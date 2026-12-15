"""Writes or checks robots/<robot>.py from the robot's URDF, its USD and a rosbag of it standing on flat ground.
See README.md."""

from __future__ import annotations

import argparse
import importlib
import re
import sys
from pathlib import Path
from typing import NamedTuple
from xml.etree import ElementTree

import numpy as np
import torch

ROBOTS = Path(__file__).resolve().parent
sys.path[:0] = [str(ROBOTS.parent), str(ROBOTS.parent / "deploy")]
import sensors  # noqa: E402
from calibration import fit  # noqa: E402
from calibration.fit import ground_plane  # noqa: E402
from calibration.rosbag import LOWSTATE_JOINTS, Bag, _Cdr, cloud_points  # noqa: E402
from sensors.sensor_model import TOPICS  # noqa: E402
from terrain_reconstructor import decimate_depth  # noqa: E402

ENV_ROBOT = "/World/envs/env_.*/Robot"
MESSAGE_TYPES = {"lidar": "sensor_msgs/msg/PointCloud2", "depth": "sensor_msgs/msg/Image"}
X = np.array([1.0, 0.0, 0.0])


def rotation_rpy(rpy) -> np.ndarray:
    (cr, cp, cy), (sr, sp, sy) = np.cos(rpy), np.sin(rpy)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def rotation_vector(vector) -> np.ndarray:
    angle = np.linalg.norm(vector)
    if angle < 1e-12:
        return np.eye(3)
    x, y, z = vector / angle
    k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + np.sin(angle) * k + (1.0 - np.cos(angle)) * k @ k


def rotation_xyzw(quaternion) -> np.ndarray:
    x, y, z, w = np.asarray(quaternion, dtype=float) / np.linalg.norm(quaternion)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def quaternion_xyzw(rotation: np.ndarray) -> np.ndarray:
    m = rotation
    i = int(np.argmax([m[0, 0], m[1, 1], m[2, 2], np.trace(m)]))
    if i == 3:
        w = np.sqrt(1.0 + np.trace(m)) / 2
        q = np.array([m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1], 4 * w * w]) / (4 * w)
    else:
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2 * np.sqrt(1.0 + m[i, i] - m[j, j] - m[k, k])
        q = np.zeros(4)
        q[i], q[j], q[k], q[3] = s / 4, (m[j, i] + m[i, j]) / s, (m[k, i] + m[i, k]) / s, (m[k, j] - m[j, k]) / s
    return q if q[3] >= 0 else -q


def heading_frame(forward: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Columns: forward projected on the plane normal to up, left, up."""
    forward = forward - (forward @ up) * up
    forward = forward / np.linalg.norm(forward)
    return np.stack((forward, np.cross(up, forward), up), axis=1)


def aligning(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    axis = np.cross(a, b)
    if not axis.any():
        return np.eye(3)
    return rotation_vector(axis / np.linalg.norm(axis) * np.arctan2(np.linalg.norm(axis), a @ b))


class Joint(NamedTuple):
    name: str
    type: str
    parent: str
    origin: np.ndarray
    axis: np.ndarray


def _floats(element, key: str, default: str = "0 0 0") -> np.ndarray:
    text = element.get(key) if element is not None else None
    return np.array([float(value) for value in (text or default).split()])


class Urdf:
    """Minimal URDF reader (plain URDF, not xacro)."""

    def __init__(self, path: str):
        robot = ElementTree.parse(path).getroot()
        self.links = {link.get("name"): link for link in robot.findall("link")}
        self.joints = {}
        for joint in robot.findall("joint"):
            origin = np.eye(4)
            origin[:3, :3] = rotation_rpy(_floats(joint.find("origin"), "rpy"))
            origin[:3, 3] = _floats(joint.find("origin"), "xyz")
            axis = _floats(joint.find("axis"), "xyz", "1 0 0")
            self.joints[joint.find("child").get("link")] = Joint(
                joint.get("name"), joint.get("type"), joint.find("parent").get("link"), origin,
                axis / max(np.linalg.norm(axis), 1e-12),
            )
        self.root = next(link for link in self.links if link not in self.joints)
        self.feet = {}
        for name, link in self.links.items():
            if "foot" in name.lower():
                sphere = link.find("collision/geometry/sphere")
                self.feet[name] = (_floats(link.find("collision/origin"), "xyz"),
                                   float(sphere.get("radius")) if sphere is not None else 0.0)

    def pose(self, link: str, base: str, angles: dict | None = None) -> np.ndarray:
        """Pose of a link in the frame of base, at the given joint angles."""

        def from_root(link: str) -> np.ndarray:
            pose = np.eye(4)
            while link != self.root:
                joint = self.joints[link]
                motion, angle = np.eye(4), (angles or {}).get(joint.name, 0.0)
                if joint.type in ("revolute", "continuous"):
                    motion[:3, :3] = rotation_vector(joint.axis * angle)
                elif joint.type == "prismatic":
                    motion[:3, 3] = joint.axis * angle
                pose, link = joint.origin @ motion @ pose, joint.parent
            return pose

        return np.linalg.inv(from_root(base)) @ from_root(link)

    def moving_joints(self) -> list[str]:
        """Actuated joints, leg by leg."""
        children = {}
        for child, joint in self.joints.items():
            children.setdefault(joint.parent, []).append(child)
        names, stack = [], [self.root]
        while stack:
            link = stack.pop()
            if link in self.joints and self.joints[link].type in ("revolute", "continuous", "prismatic"):
                names.append(self.joints[link].name)
            stack.extend(sorted(children.get(link, []), reverse=True))
        return names

    def base_height(self, base: str, angles: dict, up: np.ndarray) -> float | None:
        """Height of the base above the ground, from the feet (links named *foot*)."""
        bottoms = [(self.pose(link, base, angles) @ np.append(offset, 1.0))[:3] @ up - radius
                   for link, (offset, radius) in self.feet.items()]
        return -float(np.mean(bottoms)) if bottoms else None


class Mjcf(Urdf):
    """Minimal MJCF reader: bodies (pos, quat), one hinge or slide joint per body, sites, default classes."""

    def __init__(self, path: str):
        mujoco = ElementTree.parse(path).getroot()
        defaults = {}

        def read_defaults(element, inherited: dict) -> None:
            for child in element.findall("default"):
                classes = {tag: dict(values) for tag, values in inherited.items()}
                for item in child:
                    if item.tag != "default":
                        classes.setdefault(item.tag, {}).update(item.attrib)
                defaults[child.get("class", "main")] = classes
                read_defaults(child, classes)

        read_defaults(mujoco, {})

        def attribute(element, key: str, active: str, default: str | None = None) -> str | None:
            if key in element.attrib:
                return element.get(key)
            return defaults.get(element.get("class", active), {}).get(element.tag, {}).get(key, default)

        def frame(element) -> np.ndarray:
            unsupported = {"euler", "axisangle", "xyaxes", "zaxes"} & set(element.attrib)
            if unsupported:
                raise ValueError(f"{path}: {element.get('name')} has {sorted(unsupported)}: only pos, quat are read.")
            origin = np.eye(4)
            origin[:3, :3] = rotation_xyzw(np.roll(_floats(element, "quat", "1 0 0 0"), -1))
            origin[:3, 3] = _floats(element, "pos")
            return origin

        self.links, self.joints, self.feet = {}, {}, {}

        def walk(body, parent: str | None, active: str) -> None:
            active, name = body.get("childclass", active), body.get("name")
            self.links[name] = body
            if parent is not None:
                moving = [joint for joint in body.findall("joint")
                          if attribute(joint, "type", active, "hinge") != "free"]
                if len(moving) > 1 or (moving and _floats(moving[0], "pos").any()):
                    raise ValueError(f"{path}: body {name} needs one joint at its origin.")
                if moving:
                    kind = {"hinge": "revolute", "slide": "prismatic"}[attribute(moving[0], "type", active, "hinge")]
                    axis = np.array([float(v) for v in attribute(moving[0], "axis", active, "0 0 1").split()])
                    self.joints[name] = Joint(moving[0].get("name"), kind, parent, frame(body),
                                              axis / max(np.linalg.norm(axis), 1e-12))
                else:
                    self.joints[name] = Joint(f"{name}_fixed", "fixed", parent, frame(body), X)
            for site in body.findall("site"):
                if site.get("name"):
                    self.links[site.get("name")] = site
                    self.joints[site.get("name")] = Joint(f"{site.get('name')}_fixed", "fixed", name, frame(site), X)
            spheres = [geom for geom in body.findall("geom") if attribute(geom, "type", active, "sphere") == "sphere"]
            if "foot" in name.lower() and spheres:
                self.feet[name] = (_floats(spheres[0], "pos"), float(attribute(spheres[0], "size", active).split()[0]))
            for child in body.findall("body"):
                walk(child, name, active)

        top = mujoco.find("worldbody").findall("body")
        if len(top) != 1:
            raise ValueError(f"{path}: {len(top)} bodies in the worldbody, the robot should be the only one.")
        self.root = top[0].get("name")
        walk(top[0], None, "main")


LEGS = ("FL", "FR", "RL", "RR")


def leg_kinematics(model: Urdf, base: str) -> tuple[dict, float | None] | None:
    parts = ("hip", "thigh", "calf", "foot")
    if any(f"{leg}_{part}" not in model.links for leg in LEGS for part in parts):
        return None
    legs = []
    for leg in LEGS:
        hip, thigh, calf, foot = (model.pose(f"{leg}_{part}", base)[:3, 3] for part in parts)
        legs.append((abs(hip[0]), abs(hip[1]), abs(thigh[1] - hip[1]), thigh[2] - calf[2], calf[2] - foot[2]))
        axes = [abs(model.joints[f"{leg}_{part}"].axis) for part in parts[:3]]
        pitch = all(np.allclose(axis, (0, 1, 0), atol=1e-3) for axis in axes[1:])
        if not (np.allclose(axes[0], (1, 0, 0), atol=1e-3) and pitch):
            print(f"[WARNING] {leg}: the joints turn about {[a.round(3).tolist() for a in axes]}, the odometry assumes "
                  "x for the hip and y for the thigh and the calf.")
    legs = np.array(legs)
    if np.ptp(legs, axis=0).max() > 1e-4:
        print(f"[WARNING] The legs differ ({legs.round(4).tolist()}): LEG_KINEMATICS from FL.")
    hip_x, hip_y, offset, thigh, calf = (round(float(value), 6) for value in legs[0])
    radii = {round(model.feet[f"{leg}_foot"][1], 6) for leg in LEGS if f"{leg}_foot" in model.feet}
    if len(radii) != 1:
        print(f"[WARNING] Foot spheres {sorted(radii)}: no FOOT_RADIUS.")
    kinematics = {"hip": (hip_x, hip_y), "thigh_offset": offset, "thigh": thigh, "calf": calf}
    return kinematics, (radii.pop() if len(radii) == 1 else None)


def _kinematics_text(kinematics: dict) -> str:
    return (f'{{"hip": {kinematics["hip"]}, "thigh_offset": {kinematics["thigh_offset"]}, '
            f'"thigh": {kinematics["thigh"]}, "calf": {kinematics["calf"]}}}')


def usd_robot(path: str) -> dict:
    """Base body and visual meshes of the robot's USD, as prim expressions for the simulation."""
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(path)
    root = stage.GetDefaultPrim()
    bodies = [prim for prim in Usd.PrimRange(root) if prim.HasAPI(UsdPhysics.RigidBodyAPI)]
    boxes = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    robot = {"base": bodies[0].GetName(), "base_path": ENV_ROBOT + str(bodies[0].GetPath())[len(str(root.GetPath())):],
             "base_meshes": [], "leg_meshes": [], "base_boxes": []}
    for body in bodies:
        names, prims = [], iter(Usd.PrimRange(body))
        next(prims)
        for prim in prims:
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                prims.PruneChildren()
            elif prim.GetTypeName() == "Mesh" and UsdGeom.Imageable(prim).ComputePurpose() in ("default", "render"):
                names.append(str(prim.GetPath())[len(str(body.GetPath())) + 1:])
                if body == bodies[0]:
                    robot["base_boxes"].append(boxes.ComputeRelativeBound(prim, body).ComputeAlignedRange())
        if names:
            prefix = ENV_ROBOT + str(body.GetPath())[len(str(root.GetPath())):]
            alternatives = "|".join(re.escape(name) for name in names)
            expression = f"{prefix}/{alternatives}" if len(names) == 1 else f"{prefix}/({alternatives})"
            robot["base_meshes" if body == bodies[0] else "leg_meshes"].append(expression)
    return robot


def depth_points(data: bytes, camera) -> np.ndarray:
    """Depth image decimated as on the robot and back-projected with the model's camera (ROS optical frame)."""
    cdr = _Cdr(data)
    cdr.header()
    height, width, encoding = cdr.read("I"), cdr.read("I"), cdr.string()
    cdr.read("B")
    step, size = cdr.read("I"), cdr.read("I")
    if encoding != "16UC1":
        raise ValueError(f"A {encoding} depth image: expected 16UC1 (mm).")
    image = np.frombuffer(cdr.data[cdr.pos:cdr.pos + size], dtype="<u2").reshape(height, step // 2)[:, :width]
    depth = decimate_depth(torch.from_numpy(image.astype(np.float32) * 0.001), camera.height, camera.width).numpy()
    v, u = np.nonzero(depth > 0.0)
    z = depth[v, u].astype(np.float64)
    pixel = lambda index, size: (index + 0.5 - size / 2) / camera.focal_length  # noqa: E731
    return np.stack((pixel(u, camera.width) * z, pixel(v, camera.height) * z, z), axis=1)


def lowstate(data: bytes) -> tuple[np.ndarray, dict]:
    """IMU up vector and joint angles of a unitree_go/LowState."""
    cdr = _Cdr(data)
    for fmt in "BBBB" "II" "II" "H":
        cdr.read(fmt)
    w, x, y, z = (cdr.read("f") for _ in range(4))
    for _ in range(9):
        cdr.read("f")
    cdr.read("b")
    angles = []
    for _ in range(20):
        cdr.read("B")
        angles.append(cdr.read("f"))
        for _ in range(6):
            cdr.read("f")
        cdr.read("b")
        for _ in range(3):
            cdr.read("I")
    return rotation_xyzw((x, y, z, w))[2], dict(zip(LOWSTATE_JOINTS, angles))


def dls2_up(data: bytes) -> np.ndarray:
    cdr = _Cdr(data)
    cdr.dls2_header()
    return rotation_xyzw([cdr.read("d") for _ in range(4)])[2]


def dls2_joints(data: bytes) -> tuple[list[str], list[float]]:
    cdr = _Cdr(data)
    cdr.dls2_header()
    cdr.string()
    names = [cdr.string() for _ in range(cdr.read("I"))]
    return names, [cdr.read("d") for _ in range(cdr.read("I"))]


def standing_state(bag: Bag, joint_names: list[str] | None) -> tuple[np.ndarray, dict, list[str] | None, str]:
    """Mean IMU up vector and joint angles over the bag."""
    topic = bag.topic("unitree_go/msg/LowState", "/lowstate")
    if topic:
        states = [lowstate(data) for data in bag.messages(topic)]
        ups, angles, names, topics = [up for up, _ in states], [state for _, state in states], None, topic
    else:
        imu = bag.topic("dls2_interface/msg/Imu", "/imu")
        joints = bag.topic("dls2_interface/msg/BlindState", "/blind_state_legged")
        if not imu:
            print("[WARNING] No IMU in the bag (/lowstate, /imu): the robot is taken as level.")
        ups = [dls2_up(data) for data in bag.messages(imu)] if imu else [np.array([0.0, 0.0, 1.0])]
        messages = [dls2_joints(data) for data in bag.messages(joints)] if joints else []
        names = messages[0][0] if messages and messages[0][0] else None
        angles = [dict(zip(names or joint_names or [], values)) for _, values in messages]
        topics = ", ".join(topic for topic in (imu, joints) if topic)
    ups = np.array(ups)
    if ups.std(axis=0).max() > 0.005 or (angles and np.std([list(a.values()) for a in angles], axis=0).max() > 0.01):
        print("[WARNING] The robot moves during the bag: the check needs it standing still on flat ground.")
    mean_angles = {name: float(np.mean([a[name] for a in angles])) for name in angles[0]} if angles else {}
    return ups.mean(axis=0) / np.linalg.norm(ups.mean(axis=0)), mean_angles, names, topics


def floor_seen(position, rotation, up_sensor, ground, up_base) -> tuple[float, float]:
    """Floor tilt (deg) and depth below the base (m) with a given mount."""
    tilt = np.degrees(np.arccos(np.clip((rotation @ up_sensor) @ up_base, -1.0, 1.0)))
    return tilt, -float(np.median((ground @ rotation.T + position) @ up_base))


def fitted_mount(reference, up_sensor, sensor_height, up_base, base_height):
    """Mount that puts the floor level.

    A flat floor doesn't show the rotation about the vertical: the sensor is assumed to lean forward or
    backward as in the reference mount, never sideways."""
    position, rotation = (np.array(value, dtype=float) for value in reference)
    axis = np.eye(3)[np.argmax(np.abs(rotation.T @ up_base))]
    lean = axis - (axis @ up_sensor) * up_sensor
    if np.linalg.norm(lean) < np.sin(np.radians(2.0)):
        rotation = aligning(rotation @ up_sensor, up_base) @ rotation
    else:
        side = 1.0 if (rotation @ axis)[0] >= 0.0 else -1.0
        rotation = heading_frame(side * X, up_base) @ heading_frame(lean, up_sensor).T
    if base_height is not None:
        position[2] = (sensor_height - base_height - up_base[:2] @ position[:2]) / up_base[2]
    return position, rotation


def check_sensor(bag: Bag, name: str, model: str, references: dict, up_base, base_height, topic, count: int, rng):
    """Checks one sensor of the bag, returns the fitted mount (None without data)."""
    sensor = sensors.load(model)
    if sensor.KIND == "depth" and not hasattr(sensor, "CAMERA"):
        raise ValueError(f"{sensor.__name__} has no CAMERA (height, width, focal_length): its images cannot be read.")
    topic = topic or bag.topic(MESSAGE_TYPES[sensor.KIND], TOPICS[sensor.KIND])
    if topic is None:
        print(f"\n{name}: no {MESSAGE_TYPES[sensor.KIND]} in the bag (--topic {name}=TOPIC): not checked.")
        return None
    messages = bag.messages(topic)
    messages = [messages[i] for i in np.linspace(0, len(messages) - 1, min(count, len(messages))).astype(int)]
    points = np.concatenate(
        [cloud_points(data) if sensor.KIND == "lidar" else depth_points(data, sensor.CAMERA) for data in messages]
    )
    up_sensor, sensor_height, ground = ground_plane(points, rng)
    label, reference = next(iter(references.items()))
    position, rotation = fitted_mount(reference, up_sensor, sensor_height, up_base, base_height)
    print(f"\n{name}: {topic}, {len(messages)} messages, {len(points)} points")
    print(f"  {'mount':<34}{'floor tilt':>12}{'floor below the base':>24}")
    for name, mount in {**references, "fitted on the bag": (position, rotation)}.items():
        tilt, depth = floor_seen(*mount, up_sensor, ground, up_base)
        print(f"  {name:<34}{tilt:>8.1f} deg{depth:>22.4f} m")
    axis = np.argmax(np.abs(rotation[2]))
    print(f"  the sensor {sensor_height:.4f} m above the floor, its {'xyz'[axis]} axis "
          f"{np.degrees(np.arccos(abs(rotation[2, axis]))):.1f} deg from the base's vertical")
    source = f"x, y from {label}; rotation " + (
        "and height fitted on the floor of the bag" if base_height is not None
        else "fitted on the floor of the bag, height of the reference (CHECK: no base height without --urdf)"
    )
    print(f"  fitted: {_mount_text(position, rotation)}; {source}")
    return position, rotation, source


def _mount_text(position, rotation) -> str:
    return (f'"position": ({", ".join(f"{value:.5f}" for value in position)}), '
            f'"rotation": ({", ".join(f"{value:.5f}" for value in quaternion_xyzw(rotation))})')


def _list(items: list[str]) -> str:
    return "[\n" + "".join(f'    "{item}",\n' for item in items) + "]" if items else "[]"


def write_robot(path: Path, sources: str, usd: dict | None, base: str, mounts: dict, models: dict, joints: list,
                joints_source: str, kinematics: tuple | None, kind: str, centres: dict, masks: dict):
    sensors_text = ""
    for name, (position, rotation, source) in mounts.items():
        inside = usd is not None and any(box.Contains(tuple(position)) for box in usd["base_boxes"])
        meshes = "LEG_MESHES,  # its origin is inside BASE_MESHES" if inside else "BASE_MESHES + LEG_MESHES,"
        position_text, rotation_text = _mount_text(position, rotation).split(", \"rotation\"")
        sensor = sensors.load(models[name])
        model_text = f'        "model": "{models[name]}",\n' if models[name] != name else ""
        optical_text = ""
        if hasattr(sensor, "optical_center"):
            centre = centres.get(name) or sensor.optical_center(position, quaternion_xyzw(rotation))
            optical_text = f'        "optical_center": ({", ".join(f"{value:.5f}" for value in centre)}),\n'
        if name in masks:
            optical_text += f'        "occlusion_mask": str(Path(__file__).with_name("{masks[name]}")),\n'
        sensors_text += (f'    "{name}": {{\n        # {source}\n{model_text}        {position_text},\n'
                         f'        "rotation"{rotation_text},\n        "meshes": {meshes}\n{optical_text}    }},\n')
    if kinematics is None:
        legs_text = f"LEG_KINEMATICS = None  # CHECK: the {kind} has no FL_hip, FL_thigh, FL_calf, FL_foot links\n"
    else:
        legs_text = (f"LEG_KINEMATICS = {_kinematics_text(kinematics[0])}\n"
                     f"FOOT_RADIUS = {kinematics[1]}{'  # CHECK: the feet differ' if kinematics[1] is None else ''}\n")
    base_path = usd["base_path"] if usd else f"{ENV_ROBOT}/Geometry/{base}"
    path.write_text(f'''"""The {path.stem} robot: its sensors' mounts, the meshes they see, its joints' order.
Written by robots/setup_robot.py from {sources}. Check the lines marked CHECK."""
{chr(10) + "from pathlib import Path" + chr(10) if masks else ""}
# the body the sensors are attached to{"" if usd else "  # CHECK: as in basic-locomotion's USDs (no --usd)"}
BASE_PRIM_PATH = "{base_path}"

# Visual meshes of the robot in its USD, which the sensors see{"" if usd else " (CHECK: none without --usd)"}
BASE_MESHES = {_list(usd["base_meshes"] if usd else [])}
LEG_MESHES = {_list(usd["leg_meshes"] if usd else [])}

# sensor name -> its model (sensors/<model>.py, the name if not given), its mount, position (m) and rotation
# (quaternion x, y, z, w) of its frame in the base frame, and the robot's meshes it sees
SENSORS = {{
{sensors_text}}}

# legs of the {kind} (m): hip joints at (+-x, +-y) from the base, thigh joint offset sideways, thigh and calf lengths;
# the foot sphere's radius
{legs_text}
# the joints in the order of the robot's /blind_state_legged messages ({joints_source})
MESSAGE_JOINT_NAMES = {_list(joints)}

# (noise std, bias std) of the IMU and joint readings  # CHECK: the Go2's
PROPRIO_NOISE = {importlib.import_module("robots.go2").PROPRIO_NOISE}
''')


def save_mask(path: Path, result: dict) -> None:
    np.savez(path, mask=result["mask"], theta=fit.THETA, phi=fit.PHI, threshold=fit.MASK_THRESHOLD,
             days=np.array(result["days"]))


def report_fit(name: str, result: dict, references: dict, spec: dict | None, file_label: str) -> None:
    position, rotation = result["position"], result["rotation"]
    for label, (reference_position, reference_rotation) in references.items():
        angle = np.degrees(np.arccos(np.clip((np.trace(reference_rotation.T @ rotation) - 1.0) / 2.0, -1.0, 1.0)))
        height = (position[2] - reference_position[2]) * 1000
        print(f"  vs {label}: rotation {angle:.2f} deg apart, height {height:+.1f} mm")
    mask = result["mask"]
    line = f"  occlusion mask: {int(mask.sum())} bins of {mask.size} (rosbag x state: {', '.join(result['days'])})"
    path = spec.get("occlusion_mask") if spec else None
    if isinstance(path, str) and Path(path).exists():
        current = np.load(path)["mask"]
        if current.shape == mask.shape:
            line += (f"; {file_label} {int(current.sum())}: {int((mask & ~current).sum())} only fitted, "
                     f"{int((current & ~mask).sum())} only in the file")
    print(line)
    print(f"  fitted: {_mount_text(position, rotation)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--urdf", help="The robot's URDF (plain, not xacro).")
    parser.add_argument("--mjcf", help="The robot's MJCF (basic-locomotion's robot_model/<robot>/<robot>.xml), "
                        "instead of --urdf.")
    parser.add_argument("--usd", help="The robot's USD (basic-locomotion's robot_model/<robot>/generated_usd).")
    parser.add_argument("--bag", help="rosbag2 (sqlite3) of the robot standing still on flat ground.")
    parser.add_argument("--calibration", help="File of calibration/extract.py: the LiDARs' rotation, height and "
                        "occlusion mask fitted on its rosbags.")
    parser.add_argument("--sensor", action="append", default=[],
                        help="NAME[:MODEL]=LINK: a sensor, its model of sensors/ (default NAME), its link or site.")
    parser.add_argument("--topic", action="append", default=[], help="NAME=TOPIC, if not the default of its kind.")
    parser.add_argument("--messages", type=int, default=40, help="Sensor messages of the bag used (evenly spaced).")
    parser.add_argument("--name_robot", help="robots/<name>.py: checked if it exists, else written.")
    args = parser.parse_args()

    existing = None
    if args.name_robot:
        if not args.name_robot.isidentifier():
            parser.error(f"--name_robot {args.name_robot}: use a Python name (letters, digits, _).")
        if (ROBOTS / f"{args.name_robot}.py").exists():
            existing = importlib.import_module(f"robots.{args.name_robot}")
        elif not (args.urdf or args.mjcf):
            parser.error(f"robots/{args.name_robot}.py does not exist: writing it needs --urdf or --mjcf.")
    if args.urdf and args.mjcf:
        parser.error("Give the robot's --urdf or its --mjcf, not both.")
    links, models = {}, {}
    for item in args.sensor:
        sensor, link = item.split("=", 1) if "=" in item else (item, None)
        name, model = sensor.split(":", 1) if ":" in sensor else (sensor, None)
        links[name] = link
        if model:
            models[name] = model
    links = links or dict.fromkeys(getattr(existing, "SENSORS", {}))
    if not links:
        parser.error("Name the sensors: --sensor NAME[:MODEL]=LINK.")
    for name in links:
        models.setdefault(name, getattr(existing, "SENSORS", {}).get(name, {}).get("model", name))

    kind = "URDF" if args.urdf else "MJCF"
    urdf = Urdf(args.urdf) if args.urdf else Mjcf(args.mjcf) if args.mjcf else None
    usd = usd_robot(args.usd) if args.usd else None
    base = kinematics = None
    if urdf:
        base = usd["base"] if usd and usd["base"] in urdf.links else urdf.root
        print(f"{kind} {args.urdf or args.mjcf}: base link {base}, moving joints {urdf.moving_joints()}")
        if usd and base != usd["base"]:
            print(f"[WARNING] The USD's base body {usd['base']} is not a {kind} link: the mounts are in the frame of the "
                  f"{kind}'s root {base}, CHECK it is the same.")
        kinematics = leg_kinematics(urdf, base)
        if kinematics is None:
            print("[WARNING] No FL_hip, FL_thigh, FL_calf, FL_foot links (and the other legs): no LEG_KINEMATICS.")
        else:
            print(f"LEG_KINEMATICS {_kinematics_text(kinematics[0])}, FOOT_RADIUS {kinematics[1]}")
    if usd:
        print(f"USD {args.usd}: base {usd['base_path']}, {len(usd['base_meshes'])} + {len(usd['leg_meshes'])} "
              "mesh expressions (base + others)")

    mounts = {}
    for name, link in links.items():
        mounts[name] = {}
        if urdf and link:
            if link not in urdf.links:
                parser.error(f"--sensor {name}={link}: {link} is not a link of {args.urdf or args.mjcf}.")
            pose = urdf.pose(link, base)
            mounts[name][f"{kind} (link {link})"] = (pose[:3, 3], pose[:3, :3])
        if name in getattr(existing, "SENSORS", {}):
            mount = existing.SENSORS[name]
            mounts[name][f"robots/{args.name_robot}.py"] = (
                np.array(mount["position"]), rotation_xyzw(mount["rotation"])
            )
        if not mounts[name]:
            parser.error(f"No mount of {name} to check: give its link (--sensor {name}=LINK).")

    joints, joints_source = (urdf.moving_joints() if urdf else None), f"the {kind}'s order: CHECK against the robot"
    fitted = {}
    if args.bag:
        bag = Bag(args.bag)
        up_base, angles, message_joints, state_topics = standing_state(
            bag, getattr(existing, "MESSAGE_JOINT_NAMES", None) or joints
        )
        if message_joints:
            joints, joints_source = message_joints, f"as in {Path(args.bag).name}"
        if urdf and angles and not set(angles) & set(urdf.moving_joints()):
            print(f"[WARNING] The joints of the bag ({list(angles)[:3]}...) are not the URDF's: no base height.")
            angles = {}
        base_height = urdf.base_height(base, angles, up_base) if urdf and angles else None
        tilt = np.degrees(np.arccos(np.clip(up_base[2], -1.0, 1.0)))
        print(f"bag {args.bag}: {state_topics or 'no IMU or joints'}; base tilted {tilt:.1f} deg"
              + (f", {base_height:.4f} m above the floor (feet of the URDF)" if base_height is not None else ""))
        topics, rng = dict(item.split("=", 1) for item in args.topic), np.random.default_rng(0)
        kinds = {name: sensors.load(models[name]).KIND for name in mounts}
        for name, references in mounts.items():
            if name not in topics and list(kinds.values()).count(kinds[name]) > 1:
                print(f"\n{name}: several sensors of its kind, give its topic (--topic {name}=TOPIC): not checked.")
                continue
            result = check_sensor(bag, name, models[name], references, up_base, base_height, topics.get(name),
                                  args.messages, rng)
            if result is not None:
                fitted[name] = result

    results = {}
    if args.calibration:
        if args.bag:
            parser.error("Give --bag or --calibration, not both.")
        legs = getattr(existing, "LEG_KINEMATICS", None) or (kinematics[0] if kinematics else None)
        foot_radius = getattr(existing, "FOOT_RADIUS", None) or (kinematics[1] if kinematics else None)
        if legs is None or foot_radius is None:
            parser.error("--calibration needs LEG_KINEMATICS and FOOT_RADIUS: robots/<robot>.py, --urdf or --mjcf.")
        header, sessions = fit.load(args.calibration)
        body, rng = fit.Body(legs, foot_radius), np.random.default_rng(0)
        print(f"calibration {args.calibration}: {len(sessions)} rosbags ({', '.join(s.name for s in sessions)}), "
              f"LiDARs {list(header['sensors'])}")
        for name, references in mounts.items():
            sensor = sensors.load(models[name])
            if name not in header["sensors"] or not hasattr(sensor, "pattern"):
                print(f"\n{name}: not an L2 of the calibration file, not fitted.")
                continue
            label, reference = next(iter(references.items()))
            print(f"\n{name}: x, y from {label}", flush=True)
            results[name] = fit.fit_mount(sessions, name, body, reference, sensor.pattern(), rng)
            fitted[name] = (results[name]["position"], results[name]["rotation"],
                            f"rotation, height fitted on {Path(args.calibration).name}; x, y from {label}")
            report_fit(name, results[name], references, getattr(existing, "SENSORS", {}).get(name),
                       f"robots/{args.name_robot}.py")

    if existing:
        for name, result in results.items():
            path = Path(args.calibration).with_name(f"{Path(args.calibration).stem}_{name}_occlusion.npz")
            save_mask(path, result)
            print(f"{name}: occlusion mask written to {path}")
        if kinematics:
            for key, value in (("LEG_KINEMATICS", kinematics[0]), ("FOOT_RADIUS", kinematics[1])):
                current = getattr(existing, key, None)
                print(f"{key}: robots/{args.name_robot}.py {current}"
                      + ("" if current == value else f", {kind} {value}"))
        for name in links:
            spec, sensor = existing.SENSORS.get(name), sensors.load(models[name])
            if spec and hasattr(sensor, "optical_center"):
                centre = sensor.optical_center(spec["position"], spec["rotation"])
                print(f"{name}: optical_center {spec.get('optical_center')} in robots/{args.name_robot}.py, "
                      f"({', '.join(f'{value:.5f}' for value in centre)}) from its mount and the sensor's manual")
        print(f"\nrobots/{args.name_robot}.py exists: checked, not written.")
    elif args.name_robot:
        link_source = f"the {kind} link {{}}: CHECK it is the frame of the sensor's data"
        chosen = {
            name: fitted.get(name) or (*mounts[name][f"{kind} (link {link})"], link_source.format(link))
            for name, link in links.items()
        }
        centres = {name: tuple(float(v) for v in mounts[name][f"{kind} (link {link})"][0])
                   for name, link in links.items() if urdf and link}
        masks = {name: f"{args.name_robot}_{name}_occlusion.npz" for name in results}
        for name, result in results.items():
            save_mask(ROBOTS / masks[name], result)
        path = ROBOTS / f"{args.name_robot}.py"
        sources = ", ".join(Path(name).name for name in (args.urdf or args.mjcf, args.usd, args.bag or args.calibration)
                            if name)
        write_robot(path, sources, usd, base, chosen, models, joints, joints_source, kinematics, kind, centres, masks)
        print(f"\nWrote {path}: check the lines marked CHECK.")


if __name__ == "__main__":
    main()
