"""Fits on the file of calibration/extract.py: the robot's motion and floor, a LiDAR's mount, its range errors and the
directions the robot's body stops. The methods of the Go2's L2 estimation (2026-11)."""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import robots  # noqa: E402
from sensors import lidar_grid  # noqa: E402
from sensors.odometry import feet  # noqa: E402

FORCE_STANCE = 30.0
STANDING_JOINT_SPEED = 0.2
FAR_FLOOR = (0.8, 1.6)
GO2_LEGS = robots.load("go2").LEG_KINEMATICS
MASK_BODY = ((-0.32, 0.36), 0.13, -0.13)
MASK_ROBOT = ((-0.5, 0.45), 0.25)
LEG_RADIUS = 0.06
PROFILE_EDGES = np.arange(0.30, 1.21, 0.01)
THETA = np.concatenate((np.arange(0.0, 80.0, 2.0), np.arange(80.0, 90.01, 1.0)))
PHI = np.arange(-180.0, 180.01, 3.0)
MASK_THRESHOLD = 0.3


class Cloud:
    def __init__(self, arrays: dict, prefix: str, every: int):
        self.t, self.stamp, self.every = arrays[f"{prefix}/t"], arrays[f"{prefix}/stamp"], every
        self.points = arrays[f"{prefix}/points"]
        self.starts = np.concatenate(([0], np.cumsum(arrays[f"{prefix}/count"])))
        self.period = float(np.median(np.diff(self.stamp))) / every

    def __len__(self) -> int:
        return len(self.t)

    def scan(self, i: int) -> np.ndarray:
        return self.points[self.starts[i]:self.starts[i + 1]].astype(np.float64)


class Session:
    def __init__(self, arrays: dict, index: int, header: dict):
        self.name = header["bags"][index]["name"]
        state = f"bag{index}/state"
        self.t, self.orientation = arrays[f"{state}/t"], arrays[f"{state}/orientation"]
        self.q, self.qd, self.force = arrays[f"{state}/q"], arrays[f"{state}/qd"], arrays[f"{state}/foot_force"]
        self.clouds = {name: Cloud(arrays, f"bag{index}/{name}", header["every"]) for name in header["sensors"]}
        share = (self.force > FORCE_STANCE).mean(axis=0)
        self.working = share > 0.5 * np.median(share)
        self.feet = header["state"]["feet"]

    def at(self, times) -> np.ndarray:
        return np.clip(np.searchsorted(self.t, times, side="right") - 1, 0, len(self.t) - 1)

    def up(self, index) -> np.ndarray:
        return Rotation.from_quat(self.orientation[index]).inv().apply([0.0, 0.0, 1.0])

    def stance(self, index) -> np.ndarray:
        return (self.force[index] > FORCE_STANCE) & self.working


def load(path: str | Path) -> tuple[dict, list[Session]]:
    with np.load(path) as data:
        header = json.loads(str(data["header"]))
        arrays = {key: data[key] for key in data.files if key != "header"}
    return header, [Session(arrays, index, header) for index in range(len(header["bags"]))]


class Body:
    def __init__(self, kinematics: dict, foot_radius: float):
        self.kinematics, self.foot_radius = kinematics, foot_radius
        sx = kinematics["hip"][0] / GO2_LEGS["hip"][0]
        sy = (kinematics["hip"][1] + kinematics["thigh_offset"]) / (GO2_LEGS["hip"][1] + GO2_LEGS["thigh_offset"])
        sz = (kinematics["thigh"] + kinematics["calf"]) / (GO2_LEGS["thigh"] + GO2_LEGS["calf"])
        box = lambda b: ((b[0][0] * sx, b[0][1] * sx), b[1] * sy, b[2] * sz)  # noqa: E731
        self.mask_body = box(MASK_BODY)
        self.mask_robot = ((MASK_ROBOT[0][0] * sx, MASK_ROBOT[0][1] * sx), MASK_ROBOT[1] * sy)
        self.leg_radius = LEG_RADIUS * sz

    def feet(self, q) -> np.ndarray:
        return feet(torch.as_tensor(np.ascontiguousarray(q), dtype=torch.float64), self.kinematics).numpy()

    def legs(self, q) -> np.ndarray:
        q, k = torch.as_tensor(np.ascontiguousarray(q), dtype=torch.float64), self.kinematics
        parts = [feet(q, {**k, "thigh": 0.0, "calf": 0.0}), feet(q, {**k, "calf": 0.0}), feet(q, k)]
        return torch.stack(parts, dim=-2).numpy()

    def near_legs(self, points: np.ndarray, legs: np.ndarray) -> np.ndarray:
        near = np.zeros(len(points), dtype=bool)
        for hip, knee, foot in legs:
            for a, b in ((hip, knee), (knee, foot)):
                u = np.clip(((points - a) @ (b - a)) / ((b - a) @ (b - a)), 0.0, 1.0)
                near |= np.linalg.norm(points - (a + u[:, None] * (b - a)), axis=1) < self.leg_radius
        return near


def in_box(points: np.ndarray, box) -> np.ndarray:
    (x_min, x_max), y_max, z_min = box
    return (points[:, 0] > x_min) & (points[:, 0] < x_max) & (np.abs(points[:, 1]) < y_max) & (points[:, 2] > z_min)


def yaw_frames(up: np.ndarray) -> np.ndarray:
    return lidar_grid.yaw_frame(torch.as_tensor(-np.atleast_2d(up), dtype=torch.float64)).numpy()


def transform(position, rotation: np.ndarray) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, :3], matrix[:3, 3] = rotation, position
    return matrix


def group_medians(values: np.ndarray, groups: np.ndarray, size: int, min_count: int) -> tuple[np.ndarray, np.ndarray]:
    order = np.lexsort((values, groups))
    values, groups = values[order], groups[order]
    counts = np.bincount(groups, minlength=size)
    starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
    medians = np.full(size, np.nan)
    full = np.nonzero(counts >= min_count)[0]
    medians[full] = (values[starts[full] + (counts[full] - 1) // 2] + values[starts[full] + counts[full] // 2]) / 2
    return medians, counts


def ground_plane(points: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, float, np.ndarray]:
    """Floor plane (RANSAC + least squares): normal in the sensor frame, sensor height, floor points."""
    points = points[np.linalg.norm(points, axis=1) < 2.5]
    sample = points[rng.choice(len(points), min(len(points), 20000), replace=False)]
    best = (0, None, None)
    for _ in range(1000):
        a, b, c = sample[rng.choice(len(sample), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        if np.linalg.norm(normal) > 1e-9:
            normal /= np.linalg.norm(normal)
            count = int((np.abs((sample - a) @ normal) < 0.02).sum())
            best = max(best, (count, a, normal), key=lambda candidate: candidate[0])
    _, a, normal = best
    ground = points[np.abs((points - a) @ normal) < 0.02]
    centre = ground.mean(axis=0)
    normal = np.linalg.svd(ground - centre, full_matrices=False)[2][-1]
    height = -normal @ centre
    return (normal, height, ground) if height > 0 else (-normal, -height, ground)


def scan_plane(points: np.ndarray, rng: np.random.Generator, iterations: int = 200, tolerance: float = 0.02):
    best, best_count = None, 0
    for _ in range(iterations):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        if np.linalg.norm(normal) < 1e-9:
            continue
        normal /= np.linalg.norm(normal)
        count = np.sum(np.abs((points - a) @ normal) < tolerance)
        if count > best_count:
            best, best_count = (a, normal), count
    a, normal = best
    inliers = points[np.abs((points - a) @ normal) < tolerance]
    centre = inliers.mean(axis=0)
    normal = np.linalg.svd(inliers - centre, full_matrices=False)[2][-1]
    height = -normal @ centre
    share = len(inliers) / len(points)
    return (normal, height, share) if height > 0 else (-normal, -height, share)


def odometry(session: Session, body: Body, rate: float = 100.0):
    stride = max(1, int(round(1.0 / (rate * np.median(np.diff(session.t))))))
    keep = np.arange(0, len(session.t), stride)
    keep = keep[np.r_[True, np.diff(session.t[keep]) > 0]]
    rotation = Rotation.from_quat(session.orientation[keep])
    world = np.einsum("nij,nkj->nki", rotation.as_matrix(), body.feet(session.q[keep]))
    stance = session.stance(keep)
    position = np.zeros((len(keep), 3))
    for k in range(1, len(keep)):
        both = stance[k] & stance[k - 1]
        if both.any():
            position[k] = position[k - 1] + (world[k - 1, both] - world[k, both]).mean(axis=0)
        else:
            position[k] = position[k - 1] + (position[k - 1] - position[k - 2] if k > 1 else 0.0)
    return session.t[keep], rotation, position


def icp_pairs(cloud: Cloud, motion, reference, gaps=(4, 8)) -> dict:
    import open3d as o3d

    t, rotation, position = motion
    slerp = Slerp(t, rotation)
    times = cloud.t - cloud.period / 2
    inside = (times > t[0]) & (times < t[-1])
    continuous = np.r_[np.diff(cloud.t) < 1.5 * cloud.period * cloud.every, False]
    steps = sorted({max(1, round(gap / cloud.every)) for gap in gaps})
    mount = transform(*reference)
    registration = o3d.pipelines.registration
    criteria = registration.ICPConvergenceCriteria(max_iteration=60)
    method = registration.TransformationEstimationPointToPlane()
    cache = {}

    def pose(time: float) -> np.ndarray:
        return transform([np.interp(time, t, position[:, k]) for k in range(3)], slerp([time]).as_matrix()[0])

    def scan(i: int):
        if i not in cache:
            p = cloud.scan(i)
            r = np.linalg.norm(p, axis=1)
            points = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(p[(r > 0.6) & (r < 8.0)]))
            points = points.voxel_down_sample(0.03)
            points.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.12, max_nn=20))
            cache[i] = points
        return cache[i]

    base, lidar, quality, start = [], [], [], []
    for i in np.nonzero(inside)[0]:
        for step in steps:
            j = i + step
            if j >= len(times) or not inside[j] or not continuous[i:j].all():
                continue
            if min(len(scan(i).points), len(scan(j).points)) < 100:
                continue
            relative = np.linalg.inv(pose(times[i])) @ pose(times[j])
            result = registration.registration_icp(scan(j), scan(i), 0.15, np.linalg.inv(mount) @ relative @ mount,
                                                   method, criteria)
            result = registration.registration_icp(scan(j), scan(i), 0.05, result.transformation, method, criteria)
            base.append(relative[:3, :3])
            lidar.append(np.asarray(result.transformation)[:3, :3])
            quality.append((result.fitness, result.inlier_rmse))
            start.append(times[i])
        for k in [k for k in cache if k < i]:
            del cache[k]
    if not base:
        return {"base": np.zeros((0, 3)), "lidar": np.zeros((0, 3)), "quality": np.zeros((0, 2)), "time": np.zeros(0)}
    return {"base": Rotation.from_matrix(np.array(base)).as_rotvec(),
            "lidar": Rotation.from_matrix(np.array(lidar)).as_rotvec(), "quality": np.array(quality),
            "time": np.array(start)}


def hand_eye(pairs: dict) -> tuple[np.ndarray, np.ndarray, int]:
    angle_base = np.degrees(np.linalg.norm(pairs["base"], axis=1))
    angle_lidar = np.degrees(np.linalg.norm(pairs["lidar"], axis=1))
    use = (angle_base > 4.0) & (np.abs(angle_base - angle_lidar) < 1.5)
    if use.sum() < 30:
        raise SystemExit(f"[ERROR] Only {use.sum()} pairs of LiDAR messages turn more than 4 deg as the legs say: "
                         "the rotation needs the robot walking and turning on the spot (~60 s), walls within 8 m.")
    u, s, vt = np.linalg.svd(pairs["lidar"][use].T @ pairs["base"][use])
    if s[2] < 0.03 * s[0]:
        raise SystemExit(f"[ERROR] The robot turns about one axis only (singular values {np.round(s, 3)}): walk, so "
                         "the trunk also rolls and pitches.")
    d = np.diag([1.0, 1.0, np.sign(np.linalg.det(vt.T @ u.T))])
    return vt.T @ d @ u.T, s, int(use.sum())


def flat_windows(session: Session, cloud: Cloud, body: Body, rng: np.random.Generator, length: float = 1.0):
    windows = []
    for start in np.arange(cloud.t[0], cloud.t[-1], length):
        index = np.nonzero((cloud.t >= start) & (cloud.t < start + length))[0]
        if len(index) < max(2, 10 // cloud.every):
            continue
        p = np.concatenate([cloud.scan(i) for i in index])
        r = np.linalg.norm(p, axis=1)
        far = (r > FAR_FLOOR[0]) & (r < FAR_FLOOR[1])
        if far.sum() < 500:
            continue
        samples = np.nonzero((session.t >= start) & (session.t < start + length))[0][::10]
        if len(samples) < 5:
            continue
        up = session.up(samples)
        bottoms = np.einsum("nfj,nj->nf", body.feet(session.q[samples]), up) - body.foot_radius
        stance = session.stance(samples)
        ok = stance.sum(axis=1) >= 2
        if ok.sum() < 5:
            continue
        heights = np.array([-b[s].mean() for b, s in zip(bottoms[ok], stance[ok])])
        spreads = np.array([np.ptp(b[s]) for b, s in zip(bottoms[ok], stance[ok])])
        normal, distance, ground = ground_plane(p[far], rng)
        mean_up = up[ok].mean(axis=0)
        windows.append({"session": session.name, "start": start, "normal": normal, "distance": distance,
                        "inliers": len(ground) / far.sum(), "up": mean_up / np.linalg.norm(mean_up),
                        "base": np.median(heights), "feet_spread": np.median(spreads), "base_std": np.std(heights)})
    return windows


def is_flat(window: dict) -> bool:
    return window["inliers"] > 0.6 and window["feet_spread"] < 0.02 and window["base_std"] < 0.01


def window_height(window: dict, xy) -> float:
    return (window["distance"] - window["base"] - window["up"][:2] @ np.asarray(xy)) / window["up"][2]


def refine_rotation(initial: np.ndarray, pairs: dict, windows: list[dict], rng: np.random.Generator, boots: int = 100):
    keep = np.degrees(np.linalg.norm(pairs["base"] - pairs["lidar"] @ initial.T, axis=1)) < 1.5
    a_base, a_lidar = pairs["base"][keep], pairs["lidar"][keep]
    if len(windows) < 5:
        raise SystemExit(f"[ERROR] {len(windows)} s of flat floor with the stance feet level: stand the robot still on "
                         "flat floor, nothing within 1.6 m (~30 s).")
    normals, ups = np.array([w["normal"] for w in windows]), np.array([w["up"] for w in windows])
    weight = np.sqrt(len(a_base) / len(normals))

    def solve(i, j, start):
        def residual(v):
            rotation = Rotation.from_rotvec(v).as_matrix()
            return np.concatenate(((a_base[i] - a_lidar[i] @ rotation.T).ravel(),
                                   (normals[j] - ups[j] @ rotation).ravel() * weight))

        return least_squares(residual, start, loss="soft_l1", f_scale=0.02).x

    fitted = solve(np.arange(len(a_base)), np.arange(len(normals)), Rotation.from_matrix(initial).as_rotvec())
    rotation = Rotation.from_rotvec(fitted)
    spread = [np.degrees((Rotation.from_rotvec(solve(rng.choice(len(a_base), len(a_base)),
                                                     rng.choice(len(normals), len(normals)), fitted)).inv()
                          * rotation).magnitude()) for _ in range(boots)]
    floor = np.degrees(np.arccos(np.clip(np.sum(normals * (ups @ rotation.as_matrix()), axis=1), -1.0, 1.0)))
    return rotation.as_matrix(), {"pairs": len(a_base), "windows": len(normals), "bootstrap": float(np.median(spread)),
                                  "floor": float(np.median(floor))}


def floor_profile(clouds: dict, rng: np.random.Generator):
    bins = len(PROFILE_EDGES) - 1
    excess, true, owner = [], [], []
    for k, cloud in enumerate(clouds.values()):
        for i in range(len(cloud)):
            p = cloud.scan(i)
            r = np.linalg.norm(p, axis=1)
            far = (r > FAR_FLOOR[0]) & (r < FAR_FLOOR[1])
            if far.sum() < 300:
                continue
            normal, h, share = scan_plane(p[far], rng)
            if share < 0.6:
                continue
            cos = -(p / r[:, None]) @ normal
            ok = cos > 0.3
            distance = h / cos[ok]
            e = r[ok] - distance
            keep = np.abs(e) < 0.2
            excess.append(e[keep]), true.append(distance[keep]), owner.append(np.full(keep.sum(), k))
    if not excess:
        raise SystemExit(f"[ERROR] No LiDAR message sees flat floor at {FAR_FLOOR[0]}-{FAR_FLOOR[1]} m: record on "
                         "flat floor, nothing within 1.6 m of the robot.")
    excess, true, owner = np.concatenate(excess), np.concatenate(true), np.concatenate(owner)
    b = np.digitize(true, PROFILE_EDGES) - 1
    ok = (b >= 0) & (b < bins)
    excess, b, owner = excess[ok], b[ok], owner[ok]
    profiles = np.stack([group_medians(excess[owner == k], b[owner == k], bins, 201)[0] for k in range(len(clouds))])
    centre, _ = group_medians(excess, b, bins, 1)
    noise = group_medians(np.abs(excess - centre[b]), b, bins, 501)[0] * 1.4826
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmedian(profiles, axis=0)
    return PROFILE_EDGES[:-1] + 0.005, profiles, mean, noise


def bins(u: np.ndarray) -> np.ndarray:
    theta = np.degrees(np.arccos(np.clip(u[:, 2], -1.0, 1.0)))
    phi = np.degrees(np.arctan2(u[:, 1], u[:, 0]))
    i = np.digitize(theta, THETA) - 1
    j = np.clip(np.digitize(phi, PHI) - 1, 0, len(PHI) - 2)
    return np.where((i >= 0) & (i < len(THETA) - 1), i * (len(PHI) - 1) + j, -1)


def bin_directions() -> np.ndarray:
    theta = np.radians((THETA[:-1] + THETA[1:]) / 2)[:, None]
    phi = np.radians((PHI[:-1] + PHI[1:]) / 2)[None, :]
    u = np.broadcast_arrays(np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta))
    return np.stack(u, axis=-1).reshape(-1, 3)


def firings(pattern, messages: int = 3000) -> np.ndarray:
    from sensors.unitree_l2_lidar import unitree_l2_scan

    count = np.zeros((len(THETA) - 1) * (len(PHI) - 1))
    for start in range(0, messages, 200):
        t_end = (torch.arange(start, start + 200, dtype=torch.float64) + 1) * pattern.message_period
        directions, _, valid = unitree_l2_scan(pattern, t_end)
        b = bins(directions[valid].numpy().astype(np.float64))
        count += np.bincount(b[b >= 0], minlength=len(count))
    return count / messages


def direction_counts(session: Session, cloud: Cloud, body: Body, rotation: np.ndarray, position, lift: float) -> dict:
    size = (len(THETA) - 1) * (len(PHI) - 1)
    kinds, states = ("body", "leg", "floor", "clear"), ("stand", "walk")
    out = {f"{kind}_{state}": np.zeros(size) for kind in kinds for state in states}
    out["messages_stand"] = out["messages_walk"] = 0
    (x_min, x_max), y_max = body.mask_robot
    for i, j in enumerate(session.at(cloud.t)):
        p = cloud.scan(i)
        if len(p) == 0:
            continue
        state = "stand" if np.abs(session.qd[j]).max() < STANDING_JOINT_SPEED else "walk"
        d = p - (0.0, 0.0, lift)
        b = bins(d / np.linalg.norm(d, axis=1, keepdims=True))
        base = p @ rotation.T + position
        legs = body.legs(session.q[j])
        hit_body = in_box(base, body.mask_body)
        leg = ~hit_body & body.near_legs(base, legs)
        frame = yaw_frames(session.up(j))[0]
        floor_z = np.sort(legs[:, 2] @ frame[:, 2])[:3].mean() - body.foot_radius
        height = base @ frame[:, 2] - floor_z
        floor = ~leg & (height > -0.13) & (height < 0.05)
        level = base @ frame
        inside = (level[:, 0] > x_min) & (level[:, 0] < x_max) & (np.abs(level[:, 1]) < y_max)
        clear = (floor | ~inside | (height < -0.13)) & ~leg
        for kind, keep in (("body", hit_body), ("leg", leg), ("floor", floor), ("clear", clear)):
            k = keep & (b >= 0)
            out[f"{kind}_{state}"] += np.bincount(b[k], minlength=size)
        out[f"messages_{state}"] += 1
    return out


def occlusion_mask(counts: dict, fire: np.ndarray, threshold: float = MASK_THRESHOLD):
    ratios = {}
    for name, c in counts.items():
        for state in ("stand", "walk"):
            if c[f"messages_{state}"] >= 100:
                with np.errstate(invalid="ignore", divide="ignore"):
                    ratios[f"{name} {state}"] = c[f"clear_{state}"] / (c[f"messages_{state}"] * fire)
    if not ratios:
        raise SystemExit("[ERROR] No rosbag has 100 LiDAR messages standing or walking: record longer.")
    sampled = fire * 100 > 1.0
    mask = sampled & (np.nanmax(np.stack(list(ratios.values())), axis=0) < threshold)
    return mask.reshape(len(THETA) - 1, len(PHI) - 1), list(ratios)


def dropout(cloud: Cloud, pattern, messages: int = 3000) -> float:
    from sensors.unitree_l2_lidar import unitree_l2_scan

    t_end = (torch.arange(messages, dtype=torch.float64) + 1) * pattern.message_period
    expected = float(unitree_l2_scan(pattern, t_end)[2].sum(dim=1).double().mean())
    return float(1.0 - np.percentile(np.diff(cloud.starts), 95) / expected)


def fit_mount(sessions: list[Session], name: str, body: Body, reference, pattern, rng: np.random.Generator) -> dict:
    position, rotation = (np.asarray(value, dtype=float) for value in reference)
    lift = pattern.optical_center_height
    for session in sessions:
        if not session.working.all():
            broken = [foot for foot, ok in zip(session.feet, session.working) if not ok]
            print(f"  [WARNING] {session.name}: the foot force of {broken} rarely reaches {FORCE_STANCE:.0f}: "
                  "taken as never on the ground", flush=True)
    pairs = []
    for session in sessions:
        pairs.append(icp_pairs(session.clouds[name], odometry(session, body), (position, rotation)))
        print(f"  {session.name}: {len(pairs[-1]['base'])} pairs of LiDAR messages registered (ICP)", flush=True)
    pairs = {key: np.concatenate([p[key] for p in pairs]) for key in pairs[0]}
    initial, singular, used = hand_eye(pairs)
    windows = [w for session in sessions for w in flat_windows(session, session.clouds[name], body, rng)]
    flat = [w for w in windows if is_flat(w)]
    rotation, stats = refine_rotation(initial, pairs, flat, rng)
    stats.update(hand_eye_pairs=used, singular=singular, hand_eye=initial, windows_all=len(windows))
    heights = {}
    for window in flat:
        heights.setdefault(window["session"], []).append(window_height(window, position[:2]))
    z = float(np.median([np.median(values) for values in heights.values()]))
    print(f"  rotation: {used} hand-eye pairs (singular values {np.round(singular, 2)}), {len(flat)} of "
          f"{len(windows)} 1 s windows on flat floor; bootstrap {stats['bootstrap']:.2f} deg, floor normals off by "
          f"{stats['floor']:.2f} deg", flush=True)
    print(f"  height {z:+.4f} m, median of the rosbags: " + ", ".join(
        f"{bag} {np.median(values):+.4f} ({len(values)} s)" for bag, values in heights.items()), flush=True)
    position = np.array([position[0], position[1], z])
    counts = {s.name: direction_counts(s, s.clouds[name], body, rotation, position, lift) for s in sessions}
    fire = firings(pattern)
    mask, days = occlusion_mask(counts, fire)
    return {"position": position, "rotation": rotation, "rotation_stats": stats, "heights": heights, "mask": mask,
            "days": days, "counts": counts, "firings": fire}
