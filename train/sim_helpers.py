"""Isaac Lab helpers shared by train/ and tested/."""

from __future__ import annotations

import importlib
import inspect
import math
import os
import sys
import zipfile
from pathlib import Path

import gymnasium as gym
import torch
import yaml
from rsl_rl.runners import DistillationRunner, OnPolicyRunner

import isaaclab.sim as sim_utils
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.utils.assets import retrieve_file_path
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab_tasks.utils import get_checkpoint_path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import robots  # noqa: E402
import sensors  # noqa: E402
from sensors import lidar_grid  # noqa: E402
from terrain_reconstruction_mlp import ProprioNoise  # noqa: E402

HEIGHTMAP_HEIGHT_OFFSET = 0.5
ERROR_THRESHOLDS = (0.01, 0.03, 0.05)
PROPRIO_HISTORY = 5
HEIGHTMAP_SCANNERS = ("perceptive_height_scanner", "height_scanner")
CONTACT_SENSORS = ("contact_sensor", "contact_forces")
LEGS = ("FL", "FR", "RL", "RR")


def as_torch(value) -> torch.Tensor:
    return value.torch if hasattr(value, "torch") else value


def register_tasks() -> None:
    try:
        import basic_locomotion_isaaclab.tasks  # noqa: F401
    except ModuleNotFoundError as error:
        if error.name != "basic_locomotion_isaaclab":
            raise


def heightmap_scanner_cfg(env_cfg):
    scanner = getattr(env_cfg, "perceptive_height_scanner", None)
    return env_cfg.scene.height_scanner if scanner is None else scanner


def _scene_sensor(env, names: tuple[str, ...]):
    scene_sensors = env.unwrapped.scene.sensors
    name = next((name for name in names if name in scene_sensors), None)
    if name is None:
        raise KeyError(f"The scene has none of the sensors {names}: {sorted(scene_sensors)}")
    return scene_sensors[name]


def heightmap_spec(env_cfg) -> dict:
    """Size, resolution and offset of the policy heightmap."""
    scanner = heightmap_scanner_cfg(env_cfg)
    return {"size": tuple(scanner.pattern_cfg.size), "resolution": scanner.pattern_cfg.resolution,
            "offset": tuple(scanner.offset.pos[:2])}


class _SensorMount(dict):
    """Creates the sensors when the env adds its robot to the scene.

    Newton's ray casters look for the robot's meshes when they are created, so the sensors can't be in the scene
    cfg, which is built before the robot."""

    def __init__(self, scene, sensor_cfgs: dict):
        super().__init__(scene.articulations)
        self.scene, self.sensor_cfgs = scene, sensor_cfgs

    def __setitem__(self, name, articulation):
        super().__setitem__(name, articulation)
        if name == "robot":
            for sensor_name, sensor_cfg in self.sensor_cfgs.items():
                self.scene.sensors[sensor_name] = sensor_cfg.class_type(sensor_cfg)


def sensor_model(robot_name: str, sensor_name: str) -> str:
    return robots.load(robot_name).SENSORS[sensor_name].get("model", sensor_name)


def attach_sensor(task: str, sensor_name: str, mount, robot_name: str, debug_vis: bool = False, env_cfg=None) -> None:
    """Mounts a sensor model on the task's robot (an articulation named 'robot')."""
    robot = robots.load(robot_name)
    spec = robot.SENSORS[sensor_name]
    # where the rays start and the directions the body stops, if the robot's sensor has them
    options = {key: spec[key] for key in ("optical_center", "occlusion_mask") if key in spec}
    model = sensors.load(sensor_model(robot_name, sensor_name))
    sensor_cfg = model.sim_cfg(robot.BASE_PRIM_PATH, *mount, spec["meshes"], **options)
    sensor_cfg.debug_vis = debug_vis
    if isinstance(env_cfg, ManagerBasedRLEnvCfg):
        setattr(env_cfg.scene, sensor_name, sensor_cfg)
        return
    env_class = gym.spec(task).entry_point
    if isinstance(env_class, str):
        module, name = env_class.split(":")
        env_class = getattr(importlib.import_module(module), name)
    setup_scene = getattr(env_class, "_setup_scene_without_sensor", env_class._setup_scene)
    sensor_cfgs = {**getattr(env_class, "_sensor_cfgs", {}), sensor_name: sensor_cfg}

    def _setup_scene(env) -> None:
        env.scene._articulations = _SensorMount(env.scene, sensor_cfgs)
        try:
            setup_scene(env)
        except ValueError as error:
            if "matched no source-builder bodies" not in str(error):
                raise
            raise RuntimeError(
                f"The robot of {task} has no {robot.BASE_PRIM_PATH} (robots/{robot_name}.py): is the installed "
                "basic-locomotion-isaaclab the one the robot file is for (main)?"
            ) from error
        env.scene._articulations = dict(env.scene._articulations)
        missing = [name for name in sensor_cfgs if name not in env.scene.sensors]
        if missing:
            raise RuntimeError(
                f"{task} has no 'robot' articulation in its scene: cannot mount {', '.join(missing)} on it."
            )

    env_class._setup_scene_without_sensor = setup_scene
    env_class._sensor_cfgs = sensor_cfgs
    env_class._setup_scene = _setup_scene


class ProprioHistory:
    """Last steps of proprioception (ang vel, gravity, joint pos and vel), zeros before the episode start."""

    def __init__(self, env: RslRlVecEnvWrapper, length: int = PROPRIO_HISTORY, noise_std: dict | None = None):
        self.robot = env.unwrapped.scene.articulations["robot"]
        self.default_joint_pos = as_torch(self.robot.data.default_joint_pos).clone()
        frame = self.frame()
        self.history = torch.zeros(frame.shape[0], length, frame.shape[1], device=frame.device)
        self.noise_std = self.bias_std = None
        if noise_std is not None:
            stds = ProprioNoise(noise_std, self.robot.num_joints, length)
            self.noise_std, self.bias_std = stds.noise_std.to(frame.device), stds.bias_std.to(frame.device)
            self.bias = torch.randn_like(frame) * self.bias_std
        self.metadata = {
            "proprio_history": length,
            "proprio_joint_names": list(self.robot.joint_names),
            "proprio_default_joint_pos": self.default_joint_pos[0].tolist(),
        }

    def frame(self) -> torch.Tensor:
        data = self.robot.data
        return torch.cat((as_torch(data.root_ang_vel_b), as_torch(data.projected_gravity_b),
                          as_torch(data.joint_pos) - self.default_joint_pos, as_torch(data.joint_vel)), dim=1)

    def __call__(self, dones: torch.Tensor) -> torch.Tensor:
        dones = dones.bool().view(-1, 1)
        frame = self.frame()
        if self.noise_std is not None:
            self.bias = torch.where(dones, torch.randn_like(frame) * self.bias_std, self.bias)
            frame = frame + self.bias + torch.randn_like(frame) * self.noise_std
        history = torch.where(dones.unsqueeze(-1), 0.0, self.history)
        self.history = torch.cat((history[:, 1:], frame.unsqueeze(1)), dim=1)
        return self.history.flatten(1)


def _per_sensor(metadata: dict, key: str) -> dict:
    return metadata[key] if "sensors" in metadata else {metadata["sensor_model"]: metadata[key]}


class ReconstructorInputs:
    """Sensor input and proprioception of the reconstructor, at every step."""

    def __init__(self, env: RslRlVecEnvWrapper, mounts: dict, robot_name: str, errors: dict,
                 history: int = PROPRIO_HISTORY, proprio_noise: bool = False):
        unwrapped = env.unwrapped
        self.sensor_inputs, per_sensor = [], {}
        for sensor_name, mount in mounts.items():
            sensor = sensors.load(sensor_model(robot_name, sensor_name))
            sensor_input = sensor(
                env, unwrapped.scene.sensors[sensor_name], mount, heightmap_spec(unwrapped.cfg), **errors[sensor_name]
            )
            missing = set(sensors.REQUIRED_METADATA[sensor.KIND]) - set(sensor_input.metadata)
            if missing:
                raise ValueError(f"{sensor.__name__}.metadata lacks {sorted(missing)}: the robot needs them.")
            self.sensor_inputs.append(sensor_input)
            per_sensor[sensor_name] = {
                "sensor_mount": tuple(tuple(value) for value in mount),
                "sensor_errors": dict(errors[sensor_name]),
                "sensor_cfg": unwrapped.scene.sensors[sensor_name].cfg.to_dict(),  # the scan and its errors as simulated
                **sensor_input.metadata,
            }
        angles = {sensor_input.gravity_angle_error for sensor_input in self.sensor_inputs
                  if hasattr(sensor_input, "gravity_rotation")}
        if len(angles) > 1:
            raise ValueError(f"The sensors differ in gravity_angle_error {sorted(angles)}: the robot has one IMU.")
        self.gravity_angle_error = angles.pop() if angles else None
        if self.gravity_angle_error is not None:
            num, device = unwrapped.num_envs, unwrapped.device
            self.gravity_rotation = torch.eye(3, device=device).repeat(num, 1, 1)
            for sensor_input in self.sensor_inputs:
                if hasattr(sensor_input, "gravity_rotation"):
                    sensor_input.gravity_rotation = self.gravity_rotation
            self._sample_gravity(torch.arange(num, device=device))
        kinds = {sensor_input.KIND for sensor_input in self.sensor_inputs}
        if len(kinds) != 1:
            raise ValueError(f"One kind of sensor per dataset, not {sorted(kinds)}.")
        kind = kinds.pop()
        self.proprio = ProprioHistory(env, history, robots.load(robot_name).PROPRIO_NOISE if proprio_noise else None)
        if len(per_sensor) == 1:
            ((sensor_name, sensor_metadata),) = per_sensor.items()
            sensor_metadata = {"sensor_model": sensor_name, **sensor_metadata}
        else:
            shared = sensors.REQUIRED_METADATA[kind]
            first = next(iter(per_sensor.values()))
            for key in shared:
                if any(values[key] != first[key] for values in per_sensor.values()):
                    raise ValueError(f"The sensors differ in {key}: their inputs can't be stacked.")
            sensor_metadata = {"sensors": list(per_sensor), **{key: first[key] for key in shared}}
            for key in first.keys() - set(shared):
                sensor_metadata[key] = {name: values[key] for name, values in per_sensor.items()}
        self.metadata = {"sensor": kind, "robot": robot_name, **sensor_metadata, **self.proprio.metadata}

    @classmethod
    def from_metadata(cls, env: RslRlVecEnvWrapper, metadata: dict, proprio_noise: bool = False) -> ReconstructorInputs:
        """Inputs as in the reconstructor's training data, without the errors the sensor model no longer has."""
        errors = {}
        for sensor_name, sensor_errors in _per_sensor(metadata, "sensor_errors").items():
            accepted = inspect.signature(sensors.load(sensor_model(metadata["robot"], sensor_name)).__init__).parameters
            errors[sensor_name] = {key: value for key, value in sensor_errors.items() if key in accepted}
        return cls(env, _per_sensor(metadata, "sensor_mount"), metadata["robot"], errors, metadata["proprio_history"],
                   proprio_noise)

    def _sample_gravity(self, env_ids: torch.Tensor) -> None:
        self.gravity_rotation[env_ids] = lidar_grid.small_rotations(
            len(env_ids), self.gravity_angle_error, self.gravity_rotation.device
        )

    @property
    def sensor_input(self) -> sensors.SensorModel:
        (sensor_input,) = self.sensor_inputs
        return sensor_input

    def __call__(self, dones: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.gravity_angle_error is not None and dones.any():
            self._sample_gravity(dones.bool().nonzero().flatten())
        frames = [sensor_input(dones) for sensor_input in self.sensor_inputs]
        return (frames[0] if len(frames) == 1 else torch.stack(frames, dim=1)), self.proprio(dones)


def _forward_commands(env, env_ids: torch.Tensor | None = None) -> None:
    """Forward-only commands (0.3-0.8 m/s, turns of at most 90 deg), no stops."""

    def sample(num: int, duration_s: float) -> torch.Tensor:
        commands = torch.zeros(num, 3, device=env.device)
        commands[:, 0].uniform_(0.3, 0.8)
        heading_change = torch.empty(num, device=env.device).uniform_(-0.5 * math.pi, 0.5 * math.pi)
        commands[:, 2] = (heading_change / duration_s).clamp(-0.5, 0.5)
        return commands

    if env_ids is not None:
        env._commands[env_ids, :3] = sample(len(env_ids), (env.max_episode_length - 400) * env.step_dt)
    for steps_left, duration in ((400, 250), (150, 150)):
        resample = env.episode_length_buf == env.max_episode_length - steps_left
        if resample.any():
            env._commands[resample, :3] = sample(int(resample.sum()), duration * env.step_dt)


def set_commands(mode: str, env_cfg=None) -> None:
    """Velocity commands: 'default', 'forward', or 'external' (set by the caller)."""
    if mode == "default":
        return
    if isinstance(env_cfg, ManagerBasedRLEnvCfg):
        lin_vel_x, ang_vel_z = {"forward": ((0.3, 0.8), (-0.3, 0.3)), "external": ((0.0, 0.0), (0.0, 0.0))}[mode]
        command = env_cfg.commands.base_velocity
        command.heading_command, command.rel_standing_envs = False, 0.0
        command.ranges.heading, command.ranges.lin_vel_y = None, (0.0, 0.0)
        command.ranges.lin_vel_x, command.ranges.ang_vel_z = lin_vel_x, ang_vel_z
        return
    from basic_locomotion_isaaclab.tasks import custom_events

    commands = {"forward": _forward_commands, "external": lambda env, env_ids=None: None}[mode]
    custom_events._get_new_random_commands = commands


def commands(env: RslRlVecEnvWrapper) -> torch.Tensor:
    unwrapped = env.unwrapped
    if hasattr(unwrapped, "_commands"):
        return unwrapped._commands
    return unwrapped.command_manager.get_term("base_velocity").vel_command_b


def disable_observation_noise(env_cfg) -> None:
    if isinstance(env_cfg, ManagerBasedRLEnvCfg):
        env_cfg.observations.policy.enable_corruption = False
    else:
        env_cfg.observation_noise_model = None


def configure_from_checkpoint(task: str, metadata: dict, commands: str | None = None, debug_vis: bool = False,
                              env_cfg=None) -> None:
    """Sensor and commands as in the reconstructor's training data."""
    for sensor_name, mount in _per_sensor(metadata, "sensor_mount").items():
        attach_sensor(task, sensor_name, mount, metadata["robot"], debug_vis, env_cfg)
    set_commands(commands or ("forward" if metadata.get("commands") == "forward" else "default"), env_cfg)


def hide_task_markers(env_cfg) -> None:
    """Turns off the task's own debug drawings (noisy heightmap, edge zones, scanner rays)."""
    heightmap_scanner_cfg(env_cfg).debug_vis = False
    for name in ("visualize_height_map_with_noise", "visualize_feet_edge_swing_zone", "visualize_edge_map"):
        if hasattr(env_cfg, name):
            setattr(env_cfg, name, False)


def true_heightmap(env: RslRlVecEnvWrapper) -> torch.Tensor:
    """Policy heightmap without noise, (num_envs, cells)."""
    scanner = _scene_sensor(env, HEIGHTMAP_SCANNERS)
    heights = as_torch(scanner.data.pos_w)[:, 2:3] - as_torch(scanner.data.ray_hits_w)[..., 2] - HEIGHTMAP_HEIGHT_OFFSET
    return torch.nan_to_num(heights, nan=0.0, posinf=1.0, neginf=-1.0).clip(-1.0, 1.0)


def base_height(env: RslRlVecEnvWrapper) -> torch.Tensor:
    scanner = _scene_sensor(env, ("pose_height_scanner", *HEIGHTMAP_SCANNERS))
    return as_torch(scanner.data.pos_w)[:, 2] - as_torch(scanner.data.ray_hits_w)[..., 2].mean(dim=1)


def contact_sensor(env: RslRlVecEnvWrapper) -> tuple:
    sensor = _scene_sensor(env, CONTACT_SENSORS)
    feet, _ = sensor.find_bodies([f"{leg}_foot" for leg in LEGS], preserve_order=True)
    thighs, _ = sensor.find_bodies([f"{leg}_thigh" for leg in LEGS], preserve_order=True)
    return sensor, feet, thighs


def heightmap_slice(obs, env: RslRlVecEnvWrapper) -> slice:
    """Position of the heightmap in the policy observation."""
    if "common" not in obs:
        manager = env.unwrapped.observation_manager
        names, dims = manager.active_terms["policy"], manager.group_obs_term_dim["policy"]
        start = sum(math.prod(dim) for dim in dims[: names.index("height_scan")])
        where = slice(start, start + math.prod(dims[names.index("height_scan")]))
        if (obs["policy"][:, where] - true_heightmap(env)).mean(dim=1).abs().max() > 0.05:
            raise RuntimeError("The policy's height_scan is not the heightmap of true_heightmap: cannot replace it.")
        return where
    common_dim, cells = obs["common"].shape[1], true_heightmap(env).shape[1] #common shape:(?) - heightmap shape: (?)
    where = slice(common_dim, common_dim + cells) 
    offset = obs["policy"][:, where] - true_heightmap(env)
    if not torch.allclose(obs["policy"][:, :common_dim], obs["common"]) or offset.std(dim=1).max() > 1e-4:
        raise RuntimeError("The policy observation is not ['common', heightmap]: cannot replace the heightmap.")
    return where


def policy_checkpoint_path(args_cli, agent_cfg, model_metadata: dict) -> str:
    """--checkpoint, else the policy of the reconstructor's data, else the latest run."""
    if getattr(args_cli, "checkpoint", None):
        return retrieve_file_path(args_cli.checkpoint)
    if Path(str(model_metadata.get("checkpoint_path", ""))).is_file():
        return str(model_metadata["checkpoint_path"])
    log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    return get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)


def policy_run_dir(checkpoint: str) -> str:
    folder = Path(checkpoint).resolve().parent
    return str(folder.parent if folder.name == "exported" else folder)


def configure_heightmap_from_policy(env_cfg, checkpoint: str) -> None:
    """Uses the heightmap the policy was trained with (<run>/params/env.yaml)."""
    env_yaml = Path(policy_run_dir(checkpoint)) / "params" / "env.yaml"
    if not env_yaml.is_file():
        print(f"[WARN] {env_yaml} not found: the heightmap is the task's default.")
        return
    with open(env_yaml) as file:
        training_env = yaml.unsafe_load(file)
    training_scanner = training_env.get("perceptive_height_scanner") or training_env["scene"]["height_scanner"]
    resolution_heightmap = training_scanner["pattern_cfg"]["resolution"]
    num_rows_heightmap = round(training_scanner["pattern_cfg"]["size"][0] / resolution_heightmap) + 1
    num_cols_heightmap = round(training_scanner["pattern_cfg"]["size"][1] / resolution_heightmap) + 1

    scanner = heightmap_scanner_cfg(env_cfg)
    pattern_cfg = scanner.pattern_cfg
    task_cells = (round(pattern_cfg.size[0] / pattern_cfg.resolution) + 1) * (
        round(pattern_cfg.size[1] / pattern_cfg.resolution) + 1
    )
    pattern_cfg.resolution = resolution_heightmap
    pattern_cfg.size = tuple(training_scanner["pattern_cfg"]["size"])
    scanner.offset.pos = tuple(training_scanner["offset"]["pos"])
    if hasattr(env_cfg, "observation_space"):
        env_cfg.observation_space += num_rows_heightmap * num_cols_heightmap - task_cells
    print(
        f"[INFO] Heightmap from {env_yaml}: {num_rows_heightmap}x{num_cols_heightmap}, resolution "
        f"{resolution_heightmap} m, offset {scanner.offset.pos}"
    )


def is_torchscript(path: str) -> bool:
    if not zipfile.is_zipfile(path):
        return False
    with zipfile.ZipFile(path) as archive:
        return any(name.split("/")[1:2] == ["code"] for name in archive.namelist())


class TorchScriptPolicy:
    """Policy exported with torch.jit, run without its runner (stateless policies only)."""

    def __init__(self, path: str, obs_groups: list[str], device):
        self.model = torch.jit.load(path, map_location=device).eval()
        if hasattr(self.model, "rnn"):
            raise ValueError(
                f"{path} is a recurrent policy, whose export keeps a single hidden state: use its training checkpoint "
                "(model_*.pt) instead."
            )
        self.obs_groups = list(obs_groups)

    def __call__(self, obs) -> torch.Tensor:
        with torch.no_grad():
            return self.model(torch.cat([obs[group] for group in self.obs_groups], dim=-1))

    def reset(self, dones: torch.Tensor | None = None) -> None:
        """Stateless: nothing to reset."""


def load_policy(env: RslRlVecEnvWrapper, agent_cfg, checkpoint: str):
    """TorchScript export or rsl_rl checkpoint."""
    if checkpoint.endswith(".onnx"):
        raise ValueError(
            f"{checkpoint}: the ONNX export has batch size 1, use the TorchScript one next to it (policy.pt)."
        )
    if is_torchscript(checkpoint):
        actor = "student" if agent_cfg.class_name == "DistillationRunner" else "actor"
        return TorchScriptPolicy(checkpoint, agent_cfg.obs_groups[actor], env.unwrapped.device)
    runner_class = {"OnPolicyRunner": OnPolicyRunner, "DistillationRunner": DistillationRunner}[agent_cfg.class_name]
    runner = runner_class(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(checkpoint)
    return runner.get_inference_policy(device=env.unwrapped.device)


def marker_legend(mode: str = "tiles", show_ground_truth: bool = False, thresholds=ERROR_THRESHOLDS) -> str:
    t1, t2, t3 = (round(threshold * 100) for threshold in thresholds)
    legend = {
        "tiles": f"tiles = predicted heightmap, coloured by error: green <{t1} cm | ground too high: yellow {t1}-{t2}, "
        f"orange {t2}-{t3}, red >{t3} | too low: cyan, blue, purple",
        "spheres": "blue spheres = predicted ground height (the error is their distance from the terrain)",
        "hidden": "heightmap not drawn",
    }[mode]
    return legend + (" | white dots = true ground" if show_ground_truth and mode != "hidden" else "")


class HeightmapSurface:
    """Draws the predicted heightmap of one env as tiles coloured by the error, or as spheres."""

    MODES = ("tiles", "spheres", "hidden")
    ERROR_COLORS = ((0.1, 0.9, 0.1), (1.0, 0.9, 0.1), (1.0, 0.5, 0.05), (0.9, 0.05, 0.05),
                    (0.2, 0.9, 1.0), (0.1, 0.35, 1.0), (0.5, 0.1, 0.8))
    SPHERE_COLOR = (0.15, 0.45, 1.0)

    def __init__(self, cell_size: float = 0.1, show_ground_truth: bool = False, mode: str = "tiles",
                 sphere_radius: float = 0.02, thresholds=ERROR_THRESHOLDS):
        self.thresholds, self.thickness, self.lift, self.radius, self.mode = thresholds, 0.01, 0.01, sphere_radius, mode

        def markers(path: str, shapes: dict) -> VisualizationMarkers:
            return VisualizationMarkers(VisualizationMarkersCfg(prim_path=path, markers=shapes))

        def material(color: tuple[float, float, float]) -> sim_utils.PreviewSurfaceCfg:
            return sim_utils.PreviewSurfaceCfg(diffuse_color=color)

        tile = (0.9 * cell_size, 0.9 * cell_size, self.thickness)
        self.tiles = markers("/Visuals/DepthHeightmapSurface", {
            f"error_{i}": sim_utils.CuboidCfg(size=tile, visual_material=material(color))
            for i, color in enumerate(self.ERROR_COLORS)
        })
        self.spheres = markers("/Visuals/DepthHeightmapPrediction", {
            "prediction": sim_utils.SphereCfg(radius=sphere_radius, visual_material=material(self.SPHERE_COLOR))
        })
        self.truth = None
        if show_ground_truth:
            self.truth = markers("/Visuals/DepthHeightmapTarget", {
                "target": sim_utils.SphereCfg(radius=0.009, visual_material=material((1.0, 1.0, 1.0)))
            })
        self.set_visibility(True)

    def set_visibility(self, visible: bool) -> None:
        self.visible, self.shown_mode = visible, self.mode
        self.tiles.set_visibility(visible and self.mode == "tiles")
        self.spheres.set_visibility(visible and self.mode == "spheres")
        if self.truth is not None:
            self.truth.set_visibility(visible and self.mode != "hidden")

    def next_mode(self) -> None:
        self.mode = self.MODES[(self.MODES.index(self.mode) + 1) % len(self.MODES)]

    def update(self, env: RslRlVecEnvWrapper, env_id: int, predicted: torch.Tensor) -> torch.Tensor:
        """Draws the prediction, returns predicted minus true ground height per cell."""
        if not self.visible or self.shown_mode != self.mode:
            self.set_visibility(True)
        scanner = _scene_sensor(env, HEIGHTMAP_SCANNERS)
        sensor_z = as_torch(scanner.data.pos_w)[env_id, 2]
        ray_hits = as_torch(scanner.data.ray_hits_w)[env_id]
        predicted_z = sensor_z - predicted.reshape(-1) - HEIGHTMAP_HEIGHT_OFFSET
        error = predicted_z - ray_hits[:, 2]
        valid = torch.isfinite(predicted_z) & torch.isfinite(ray_hits).all(dim=1)

        if self.mode == "tiles":
            level = sum((error.abs() >= threshold).long() for threshold in self.thresholds)
            indices = torch.where(error >= 0, level, torch.where(level > 0, level + 3, 0))
            centers = torch.cat((ray_hits[:, :2], (predicted_z + self.lift + 0.5 * self.thickness).unsqueeze(1)), dim=1)
            x, y, z, w = as_torch(scanner.data.quat_w)[env_id].unbind(-1)
            yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            heading = torch.stack((torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw / 2), torch.cos(yaw / 2)))
            self.tiles.visualize(
                translations=centers[valid], orientations=heading.expand(int(valid.sum()), 4), marker_indices=indices[valid]
            )
        elif self.mode == "spheres":
            centers = torch.cat((ray_hits[:, :2], (predicted_z + self.radius).unsqueeze(1)), dim=1)
            self.spheres.visualize(translations=centers[valid])
        if self.truth is not None and self.mode != "hidden":
            self.truth.visualize(translations=ray_hits[valid] + torch.tensor([0.0, 0.0, 0.009], device=ray_hits.device))
        return error.view_as(predicted)
