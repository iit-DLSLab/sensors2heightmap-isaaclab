# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Closed loop: the policy walks on the true, predicted, flat or all-zero heightmap and its falls and tracking are
measured."""


import argparse
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))
import cli_args  # isort: skip


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--terrain_model_path", type=str, required=True, help="Checkpoint of the terrain reconstructor.")
parser.add_argument(
    "--heightmap",
    choices=("true", "predicted", "flat", "zeros", "true_low", "true_blur", "true_delay", "true_degraded"),
    required=True,
    help="Map the policy gets. true_low/blur/delay: the true map with one error of the real reconstructor "
    "(relief scaled by --low_scale, edges smoothed over the neighbouring cells, --delay_steps old); true_degraded: all three.",
)
parser.add_argument("--low_scale", type=float, default=0.9, help="true_low: relief kept around the map's median.")
parser.add_argument("--delay_steps", type=int, default=5, help="true_delay: control steps the map lags behind.")
parser.add_argument(
    "--foot_trace", type=str, default=None, help="Save joint positions, gravity and foot forces of the first robots here."
)
parser.add_argument("--foot_trace_envs", type=int, default=64, help="Robots in --foot_trace.")
parser.add_argument("--task", type=str, default="Locomotion-Go2-Rough-Vision", help="Isaac Lab task to run.")
parser.add_argument("--num_envs", type=int, default=256, help="Number of simulated environments.")
parser.add_argument("--num_steps", type=int, default=3000, help="Control steps to run (50 per second), random commands.")
parser.add_argument("--scenario", action="store_true", help="Scripted commands (SCENARIO), the same for every robot.")
parser.add_argument("--results", type=str, required=True, help="CSV file the results lines are appended to.")
parser.add_argument("--seed", type=int, default=7, help="Seed used for the environment.")
parser.add_argument(
    "--observation_noise",
    choices=("off", "robot", "collection"),
    default="off",
    help="robot: noisy proprioception for policy and reconstructor; collection: as in the recorded data.",
)
parser.add_argument("--trace", type=str, default=None, help="Save per-step, per-robot map errors and base state here.")
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="RSL-RL agent configuration entry point."
)
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


import importlib.metadata as metadata

import gymnasium as gym
import torch

from isaaclab.envs import DirectMARLEnv, DirectMARLEnvCfg, DirectRLEnvCfg, ManagerBasedRLEnvCfg, multi_agent_to_single_agent
from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg

import isaaclab_tasks  # noqa: F401
import basic_locomotion_isaaclab.tasks  # noqa: F401
from isaaclab_tasks.utils.hydra import hydra_task_config

import sim_helpers
from terrain_reconstruction_mlp import build_terrain_reconstructor

import robots
from sensors import lidar_grid
from sensors.odometry import Odometry

SCENARIO = (
    ("stand", 3.0, 0.0),
    ("slow 0.2", 10.0, 0.2),
    ("stand after slow", 5.0, 0.0),
    ("fast 0.8", 10.0, 0.8),
    ("stand after fast", 5.0, 0.0),
    ("medium 0.5", 8.0, 0.5),
    ("stand after medium", 5.0, 0.0),
    ("backward -0.5", 8.0, -0.5),
    ("stand after backward", 5.0, 0.0),
)


class MapDegradation:
    """The true map with the errors the real reconstructor makes on obstacles: lower relief, soft edges, a lag."""

    def __init__(self, mode: str, num_envs: int, rows: int, cols: int, device, low_scale: float, delay_steps: int):
        self.low = mode in ("true_low", "true_degraded")
        self.blur = mode in ("true_blur", "true_degraded")
        self.delay = delay_steps if mode in ("true_delay", "true_degraded") else 0
        self.rows, self.cols, self.low_scale = rows, cols, low_scale
        kernel = torch.tensor([1.0, 2.0, 1.0], device=device)
        self.kernel = (torch.outer(kernel, kernel) / 16.0).view(1, 1, 3, 3)  # sigma ~0.7 cell
        self.past = torch.zeros(self.delay + 1, num_envs, rows * cols, device=device)

    def __call__(self, true_map: torch.Tensor, fresh: torch.Tensor) -> torch.Tensor:
        given = true_map
        if self.delay:
            self.past = torch.where(fresh.view(1, -1, 1), true_map.unsqueeze(0), self.past.roll(1, dims=0))
            self.past[0] = true_map
            given = self.past[-1]
        if self.low:  # heights are distances below the base: the relief around the median shrinks
            median = given.median(dim=1, keepdim=True).values
            given = median + self.low_scale * (given - median)
        if self.blur:
            image = given.view(-1, 1, self.rows, self.cols)
            image = torch.nn.functional.pad(image, (1, 1, 1, 1), mode="replicate")
            given = torch.nn.functional.conv2d(image, self.kernel).reshape(given.shape)
        return given


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    model_path = Path(args_cli.terrain_model_path).expanduser().resolve()
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    model_metadata = checkpoint.get("dataset_metadata", {})

    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    sim_helpers.configure_from_checkpoint(args_cli.task, model_metadata, "external" if args_cli.scenario else None)
    if args_cli.observation_noise == "off":
        env_cfg.observation_noise_model = None
    sim_helpers.hide_task_markers(env_cfg)
    if args_cli.scenario:
        env_cfg.episode_length_s = sum(duration for _, duration, _ in SCENARIO) + 10.0
    policy_checkpoint = sim_helpers.policy_checkpoint_path(args_cli, agent_cfg, model_metadata)
    env_cfg.log_dir = sim_helpers.policy_run_dir(policy_checkpoint)
    sim_helpers.configure_heightmap_from_policy(env_cfg, policy_checkpoint)

    env = gym.make(args_cli.task, cfg=env_cfg)
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    policy = sim_helpers.load_policy(env, agent_cfg, policy_checkpoint)

    device = env.unwrapped.device
    model = build_terrain_reconstructor(checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    mean, std = checkpoint["target_normalization"]["mean"], checkpoint["target_normalization"]["std"]
    rows, cols = checkpoint["model_config"]["heightmap_size"]
    inputs = sim_helpers.ReconstructorInputs.from_metadata(
        env, model_metadata, proprio_noise=args_cli.observation_noise == "robot"
    )
    unwrapped = env.unwrapped
    num_envs = unwrapped.num_envs
    step_dt = float(unwrapped.step_dt)
    if args_cli.scenario:
        phases = [(name, round(duration / step_dt), speed) for name, duration, speed in SCENARIO]
    else:
        phases = [("random commands", args_cli.num_steps, None)]

    obs = env.get_observations()
    if args_cli.scenario:
        env.episode_length_buf = torch.zeros_like(unwrapped.episode_length_buf)
    heightmap_slice = sim_helpers.heightmap_slice(obs, env)
    print(f"[INFO] Heightmap given to the policy: {args_cli.heightmap} | reconstructor: {model_path.stem} "
          f"({model_metadata['sensor_model']}) | observation noise: {args_cli.observation_noise} | "
          f"{sum(n for _, n, _ in phases)} steps in {len(phases)} phase(s)")

    keys = ("falls", "timeouts", "lin_vel_error", "yaw_rate_error", "thigh_collisions", "foot_stumbles", "reward",
            "map_error", "relief_steps", "relief_stumbles", "relief_map_error")
    totals = [dict.fromkeys(keys, 0.0) for _ in phases]
    flat_map = torch.full((num_envs, rows * cols), mean, device=device)
    fresh = torch.ones(num_envs, dtype=torch.bool, device=device)
    hidden_state = torch.zeros(1, num_envs, model.memory.hidden_size, device=device)
    predicted_map = flat_map.clone()
    on_message = checkpoint.get("step_on_message", False)  # else the reconstructor steps at every control step
    window = checkpoint.get("lidar_window") or {"messages": 1}
    messages, window_mode = window["messages"], window.get("mode", "aligned")
    if messages > 1:
        if not on_message:
            raise ValueError("A window of LiDAR messages needs step_on_message.")
        history, grid, model_dt = model_metadata["proprio_history"], model_metadata["lidar_grid"], model_metadata["step_dt"]
        grids = None
        message_step = torch.zeros(num_envs, messages, device=device)
        poses = torch.zeros(num_envs, messages, 4, device=device)
        valid = torch.zeros(num_envs, messages, dtype=torch.bool, device=device)
        odometry_state = Odometry(num_envs, torch.as_tensor(model_metadata["proprio_default_joint_pos"]).float(),
                                  robots.load(model_metadata["robot"]).LEG_KINEMATICS, model_dt, device)
    clock = 0
    degradation = MapDegradation(args_cli.heightmap, num_envs, rows, cols, device, args_cli.low_scale, args_cli.delay_steps)
    # cells around the feet (|x|, |y| <= 0.3 m on the 10 cm map): a step with an obstacle there has relief
    centre = torch.zeros(rows, cols, dtype=torch.bool, device=device)
    centre[rows // 2 - 3:rows // 2 + 4, cols // 2 - 3:cols // 2 + 4] = True
    centre = centre.flatten()
    foot_trace = None
    if args_cli.foot_trace:
        foot_trace = {key: [] for key in ("joint_pos", "gravity", "foot_force_z", "foot_force_xy", "relief", "dones")}
        traced = slice(0, min(args_cli.foot_trace_envs, num_envs))
    trace = None
    if args_cli.trace:
        trace = {key: [] for key in ("ground_error", "abs_ground_error", "base_height", "forward_velocity", "ready", "dones")}
        pose_scanner = unwrapped._pose_height_scanner
    with torch.inference_mode():
        for phase, (name, phase_steps, speed) in enumerate(phases):
            total = totals[phase]
            for step in range(phase_steps):
                if speed is not None:
                    unwrapped._commands[:, 0] = speed
                    unwrapped._commands[:, 1:3] = 0.0
                true_map = sim_helpers.true_heightmap(env)
                frame, proprio = inputs(fresh)
                if messages > 1:
                    if grids is None:
                        grids = torch.zeros(num_envs, messages, *frame.shape[1:], device=device)
                    valid[fresh] = False
                    pose = odometry_state.step(proprio.view(num_envs, history, -1)[:, -1], fresh)
                    ids = inputs.sensor_input.new_message.nonzero().flatten()
                    shifted = lambda buffer, new: torch.cat((buffer[ids, 1:], new[:, None]), dim=1)  # noqa: E731
                    grids[ids] = shifted(grids, frame[ids].float())
                    message_step[ids] = shifted(message_step, torch.full((len(ids),), float(clock), device=device))
                    valid[ids] = shifted(valid, torch.ones(len(ids), dtype=torch.bool, device=device))
                    poses[ids] = shifted(poses, pose[ids])
                    frame = lidar_grid.window_input(grids, (clock - message_step) * model_dt, valid, window_mode, grid,
                                                    poses if window_mode == "aligned" else None)
                clock += 1
                prediction = model(depth_data=frame[:, None], robot_info=proprio[:, None], hidden_state=hidden_state)
                # between messages the memory and the map stay as they are
                stepping = (inputs.sensor_input.new_message if on_message else torch.ones_like(fresh)) & ~fresh
                hidden_state = torch.where(stepping.view(1, -1, 1), prediction.hidden_state, hidden_state)
                hidden_state = torch.where(fresh.view(1, -1, 1), torch.zeros_like(hidden_state), hidden_state)
                ready = ~fresh
                new_map = (prediction.refined_heightmap.reshape(num_envs, -1) * std + mean).clip(-1.0, 1.0)
                predicted_map = torch.where(stepping[:, None], new_map, predicted_map)
                predicted_map = torch.where(ready[:, None], predicted_map, flat_map)
                cell_error = (predicted_map - true_map).abs().view(num_envs, rows, cols)
                total["map_error"] += cell_error.mean(dim=(1, 2)).sum().item()
                if trace is not None:
                    ground_error = (true_map - predicted_map).view(num_envs, rows, cols)
                    trace["ground_error"].append(ground_error.mean(dim=1).half().cpu())
                    trace["abs_ground_error"].append(cell_error.mean(dim=1).half().cpu())
                    base_height = (sim_helpers.as_torch(pose_scanner.data.pos_w)[:, 2]
                                   - sim_helpers.as_torch(pose_scanner.data.ray_hits_w)[..., 2].mean(dim=1))
                    trace["base_height"].append(base_height.cpu())
                    trace["forward_velocity"].append(sim_helpers.as_torch(unwrapped._robot.data.root_lin_vel_b)[:, 0].cpu())
                    trace["ready"].append(ready.cpu())
                relief = (true_map[:, centre].max(dim=1).values - true_map[:, centre].min(dim=1).values) > 0.05
                total["relief_steps"] += relief.sum().item()
                total["relief_map_error"] += cell_error.mean(dim=(1, 2))[relief].sum().item()
                if args_cli.heightmap == "predicted":
                    given_map = predicted_map
                elif args_cli.heightmap.startswith("true_"):
                    given_map = degradation(true_map, fresh)
                elif args_cli.heightmap == "flat":
                    given_map = flat_map
                elif args_cli.heightmap == "zeros":
                    given_map = torch.zeros_like(true_map)
                else:
                    given_map = true_map
                policy_obs = obs["policy"]
                if args_cli.observation_noise == "collection":
                    given_map = given_map + policy_obs[:, heightmap_slice] - true_map
                obs["policy"] = torch.cat((policy_obs[:, :heightmap_slice.start], given_map, policy_obs[:, heightmap_slice.stop:]), dim=1)

                actions = policy(obs)
                obs, rewards, dones, extras = env.step(actions)
                dones = dones.bool()
                if hasattr(policy, "reset"):
                    policy.reset(dones)
                fresh = dones
                if trace is not None:
                    trace["dones"].append(dones.cpu())

                time_outs = extras.get("time_outs", torch.zeros_like(dones)).bool()
                total["falls"] += (dones & ~time_outs).sum().item()
                total["timeouts"] += (dones & time_outs).sum().item()
                commands = unwrapped._commands
                lin_vel = sim_helpers.as_torch(unwrapped._robot.data.root_lin_vel_b)
                ang_vel = sim_helpers.as_torch(unwrapped._robot.data.root_ang_vel_b)
                total["lin_vel_error"] += (commands[:, :2] - lin_vel[:, :2]).norm(dim=1).sum().item()
                total["yaw_rate_error"] += (commands[:, 2] - ang_vel[:, 2]).abs().sum().item()
                forces = sim_helpers.as_torch(unwrapped._contact_sensor.data.net_forces_w)
                thighs = forces[:, unwrapped._thigh_contact_sensor_ids]
                total["thigh_collisions"] += (thighs.norm(dim=-1) > 1.0).any(dim=1).sum().item()
                feet = forces[:, unwrapped._feet_contact_sensor_ids]
                stumbles = (feet[..., :2].norm(dim=-1) > 5.0 * feet[..., 2].abs()).any(dim=1)
                total["foot_stumbles"] += stumbles.sum().item()
                total["relief_stumbles"] += (stumbles & relief).sum().item()
                if foot_trace is not None:
                    robot = unwrapped._robot
                    foot_trace["joint_pos"].append(sim_helpers.as_torch(robot.data.joint_pos)[traced].half().cpu())
                    foot_trace["gravity"].append(sim_helpers.as_torch(robot.data.projected_gravity_b)[traced].half().cpu())
                    foot_trace["foot_force_z"].append(feet[traced, :, 2].half().cpu())
                    foot_trace["foot_force_xy"].append(feet[traced, :, :2].norm(dim=-1).half().cpu())
                    foot_trace["relief"].append(relief[traced].cpu())
                    foot_trace["dones"].append(dones[traced].cpu())
                total["reward"] += rewards.sum().item()
                if (step + 1) % 250 == 0 or step + 1 == phase_steps:
                    done_steps = (step + 1) * num_envs
                    print(f"[INFO] {name}: step {step + 1}/{phase_steps}, falls {int(total['falls'])}, "
                          f"map MAE {1000 * total['map_error'] / done_steps:.1f} mm")

    results = Path(args_cli.results)
    results.parent.mkdir(parents=True, exist_ok=True)
    for (name, phase_steps, _), total in zip(phases, totals):
        env_steps = phase_steps * num_envs
        row = {
            "model": model_path.parent.name + "/" + model_path.stem,
            "heightmap": args_cli.heightmap,
            "observation_noise": args_cli.observation_noise,
            "seed": agent_cfg.seed,
            "phase": name,
            "env_steps": env_steps,
            "falls": int(total["falls"]),
            "timeouts": int(total["timeouts"]),
            "falls_per_1000_steps": 1000 * total["falls"] / env_steps,
            "lin_vel_error_m_s": total["lin_vel_error"] / env_steps,
            "yaw_rate_error_rad_s": total["yaw_rate_error"] / env_steps,
            "thigh_collision_steps_pct": 100 * total["thigh_collisions"] / env_steps,
            "foot_stumble_steps_pct": 100 * total["foot_stumbles"] / env_steps,
            "relief_steps_pct": 100 * total["relief_steps"] / env_steps,
            "relief_foot_stumble_steps_pct": 100 * total["relief_stumbles"] / max(total["relief_steps"], 1),
            "relief_map_mae_mm": 1000 * total["relief_map_error"] / max(total["relief_steps"], 1),
            "reward_per_step": total["reward"] / env_steps,
            "map_mae_mm": 1000 * total["map_error"] / env_steps,
        }
        print("[INFO] " + ", ".join(f"{key} {value:.4g}" if isinstance(value, float) else f"{key} {value}" for key, value in row.items()))
        new_file = not results.exists()
        if not new_file and results.read_text().split("\n", 1)[0] != ",".join(row):
            raise ValueError(f"{results} has other columns: write the results to a new file")
        with open(results, "a") as file:
            if new_file:
                file.write(",".join(row) + "\n")
            file.write(",".join(f"{value:.4f}" if isinstance(value, float) else str(value) for value in row.values()) + "\n")
    if foot_trace is not None:
        foot_trace = {key: torch.stack(values) for key, values in foot_trace.items()}
        foot_trace.update(joint_names=list(unwrapped._robot.joint_names), step_dt=step_dt, heightmap=args_cli.heightmap,
                          feet_ids=list(unwrapped._feet_contact_sensor_ids), seed=agent_cfg.seed)
        torch.save(foot_trace, args_cli.foot_trace)
    if trace is not None:
        trace = {key: torch.stack(values) for key, values in trace.items()}
        trace.update(phases=[(name, phase_steps) for name, phase_steps, _ in phases], model=model_path.stem,
                     heightmap=args_cli.heightmap, observation_noise=args_cli.observation_noise, seed=agent_cfg.seed)
        torch.save(trace, args_cli.trace)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
