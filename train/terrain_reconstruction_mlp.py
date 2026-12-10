"""Recurrent terrain reconstructor and its training."""

from __future__ import annotations

import argparse
import bisect
import glob
import os
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, Dataset, RandomSampler, Subset
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deploy import config as deploy_config  # noqa: E402
import provenance  # noqa: E402
import robots  # noqa: E402
from sensors import lidar_grid  # noqa: E402
from sensors.odometry import Odometry, odometry  # noqa: E402
 
MEMORY_AGE_BINS = ((0, 10), (10, 25), (25, 50), (50, 100), (100, 200), (200, 100_000))
BODY_CELLS = (slice(4, 7), slice(3, 8))  #

TEST_WARMUP_STEPS = deploy_config.TEST_WARMUP_STEPS
NON_FLAT_STD_THRESHOLD_M = deploy_config.NON_FLAT_STD_THRESHOLD_M
FRAME_KEYS = deploy_config.FRAME_KEYS
FUSION_MODULES = deploy_config.FUSION_MODULES
PROPRIO_NOISE_TERMS = deploy_config.PROPRIO_NOISE_TERMS


def _make_group_norm(num_channels: int) -> nn.GroupNorm:
    for num_groups in (8, 4, 2, 1):
        if num_channels % num_groups == 0:
            return nn.GroupNorm(num_groups=num_groups, num_channels=num_channels)
    raise ValueError(f"Could not build GroupNorm for {num_channels} channels.")


class ConvNormAct(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=False,
            ),
            _make_group_norm(out_channels),
            nn.GELU(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            ConvNormAct(in_channels, out_channels, kernel_size=3, padding=1),
            ConvNormAct(out_channels, out_channels, kernel_size=3, padding=1),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class DepthTokenEncoder(nn.Module):
    def __init__(self, depth_channels: int, embed_dim: int, token_grid_size: tuple[int, int], context_channels: int):
        super().__init__()
        self.encoder = nn.Sequential(
            ConvNormAct(depth_channels, 32, kernel_size=5, stride=2, padding=2),
            ConvNormAct(32, 64, kernel_size=3, stride=2, padding=1),
            ConvNormAct(64, 96, kernel_size=3, stride=2, padding=1),
            ConvNormAct(96, embed_dim, kernel_size=3, padding=1),
        )
        self.token_pool = nn.AdaptiveAvgPool2d(token_grid_size)
        self.token_projection = nn.Conv2d(embed_dim, embed_dim, kernel_size=1)
        self.context_projection = nn.Sequential(
            nn.Conv2d(embed_dim, context_channels, kernel_size=1),
            nn.GELU(),
        )

    def encode_frames(self, frames: Tensor) -> Tensor:
        return self.token_projection(self.token_pool(self.encoder(frames)))

    def token_maps(self, features: Tensor) -> Tensor:
        return features

    def on_heightmap(self, context: Tensor, heightmap_size: tuple[int, int]) -> Tensor:
        return _context_on_heightmap(context, heightmap_size)


class LidarGridEncoder(nn.Module):
    """Encodes the LiDAR grid into features on cells centred on the heightmap's."""

    def __init__(self, channels: int, embed_dim: int, token_grid_size: tuple[int, int], context_channels: int,
                 crop: tuple[int, int]):
        super().__init__()
        self.encoder = nn.Sequential(
            ConvNormAct(channels, 32, kernel_size=3, padding=1),
            ConvNormAct(32, 64, kernel_size=4, stride=2, padding=1),
            ConvNormAct(64, 96, kernel_size=3, padding=1),
            ConvNormAct(96, embed_dim, kernel_size=3, padding=1),
        )
        self.crop = tuple(crop)
        self.token_pool = nn.AdaptiveAvgPool2d(token_grid_size)
        self.token_projection = nn.Conv2d(embed_dim, embed_dim, kernel_size=1)
        self.context_projection = nn.Sequential(
            nn.Conv2d(embed_dim, context_channels, kernel_size=1),
            nn.GELU(),
        )

    def encode_frames(self, frames: Tensor) -> Tensor:
        return self.encoder(frames)

    def token_maps(self, features: Tensor) -> Tensor:
        return self.token_projection(self.token_pool(features))

    def on_heightmap(self, context: Tensor, heightmap_size: tuple[int, int]) -> Tensor:
        row, col = self.crop
        return context[..., row : row + heightmap_size[0], col : col + heightmap_size[1]]


class ProprioceptiveEncoder(nn.Module):
    def __init__(self, proprio_dim: int, embed_dim: int, hidden_dim: int):
        super().__init__()
        self.input_norm = nn.LayerNorm(proprio_dim)
        self.encoder = nn.Sequential(
            nn.Linear(proprio_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
        )
        self.output_norm = nn.LayerNorm(embed_dim)

    def forward(self, proprio: Tensor) -> Tensor:
        return self.output_norm(self.encoder(self.input_norm(proprio)))


class ConditionalUNetRefiner(nn.Module):
    def __init__(self, input_channels: int, base_channels: int):
        super().__init__()
        self.enc1 = DoubleConv(input_channels, base_channels)
        self.enc2 = DoubleConv(base_channels, base_channels * 2)
        self.bottleneck = DoubleConv(base_channels * 2, base_channels * 4)
        self.dec1 = DoubleConv(base_channels * 4 + base_channels * 2, base_channels * 2)
        self.dec2 = DoubleConv(base_channels * 2 + base_channels, base_channels)
        self.output_projection = nn.Conv2d(base_channels, 1, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        skip_1 = self.enc1(x)
        skip_2 = self.enc2(F.max_pool2d(skip_1, kernel_size=2))
        bottleneck = self.bottleneck(F.max_pool2d(skip_2, kernel_size=2))

        x = F.interpolate(bottleneck, size=skip_2.shape[-2:], mode="bilinear", align_corners=False)
        x = self.dec1(torch.cat((x, skip_2), dim=1))
        x = F.interpolate(x, size=skip_1.shape[-2:], mode="bilinear", align_corners=False)
        x = self.dec2(torch.cat((x, skip_1), dim=1))
        return self.output_projection(x)


def _encode_frames(encoder: nn.Module, frames: Tensor, chunk_size: int, checkpointed: bool) -> Tensor:
    """Encodes frames in chunks, with gradient checkpointing when training."""
    chunks = frames.split(chunk_size)
    if checkpointed:
        return torch.cat([checkpoint(encoder.encode_frames, chunk, use_reentrant=False) for chunk in chunks])
    return torch.cat([encoder.encode_frames(chunk) for chunk in chunks])


def _context_on_heightmap(context: Tensor, heightmap_size: tuple[int, int]) -> Tensor:
    """Resamples image features onto the heightmap layout (rows along y, cols along x)."""
    n_y, n_x = heightmap_size
    context = F.interpolate(context, size=(n_x, n_y), mode="bilinear", align_corners=False)
    return context.transpose(-1, -2).flip(-2, -1)


@dataclass
class TerrainReconstructionOutput:
    rough_heightmap: Tensor
    refined_heightmap: Tensor
    hidden_state: Tensor | None


class RecurrentTerrainReconstructor(nn.Module):
    """At every step the sensor features and the proprioception go through an MLP into a GRU; the heightmap
    is decoded from the GRU state and refined with the current sensor features.

    Inputs (B, L, C, H, W) and (B, L, F), outputs (B, L, 1, h, w)."""

    frames_per_chunk = 256

    def __init__(
        self,
        proprio_dim: int,
        depth_channels: int = 1,
        heightmap_size: tuple[int, int] = (9, 7),
        embed_dim: int = 128,
        proprio_hidden_dim: int = 256,
        recurrent_hidden_dim: int = 192,
        token_grid_size: tuple[int, int] = (6, 8),
        refinement_context_channels: int = 32,
        refinement_base_channels: int = 32,
        frame_channels: int = 16,
        sensor: str = "depth",
        context_crop: tuple[int, int] = (0, 0),
    ):
        super().__init__()
        self.heightmap_size = heightmap_size
        self.sensor = sensor
        if sensor == "depth":
            self.depth_encoder = DepthTokenEncoder(depth_channels, embed_dim, token_grid_size, refinement_context_channels)
        elif sensor == "lidar":
            self.lidar_encoder = LidarGridEncoder(
                depth_channels, embed_dim, token_grid_size, refinement_context_channels, context_crop
            )
        else:
            raise ValueError(f"Unknown sensor: {sensor}")
        self.proprio_encoder = ProprioceptiveEncoder(proprio_dim, embed_dim, proprio_hidden_dim)
        self.frame_reduction = nn.Conv2d(embed_dim, frame_channels, kernel_size=1)
        fused_dim = frame_channels * token_grid_size[0] * token_grid_size[1] + embed_dim
        self.step_mlp = nn.Sequential(
            nn.LayerNorm(fused_dim), nn.Linear(fused_dim, 2 * embed_dim), nn.GELU(), nn.Linear(2 * embed_dim, embed_dim)
        )
        self.memory = nn.GRU(input_size=embed_dim, hidden_size=recurrent_hidden_dim, batch_first=True)
        self.rough_decoder = nn.Sequential(
            nn.LayerNorm(recurrent_hidden_dim),
            nn.Linear(recurrent_hidden_dim, recurrent_hidden_dim * 2),
            nn.GELU(),
            nn.Linear(recurrent_hidden_dim * 2, heightmap_size[0] * heightmap_size[1]),
        )
        self.refinement_context_projection = nn.Sequential(
            nn.Conv2d(refinement_context_channels, refinement_base_channels, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.refiner = ConditionalUNetRefiner(1 + refinement_base_channels, refinement_base_channels)

    def forward(
        self, depth_data: Tensor, robot_info: Tensor, hidden_state: Tensor | None = None
    ) -> TerrainReconstructionOutput:
        batch_size, steps = robot_info.shape[:2]
        encoder = self.depth_encoder if self.sensor == "depth" else self.lidar_encoder
        features = _encode_frames(
            encoder, depth_data.flatten(0, 1), self.frames_per_chunk, self.training and torch.is_grad_enabled()
        )
        token_maps = encoder.token_maps(features)
        proprio_token = self.proprio_encoder(robot_info.flatten(0, 1))
        frame = self.frame_reduction(token_maps).flatten(1)
        step_input = self.step_mlp(torch.cat((frame, proprio_token), dim=1))
        memory, hidden_state = self.memory(step_input.view(batch_size, steps, -1), hidden_state)

        rough_heightmap = self.rough_decoder(memory.flatten(0, 1)).view(-1, 1, *self.heightmap_size)
        depth_context = self.refinement_context_projection(encoder.context_projection(features))
        depth_context = encoder.on_heightmap(depth_context, self.heightmap_size)
        refined_heightmap = rough_heightmap + self.refiner(torch.cat((rough_heightmap, depth_context), dim=1))
        return TerrainReconstructionOutput(
            rough_heightmap=rough_heightmap.unflatten(0, (batch_size, steps)),
            refined_heightmap=refined_heightmap.unflatten(0, (batch_size, steps)),
            hidden_state=hidden_state,
        )


def build_terrain_reconstructor(model_config: dict) -> nn.Module:
    return RecurrentTerrainReconstructor(**model_config)

class ProprioNoise:
    """IMU and joint noise on a proprioception history: white noise per reading plus a bias, with the
    task's observation_noise_std."""

    def __init__(self, observation_noise_std: dict, num_joints: int, history: int):
        sizes = (3, 3, num_joints, num_joints)
        self.noise_std, self.bias_std = (
            torch.tensor([observation_noise_std[term][i] for term, size in zip(PROPRIO_NOISE_TERMS, sizes) for _ in range(size)])
            for i in (0, 1)
        )
        self.history = history

    def __call__(self, proprio: Tensor, generator: torch.Generator | None = None, offsets: Tensor | None = None) -> Tensor:
        """Noise on the steps of segments, (B, L, F). offsets: control step of each (B, L), consecutive if None.
        One reading per control step, with its noise in every history that holds it."""
        batch, steps = proprio.shape[:2]
        device = proprio.device
        frames = proprio.view(batch, steps, self.history, -1)
        if offsets is None:
            offsets = torch.arange(steps, device=device).expand(batch, steps)
        noise_std, bias_std = self.noise_std.to(device), self.bias_std.to(device)
        readings = torch.randn(batch, int(offsets.max()) + self.history, frames.shape[-1], device=device, generator=generator)
        window = offsets[..., None] + torch.arange(self.history, device=device)
        noise = readings[torch.arange(batch, device=device)[:, None, None], window] * noise_std
        bias = torch.randn(batch, 1, 1, frames.shape[-1], device=device, generator=generator) * bias_std
        return (frames + (noise + bias) * (frames != 0).any(dim=-1, keepdim=True)).view_as(proprio)

    def step(self, proprio: Tensor, restart: Tensor, state: dict | None, generator: torch.Generator | None = None):
        """Noise on one step, state carries it to the next."""
        frames = proprio.view(proprio.shape[0], self.history, -1)
        noise_std, bias_std = self.noise_std.to(proprio.device), self.bias_std.to(proprio.device)
        draw = lambda: torch.randn(frames.shape[0], frames.shape[-1], device=proprio.device, generator=generator)  # noqa: E731
        if state is None:
            state = {"readings": torch.zeros_like(frames), "bias": draw() * bias_std}
        state["bias"] = torch.where(restart.view(-1, 1), draw() * bias_std, state["bias"])
        state["readings"] = torch.cat((state["readings"][:, 1:], (draw() * noise_std)[:, None]), dim=1)
        noisy = frames + (state["readings"] + state["bias"][:, None]) * (frames != 0).any(dim=-1, keepdim=True)
        return noisy.view_as(proprio), state


def task_proprio_noise(metadata: dict) -> ProprioNoise | None:
    """ProprioNoise of the task the data come from (policy's env.yaml), or None."""
    import yaml

    policy = Path(str(metadata.get("checkpoint_path", "")))
    env_yaml = (policy.parent.parent if policy.parent.name == "exported" else policy.parent) / "params" / "env.yaml"
    if not env_yaml.is_file():
        return None
    with open(env_yaml) as file:
        observation_noise_std = yaml.unsafe_load(file)["observation_noise_std"]
    return ProprioNoise(observation_noise_std, len(metadata["proprio_joint_names"]), metadata["proprio_history"])


def relief_weights(target_m: Tensor, relief_weight: float, threshold: float = 0.04) -> Tensor | None:
    """Per-cell loss weights (..., 1, h, w): relief_weight where the true map is more than threshold (m) above or below
    the floor under the body (the median of BODY_CELLS of the same map), 1 elsewhere. None for relief_weight 1."""
    if relief_weight == 1.0:
        return None
    floor = target_m[..., BODY_CELLS[0], BODY_CELLS[1]].flatten(-2).median(dim=-1).values[..., None, None]
    return 1.0 + (relief_weight - 1.0) * ((target_m - floor).abs() > threshold).float()


def _weighted_mean(values: Tensor, weights: Tensor | None) -> Tensor:
    return values.mean() if weights is None else (weights * values).sum() / weights.sum()


def compute_reconstruction_losses(
    prediction: TerrainReconstructionOutput, target_heightmap: Tensor, rough_loss_type: str = "mse",
    weights: Tensor | None = None,
) -> dict[str, Tensor]:
    """weights (from relief_weights, broadcastable to the maps): each cell's error counts that much; None = all 1."""
    rough_error = prediction.rough_heightmap - target_heightmap
    if rough_loss_type == "l1":
        rough_loss = _weighted_mean(rough_error.abs(), weights)
    elif rough_loss_type == "mse":
        rough_loss = _weighted_mean(rough_error.square(), weights)
    else:
        raise ValueError(f"Unknown rough_loss_type: {rough_loss_type}")
    refined_error = (prediction.refined_heightmap - target_heightmap).abs()
    refined_loss = _weighted_mean(refined_error, weights)
    total_loss = rough_loss + refined_loss
    return {
        "loss": total_loss,
        "rough_loss": rough_loss,
        "refined_loss": refined_loss,
        "refined_mae": refined_error.mean(),  # unweighted, in normalized units
    }

def message_steps(chunks: list[dict]) -> Tensor:
    """(steps, envs), True where a new LiDAR message arrived: the age channel of a grid drops."""
    age_channel = chunks[0]["metadata"]["lidar_grid"]["channels"].index("age")
    age = torch.cat([chunk["lidar_grid"][..., age_channel, 0, 0].float() for chunk in chunks])
    drops = age[1:] < age[:-1] - 1e-3
    if drops.dim() == 3:
        drops = drops.any(dim=-1)
    return torch.cat((torch.zeros(1, age.shape[1], dtype=torch.bool), drops))


class SequenceTerrainReconstructionDataset(Dataset):
    """Segments of consecutive steps of one env, cut from the recordings, without resets inside.

    With on_message the steps are the control steps at which a LiDAR message arrived (the reconstructor steps at the
    LiDAR rate), each with its proprioception history at the control step. With a window of K messages the sensor input
    of a step comes from the last K messages (sensors/lidar_grid.window_input): stacked as they are, or aligned with
    the odometry from the proprioception (sensors/odometry.py)."""

    def __init__(self, dataset_path: str | Sequence[str], segment_length: int = 1, on_message: bool = False,
                 window: int = 1, window_mode: str = "aligned", lidar_fusion: str = "stacked"):
        super().__init__()
        directories = [dataset_path] if isinstance(dataset_path, (str, Path)) else list(dataset_path)
        self.segment_length = segment_length
        self.on_message = on_message
        self.window, self.window_mode = window, window_mode
        self.lidar_fusion = lidar_fusion
        self.proprio_noise = None  # aligned windows: the noise goes on the readings here, the odometry needs it
        if window > 1 and not on_message:
            raise ValueError("A window of LiDAR messages needs on_message.")

        self.runs: list[dict] = []
        index, targets = [], []
        for run, directory in enumerate(directories):
            paths = sorted(glob.glob(os.path.join(str(directory), "chunk_*.pt")))
            if not paths:
                raise FileNotFoundError(f"No chunk_*.pt files in {directory}")
            chunks = [torch.load(path, map_location="cpu", mmap=True, weights_only=True) for path in paths]
            frame_key = FRAME_KEYS[chunks[0]["metadata"].get("sensor", "depth")]
            sensor_names = chunks[0]["metadata"].get("sensors")
            if run == 0:
                self.frame_key, self.sensor_names = frame_key, sensor_names
            elif frame_key != self.frame_key:
                raise ValueError(f"{directory} has {frame_key}, the first run {self.frame_key}: one sensor per dataset.")
            elif sensor_names != self.sensor_names:
                raise ValueError(f"{directory} has the LiDARs {sensor_names}, the first run {self.sensor_names}.")
            if sensor_names and window > 1:
                raise ValueError(f"{directory} has several LiDARs: they take a window of one message.")
            required_keys = {frame_key, "proprio", "heightmaps", "dones"}
            for path, chunk in zip(paths, chunks):
                missing_keys = required_keys.difference(chunk)
                if missing_keys:
                    raise KeyError(f"Chunk {path} is missing required keys: {', '.join(sorted(missing_keys))}")
            starts = [0]
            for chunk in chunks:
                if chunk["metadata"]["first_step"] != starts[-1]:
                    raise ValueError(f"Chunks in {directory} are not consecutive: {paths}")
                starts.append(starts[-1] + chunk["dones"].shape[0])

            dones = torch.cat([chunk["dones"] for chunk in chunks])
            resets = torch.cat([torch.zeros(1, dones.shape[1], dtype=torch.long), dones.long().cumsum(dim=0)])
            all_targets = torch.cat([chunk["heightmaps"] for chunk in chunks])
            record = {"chunks": chunks, "starts": starts, "resets": resets}
            if on_message:
                if frame_key != "lidar_grid":
                    raise ValueError(f"{directory}: stepping at every message needs LiDAR data.")
                record["messages"] = message_steps(chunks)
                record["message_steps"] = [steps.nonzero().flatten() for steps in record["messages"].T]
                needed = segment_length + window - 1  # the window's older messages come before the segment
                for env, steps in enumerate(record["message_steps"]):
                    count = len(steps) - needed + 1
                    if count <= 0:
                        continue
                    first, last = steps[:count], steps[needed - 1:]
                    positions = (resets[last + 1, env] == resets[first, env]).nonzero().flatten()
                    index.append(torch.stack((torch.full_like(positions, run), positions, torch.full_like(positions, env)), dim=1))
                    targets.append(all_targets[last[positions], env].float())
            else:
                first = torch.arange(dones.shape[0] - segment_length + 1)
                clean = resets[first + segment_length] == resets[first]
                sample_steps, sample_envs = clean.nonzero(as_tuple=True)
                sample_steps = first[sample_steps]
                index.append(torch.stack((torch.full_like(sample_steps, run), sample_steps, sample_envs), dim=1))
                targets.append(all_targets[sample_steps + segment_length - 1, sample_envs].float())
            self.runs.append(record)

        self.index = torch.cat(index)
        self.heightmaps = torch.cat(targets)
        self.env_ids = self.index[:, 0] * 1_000_000 + self.index[:, 2]
        metadata = self.runs[0]["chunks"][0]["metadata"]
        self.metadata = {
            **{key: value for key, value in metadata.items()
               if not torch.is_tensor(value) and key not in ("chunk_index", "first_step", "num_steps")},
            "dataset_directories": [str(directory) for directory in directories],
            "segment_length": segment_length,
            "step_on_message": on_message,
            "lidar_window": {"messages": window, "mode": window_mode},
        }
        if self.sensor_names:
            self.metadata["lidar_fusion"] = lidar_fusion
            self.sensor_grid = metadata["lidar_grid"]
        if window > 1:
            self.grid, self.step_dt = metadata["lidar_grid"], metadata["step_dt"]
            self.history = metadata["proprio_history"]
            joint_names = metadata["proprio_joint_names"]
            legs = [f"{leg}_{joint}_joint" for leg in ("FL", "FR", "RL", "RR") for joint in ("hip", "thigh", "calf")]
            if list(joint_names) != legs:
                raise ValueError(f"The odometry needs the joints leg by leg (FL, FR, RL, RR): {joint_names}")
            self.default_joint_pos = torch.tensor(metadata["proprio_default_joint_pos"])
            self.kinematics = robots.load(metadata["robot"]).LEG_KINEMATICS
        commands = {run["chunks"][0]["metadata"].get("commands", "default") for run in self.runs}
        self.metadata["commands"] = commands.pop() if len(commands) == 1 else "mixed"

    def _rows(self, run: int, name: str, start: int, stop: int, env: int) -> Tensor:
        chunks, starts = self.runs[run]["chunks"], self.runs[run]["starts"]
        parts = []
        chunk = bisect.bisect_right(starts, start) - 1
        while start < stop:
            end = min(stop, starts[chunk + 1])
            parts.append(chunks[chunk][name][start - starts[chunk] : end - starts[chunk], env])
            start, chunk = end, chunk + 1
        return parts[0] if len(parts) == 1 else torch.cat(parts)

    def step_rows(self, run: int, name: str, step: int) -> Tensor:
        chunks, starts = self.runs[run]["chunks"], self.runs[run]["starts"]
        chunk = bisect.bisect_right(starts, step) - 1
        return chunks[chunk][name][step - starts[chunk]]

    def sensor_input(self, frames: Tensor) -> Tensor:
        return lidar_grid.sensors_input(frames, self.lidar_fusion, self.sensor_grid) if self.sensor_names else frames

    def __len__(self) -> int:
        return self.index.shape[0]

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Sensor inputs, proprioception, targets and the control step of each step from the first."""
        run, first, env = self.index[index].tolist()
        names = (self.frame_key, "proprio", "heightmaps")
        if not self.on_message:
            stop = first + self.segment_length
            frames, proprio, heightmaps = (self._rows(run, name, first, stop, env).float() for name in names)
            return self.sensor_input(frames), proprio, heightmaps, torch.arange(self.segment_length)
        if self.window == 1:
            steps = self.runs[run]["message_steps"][env][first:first + self.segment_length]
            offsets = steps - steps[0]
            span = (int(steps[0]), int(steps[-1]) + 1)
            frames, proprio, heightmaps = (self._rows(run, name, *span, env)[offsets].float() for name in names)
            return self.sensor_input(frames), proprio, heightmaps, offsets

        steps = self.runs[run]["message_steps"][env][first:first + self.segment_length + self.window - 1]
        segment = steps[self.window - 1:]
        span = (int(steps[0]), int(steps[-1]) + 1)
        at = steps - steps[0]
        grids = self._rows(run, self.frame_key, *span, env)[at].float()
        proprio = self._rows(run, "proprio", *span, env).float()
        heightmaps = self._rows(run, "heightmaps", *span, env)[at[self.window - 1:]].float()
        windows = torch.arange(self.segment_length)[:, None] + torch.arange(self.window)
        dt = (segment[:, None] - steps[windows]).float() * self.step_dt
        valid = torch.ones(windows.shape, dtype=torch.bool)
        histories, poses = proprio[at[self.window - 1:]], None
        if self.window_mode == "aligned":
            readings = proprio.view(len(proprio), self.history, -1)[:, -1]  # one reading per control step
            if self.proprio_noise is not None:
                # validation envs always get the same noise
                generator = torch.Generator().manual_seed(index) if env % 5 == 4 else None
                readings, histories = self._noisy(readings, proprio, at[self.window - 1:], generator)
            poses = odometry(readings, self.default_joint_pos, self.kinematics, self.step_dt)[at][windows]
        frames = lidar_grid.window_input(grids[windows], dt, valid, self.window_mode, self.grid, poses)
        return frames, histories, heightmaps, segment - segment[0]

    def _noisy(self, readings: Tensor, proprio: Tensor, at: Tensor, generator: torch.Generator | None):
        """The readings with the robot's noise, and the histories at the steps at, with the same noise."""
        noise = self.proprio_noise
        history = noise.history
        draws = torch.randn(len(readings) + history - 1, readings.shape[-1], generator=generator) * noise.noise_std
        bias = torch.randn(readings.shape[-1], generator=generator) * noise.bias_std
        frames = proprio[at].view(len(at), history, -1)
        held = draws[at[:, None] + torch.arange(history)]  # reading at step s - history + 1 + j for frame j
        histories = frames + (held + bias) * (frames != 0).any(dim=-1, keepdim=True)
        return readings + draws[history - 1:] + bias, histories.view(len(at), -1)


def _segment_prediction(model: nn.Module, depth_data: Tensor, robot_info: Tensor, burn_in: int = 0) -> TerrainReconstructionOutput:
    """Prediction on segments, the first burn_in steps only warm up the memory."""
    if burn_in == 0:
        return model(depth_data=depth_data, robot_info=robot_info)
    with torch.no_grad():
        hidden_state = model(depth_data=depth_data[:, :burn_in], robot_info=robot_info[:, :burn_in]).hidden_state
    return model(depth_data=depth_data[:, burn_in:], robot_info=robot_info[:, burn_in:], hidden_state=hidden_state)


def _run_epoch(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    target_mean: float = 0.0,
    target_std: float = 1.0,
    rough_loss_type: str = "mse",
    burn_in: int = 0,
    max_grad_norm: float | None = None,
    proprio_noise: ProprioNoise | None = None,
    relief_weight: float = 1.0,
    relief_threshold: float = 0.04,
) -> dict[str, float]:
    is_training = optimizer is not None
    model.train(mode=is_training)
    generator = None if is_training else torch.Generator(device).manual_seed(0)

    total_loss = 0.0
    total_rough_loss = 0.0
    total_refined_loss = 0.0
    total_refined_mae = 0.0
    total_samples = 0

    progress = tqdm(data_loader, desc="train" if is_training else "val", leave=False, dynamic_ncols=True)
    for batch in progress:
        depth_data = batch[0].to(device)
        robot_info = batch[1].to(device)
        if proprio_noise is not None:
            robot_info = proprio_noise(robot_info, generator, batch[3].to(device))
        target_m = batch[2].to(device)
        target_heightmap = (target_m - target_mean) / target_std
        weights = relief_weights(target_m[:, burn_in:], relief_weight, relief_threshold)

        if is_training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_training):
            prediction = _segment_prediction(model, depth_data, robot_info, burn_in)
            target_heightmap = target_heightmap[:, burn_in:]
            losses = compute_reconstruction_losses(
                prediction=prediction, target_heightmap=target_heightmap, rough_loss_type=rough_loss_type,
                weights=weights,
            )

        if is_training:
            losses["loss"].backward()
            if max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()

        batch_size = target_heightmap.numel() // target_heightmap.shape[-3:].numel()
        total_samples += batch_size
        total_loss += losses["loss"].item() * batch_size
        total_rough_loss += losses["rough_loss"].item() * batch_size
        total_refined_loss += losses["refined_loss"].item() * batch_size
        total_refined_mae += losses["refined_mae"].item() * batch_size
        progress.set_postfix(loss=f"{total_loss / total_samples:.4f}")

    return {
        "loss": total_loss / max(total_samples, 1),
        "rough_loss": total_rough_loss / max(total_samples, 1),
        "refined_loss": total_refined_loss / max(total_samples, 1),  # weighted with relief_weight != 1
        "refined_mae_m": total_refined_mae / max(total_samples, 1) * target_std,  # unweighted
    }


def train_terrain_reconstructor(
    model: nn.Module,
    train_loader: DataLoader,
    validation_loader: DataLoader | None = None,
    num_epochs: int = 5,
    learning_rate: float = 3e-4,
    weight_decay: float = 1e-4,
    device: str | torch.device = "cpu",
    epoch_callback: Callable[[dict[str, float]], None] | None = None,
    target_mean: float = 0.0,
    target_std: float = 1.0,
    rough_loss_type: str = "mse",
    lr_schedule: str = "constant",
    restore_best: bool = False,
    burn_in: int = 0,
    max_grad_norm: float | None = None,
    resume_path: str | Path | None = None,
    resume_info: dict | None = None,
    proprio_noise: ProprioNoise | None = None,
    relief_weight: float = 1.0,
    relief_threshold: float = 0.04,
) -> list[dict[str, float]]:
    """Training loop: cosine LR, best epoch restored (on the validation refined loss, weighted as the training's),
    resumable."""
    device = torch.device(device)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    if lr_schedule == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=0.01 * learning_rate)
    elif lr_schedule == "constant":
        scheduler = None
    else:
        raise ValueError(f"Unknown lr_schedule: {lr_schedule}")
    epoch_kwargs = dict(
        target_mean=target_mean,
        target_std=target_std,
        rough_loss_type=rough_loss_type,
        burn_in=burn_in,
        max_grad_norm=max_grad_norm,
        proprio_noise=proprio_noise,
        relief_weight=relief_weight,
        relief_threshold=relief_threshold,
    )

    best_val_loss = float("inf")
    best_state: dict[str, Tensor] | None = None
    history: list[dict[str, float]] = []
    if resume_path is not None and os.path.exists(resume_path):
        resume = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(resume["model"])
        optimizer.load_state_dict(resume["optimizer"])
        if scheduler is not None:
            scheduler.load_state_dict(resume["scheduler"])
        history, best_val_loss, best_state = resume["history"], resume["best_val_loss"], resume["best_state"]
        tqdm.write(f"[INFO] Resuming from {resume_path} after epoch {len(history)}/{num_epochs}.")
    first_epoch = len(history)
    for epoch in tqdm(range(first_epoch, num_epochs), desc="epochs", initial=first_epoch, total=num_epochs, dynamic_ncols=True):
        current_lr = optimizer.param_groups[0]["lr"]
        train_metrics = _run_epoch(model=model, data_loader=train_loader, device=device, optimizer=optimizer, **epoch_kwargs)
        if scheduler is not None:
            scheduler.step()
        epoch_metrics = {
            "epoch": float(epoch + 1),
            "lr": current_lr,
            "train_loss": train_metrics["loss"],
            "train_rough_loss": train_metrics["rough_loss"],
            "train_refined_loss": train_metrics["refined_loss"],
            "train_refined_mae_m": train_metrics["refined_mae_m"],
        }

        if validation_loader is not None:
            with torch.no_grad():
                validation_metrics = _run_epoch(
                    model=model, data_loader=validation_loader, device=device, optimizer=None, **epoch_kwargs
                )
            epoch_metrics.update(
                {
                    "val_loss": validation_metrics["loss"],
                    "val_rough_loss": validation_metrics["rough_loss"],
                    "val_refined_loss": validation_metrics["refined_loss"],
                    "val_refined_mae_m": validation_metrics["refined_mae_m"],
                }
            )
            if restore_best and validation_metrics["refined_loss"] < best_val_loss:
                best_val_loss = validation_metrics["refined_loss"]
                best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}

        history.append(epoch_metrics)
        if epoch_callback is not None:
            epoch_callback(epoch_metrics)

        summary = (
            f"Epoch {epoch + 1}/{num_epochs} | "
            f"train: total={epoch_metrics['train_loss']:.4f}, "
            f"rough={epoch_metrics['train_rough_loss']:.4f}, "
            f"refined={epoch_metrics['train_refined_loss']:.4f}"
        )
        if validation_loader is not None:
            summary += (
                f" | val: total={epoch_metrics['val_loss']:.4f}, "
                f"rough={epoch_metrics['val_rough_loss']:.4f}, "
                f"refined={epoch_metrics['val_refined_loss']:.4f}, "
                f"MAE={epoch_metrics['val_refined_mae_m'] * 1000:.2f} mm"
            )
        tqdm.write(summary)
        if resume_path is not None:
            state = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict() if scheduler is not None else None,
                "history": history,
                "best_val_loss": best_val_loss,
                "best_state": best_state,
                "info": resume_info,
            }
            torch.save(state, f"{resume_path}.tmp")
            os.replace(f"{resume_path}.tmp", resume_path)

    if best_state is not None:
        model.load_state_dict(best_state)
        best_epoch = min(history, key=lambda metrics: metrics["val_refined_loss"])["epoch"]
        tqdm.write(f"[INFO] Restored best weights from epoch {int(best_epoch)} (val refined loss {best_val_loss:.4f}).")

    return history


def run_terrain_reconstruction(
    path: str | Sequence[str],
    device: str | torch.device | None = None,
    batch_size: int = 32,
    num_epochs: int = 100,
    model_path: str | None = None,
    use_wandb: bool = False,
    wandb_project: str = "sensors2heightmap",
    run_name: str | None = None,
    num_workers: int = 0,
    test_dataset_path: str | Sequence[str] | None = None,
    segment_length: int = 96,
    burn_in: int = 0,
    samples_per_epoch: int | None = None,
    max_val_samples: int | None = None,
    init_checkpoint: str | None = None,
    learning_rate: float = 3e-4,
    reinit_fusion: bool = False,
    proprio_noise: bool = False,
    step_on_message: bool = False,
    lidar_window: int = 1,
    lidar_window_mode: str = "aligned",
    lidar_fusion: str = "stacked",
    bag_eval: Sequence[str] | None = None,
    relief_weight: float = 1.0,
    relief_threshold: float = 0.04,
) -> None:
    dataset_paths = [Path(p).expanduser().resolve() for p in ([path] if isinstance(path, (str, Path)) else path)]
    for dataset_path in dataset_paths:
        if not dataset_path.is_dir():
            raise FileNotFoundError(f"Not a sequence directory: {dataset_path}")
    dataset_path = dataset_paths[0]
    dataset_path_record = str(dataset_path) if len(dataset_paths) == 1 else [str(p) for p in dataset_paths]
    if segment_length < 2:
        raise ValueError("The model trains on segments of consecutive steps: set segment_length > 1.")

    torch.manual_seed(0)
    code_versions = provenance.versions()
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dataset = SequenceTerrainReconstructionDataset([str(p) for p in dataset_paths], segment_length, step_on_message,
                                                   lidar_window, lidar_window_mode, lidar_fusion)
    window_record = {"messages": lidar_window, "mode": lidar_window_mode}
    is_valid = dataset.env_ids % 5 == 4
    train_ids, valid_ids = (~is_valid).nonzero().flatten(), is_valid.nonzero().flatten()
    if max_val_samples and len(valid_ids) > max_val_samples:
        subset = torch.randperm(len(valid_ids), generator=torch.Generator().manual_seed(0))[:max_val_samples]
        valid_ids = valid_ids[subset.sort().values]
    train_dataset = Subset(dataset, train_ids.tolist())
    valid_dataset = Subset(dataset, valid_ids.tolist())
    train_size, val_size = len(train_dataset), len(valid_dataset)
    loader_kwargs = {"num_workers": num_workers, "persistent_workers": num_workers > 0}
    train_sampler = RandomSampler(train_dataset, num_samples=samples_per_epoch) if samples_per_epoch else None
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=train_sampler is None, sampler=train_sampler, **loader_kwargs
    )
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False, **loader_kwargs)

    sample_depth, sample_robot_info, sample_target, _ = dataset[0]
    model_config = {
        "proprio_dim": sample_robot_info.shape[-1],
        "depth_channels": sample_depth.shape[-3],
        "heightmap_size": tuple(sample_target.shape[-2:]),
        "sensor": dataset.metadata["sensor"],
    }
    if model_config["sensor"] == "lidar":
        model_config["token_grid_size"] = tuple(size // 2 for size in sample_depth.shape[-2:])
        model_config["context_crop"] = tuple(dataset.metadata["lidar_grid"]["crop"])

    noise = task_proprio_noise(dataset.metadata)
    if proprio_noise and noise is None:
        raise FileNotFoundError("--proprio_noise needs the policy's params/env.yaml (checkpoint_path of the data).")
    train_noise = noise if proprio_noise else None
    if train_noise is not None and lidar_window > 1 and lidar_window_mode == "aligned":
        dataset.proprio_noise, train_noise = noise, None  # the odometry works on the noisy readings
    train_heightmaps = dataset.heightmaps[train_dataset.indices]
    target_normalization = {
        "mean": train_heightmaps.mean().item(),
        "std": max(train_heightmaps.std().item(), 1e-6),
    }
    model = build_terrain_reconstructor(model_config)
    if init_checkpoint:
        init = torch.load(init_checkpoint, map_location="cpu", weights_only=False)
        target_normalization = init["target_normalization"]
        init_state = init["model_state_dict"]
        if reinit_fusion:
            init_state = {key: value for key, value in init_state.items() if not key.startswith(FUSION_MODULES)}
        missing, unexpected = model.load_state_dict(init_state, strict=False)
        if unexpected or any(not key.startswith(FUSION_MODULES) for key in missing):
            raise ValueError(f"{init_checkpoint} does not match the model: missing {missing}, unexpected {unexpected}")
        new = sorted({key.split(".")[0] for key in missing})
        print(f"[INFO] Initialised from {init_checkpoint}" + (f", new: {', '.join(new)}" if new else ""))
    baseline_mae = (dataset.heightmaps[valid_dataset.indices] - train_heightmaps.mean(dim=0, keepdim=True)).abs().mean().item()
    print(
        f"[INFO] Target normalization: mean={target_normalization['mean']:.4f} m, std={target_normalization['std']:.4f} m | "
        f"constant-prediction baseline val MAE: {baseline_mae * 1000:.2f} mm"
    )
    train_settings = {
        "rough_loss_type": "l1",
        "lr_schedule": "cosine",
        "restore_best": True,
        "learning_rate": learning_rate,
        "burn_in": burn_in,
        "max_grad_norm": 1.0,
    }
    if relief_weight != 1.0:  # kept out otherwise: the settings of the earlier models stay as they were
        train_settings.update(relief_weight=relief_weight, relief_threshold=relief_threshold)

    output_path = Path(model_path) if model_path else dataset_path.with_name("terrain_reconstructor.pt")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    resume_path = output_path.with_suffix(".resume.pt")
    run_setup = {"model_config": model_config, "train_settings": train_settings, "num_epochs": num_epochs,
                 "batch_size": batch_size, "samples_per_epoch": samples_per_epoch, "dataset_path": dataset_path_record,
                 "proprio_noise": proprio_noise, "step_on_message": step_on_message, "lidar_window": window_record}
    resume_info = {"setup": run_setup}
    if resume_path.exists():
        previous = torch.load(resume_path, map_location="cpu", weights_only=False)["info"]
        if previous["setup"] != run_setup:
            raise ValueError(f"{resume_path} is from a different setup: delete it to start over.")
        resume_info = previous

    wandb_run = None
    epoch_callback = None
    if use_wandb:
        import wandb

        wandb_run = wandb.init(
            project=wandb_project,
            name=run_name,
            job_type="terrain_reconstruction",
            id=resume_info.get("wandb_id"),
            resume="allow",
            config={
                **model_config,
                "batch_size": batch_size,
                "num_epochs": num_epochs,
                "num_samples": len(dataset),
                "train_samples": train_size,
                "val_samples": val_size,
                "samples_per_epoch": samples_per_epoch or train_size,
                "init_checkpoint": init_checkpoint,
                "reinit_fusion": reinit_fusion,
                "proprio_noise": proprio_noise,
                "step_on_message": step_on_message,
                "lidar_window": window_record,
                "dataset_path": dataset_path_record,
                "target_mean": target_normalization["mean"],
                "target_std": target_normalization["std"],
                "versions": code_versions,
                **train_settings,
                **{f"dataset/{key}": value for key, value in dataset.metadata.items()},
            },
        )
        wandb_run.summary["val/constant_baseline_mae_m"] = baseline_mae
        resume_info["wandb_id"] = wandb_run.id

        def epoch_callback(metrics: dict[str, float]) -> None:
            logged = {key.replace("_", "/", 1): value for key, value in metrics.items() if key != "epoch"}
            if "val_refined_mae_m" in metrics:
                logged["val/refined_mae_over_baseline"] = metrics["val_refined_mae_m"] / max(baseline_mae, 1e-12)
            wandb_run.log(logged, step=int(metrics["epoch"]))

    history = train_terrain_reconstructor(
        model=model,
        train_loader=train_loader,
        validation_loader=valid_loader,
        num_epochs=num_epochs,
        device=device,
        epoch_callback=epoch_callback,
        target_mean=target_normalization["mean"],
        target_std=target_normalization["std"],
        resume_path=resume_path,
        resume_info=resume_info,
        proprio_noise=train_noise,
        **train_settings,
    )
    best_metrics = min(history, key=lambda metrics: metrics["val_refined_loss"])

    test_metrics = {}
    if test_dataset_path:
        test_dataset = SequenceTerrainReconstructionDataset(test_dataset_path, on_message=step_on_message,
                                                            window=lidar_window, window_mode=lidar_window_mode,
                                                            lidar_fusion=lidar_fusion)
        test_metrics = _evaluate_refiner_breakdown(
            model, lambda: _predict_rollouts(model, test_dataset, device, target_normalization, TEST_WARMUP_STEPS)
        )
        print(
            f"[INFO] Test MAE {test_metrics['test/mae_m'] * 1000:.2f} mm (non-flat {test_metrics['test/non_flat_mae_m'] * 1000:.2f}, "
            f"flat {test_metrics['test/flat_mae_m'] * 1000:.2f}, n={test_metrics['test/samples']}) | refiner: rough alone "
            f"{test_metrics['test/rough_mae_m'] * 1000:.2f} mm, gain {test_metrics['test/refiner_gain_m'] * 1000:+.2f} mm, "
            f"of which from the image {test_metrics['test/refiner_image_gain_m'] * 1000:+.2f} mm"
        )
        age_metrics = [(key, value) for key, value in test_metrics.items() if key.startswith("test/mae_age")]
        if age_metrics:
            print("[INFO] Test MAE by memory age (steps) | " + " | ".join(
                f"{key[len('test/mae_age'):-2]}: {value * 1000:.2f} mm" for key, value in age_metrics))
        if noise is not None:
            noisy = _predict_rollouts(model, test_dataset, device, target_normalization, TEST_WARMUP_STEPS, noise)
            error = (noisy["refined"] - noisy["target"]).abs()
            non_flat = noisy["target"].flatten(1).std(dim=1) >= NON_FLAT_STD_THRESHOLD_M
            test_metrics["test/noisy_proprio_mae_m"] = error.mean().item()
            test_metrics["test/noisy_proprio_non_flat_mae_m"] = error[non_flat].mean().item()
            print(f"[INFO] Test MAE with the robot's proprioception noise {error.mean().item() * 1000:.2f} mm "
                  f"(non-flat {error[non_flat].mean().item() * 1000:.2f})")

    saved = {
        "model_state_dict": {name: parameter.detach().cpu() for name, parameter in model.state_dict().items()},
        "model_config": model_config,
        "target_normalization": target_normalization,
        "train_settings": train_settings,
        "best_epoch": int(best_metrics["epoch"]),
        "dataset_path": dataset_path_record,
        "dataset_metadata": dataset.metadata,
        "history": history,
        "test_dataset_path": test_dataset_path,
        "init_checkpoint": init_checkpoint,
        "reinit_fusion": reinit_fusion,
        "proprio_noise": proprio_noise,
        "step_on_message": step_on_message,
        "lidar_window": window_record,
        "test_metrics": test_metrics,
        "versions": code_versions,  # of the training, the data's are in dataset_metadata
    }
    torch.save(saved, output_path)
    resume_path.unlink(missing_ok=True)
    print(
        f"[INFO] Saved the terrain reconstructor (best epoch {int(best_metrics['epoch'])}, "
        f"val MAE {best_metrics['val_refined_mae_m'] * 1000:.2f} mm vs baseline {baseline_mae * 1000:.2f} mm) to: {output_path}"
    )

    bag_metrics = {}
    from deploy.terrain_reconstructor import export

    if dataset.sensor_names:
        print(f"[INFO] No export: the runtime takes one LiDAR, the data has {', '.join(dataset.sensor_names)}.")
        bag_eval = None
    else:
        try:
            export(str(output_path), str(output_path.with_suffix(".ts")))
        except Exception as error:  # noqa: BLE001
            print(f"[ERROR] Export failed: {error!r}")
            bag_eval = None
    if bag_eval:
        from tested.bag_offset import evaluate, print_metrics

        try:
            bag_metrics = evaluate(output_path.with_suffix(".ts"), bag_eval)
            print_metrics(bag_metrics)
            saved["bag_metrics"] = bag_metrics
            torch.save(saved, output_path)
        except Exception as error:  # noqa: BLE001
            print(f"[ERROR] Rosbag evaluation failed: {error!r}")

    val_predictions = _predict(model, valid_loader, device, target_normalization, burn_in)
    val_target, val_prediction = val_predictions["target"], val_predictions["refined"]
    non_flat = val_target.flatten(1).std(dim=1) >= NON_FLAT_STD_THRESHOLD_M
    constant_prediction = train_heightmaps.mean(dim=0, keepdim=True)
    split_metrics = {}
    for split_name, mask in (("flat", ~non_flat), ("non_flat", non_flat)):
        if mask.any():
            split_metrics[f"val/{split_name}_mae_m"] = (val_prediction[mask] - val_target[mask]).abs().mean().item()
            split_metrics[f"val/{split_name}_constant_baseline_mae_m"] = (
                (constant_prediction - val_target[mask]).abs().mean().item()
            )
        split_metrics[f"val/{split_name}_samples"] = int(mask.sum().item())
    print(
        "[INFO] Val MAE by terrain | "
        + " | ".join(
            f"{split_name}: {split_metrics[f'val/{split_name}_mae_m'] * 1000:.2f} mm "
            f"(constant {split_metrics[f'val/{split_name}_constant_baseline_mae_m'] * 1000:.2f} mm, "
            f"n={split_metrics[f'val/{split_name}_samples']})"
            for split_name in ("flat", "non_flat")
            if f"val/{split_name}_mae_m" in split_metrics
        )
    )

    if wandb_run is not None:
        wandb_run.summary["best_epoch"] = int(best_metrics["epoch"])
        wandb_run.summary["best/val_refined_mae_m"] = best_metrics["val_refined_mae_m"]
        wandb_run.summary.update(split_metrics)
        figure = _heightmap_comparison_figure(val_target, val_prediction, non_flat)
        wandb_run.log({"heightmaps": figure, **bag_metrics}, step=num_epochs)
        wandb_run.summary.update(test_metrics)
        wandb_run.summary.update(bag_metrics)
        wandb_run.summary["model_path"] = str(output_path)
        wandb_run.finish()


def heightmap_error_summary(ground_error: Tensor) -> dict[str, float]:
    """Error statistics of predicted heightmaps (predicted minus true ground height)."""
    error = ground_error.abs()
    per_step_off = (error > 0.05).flatten(1).any(dim=1)
    return {
        "steps": int(error.shape[0]),
        "mae_mm": error.mean().item() * 1000,
        "cells_within_1cm_pct": (error < 0.01).float().mean().item() * 100,
        "cells_within_3cm_pct": (error < 0.03).float().mean().item() * 100,
        "cells_too_high_5cm_pct": (ground_error > 0.05).float().mean().item() * 100,
        "cells_too_low_5cm_pct": (ground_error < -0.05).float().mean().item() * 100,
        "steps_with_a_cell_off_5cm_pct": per_step_off.float().mean().item() * 100,
    }


def _evaluate_refiner_breakdown(model: nn.Module, predict: Callable[[], dict[str, Tensor]]) -> dict[str, float]:
    """Test metrics, and how much of the refiner's gain comes from the sensor input."""
    state = {"use_mean": False, "sum": 0.0, "count": 0}

    def context_hook(module, inputs, output):
        if state["use_mean"]:
            return (state["sum"] / state["count"]).expand_as(output)
        state["sum"] = state["sum"] + output.sum(dim=0, keepdim=True)
        state["count"] += output.shape[0]
        return output

    handle = model.refinement_context_projection.register_forward_hook(context_hook)
    try:
        result = predict()
        state["use_mean"] = True
        refined_mean_context = predict()["refined"]
    finally:
        handle.remove()
    rough, refined, target = result["rough"], result["refined"], result["target"]

    error = (refined - target).abs()
    non_flat = target.flatten(1).std(dim=1) >= NON_FLAT_STD_THRESHOLD_M
    rough_mae = (rough - target).abs().mean().item()
    mean_context_mae = (refined_mean_context - target).abs().mean().item()
    metrics = {
        "test/mae_m": error.mean().item(),
        "test/non_flat_mae_m": error[non_flat].mean().item() if non_flat.any() else float("nan"),
        "test/flat_mae_m": error[~non_flat].mean().item() if (~non_flat).any() else float("nan"),
        "test/rough_mae_m": rough_mae,
        "test/mean_image_context_mae_m": mean_context_mae,
        "test/refiner_gain_m": rough_mae - error.mean().item(),
        "test/refiner_image_gain_m": mean_context_mae - error.mean().item(),
        "test/samples": int(len(target)),
    }
    if non_flat.any():
        for column, column_error in enumerate(error[non_flat].mean(dim=(0, 1)).tolist()):
            metrics[f"test/non_flat_mae_col{column}_m"] = column_error
    if "age" in result:
        for low, high in MEMORY_AGE_BINS:
            in_bin = (result["age"] >= low) & (result["age"] < high)
            if in_bin.any():
                metrics[f"test/mae_age{low}-{high if high < 100_000 else 'inf'}_m"] = error[in_bin].mean().item()
    return metrics


def _predict(
    model: nn.Module,
    data_loader: DataLoader,
    device: str | torch.device,
    target_normalization: dict[str, float],
    burn_in: int = 0,
) -> dict[str, Tensor]:
    mean, std = target_normalization["mean"], target_normalization["std"]
    outputs = {"rough": [], "refined": [], "target": []}
    model.eval()
    with torch.no_grad():
        for depth_data, robot_info, target, _ in data_loader:
            prediction = _segment_prediction(model, depth_data.to(device), robot_info.to(device), burn_in)
            target = target[:, burn_in:]
            heightmap_size = target.shape[-2:]
            outputs["rough"].append(prediction.rough_heightmap.cpu().reshape(-1, *heightmap_size) * std + mean)
            outputs["refined"].append(prediction.refined_heightmap.cpu().reshape(-1, *heightmap_size) * std + mean)
            outputs["target"].append(target.reshape(-1, *heightmap_size))
    return {key: torch.cat(value) for key, value in outputs.items()}


def _predict_rollouts(
    model: nn.Module,
    dataset: SequenceTerrainReconstructionDataset,
    device: str | torch.device,
    target_normalization: dict[str, float],
    min_age: int = 0,
    proprio_noise: ProprioNoise | None = None,
) -> dict[str, Tensor]:
    """Runs the model through the recordings step by step, as on the robot: at every control step, or (dataset
    on_message) at every LiDAR message with the last prediction held in between. Scored at every control step."""
    mean, std = target_normalization["mean"], target_normalization["std"]
    outputs = {key: [] for key in ("rough", "refined", "target", "run", "step", "env", "age")}
    model.eval()
    with torch.no_grad():
        for run, record in enumerate(dataset.runs):
            resets = record["resets"]
            num_envs = resets.shape[1]
            robot_info = torch.cat([chunk["proprio"] for chunk in record["chunks"]]).to(device)
            age = torch.full((num_envs,), -1)
            hidden_state = torch.zeros(1, num_envs, model.memory.hidden_size, device=device)
            rough = refined = None
            noise_state, generator = None, torch.Generator(device).manual_seed(run)
            window, aligned = dataset.window, dataset.window_mode == "aligned"
            if window > 1:  # the last messages of every env, with their control step and base pose
                grid_shape = dataset.step_rows(run, dataset.frame_key, 0).shape[1:]
                grids = torch.zeros(num_envs, window, *grid_shape, device=device)
                message_step = torch.zeros(num_envs, window, device=device)
                poses = torch.zeros(num_envs, window, 4, device=device)
                valid = torch.zeros(num_envs, window, dtype=torch.bool, device=device)
                odometry_state = Odometry(
                    num_envs, dataset.default_joint_pos, dataset.kinematics, dataset.step_dt, device
                )
            for step in range(resets.shape[0] - 1):
                clean = resets[step + 1] == resets[step]
                age = torch.where(clean, age + 1, -1)
                hidden_state[:, (age == 0).to(device)] = 0.0
                proprio = robot_info[step].float()
                restart = (age <= 0).to(device)
                if proprio_noise is not None:
                    proprio, noise_state = proprio_noise.step(proprio, restart, noise_state, generator)
                if window > 1:
                    valid[restart] = False
                    pose = odometry_state.step(proprio.view(num_envs, dataset.history, -1)[:, -1], restart)
                stepping = record["messages"][step] if dataset.on_message else torch.ones(num_envs, dtype=torch.bool)
                ids = stepping.nonzero().flatten().to(device)
                if len(ids):
                    sensor = dataset.step_rows(run, dataset.frame_key, step).to(device)[ids].float()
                    sensor = dataset.sensor_input(sensor)
                    if window > 1:
                        shifted = lambda buffer, new: torch.cat((buffer[ids, 1:], new[:, None]), dim=1)  # noqa: E731
                        grids[ids] = shifted(grids, sensor)
                        message_step[ids] = shifted(message_step, torch.full((len(ids),), float(step), device=device))
                        valid[ids] = shifted(valid, torch.ones(len(ids), dtype=torch.bool, device=device))
                        poses[ids] = shifted(poses, pose[ids])
                        dt = (step - message_step[ids]) * dataset.step_dt
                        sensor = lidar_grid.window_input(grids[ids], dt, valid[ids], dataset.window_mode, dataset.grid,
                                                         poses[ids] if aligned else None)
                    prediction = model(
                        depth_data=sensor[:, None],
                        robot_info=proprio[ids, None],
                        hidden_state=hidden_state[:, ids].contiguous(),
                    )
                    hidden_state[:, ids] = prediction.hidden_state
                    if rough is None:
                        rough = torch.zeros(num_envs, *prediction.rough_heightmap.shape[-2:], device=device)
                        refined = torch.zeros_like(rough)
                    rough[ids], refined[ids] = prediction.rough_heightmap[:, 0, 0], prediction.refined_heightmap[:, 0, 0]

                envs = (age >= min_age).nonzero().flatten()
                if rough is None:
                    continue
                outputs["rough"].append(rough[envs.to(device)].cpu() * std + mean)
                outputs["refined"].append(refined[envs.to(device)].cpu() * std + mean)
                outputs["target"].append(dataset.step_rows(run, "heightmaps", step)[envs, 0].float())
                outputs["run"].append(torch.full_like(envs, run))
                outputs["step"].append(torch.full_like(envs, step))
                outputs["env"].append(envs)
                outputs["age"].append(age[envs])
    return {key: torch.cat(value) for key, value in outputs.items()}


def _heightmap_comparison_figure(
    target: Tensor,
    prediction: Tensor,
    non_flat: Tensor,
    num_non_flat: int = 3,
    num_flat: int = 1,
    error_scale_mm: float = 30.0,
    min_height_span_mm: float = 20.0,
):
    """Target / prediction / error figure for wandb."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import wandb

    generator = torch.Generator().manual_seed(0)
    non_flat_ids = non_flat.nonzero().flatten()
    flat_ids = (~non_flat).nonzero().flatten()
    sample_ids = torch.cat(
        (
            non_flat_ids[torch.randperm(len(non_flat_ids), generator=generator)[:num_non_flat]],
            flat_ids[torch.randperm(len(flat_ids), generator=generator)[:num_flat]],
        )
    ).tolist()

    figure, axes = plt.subplots(len(sample_ids), 3, figsize=(7.5, 2.6 * len(sample_ids)), squeeze=False)
    for row, sample_id in enumerate(sample_ids):
        target_map, predicted_map = target[sample_id] * 1000, prediction[sample_id] * 1000
        vmin = min(target_map.min().item(), predicted_map.min().item())
        vmax = max(target_map.max().item(), predicted_map.max().item())
        if vmax - vmin < min_height_span_mm:
            center = 0.5 * (vmax + vmin)
            vmin, vmax = center - 0.5 * min_height_span_mm, center + 0.5 * min_height_span_mm
        kind = "non-flat" if non_flat[sample_id] else "flat"
        panels = (
            (target_map, f"target [mm] ({kind})", dict(vmin=vmin, vmax=vmax)),
            (predicted_map, "prediction [mm]", dict(vmin=vmin, vmax=vmax)),
            ((predicted_map - target_map).abs(), "|error| [mm]", dict(cmap="magma", vmin=0.0, vmax=error_scale_mm)),
        )
        for column, (image, title, kwargs) in enumerate(panels):
            axis = axes[row, column]
            figure.colorbar(axis.imshow(image.numpy(), **kwargs), ax=axis, fraction=0.046)
            axis.set_title(title, fontsize=9)
            axis.set_xticks([])
            axis.set_yticks([])
    figure.tight_layout()
    image = wandb.Image(figure)
    plt.close(figure)
    return image


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the terrain reconstructor (one sensor input and the proprioception per step, GRU memory). "
        "The defaults are the recipe of the reference model."
    )
    parser.add_argument(
        "--dataset_path",
        type=str,
        nargs="+",
        required=True,
        help="Sequence directories written by collect_sensors2heightmap.py (chunk_*.pt), trained on as one dataset.",
    )
    parser.add_argument(
        "--test_dataset_path",
        type=str,
        nargs="+",
        default=None,
        help="Independent test set(s), collected with another seed, scored step by step after training.",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="Where to save the trained model. Defaults to terrain_reconstructor.pt next to the first dataset directory.",
    )
    parser.add_argument(
        "--init_checkpoint",
        type=str,
        default=None,
        help="Start from this trained model (weights and normalization).",
    )
    parser.add_argument(
        "--proprio_noise",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Noisy proprioception in training, as the robot's readings (the task's observation_noise_std).",
    )
    parser.add_argument(
        "--step_on_message",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="The reconstructor steps at every LiDAR message (~15 Hz) instead of every control step (50 Hz); the "
        "proprioception history stays at the control step. --segment_length then counts messages (e.g. 32).",
    )
    parser.add_argument(
        "--lidar_window", type=int, default=1,
        help="With --step_on_message: the sensor input comes from the last N LiDAR messages (1: the current one only).",
    )
    parser.add_argument(
        "--lidar_window_mode", choices=("aligned", "stacked"), default="aligned",
        help="aligned: the older messages moved into the current one with the odometry from the proprioception and "
        "merged into one grid; stacked: the grids as they are, one after the other, the network aligns them.",
    )
    parser.add_argument(
        "--lidar_fusion", choices=("stacked", "merged"), default="stacked",
        help="Data of several LiDARs: stacked: their grids one after the other on the channels; merged: one grid.",
    )
    parser.add_argument(
        "--reinit_fusion",
        action="store_true",
        help="With --init_checkpoint: the fusion MLP starts from random weights.",
    )
    parser.add_argument("--epochs", type=int, default=200, help="Number of training epochs.")
    parser.add_argument("--batch_size", type=int, default=32, help="Segments per batch.")
    parser.add_argument(
        "--segment_length", type=int, default=32,
        help="Consecutive steps of the reconstructor (one env) per sample; the memory starts at zero."
    )
    parser.add_argument(
        "--burn_in", type=int, default=0, help="First steps of each segment: memory warm-up only, no loss and no gradient."
    )
    parser.add_argument("--samples_per_epoch", type=int, default=4000, help="Random training segments per epoch (0: all).")
    parser.add_argument("--max_val_samples", type=int, default=400, help="Fixed random subset of validation segments (0: all).")
    parser.add_argument("--learning_rate", type=float, default=3e-4, help="Peak learning rate (cosine schedule).")
    parser.add_argument("--num_workers", type=int, default=4, help="DataLoader worker processes that read samples from disk.")
    parser.add_argument("--device", type=str, default=None, help="Training device. Defaults to cuda if available.")
    parser.add_argument("--wandb", action="store_true", help="Log training metrics to Weights & Biases.")
    parser.add_argument("--wandb_project", type=str, default="sensors2heightmap", help="W&B project name.")
    parser.add_argument("--run_name", type=str, default=None, help="W&B run name.")
    parser.add_argument(
        "--relief_weight", type=float, default=3.0,
        help="Loss weight of the cells more than --relief_threshold above or below the floor under the body (the "
        "median of the true map's cells under it); 1: every cell counts the same (the earlier models).",
    )
    parser.add_argument("--relief_threshold", type=float, default=0.04, help="m, see --relief_weight.")
    parser.add_argument(
        "--bag_eval", type=str, nargs="+", default=None,
        help="Robot rosbags: after training the model is exported next to --model_path (.ts) and its map is scored "
        "against the stance feet on them (tested/bag_offset.py), logged as bag/... metrics.",
    )
    return parser.parse_args()


__all__ = [
    "RecurrentTerrainReconstructor",
    "SequenceTerrainReconstructionDataset",
    "TerrainReconstructionOutput",
    "build_terrain_reconstructor",
    "compute_reconstruction_losses",
    "heightmap_error_summary",
    "run_terrain_reconstruction",
    "train_terrain_reconstructor",
]


if __name__ == "__main__":
    args = _parse_args()
    run_terrain_reconstruction(
        path=args.dataset_path,
        device=args.device,
        batch_size=args.batch_size,
        num_epochs=args.epochs,
        model_path=args.model_path,
        use_wandb=args.wandb,
        wandb_project=args.wandb_project,
        run_name=args.run_name,
        num_workers=args.num_workers,
        test_dataset_path=args.test_dataset_path,
        segment_length=args.segment_length,
        burn_in=args.burn_in,
        samples_per_epoch=args.samples_per_epoch,
        max_val_samples=args.max_val_samples,
        init_checkpoint=args.init_checkpoint,
        learning_rate=args.learning_rate,
        reinit_fusion=args.reinit_fusion,
        proprio_noise=args.proprio_noise,
        step_on_message=args.step_on_message,
        lidar_window=args.lidar_window,
        lidar_window_mode=args.lidar_window_mode,
        lidar_fusion=args.lidar_fusion,
        bag_eval=args.bag_eval,
        relief_weight=args.relief_weight,
        relief_threshold=args.relief_threshold,
    )
