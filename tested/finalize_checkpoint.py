"""The end of a training, for a checkpoint written without it (train/online_sensors2heightmap.py): the step-by-step test
on recorded test sets (with and without the robot's proprioception noise), the export to TorchScript and the rosbag
scores, saved into the checkpoint as terrain_reconstruction_mlp.py saves them.

    python tested/finalize_checkpoint.py --checkpoint <model>.pt --test_dataset_path <dirs> --bag_eval <bags>
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1] / "train")]
from terrain_reconstruction_mlp import (  # noqa: E402
    NON_FLAT_STD_THRESHOLD_M,
    TEST_WARMUP_STEPS,
    SequenceTerrainReconstructionDataset,
    _evaluate_refiner_breakdown,
    _predict_rollouts,
    build_terrain_reconstructor,
    task_proprio_noise,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--test_dataset_path", nargs="+", required=True)
    parser.add_argument("--bag_eval", nargs="+", default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    path = Path(args.checkpoint)
    saved = torch.load(path, map_location="cpu", weights_only=False)
    config = saved["model_config"]
    model = build_terrain_reconstructor(config)
    model.load_state_dict(saved["model_state_dict"])
    model.to(args.device).eval()
    normalization = saved["target_normalization"]
    window = saved.get("lidar_window", {"messages": 1, "mode": "aligned"})
    frames = {"proprio_readings": window["proprio_readings"]} if window["mode"] == "frames" else {}  # branch only
    test = SequenceTerrainReconstructionDataset(
        args.test_dataset_path, on_message=saved.get("step_on_message", False), window=window["messages"],
        window_mode=window["mode"], **frames,
    )
    metrics = _evaluate_refiner_breakdown(
        model, lambda: _predict_rollouts(model, test, args.device, normalization, TEST_WARMUP_STEPS)
    )
    noise = task_proprio_noise(test.metadata)
    if noise is not None:
        noisy = _predict_rollouts(model, test, args.device, normalization, TEST_WARMUP_STEPS, noise)
        error = (noisy["refined"] - noisy["target"]).abs()
        non_flat = noisy["target"].flatten(1).std(dim=1) >= NON_FLAT_STD_THRESHOLD_M
        metrics["test/noisy_proprio_mae_m"] = error.mean().item()
        metrics["test/noisy_proprio_non_flat_mae_m"] = error[non_flat].mean().item()
    print(f"[INFO] Test MAE {metrics['test/mae_m'] * 1000:.2f} mm (non-flat {metrics['test/non_flat_mae_m'] * 1000:.2f}, "
          f"flat {metrics['test/flat_mae_m'] * 1000:.2f}, n={metrics['test/samples']})"
          + (f" | with the robot's proprio noise {metrics['test/noisy_proprio_mae_m'] * 1000:.2f} mm" if noise else ""))
    age = [(key, value) for key, value in metrics.items() if key.startswith("test/mae_age")]
    if age:
        print("[INFO] Test MAE by memory age (steps) | " + " | ".join(
            f"{key[len('test/mae_age'):-2]}: {value * 1000:.2f} mm" for key, value in age))
    saved["test_metrics"] = metrics
    saved["test_dataset_path"] = args.test_dataset_path
    torch.save(saved, path)

    if args.bag_eval:
        from deploy.terrain_reconstructor import export
        from tested.bag_offset import evaluate, print_metrics

        export(str(path), str(path.with_suffix(".ts")))
        bag_metrics = evaluate(path.with_suffix(".ts"), args.bag_eval)
        print_metrics(bag_metrics)
        saved["bag_metrics"] = bag_metrics
        torch.save(saved, path)


if __name__ == "__main__":
    main()
