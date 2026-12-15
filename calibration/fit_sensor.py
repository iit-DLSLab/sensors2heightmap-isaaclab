"""Fits the range errors of a robot's Unitree L2 LiDARs on the file of calibration/extract.py and writes
sensors/<name>.py: a UnitreeL2LidarModel with the fitted parameters. The LiDARs and their models come from
robots/<robot>.py. See robots/README.md.

    python calibration/fit_sensor.py --calibration <file>.npz --robot <robot> --name <name>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import robots  # noqa: E402
import sensors  # noqa: E402
from calibration import fit  # noqa: E402
from sensors.unitree_l2_lidar import UnitreeL2LidarModel  # noqa: E402

PROFILE_STEP = 0.02


def class_name(name: str) -> str:
    return "".join(part[:1].upper() + part[1:] for part in name.split("_")) + "Model"


def profile_table(centres: np.ndarray, mean: np.ndarray) -> tuple[tuple[float, ...], float]:
    stride = int(round(PROFILE_STEP / (centres[1] - centres[0])))
    values = mean[::stride]
    finite = np.nonzero(np.isfinite(values))[0]
    if len(finite) < 2:
        raise SystemExit("[ERROR] Too few LiDAR messages see flat floor for the range error profile.")
    values = values[finite[0]:finite[-1] + 1]
    k = np.arange(len(values))
    values = np.interp(k, k[np.isfinite(values)], values[np.isfinite(values)])
    return tuple(round(float(v), 3) for v in values), round(float(centres[0] + PROFILE_STEP * finite[0]), 3)


def scale_offset(profiles: np.ndarray, mean: np.ndarray) -> np.ndarray:
    fits = []
    for profile in profiles:
        ok = np.isfinite(profile) & np.isfinite(mean)
        if ok.sum() >= 10:
            fits.append(np.polyfit(mean[ok], profile[ok], 1))
    return np.array(fits).reshape(-1, 2)


def widened(current: tuple[float, float], measured: np.ndarray) -> tuple[float, float] | None:
    if len(measured) == 0 or (measured.min() >= current[0] and measured.max() <= current[1]):
        return None
    return round(float(min(current[0], measured.min())), 4), round(float(max(current[1], measured.max())), 4)


def pattern_text(fitted: dict) -> str:
    lines = []
    for key, value in fitted.items():
        if key == "range_bias_profile":
            rows = [", ".join(f"{v:.3f}" for v in value[i:i + 12]) for i in range(0, len(value), 12)]
            lines.append(f'        "{key}": (\n' + "".join(f"            {row},\n" for row in rows) + "        ),")
        else:
            lines.append(f'        "{key}": {value!r},')
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--calibration", required=True, help="File of calibration/extract.py.")
    parser.add_argument("--robot", required=True, help="robots/<robot>.py: its LiDARs.")
    parser.add_argument("--name", required=True, help="sensors/<name>.py: the model written.")
    parser.add_argument("--sensor", nargs="+", help="The LiDARs fitted together (default: all of the file).")
    parser.add_argument("--out", help="Write the model here instead of sensors/<name>.py.")
    args = parser.parse_args()

    if not args.name.isidentifier():
        parser.error(f"--name {args.name}: use a Python name (letters, digits, _).")
    path = Path(args.out) if args.out else ROOT / "sensors" / f"{args.name}.py"
    if path.exists():
        parser.error(f"{path} exists: it is never overwritten.")
    header, sessions = fit.load(args.calibration)
    robot = robots.load(args.robot)
    names = args.sensor or [name for name in header["sensors"] if name in robot.SENSORS]
    unknown = [name for name in names if name not in header["sensors"] or name not in robot.SENSORS]
    if unknown or not names:
        parser.error(f"LiDARs {unknown or names} not in both {args.calibration} and robots/{args.robot}.py.")
    models = {name: sensors.load(robot.SENSORS[name].get("model", name)) for name in names}
    for name, model in models.items():
        if not issubclass(model, UnitreeL2LidarModel):
            parser.error(f"{name}: {model.__name__} is not a Unitree L2 model.")
    reference = next(iter(models.values())).pattern()
    rng = np.random.default_rng(0)
    clouds = {f"{session.name}/{name}": session.clouds[name] for session in sessions for name in names}
    print(f"calibration {args.calibration}: {len(sessions)} rosbags, LiDARs {names}", flush=True)

    period = float(np.median([cloud.period for cloud in clouds.values()]))
    ranges = np.concatenate([np.linalg.norm(cloud.points, axis=1) for cloud in clouds.values()])
    min_range = float(np.floor(np.quantile(ranges, 0.001) * 100.0) / 100.0)
    centres, profiles, mean, noise = fit.floor_profile(clouds, rng)
    profile, start = profile_table(centres, mean)
    per_meter = float(np.nanmedian(noise / centres))
    noise_range = (round(float(np.nanpercentile(noise, 10)), 4), round(float(np.nanpercentile(noise, 90)), 4))
    drops = [fit.dropout(cloud, models[label.split("/", 1)[1]].pattern()) for label, cloud in clouds.items()]
    fits = scale_offset(profiles, mean)

    fitted = {
        "message_period": round(period, 5),
        "min_range": round(min_range, 2),
        "dropout_probability": round(float(np.median(drops)), 4),
        "range_noise_std_per_meter": round(per_meter, 4),
        "range_noise_std_range": noise_range,
        "range_bias_profile": profile,
        "range_bias_profile_start": start,
        "range_bias_profile_step": PROFILE_STEP,
    }
    for key, column in (("range_bias_scale_range", 0), ("range_bias_offset_range", 1)):
        value = widened(getattr(reference, key), fits[:, column])
        if value is not None:
            fitted[key] = value

    print(f"\n{'':32s}{'fitted':>24s}{'current':>24s}")
    for key, value in fitted.items():
        if key == "range_bias_profile":
            continue
        print(f"  {key:30s}{value!s:>24s}{getattr(reference, key)!s:>24s}")
    current = np.array(reference.range_bias_profile)
    distances = start + PROFILE_STEP * np.arange(len(profile))
    compared = np.interp(distances, reference.range_bias_profile_start
                         + reference.range_bias_profile_step * np.arange(len(current)), current, right=np.nan)
    print(f"  range_bias_profile: {len(profile)} values from {start} m; minus the current one (mm):")
    print("   " + " ".join(f"{d:6.3f}" for d in distances))
    differences = [f"{(p - c) * 1000:+6.0f}" if np.isfinite(c) else "     ." for p, c in zip(profile, compared)]
    print("   " + " ".join(differences))
    print("  per rosbag x LiDAR, profile = scale x common + offset: "
          + ", ".join(f"{label} {a:.2f} {b * 1000:+.1f} mm" for label, (a, b) in zip(clouds, fits)))
    print("  dropout per rosbag x LiDAR (1 - 95th percentile of the points per message / firings): "
          + ", ".join(f"{label} {value:.4f}" for label, value in zip(clouds, drops)))

    bags = ", ".join(info["name"] for info in header["bags"])
    source = Path(args.calibration).name
    path.write_text(f'''"""Unitree L2 of the {args.robot}: range errors fitted by calibration/fit_sensor.py on {source}
({bags})."""

from sensors.unitree_l2_lidar import UnitreeL2LidarModel


class {class_name(args.name)}(UnitreeL2LidarModel):
    PATTERN = {{
{pattern_text(fitted)}
    }}
''')
    print(f"\nWrote {path}. In robots/{args.robot}.py, give its LiDARs \"model\": \"{args.name}\".")


if __name__ == "__main__":
    main()
