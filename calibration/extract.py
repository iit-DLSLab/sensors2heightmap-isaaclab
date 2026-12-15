"""Reads a folder of rosbags (sqlite3) of a robot into one file, for robots/setup_robot.py --calibration and
calibration/fit_sensor.py. Each rosbag needs its LiDARs' clouds and /lowstate. See robots/README.md.

    python calibration/extract.py --bags <folder> --out <file>.npz --robot <robot>
    python calibration/extract.py --bags <folder> --out <file>.npz --sensor <name>[:<model>] [--topic <name>=<topic>]
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import robots  # noqa: E402
import sensors  # noqa: E402
from calibration.rosbag import CLOUD_TYPE, FEET, JOINTS, LOWSTATE_TYPE, Bag, cloud_message, lowstates  # noqa: E402

STATE_TOPIC = "/lowstate"


def bag_folders(folder: Path) -> list[Path]:
    if any(folder.glob("*.db3")):
        return [folder]
    return sorted({path.parent for path in folder.glob("*/*.db3")})


def lidars(args, parser) -> dict[str, str]:
    if args.sensor:
        models = dict(item.split(":", 1) if ":" in item else (item, item) for item in args.sensor)
    elif args.robot:
        models = {name: spec.get("model", name) for name, spec in robots.load(args.robot).SENSORS.items()}
    else:
        parser.error("Name the robot (--robot) or its LiDARs (--sensor NAME[:MODEL]).")
    models = {name: model for name, model in models.items() if sensors.load(model).KIND == "lidar"}
    if not models:
        parser.error("No LiDAR among the sensors.")
    return models


def listing(bag: Bag, counts: dict[str, int]) -> str:
    return "\n".join(f"      {name} ({kind}, {counts.get(name, 0)})" for name, kind in sorted(bag.types.items()))


def check_topics(bags: dict[Path, Bag], models: dict[str, str], given: dict[str, str]) -> dict[str, str]:
    topics, problems = dict(given), []
    for path, bag in bags.items():
        counts = bag.counts()
        clouds = sorted(name for name, kind in bag.types.items() if kind == CLOUD_TYPE and counts.get(name))
        for name in models:
            if name not in topics and len(models) == 1 and len(clouds) == 1:
                topics[name] = clouds[0]
        missing = [f"{STATE_TOPIC} ({LOWSTATE_TYPE})"] if not (
            bag.types.get(STATE_TOPIC) == LOWSTATE_TYPE and counts.get(STATE_TOPIC)) else []
        for name in models:
            topic = topics.get(name)
            if topic is None:
                missing.append(f"the cloud of {name} ({CLOUD_TYPE}): give it with --topic {name}=TOPIC")
            elif not (bag.types.get(topic) == CLOUD_TYPE and counts.get(topic)):
                missing.append(f"{topic} ({CLOUD_TYPE}), the cloud of {name}")
        if missing:
            problems.append(f"  {path.name}: missing " + "; ".join(missing) + "\n    in the rosbag:\n"
                            + listing(bag, counts))
    if problems:
        needed = ", ".join([*(topics.get(name, f"<cloud of {name}>") for name in models), STATE_TOPIC])
        raise SystemExit("[ERROR] Topics missing, nothing written:\n" + "\n".join(problems)
                         + f"\nRecord the rosbags with: {needed}")
    return topics


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bags", required=True, help="A rosbag, or a folder of rosbags (sqlite3).")
    parser.add_argument("--out", required=True, help="The file written (.npz).")
    parser.add_argument("--robot", help="robots/<robot>.py: its LiDARs.")
    parser.add_argument("--sensor", action="append", default=[],
                        help="NAME[:MODEL]: a LiDAR, its model of sensors/ (default NAME), for a robot without file.")
    parser.add_argument("--topic", action="append", default=[], help="NAME=TOPIC: the cloud of a LiDAR.")
    parser.add_argument("--every", type=int, default=1, help="Keep one cloud message every N.")
    args = parser.parse_args()

    models = lidars(args, parser)
    folders = bag_folders(Path(args.bags).resolve())
    if not folders:
        parser.error(f"No rosbag (*.db3) in {args.bags}.")
    bags = {path: Bag(str(path)) for path in folders}
    topics = check_topics(bags, models, dict(item.split("=", 1) for item in args.topic))

    arrays, infos, frames = {}, [], {name: set() for name in models}
    for index, (path, bag) in enumerate(bags.items()):
        state = bag.stamped(STATE_TOPIC)
        clouds = {name: bag.stamped(topic)[::args.every] for name, topic in topics.items()}
        start = min([state[0][0]] + [rows[0][0] for rows in clouds.values()])
        end = max([state[-1][0]] + [rows[-1][0] for rows in clouds.values()])
        prefix = f"bag{index}"
        arrays[f"{prefix}/state/t"] = (np.array([t for t, _ in state], dtype=np.int64) - start) * 1e-9
        for key, value in lowstates([data for _, data in state]).items():
            arrays[f"{prefix}/state/{key}"] = value
        report = [f"{len(state)} {STATE_TOPIC}"]
        for name, rows in clouds.items():
            messages = [cloud_message(data) for _, data in rows]
            frames[name].update(frame for _, frame, _, _ in messages)
            arrays[f"{prefix}/{name}/t"] = (np.array([t for t, _ in rows], dtype=np.int64) - start) * 1e-9
            arrays[f"{prefix}/{name}/stamp"] = (np.array([m[0] for m in messages], dtype=np.int64) - start) * 1e-9
            arrays[f"{prefix}/{name}/count"] = np.array([len(m[2]) for m in messages], dtype=np.int32)
            arrays[f"{prefix}/{name}/points"] = np.concatenate([m[2] for m in messages]).astype(np.float32)
            arrays[f"{prefix}/{name}/point_time"] = np.concatenate([m[3] for m in messages]).astype(np.float32)
            report.append(f"{len(rows)} clouds of {name} ({topics[name]})")
        infos.append({"name": path.name, "path": str(path), "start_ns": int(start), "duration": (end - start) * 1e-9})
        print(f"{path.name}: {(end - start) * 1e-9:.1f} s, " + ", ".join(report), flush=True)

    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    robot_file = ROOT / "robots" / f"{args.robot}.py" if args.robot else None
    header = {
        "format": 1,
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "commit": commit.strip() or None,
        "robot": args.robot,
        "robot_sha256": hashlib.sha256(robot_file.read_bytes()).hexdigest() if robot_file else None,
        "every": args.every,
        "bags": infos,
        "sensors": {name: {"model": models[name], "topic": topics[name], "frame_id": sorted(frames[name])}
                    for name in models},
        "state": {"topic": STATE_TOPIC, "type": LOWSTATE_TYPE, "joint_names": JOINTS, "feet": list(FEET)},
        "clock": "t: rosbag receive time, stamp: header stamp, both in s from the rosbag's start_ns",
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, header=np.array(json.dumps(header)), **arrays)
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.0f} MB): {len(infos)} rosbags, LiDARs {list(models)}")


if __name__ == "__main__":
    main()
