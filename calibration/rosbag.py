"""rosbag2 (sqlite3) readers of the Unitree robots' messages, no ROS needed."""

from __future__ import annotations

import glob
import os
import re
import sqlite3
import struct

import numpy as np

CLOUD_TYPE = "sensor_msgs/msg/PointCloud2"
LOWSTATE_TYPE = "unitree_go/msg/LowState"
LOWSTATE_JOINTS = [f"{leg}_{joint}_joint" for leg in ("FR", "FL", "RR", "RL") for joint in ("hip", "thigh", "calf")]
FEET = ("FL", "FR", "RL", "RR")
JOINTS = [f"{leg}_{joint}_joint" for leg in FEET for joint in ("hip", "thigh", "calf")]


class _Cdr:
    """Little-endian CDR reader."""

    def __init__(self, data: bytes):
        self.data, self.pos = data, 4

    def read(self, fmt: str):
        size = struct.calcsize(fmt)
        self.pos += -(self.pos - 4) % min(size, 8)
        value = struct.unpack_from("<" + fmt, self.data, self.pos)[0]
        self.pos += size
        return value

    def offset(self, fmt: str) -> int:
        self.read(fmt)
        return self.pos - struct.calcsize(fmt)

    def string(self) -> str:
        length = self.read("I")
        value = self.data[self.pos:self.pos + length - 1].decode()
        self.pos += length
        return value

    def header(self) -> tuple[int, str]:
        seconds, nanoseconds = self.read("i"), self.read("I")
        return seconds * 1_000_000_000 + nanoseconds, self.string()

    def dls2_header(self) -> None:
        self.string(), self.read("I"), self.read("Q")


def _file_index(path: str) -> int:
    match = re.search(r"(\d+)\.db3$", path)
    return int(match.group(1)) if match else -1


class Bag:
    """rosbag2 reader (sqlite3 storage), no ROS needed."""

    def __init__(self, path: str):
        files = [path] if path.endswith(".db3") else sorted(glob.glob(os.path.join(path, "*.db3")), key=_file_index)
        if not files:
            raise FileNotFoundError(f"No .db3 file in {path}: the rosbag must use the sqlite3 storage.")
        self.databases = [sqlite3.connect(f"file:{file}?mode=ro", uri=True) for file in files]
        self.database = self.databases[0]
        self.types = {}
        for database in self.databases:
            self.types.update(database.execute("select name, type from topics"))

    def stamped(self, topic: str) -> list[tuple[int, bytes]]:
        query = ("select timestamp, data from messages join topics on topic_id = topics.id where name = ? "
                 "order by timestamp")
        return [row for database in self.databases for row in database.execute(query, (topic,))]

    def messages(self, topic: str) -> list[bytes]:
        return [data for _, data in self.stamped(topic)]

    def counts(self) -> dict[str, int]:
        query = "select name, count(messages.id) from topics left join messages on topic_id = topics.id group by name"
        counts: dict[str, int] = {}
        for database in self.databases:
            for name, count in database.execute(query):
                counts[name] = counts.get(name, 0) + count
        return counts

    def topic(self, message_type: str, preferred: str | None = None) -> str | None:
        topics = [name for name, kind in self.types.items() if kind == message_type]
        return preferred if preferred in topics else (topics[0] if len(topics) == 1 else None)


def cloud_message(data: bytes) -> tuple[int, str, np.ndarray, np.ndarray]:
    cdr = _Cdr(data)
    stamp, frame = cdr.header()
    height, width = cdr.read("I"), cdr.read("I")
    fields = {}
    for _ in range(cdr.read("I")):
        name, offset = cdr.string(), cdr.read("I")
        fields[name] = (offset, cdr.read("B"))
        cdr.read("I")
    cdr.read("B")
    point_step, _, size = cdr.read("I"), cdr.read("I"), cdr.read("I")
    raw = np.frombuffer(cdr.data[cdr.pos:cdr.pos + size], dtype=np.uint8).reshape(height * width, point_step)
    field = lambda name: raw[:, fields[name][0]:fields[name][0] + 4].copy().view(np.float32)[:, 0]  # noqa: E731
    points = np.stack([field(axis) for axis in "xyz"], axis=1)
    time = field("time") if fields.get("time", (0, 0))[1] == 7 else np.zeros(len(points), np.float32)
    keep = np.isfinite(points).all(axis=1)
    return stamp, frame, points[keep], time[keep]


def cloud_points(data: bytes) -> np.ndarray:
    return cloud_message(data)[2].astype(np.float64)


def _lowstate_offsets(data: bytes) -> dict:
    cdr = _Cdr(data)
    for fmt in "BBBB" "II" "II" "H":
        cdr.read(fmt)
    offsets = {"quaternion": cdr.offset("f")}
    for _ in range(3):
        cdr.read("f")
    offsets["gyroscope"] = cdr.offset("f")
    for _ in range(2 + 6):
        cdr.read("f")
    cdr.read("b")
    offsets["q"], offsets["dq"] = [], []
    for _ in range(20):
        cdr.read("B")
        offsets["q"].append(cdr.offset("f"))
        offsets["dq"].append(cdr.offset("f"))
        for _ in range(5):
            cdr.read("f")
        cdr.read("b")
        for _ in range(3):
            cdr.read("I")
    for fmt in "BBBB" "i" "H" "bbbb" + "H" * 15:
        cdr.read(fmt)
    offsets["foot_force"] = cdr.offset("h")
    return offsets


def lowstates(messages: list[bytes]) -> dict[str, np.ndarray]:
    if len({len(message) for message in messages}) != 1:
        raise ValueError("The LowState messages differ in size: not a unitree_go/msg/LowState of fixed layout.")
    offsets = _lowstate_offsets(messages[0])
    raw = np.frombuffer(b"".join(messages), dtype=np.uint8).reshape(len(messages), -1)
    column = lambda start, dtype="<f4": raw[:, start:start + np.dtype(dtype).itemsize].copy().view(dtype)[:, 0]  # noqa: E731
    wxyz = np.stack([column(offsets["quaternion"] + 4 * k) for k in range(4)], axis=1)
    order = [LOWSTATE_JOINTS.index(name) for name in JOINTS]
    return {
        "orientation": wxyz[:, [1, 2, 3, 0]].astype(np.float64),
        "gyro": np.stack([column(offsets["gyroscope"] + 4 * k) for k in range(3)], axis=1).astype(np.float64),
        "q": np.stack([column(offsets["q"][i]) for i in order], axis=1).astype(np.float64),
        "qd": np.stack([column(offsets["dq"][i]) for i in order], axis=1).astype(np.float64),
        "foot_force": np.stack([column(offsets["foot_force"] + 2 * k, "<i2") for k in (1, 0, 3, 2)],
                               axis=1).astype(np.float64),
    }
