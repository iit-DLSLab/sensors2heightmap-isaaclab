"""The Go2 of Isaac Lab's assets (Isaac-Velocity-*-UnitreeGo2): the sensors of go2.py on the prims of its USD."""

from .go2 import FOOT_RADIUS, LEG_KINEMATICS, MESSAGE_JOINT_NAMES, PROPRIO_NOISE  # noqa: F401
from .go2 import SENSORS as GO2_SENSORS

BASE_PRIM_PATH = "/World/envs/env_.*/Robot/base"

BASE_MESHES = ["/World/envs/env_.*/Robot/base/visuals"]
LEG_MESHES = ["/World/envs/env_.*/Robot/[FR][LR]_(hip|thigh|calf|foot)/visuals"]

SENSORS = {
    "unitree_l2_lidar": {**GO2_SENSORS["unitree_l2_lidar"], "meshes": LEG_MESHES},
    "realsense_d435": {**GO2_SENSORS["realsense_d435"], "meshes": BASE_MESHES + LEG_MESHES},
}
