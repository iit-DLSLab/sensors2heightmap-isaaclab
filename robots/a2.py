from pathlib import Path

BASE_PRIM_PATH = "/World/envs/env_.*/Robot/Geometry/base"

BASE_MESHES = ["/World/envs/env_.*/Robot/Geometry/base/base_link"]
LEG_MESHES = [
    "/World/envs/env_.*/Robot/Geometry/base/[FR][LR]_hip/(left|right)_(front|hind)_Link1",
    "/World/envs/env_.*/Robot/Geometry/base/[FR][LR]_hip/[FR][LR]_thigh/(left|right)_(front|hind)_Link2",
    "/World/envs/env_.*/Robot/Geometry/base/[FR][LR]_hip/[FR][LR]_thigh/[FR][LR]_calf/(left|right)_(front|hind)_Link[34]",
]

TRUNK_MESH = {"prim_expr": "/World/envs/env_.*/Robot/Geometry/base/base_link", "x_max": 0.25}

L2_OCCLUSION_MASK = ...

SENSORS = {
    "unitree_l2_lidar_front": {
        "model": "unitree_l2_lidar",
        "position": (0.33767, 0.0, 0.08134),
        "rotation": (0.5, 0.5, 0.5, 0.5),
        "meshes": LEG_MESHES,  # the trunk would stop the rays, see TRUNK_MESH
        "occlusion_mask": L2_OCCLUSION_MASK,
        "optical_center": (0.38217, 0.0, 0.08134),
    },
    "unitree_l2_lidar_rear": {
        "model": "unitree_l2_lidar",
        "position": (-0.279974, 0.0, 0.087337),
        "rotation": (0.5, -0.5, -0.5, 0.5),
        "meshes": LEG_MESHES,  # the trunk would stop the rays, see TRUNK_MESH
        "occlusion_mask": L2_OCCLUSION_MASK,
        "optical_center": (-0.324474, 0.0, 0.087337),
    }
}

LEG_KINEMATICS = {"hip": (0.25944, 0.075113), "thigh_offset": 0.12779, "thigh": 0.275, "calf": 0.275}
FOOT_RADIUS = 0.032
PROPRIO_NOISE = {"base_ang_vel": (0.05, 0.01), "projected_gravity": (0.05, 0.01), "joint_pos": (0.01, 0.01), "joint_vel": (0.1, 0.01)}
