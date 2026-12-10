from pathlib import Path 
import torch

BASE_PRIM_PATH = "/World/envs/env_.*/Robot/Geometry/base"

BASE_MESHES = ["/World/envs/env_.*/Robot/Geometry/base/base_link"]
LEG_MESHES = [
    "/World/envs/env_.*/Robot/Geometry/base/[FR][LR]_hip/(left|right)_(front|hind)_Link1",
    "/World/envs/env_.*/Robot/Geometry/base/[FR][LR]_hip/[FR][LR]_thigh/(left|right)_(front|hind)_Link2",
    "/World/envs/env_.*/Robot/Geometry/base/[FR][LR]_hip/[FR][LR]_thigh/[FR][LR]_calf/(left|right)_(front|hind)_Link[34]",
]

TRUNK_MESH = {"prim_expr": "/World/envs/env_.*/Robot/Geometry/base/base_link", "x_max": 0.25}

L2_OCCLUSION_MASK = str(Path(__file__).with_name("go2_l2_occlusion.npz"))

SENSORS = {
    "unitree_l2_lidar_front": {
        "model": "unitree_l2_lidar",
        "position": (0.0, 0.0, 0.0),
        "rotation": torch.arange(4),  # placeholder, replace with actual quaternion
        "meshes": LEG_MESHES,  # the trunk would stop the rays, see TRUNK_MESH
        "occlusion_mask": L2_OCCLUSION_MASK,
        "optical_center": (0.300, 0.0, -0.04), # placeholder, replace with actual optical center
    },
    "unitree_l2_lidar_rear": {
        "model": "unitree_l2_lidar",
        "position": (0.0, 0.0, 0.0),
        "rotation": torch.arange(4),  # placeholder, replace with actual quaternion
        "meshes": LEG_MESHES,  # the trunk would stop the rays, see TRUNK_MESH
        "occlusion_mask": L2_OCCLUSION_MASK,
        "optical_center": (0.300, 0.0, -0.04), # placeholder, replace with actual optical center
    }
}