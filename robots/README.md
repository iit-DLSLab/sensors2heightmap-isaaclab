# Robots

`robots/<robot>.py` tells the pipeline where a robot carries its sensors, what of the robot they see and the order of
its joints on the real robot. Collection, tests and deploy read it with `--robot <robot>`.

| | |
|---|---|
| `BASE_PRIM_PATH` | the body the sensors are attached to, in the simulation |
| `BASE_MESHES`, `LEG_MESHES` | the robot's visual meshes, which the sensors see |
| `SENSORS` | per sensor: `model` (file of `sensors/`, default the sensor's name), `position`, `rotation` (quaternion x, y, z, w) in the base frame, `meshes` it sees; an L2 also `optical_center`, `occlusion_mask` |
| `MESSAGE_JOINT_NAMES` | the joints in the order of the robot's `/blind_state_legged` |
| `PROPRIO_NOISE` | (noise std, bias std) of the robot's IMU and joint readings, per term: the proprioception noise in training and tests |

> [!NOTE]
> A file is for one USD: `go2.py` is basic-locomotion's Go2, `go2_isaaclab.py` the same robot and sensors on the prims
> of Isaac Lab's Go2. `setup_robot.py` writes a file from the robot's files, or checks it.

## 1. Add a robot

Get the robot's files:
- its URDF (plain, not xacro);
- the USD of the task's robot, e.g. basic-locomotion's `robot_model/<robot>/generated_usd/<robot>.usda`;
- a rosbag (sqlite3) of the robot standing still on flat ground for ~10 s, with the sensors, the IMU and the joints.

Find in the URDF the link of each sensor: the frame its data are in (a camera: its optical frame, z forward, x right,
y down). Then run, with one `--sensor MODEL=LINK` per sensor (`MODEL`: a file of `sensors/`):

```bash
python robots/setup_robot.py --urdf <robot>.urdf --usd <robot>.usda --bag <rosbag> \
  --sensor unitree_l2_lidar=radar --name_robot <robot>
```

The report gives, for each sensor and mount (the URDF's, the one fitted on the bag), the tilt of the floor (0 = the
mount is right) and the floor's depth below the base (= the base height from the feet). The file gets the fitted
mount.

> [!IMPORTANT]
> Open `robots/<robot>.py` and **check the lines marked `CHECK`**, then use it:
> `python train/collect_sensors2heightmap.py ... --robot <robot>`.

> [!TIP]
> On the Go2: `ros2 bag record -s sqlite3 /utlidar/cloud /lowstate`; with a camera: the depth topic, `/imu`,
> `/blind_state_legged`. Without `--bag` the mounts are the URDF's; without `--usd` there are no meshes (the sensors
> see only the terrain).

## 2. Check a robot

After moving a sensor, or with a new rosbag:

```bash
python robots/setup_robot.py --name_robot go2 --bag <rosbag> [--urdf go2.urdf]
```

An existing `robots/<robot>.py` is never overwritten: its mounts are checked next to the URDF's and the fitted one.
With `--urdf` the base height comes from the feet, and the fitted mount gets its height too. `--topic MODEL=TOPIC` if a
sensor is not on the default topic (`/utlidar/cloud`, `/camera/camera/depth/image_rect_raw`).

> [!NOTE]
> - A flat floor does not show the rotation about the vertical: the fit keeps the sensor leaning forward or backward,
>   as in the URDF or the robot file, never sideways.
> - The IMU frame is taken as the base frame.
> - Depth images must be 16UC1 (mm); they are decimated as on the robot, to the `CAMERA` of the sensor model.

## 3. Calibrate from rosbags

> [!TIP]
> **Go2 and A2 are already set up.** For a different robot, or a different or modified LiDAR (Unitree L2), fit the
> LiDARs' mounts, occlusion masks and range errors on rosbags of the robot.

Record in a room, on flat floor with nothing within 1.6 m of the robot: ~30 s standing still, then ~60 s walking slowly
and turning on the spot. Several rosbags (days, boots) in one folder are fine.

> [!IMPORTANT]
> Each rosbag needs these topics, **or the scripts stop**:
> - the cloud of each L2, `sensor_msgs/msg/PointCloud2` (`/utlidar/cloud` on the Go2);
> - `/lowstate`, `unitree_go/msg/LowState`: the base IMU, the joints, the foot force.

```bash
ros2 bag record -s sqlite3 /utlidar/cloud /lowstate
```

Then:

```bash
python calibration/extract.py --bags <folder> --out <robot>.npz --robot <robot>
python robots/setup_robot.py --name_robot <robot> --calibration <robot>.npz
python calibration/fit_sensor.py --calibration <robot>.npz --robot <robot> --name <model>
```

1. `extract.py` reads the rosbags once into one file. A robot without file: `--sensor NAME[:MODEL]`; several LiDARs:
   `--topic NAME=TOPIC`.
2. `setup_robot.py --calibration` fits each L2's rotation (ICP between its messages against the legs' odometry, and
   the floor), its height (the far floor against the stance feet) and its occlusion mask; x, y come from the URDF or
   the robot file. A new robot file (`--urdf`/`--mjcf`, `--usd`, `--sensor NAME:MODEL=LINK`) gets them, with the
   optical centre at the URDF link; an existing one is only checked, the fitted mask goes next to the `.npz`.
3. `fit_sensor.py` writes `sensors/<model>.py`: the L2 with the fitted message period, minimum range, dropout, noise
   and range error profile. Give it as `"model"` of the robot's LiDARs.
