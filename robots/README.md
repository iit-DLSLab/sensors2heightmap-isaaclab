# Robots

`robots/<robot>.py` tells the pipeline where a robot carries its sensors, what of the robot they see and the order of
its joints on the real robot. Collection, tests and deploy read it with `--robot <robot>`.

| | |
|---|---|
| `BASE_PRIM_PATH` | the body the sensors are attached to, in the simulation |
| `BASE_MESHES`, `LEG_MESHES` | the robot's visual meshes, which the sensors see |
| `SENSORS` | per sensor: `model` (file of `sensors/`, default the sensor's name), `position`, `rotation` (quaternion x, y, z, w) in the base frame, `meshes` it sees; an L2 also `optical_center`, `occlusion_mask` |
| `MESSAGE_JOINT_NAMES` | the joints in the order of the robot's `/blind_state_legged` |

`setup_robot.py` writes it from the robot's files, or checks it.

## Add a robot

1. Get the robot's files:
   - its URDF (plain, not xacro);
   - its USD, from basic-locomotion: `robot_model/<robot>/generated_usd/<robot>.usda`;
   - a rosbag (sqlite3) of the robot standing still on flat ground for ~10 s, with the sensors, the IMU and the joints,
     e.g. `ros2 bag record -s sqlite3 /utlidar/cloud /lowstate` on the Go2, or the depth topic, `/imu`,
     `/blind_state_legged`.
2. Find in the URDF the link of each sensor: the frame its data are in (a camera: its optical frame, z forward, x right,
   y down).
3. Run, with one `--sensor MODEL=LINK` per sensor (`MODEL`: a file of `sensors/`):

   ```bash
   python robots/setup_robot.py --urdf <robot>.urdf --usd <robot>.usda --bag <rosbag> \
     --sensor unitree_l2_lidar=radar --name_robot <robot>
   ```

4. Read the report. For each sensor and mount (the URDF's, the one fitted on the bag): the tilt of the floor (0 = the
   mount is right) and the floor's depth below the base (= the base height from the feet). The file gets the fitted
   mount.
5. Open `robots/<robot>.py` and check the lines marked `CHECK`.
6. Use it: `python train/collect_sensors2heightmap.py ... --robot <robot>`.

Without `--bag` the mounts are the URDF's; without `--usd` there are no meshes (the sensors see only the terrain).

## Check a robot

After moving a sensor, or with a new rosbag:

```bash
python robots/setup_robot.py --name_robot go2 --bag <rosbag> [--urdf go2.urdf]
```

An existing `robots/<robot>.py` is never overwritten: its mounts are checked next to the URDF's and the fitted one.
With `--urdf` the base height comes from the feet, and the fitted mount gets its height too. `--topic MODEL=TOPIC` if a
sensor is not on the default topic (`/utlidar/cloud`, `/camera/camera/depth/image_rect_raw`).

Good to know:
- a flat floor does not show the rotation about the vertical: the fit keeps the sensor leaning forward or backward, as
  in the URDF or the robot file, never sideways;
- the IMU frame is taken as the base frame;
- depth images must be 16UC1 (mm); they are decimated as on the robot, to the `CAMERA` of the sensor model.

## Calibrate from rosbags

Go2 and A2 are already set up. For a different robot, or a different or modified LiDAR (Unitree L2), fit the LiDARs'
mounts, occlusion masks and range errors on rosbags of the robot.

Record in a room, on flat floor with nothing within 1.6 m of the robot: ~30 s standing still, then ~60 s walking slowly
and turning on the spot. Several rosbags (days, boots) in one folder are fine. Each rosbag needs these topics, or the
scripts stop:
- the cloud of each L2, `sensor_msgs/msg/PointCloud2` (`/utlidar/cloud` on the Go2);
- `/lowstate`, `unitree_go/msg/LowState`: the base IMU, the joints, the foot force.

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
   the floor), its height (the far floor against the stance feet) and its occlusion mask; x, y come from
   the URDF or the robot file. A new robot file (`--urdf`/`--mjcf`, `--usd`, `--sensor NAME:MODEL=LINK`) gets them, with
   the optical centre at the URDF link; an existing one is only checked, the fitted mask goes next to the `.npz`.
3. `fit_sensor.py` writes `sensors/<model>.py`: the L2 with the fitted message period, minimum range, dropout, noise
   and range error profile. Give it as `"model"` of the robot's LiDARs.
