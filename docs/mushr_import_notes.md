# MuSHR Import Notes

Source repository: `https://github.com/prl-mushr/mushr_mujoco_ros`

The full upstream source snapshot is kept under `third_party/mushr_mujoco_ros`.
Reusable local copies are under `envs/mujoco_assets/mushr`.

## Pieces Worth Reusing

- `models/cars/base_car/buddy.xml`: base MuSHR car model.
- `models/cars/pusher_car/buddy.xml`: car variant with front pusher geometry.
- `models/cars/meshes/*.stl`: MuSHR body, wheel, lidar, and collision meshes.
- `models/block.xml`: block, wall, and floor friction examples.
- `config/*.yaml`: ROS connector naming conventions for cars and bodies.
- `launch/*.launch`: original ROS launch structure, useful as documentation only.

## Key Vehicle Parameters

- Front axle x-position: `0.1385`
- Rear axle x-position: `-0.158`
- Approximate wheelbase: `0.2965 m`
- Track width: `0.23 m`
- Steering joint range: `[-0.38, 0.38] rad`
- Wheel friction: `2 0.005 0.0001`
- Floor friction: `.5 0.005 0.0001`
- Base body mass: `3.542137 kg`
- Wheel mass: `0.498952 kg` per wheel
- Sensor masses: RealSense `0.072 kg`, YDLidar `0.180 kg`

## Direct Python Translation

The original ROS connector maps:

- `AckermannDriveStamped.drive.speed` to actuator `buddy_throttle_velocity`
- `AckermannDriveStamped.drive.steering_angle` to actuator `buddy_steering_pos`

The direct Python version in `envs/mushr_mujoco_direct.py` does the same mapping without ROS:

```python
data.ctrl[speed_actuator_id] = speed_command
data.ctrl[steering_actuator_id] = steering_angle
mujoco.mj_step(model, data)
```

This gives us the MuSHR car asset and actuator convention while keeping the project compatible with a Gymnasium-style `reset()` / `step(action)` control loop.
