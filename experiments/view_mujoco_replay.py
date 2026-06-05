from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from envs.mushr_mujoco_direct import DEFAULT_MODEL_PATH
from experiments.run_mpc_mujoco import build_trajectory, load_yaml


TEMP_SCENE_PATH = DEFAULT_MODEL_PATH.with_name("visual_replay_tmp.xml")


def read_records(log_path: Path) -> list[dict]:
    with log_path.open("r", newline="", encoding="utf-8") as file_handle:
        return list(csv.DictReader(file_handle))


def build_visual_scene(
    records: list[dict],
    tracking_config_path: Path,
    cbf_config_path: Path | None,
    trajectory_name: str,
    actual_stride: int,
    reference_stride: int,
) -> Path:
    base_xml = DEFAULT_MODEL_PATH.read_text(encoding="utf-8")
    geoms = []
    geoms.extend(_obstacle_geoms(cbf_config_path))
    geoms.extend(_reference_geoms(tracking_config_path, trajectory_name, reference_stride))
    geoms.extend(_actual_trail_geoms(records, actual_stride))

    insertion = "\n".join(f"    {geom}" for geom in geoms)
    scene_xml = base_xml.replace("</worldbody>", f"{insertion}\n  </worldbody>")
    TEMP_SCENE_PATH.write_text(scene_xml, encoding="utf-8")
    return TEMP_SCENE_PATH


def replay_records(
    scene_path: Path,
    records: list[dict],
    speed: float,
    stride: int,
    dynamic_obstacles: list[dict],
) -> None:
    import mujoco
    import mujoco.viewer

    model = mujoco.MjModel.from_xml_path(str(scene_path))
    data = mujoco.MjData(model)
    dt = _estimate_dt(records)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        for record in records[::stride]:
            if not viewer.is_running():
                break
            _set_car_pose(data, record)
            _set_dynamic_obstacle_poses(model, data, dynamic_obstacles, float(record["time"]))
            mujoco.mj_forward(model, data)
            viewer.sync()
            time.sleep(max(0.0, dt / max(speed, 1.0e-6)))


def _set_car_pose(data, record: dict) -> None:
    x_position = float(record["state_x"])
    y_position = float(record["state_y"])
    yaw = float(record["state_yaw"])
    data.qpos[0:3] = np.array([x_position, y_position, 0.0], dtype=float)
    data.qpos[3:7] = _yaw_to_quaternion(yaw)
    if "control_v" in record and data.ctrl.size >= 1:
        data.ctrl[0] = float(record["control_v"])
    if "control_omega" in record and data.ctrl.size >= 2:
        data.ctrl[1] = float(record["control_omega"])


def _load_dynamic_obstacles(cbf_config_path: Path | None) -> list[dict]:
    if cbf_config_path is None or not cbf_config_path.exists():
        return []

    config = load_yaml(cbf_config_path)
    dynamic_obstacles = []
    for index, obstacle in enumerate(config.get("obstacles", [])):
        if not obstacle.get("enabled", True):
            continue
        velocity_x = float(obstacle.get("velocity_x", obstacle.get("vx", 0.0)))
        velocity_y = float(obstacle.get("velocity_y", obstacle.get("vy", 0.0)))
        if abs(velocity_x) <= 1.0e-9 and abs(velocity_y) <= 1.0e-9:
            continue
        dynamic_obstacles.append(
            {
                "body_name": f"vis_dynamic_obstacle_{index}",
                "x": float(obstacle["x"]),
                "y": float(obstacle["y"]),
                "velocity_x": velocity_x,
                "velocity_y": velocity_y,
            }
        )
    return dynamic_obstacles


def _set_dynamic_obstacle_poses(model, data, dynamic_obstacles: list[dict], time_value: float) -> None:
    if not dynamic_obstacles:
        return

    import mujoco

    for obstacle in dynamic_obstacles:
        body_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_BODY,
            obstacle["body_name"],
        )
        if body_id < 0:
            continue
        mocap_id = int(model.body_mocapid[body_id])
        if mocap_id < 0:
            continue
        data.mocap_pos[mocap_id, :] = np.array(
            [
                obstacle["x"] + obstacle["velocity_x"] * time_value,
                obstacle["y"] + obstacle["velocity_y"] * time_value,
                0.0,
            ],
            dtype=float,
        )
        data.mocap_quat[mocap_id, :] = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)


def _obstacle_geoms(cbf_config_path: Path | None) -> list[str]:
    if cbf_config_path is None or not cbf_config_path.exists():
        return []
    config = load_yaml(cbf_config_path)
    robot_radius = float(config["cbf"].get("robot_radius", 0.25))
    default_safety_margin = float(config["cbf"].get("safety_margin", 0.20))
    geoms = []

    for index, obstacle in enumerate(config.get("obstacles", [])):
        if not obstacle.get("enabled", True):
            continue
        x_position = float(obstacle["x"])
        y_position = float(obstacle["y"])
        radius = float(obstacle["radius"])
        safety_margin = float(obstacle.get("safety_margin", default_safety_margin))
        cbf_margin = float(obstacle.get("cbf_margin", safety_margin))
        detection_range = obstacle.get("detection_range")
        velocity_x = float(obstacle.get("velocity_x", obstacle.get("vx", 0.0)))
        velocity_y = float(obstacle.get("velocity_y", obstacle.get("vy", 0.0)))
        is_dynamic = abs(velocity_x) > 1.0e-9 or abs(velocity_y) > 1.0e-9
        safety_radius = robot_radius + radius + safety_margin
        cbf_radius = robot_radius + radius + cbf_margin

        if is_dynamic:
            dynamic_geoms = []
            if detection_range is not None:
                dynamic_geoms.append(
                    _cylinder_geom(
                        name=f"vis_detection_{index}",
                        x_position=0.0,
                        y_position=0.0,
                        radius=float(detection_range),
                        z_position=0.006,
                        height=0.004,
                        rgba="0.45 0.1 1.0 0.08",
                    )
                )
            dynamic_geoms.extend(
                [
                    _cylinder_geom(
                        name=f"vis_safety_{index}",
                        x_position=0.0,
                        y_position=0.0,
                        radius=safety_radius,
                        z_position=0.010,
                        height=0.010,
                        rgba="1.0 0.55 0.0 0.18",
                    ),
                    _cylinder_geom(
                        name=f"vis_cbf_buffer_{index}",
                        x_position=0.0,
                        y_position=0.0,
                        radius=cbf_radius,
                        z_position=0.018,
                        height=0.006,
                        rgba="1.0 0.8 0.0 0.12",
                    ),
                    _cylinder_geom(
                        name=f"vis_obstacle_{index}",
                        x_position=0.0,
                        y_position=0.0,
                        radius=radius,
                        z_position=0.070,
                        height=0.070,
                        rgba="0.9 0.05 0.05 0.85",
                    ),
                ]
            )
            body_xml = "\n      ".join(dynamic_geoms)
            geoms.append(
                f'<body name="vis_dynamic_obstacle_{index}" mocap="true" pos="{x_position:.6f} {y_position:.6f} 0.0">\n'
                f"      {body_xml}\n"
                f"    </body>"
            )
            continue

        if detection_range is not None:
            geoms.append(
                _cylinder_geom(
                    name=f"vis_detection_{index}",
                    x_position=x_position,
                    y_position=y_position,
                    radius=float(detection_range),
                    z_position=0.006,
                    height=0.004,
                    rgba="0.45 0.1 1.0 0.08",
                )
            )
        geoms.append(
            _cylinder_geom(
                name=f"vis_safety_{index}",
                x_position=x_position,
                y_position=y_position,
                radius=safety_radius,
                z_position=0.010,
                height=0.010,
                rgba="1.0 0.55 0.0 0.18",
            )
        )
        geoms.append(
            _cylinder_geom(
                name=f"vis_cbf_buffer_{index}",
                x_position=x_position,
                y_position=y_position,
                radius=cbf_radius,
                z_position=0.018,
                height=0.006,
                rgba="1.0 0.8 0.0 0.12",
            )
        )
        geoms.append(
            _cylinder_geom(
                name=f"vis_obstacle_{index}",
                x_position=x_position,
                y_position=y_position,
                radius=radius,
                z_position=0.070,
                height=0.070,
                rgba="0.9 0.05 0.05 0.85",
            )
        )
    return geoms


def _reference_geoms(
    tracking_config_path: Path,
    trajectory_name: str,
    stride: int,
) -> list[str]:
    if not tracking_config_path.exists():
        return []
    config = load_yaml(tracking_config_path)
    trajectory = build_trajectory(config, trajectory_name)
    geoms = []
    for marker_index, point_index in enumerate(range(0, len(trajectory.time), stride)):
        geoms.append(
            _sphere_geom(
                name=f"vis_ref_{marker_index}",
                x_position=float(trajectory.x_position[point_index]),
                y_position=float(trajectory.y_position[point_index]),
                z_position=0.030,
                radius=0.035,
                rgba="0.05 0.25 1.0 0.45",
            )
        )
    return geoms


def _actual_trail_geoms(records: list[dict], stride: int) -> list[str]:
    geoms = []
    for marker_index, record in enumerate(records[::stride]):
        geoms.append(
            _sphere_geom(
                name=f"vis_actual_{marker_index}",
                x_position=float(record["state_x"]),
                y_position=float(record["state_y"]),
                z_position=0.045,
                radius=0.025,
                rgba="0.0 0.8 0.2 0.55",
            )
        )
    return geoms


def _cylinder_geom(
    name: str,
    x_position: float,
    y_position: float,
    radius: float,
    z_position: float,
    height: float,
    rgba: str,
) -> str:
    return (
        f'<geom name="{name}" type="cylinder" pos="{x_position:.6f} {y_position:.6f} {z_position:.6f}" '
        f'size="{radius:.6f} {height:.6f}" rgba="{rgba}" contype="0" conaffinity="0"/>'
    )


def _sphere_geom(
    name: str,
    x_position: float,
    y_position: float,
    z_position: float,
    radius: float,
    rgba: str,
) -> str:
    return (
        f'<geom name="{name}" type="sphere" pos="{x_position:.6f} {y_position:.6f} {z_position:.6f}" '
        f'size="{radius:.6f}" rgba="{rgba}" contype="0" conaffinity="0"/>'
    )


def _yaw_to_quaternion(yaw: float) -> np.ndarray:
    half_yaw = 0.5 * yaw
    return np.array([np.cos(half_yaw), 0.0, 0.0, np.sin(half_yaw)], dtype=float)


def _estimate_dt(records: list[dict]) -> float:
    if len(records) < 2:
        return 0.05
    return float(records[1]["time"]) - float(records[0]["time"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Replay logged MuSHR/MuJoCo experiments in the native MuJoCo viewer.")
    parser.add_argument(
        "--log",
        type=Path,
        default=PROJECT_ROOT / "results" / "logs" / "mpc_cbf_lookahead_obstacle_lane_change.csv",
        help="CSV log to replay.",
    )
    parser.add_argument(
        "--tracking-config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "mujoco_tracking.yaml",
    )
    parser.add_argument(
        "--cbf-config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "cbf_lookahead.yaml",
    )
    parser.add_argument("--trajectory", default="lane_change")
    parser.add_argument("--speed", type=float, default=1.0, help="Replay speed multiplier.")
    parser.add_argument("--stride", type=int, default=1, help="Replay every Nth record.")
    parser.add_argument("--actual-stride", type=int, default=10, help="Actual trail marker stride.")
    parser.add_argument("--reference-stride", type=int, default=10, help="Reference marker stride.")
    parser.add_argument("--dry-run", action="store_true", help="Build and load the visual scene without opening a viewer.")
    parser.add_argument("--keep-scene", action="store_true", help="Keep the generated temporary visual XML.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = read_records(args.log)
    scene_path = build_visual_scene(
        records=records,
        tracking_config_path=args.tracking_config,
        cbf_config_path=args.cbf_config,
        trajectory_name=args.trajectory,
        actual_stride=max(1, args.actual_stride),
        reference_stride=max(1, args.reference_stride),
    )

    try:
        import mujoco

        model = mujoco.MjModel.from_xml_path(str(scene_path))
        print(f"Loaded visual scene: {scene_path}")
        print(f"Records: {len(records)}, geoms: {model.ngeom}, qpos: {model.nq}")
        if not args.dry_run:
            replay_records(
                scene_path,
                records,
                speed=args.speed,
                stride=max(1, args.stride),
                dynamic_obstacles=_load_dynamic_obstacles(args.cbf_config),
            )
    finally:
        if not args.keep_scene and scene_path.exists():
            scene_path.unlink()


if __name__ == "__main__":
    main()
