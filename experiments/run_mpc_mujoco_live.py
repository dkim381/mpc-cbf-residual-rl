from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.compute_metrics import compute_tracking_metrics_from_records
from controllers.ackermann_adapter import AckermannAdapterConfig, UnicycleToAckermannAdapter
from controllers.mpc_controller import UnicycleMPC
from controllers.nominal_models import wrap_angle
from envs.mushr_gym_env import MushrMujocoGymEnv
from envs.mushr_mujoco_direct import DEFAULT_MODEL_PATH
from experiments.run_mpc_cbf import build_cbf_filter
from experiments.run_mpc_mujoco import (
    TRAJECTORY_CHOICES,
    build_initial_pose,
    build_trajectory,
    load_yaml,
)
from experiments.view_mujoco_replay import _obstacle_geoms, _reference_geoms
from trajectories.trajectory_utils import get_reference_window, tracking_error


MODES = ("mpc_only", "mpc_cbf")
TEMP_SCENE_PATH = DEFAULT_MODEL_PATH.with_name("live_visual_tmp.xml")


def build_live_scene(
    tracking_config_path: Path,
    cbf_config_path: Path | None,
    trajectory_name: str,
    reference_stride: int,
) -> Path:
    base_xml = DEFAULT_MODEL_PATH.read_text(encoding="utf-8")
    geoms = []
    geoms.extend(_obstacle_geoms(cbf_config_path))
    geoms.extend(_reference_geoms(tracking_config_path, trajectory_name, reference_stride))

    insertion = "\n".join(f"    {geom}" for geom in geoms)
    scene_xml = base_xml.replace("</worldbody>", f"{insertion}\n  </worldbody>")
    TEMP_SCENE_PATH.write_text(scene_xml, encoding="utf-8")
    return TEMP_SCENE_PATH


def run_live_control(args: argparse.Namespace) -> list[dict]:
    tracking_config = load_yaml(args.tracking_config)
    mpc_config = load_yaml(args.mpc_config)
    cbf_config = load_yaml(args.cbf_config) if args.cbf_config is not None else None

    trajectory = build_trajectory(tracking_config, args.trajectory)
    controller = UnicycleMPC.from_config(mpc_config)
    adapter = UnicycleToAckermannAdapter(
        AckermannAdapterConfig(**tracking_config["adapter"])
    )
    cbf_filter = (
        build_cbf_filter(cbf_config)
        if args.mode == "mpc_cbf" and cbf_config is not None
        else None
    )
    scene_path = build_live_scene(
        tracking_config_path=args.tracking_config,
        cbf_config_path=args.cbf_config,
        trajectory_name=args.trajectory,
        reference_stride=max(1, args.reference_stride),
    )

    env = MushrMujocoGymEnv(
        model_path=scene_path,
        car_name=tracking_config["mujoco"]["car_name"],
        frame_skip=tracking_config["mujoco"]["frame_skip"],
        episode_duration=tracking_config["mujoco"]["episode_duration"],
        speed_range=(
            tracking_config["adapter"]["speed_min"],
            tracking_config["adapter"]["speed_max"],
        ),
        steering_range=(
            tracking_config["adapter"]["steering_min"],
            tracking_config["adapter"]["steering_max"],
        ),
        disturbance_config=tracking_config.get("disturbance", {}),
    )

    initial_pose = build_initial_pose(tracking_config, trajectory.states[0])
    observation, reset_info = env.reset(
        seed=int(tracking_config.get("random_seed", 7)),
        options={"initial_pose": initial_pose},
    )
    true_observation = reset_info["true_observation"]
    previous_mpc_control = None
    records: list[dict] = []

    try:
        if args.dry_run:
            _run_control_loop(
                args=args,
                env=env,
                trajectory=trajectory,
                controller=controller,
                adapter=adapter,
                cbf_filter=cbf_filter,
                initial_observation=observation,
                initial_true_observation=true_observation,
                previous_mpc_control=previous_mpc_control,
                viewer=None,
                records=records,
            )
        else:
            import mujoco.viewer

            with mujoco.viewer.launch_passive(env.direct_env.model, env.direct_env.data) as viewer:
                viewer.sync()
                _run_control_loop(
                    args=args,
                    env=env,
                    trajectory=trajectory,
                    controller=controller,
                    adapter=adapter,
                    cbf_filter=cbf_filter,
                    initial_observation=observation,
                    initial_true_observation=true_observation,
                    previous_mpc_control=previous_mpc_control,
                    viewer=viewer,
                    records=records,
                )
    finally:
        if not args.keep_scene and scene_path.exists():
            scene_path.unlink()

    return records


def _run_control_loop(
    args: argparse.Namespace,
    env: MushrMujocoGymEnv,
    trajectory,
    controller: UnicycleMPC,
    adapter: UnicycleToAckermannAdapter,
    cbf_filter,
    initial_observation: np.ndarray,
    initial_true_observation: np.ndarray,
    previous_mpc_control: np.ndarray | None,
    viewer,
    records: list[dict],
) -> None:
    observation = initial_observation
    true_observation = initial_true_observation
    start_wall_time = time.perf_counter()
    max_steps = len(trajectory.time) - 1 if args.max_steps is None else min(args.max_steps, len(trajectory.time) - 1)

    for step_index, time_value in enumerate(trajectory.time[:max_steps]):
        if viewer is not None and not viewer.is_running():
            break

        observed_state = observation[:3].astype(float)
        observed_state[2] = wrap_angle(observed_state[2])
        true_state = true_observation[:3].astype(float)
        true_state[2] = wrap_angle(true_state[2])
        reference_state = trajectory.states[step_index]
        reference_states, reference_controls = get_reference_window(
            trajectory=trajectory,
            start_index=step_index,
            horizon=controller.horizon,
        )

        mpc_control, mpc_info = controller.solve(
            current_state=observed_state,
            reference_states=reference_states,
            reference_controls=reference_controls,
            previous_control=previous_mpc_control,
        )
        safe_unicycle_control = mpc_control.copy()
        cbf_active = False
        cbf_status = "disabled"
        visible_obstacle_count = 0
        if args.mode == "mpc_cbf" and cbf_filter is not None:
            visible_obstacle_count = (
                len(cbf_filter.visible_obstacles(observed_state, time_value=float(time_value)))
                if hasattr(cbf_filter, "visible_obstacles")
                else len(getattr(cbf_filter, "obstacles", []))
            )
            cbf_result = cbf_filter.filter(
                observed_state,
                mpc_control,
                time_value=float(time_value),
            )
            safe_unicycle_control = cbf_result.safe_control
            cbf_active = bool(cbf_result.active)
            cbf_status = cbf_result.status

        ackermann_command, conversion_info = adapter.convert_with_info(safe_unicycle_control)
        ackermann_action = ackermann_command.as_array()
        position_error, yaw_error = tracking_error(true_state, reference_state)

        observation, _, _, truncated, info = env.step(ackermann_action)
        true_observation = info["true_observation"]
        next_true_state = true_observation[:3].astype(float)
        next_true_state[2] = wrap_angle(next_true_state[2])

        records.append(
            {
                "time": float(time_value),
                "trajectory": args.trajectory,
                "controller": args.mode,
                "state_x": float(true_state[0]),
                "state_y": float(true_state[1]),
                "state_yaw": float(true_state[2]),
                "observed_x": float(observed_state[0]),
                "observed_y": float(observed_state[1]),
                "observed_yaw": float(observed_state[2]),
                "reference_x": float(reference_state[0]),
                "reference_y": float(reference_state[1]),
                "reference_yaw": float(reference_state[2]),
                "control_v": float(ackermann_action[0]),
                "control_omega": float(ackermann_action[1]),
                "mpc_v": float(mpc_control[0]),
                "mpc_omega": float(mpc_control[1]),
                "cbf_v": float(safe_unicycle_control[0]),
                "cbf_omega": float(safe_unicycle_control[1]),
                "raw_steering_angle": float(conversion_info.raw_steering_angle),
                "speed_saturated": int(conversion_info.speed_saturated),
                "steering_saturated": int(conversion_info.steering_saturated),
                "tracking_error": float(position_error),
                "yaw_error": float(yaw_error),
                "mpc_status": mpc_info["status"],
                "mpc_cost": float(mpc_info["cost"]),
                "cbf_status": cbf_status,
                "cbf_active": int(cbf_active),
                "visible_obstacle_count": int(visible_obstacle_count),
                "next_state_x": float(next_true_state[0]),
                "next_state_y": float(next_true_state[1]),
                "next_state_yaw": float(next_true_state[2]),
            }
        )

        previous_mpc_control = mpc_control.copy()

        if viewer is not None:
            _sync_dynamic_obstacles(env, cbf_filter, float(time_value))
            viewer.sync()
            _sleep_to_realtime(
                start_wall_time=start_wall_time,
                simulated_time=(step_index + 1) * env.dt,
                realtime_speed=args.realtime_speed,
            )

        if args.print_every > 0 and step_index % args.print_every == 0:
            print(
                f"step={step_index:04d} t={time_value:5.2f}s "
                f"err={position_error:.3f} "
                f"u_mpc=({mpc_control[0]:.2f}, {mpc_control[1]:.2f}) "
                f"u_safe=({safe_unicycle_control[0]:.2f}, {safe_unicycle_control[1]:.2f}) "
                f"steer={ackermann_action[1]:.2f} "
                f"visible_obs={visible_obstacle_count} "
                f"cbf={cbf_status}"
            )

        if truncated:
            break


def _sleep_to_realtime(start_wall_time: float, simulated_time: float, realtime_speed: float) -> None:
    target_wall_time = start_wall_time + simulated_time / max(realtime_speed, 1.0e-6)
    sleep_duration = target_wall_time - time.perf_counter()
    if sleep_duration > 0.0:
        time.sleep(sleep_duration)


def _sync_dynamic_obstacles(
    env: MushrMujocoGymEnv,
    cbf_filter,
    time_value: float,
) -> None:
    if cbf_filter is None:
        return

    mujoco = env.direct_env.mujoco
    model = env.direct_env.model
    data = env.direct_env.data
    for obstacle_index, obstacle in enumerate(getattr(cbf_filter, "obstacles", [])):
        if np.linalg.norm(obstacle.velocity) <= 1.0e-9:
            continue
        body_name = f"vis_dynamic_obstacle_{obstacle_index}"
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if body_id < 0:
            continue
        mocap_id = int(model.body_mocapid[body_id])
        if mocap_id < 0:
            continue
        obstacle_position = obstacle.position_at(time_value)
        data.mocap_pos[mocap_id, :] = np.array(
            [obstacle_position[0], obstacle_position[1], 0.0],
            dtype=float,
        )
        data.mocap_quat[mocap_id, :] = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run MPC/MPC+CBF live in the native MuJoCo viewer.")
    parser.add_argument(
        "--trajectory",
        choices=TRAJECTORY_CHOICES,
        default="lane_change",
        help="Reference trajectory to track live.",
    )
    parser.add_argument(
        "--mode",
        choices=MODES,
        default="mpc_cbf",
        help="Controller to run in the live MuJoCo loop.",
    )
    parser.add_argument(
        "--tracking-config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "mujoco_tracking.yaml",
    )
    parser.add_argument(
        "--mpc-config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "mpc_mujoco.yaml",
    )
    parser.add_argument(
        "--cbf-config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "cbf_lookahead.yaml",
    )
    parser.add_argument(
        "--realtime-speed",
        type=float,
        default=1.0,
        help="1.0 runs at real time; 2.0 runs twice as fast.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Optional step limit for quick smoke tests.",
    )
    parser.add_argument(
        "--reference-stride",
        type=int,
        default=10,
        help="Draw every Nth reference marker in the live scene.",
    )
    parser.add_argument(
        "--print-every",
        type=int,
        default=50,
        help="Print one control status line every N steps; use 0 to disable.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Run the control loop without opening the viewer.")
    parser.add_argument("--keep-scene", action="store_true", help="Keep the generated temporary visual XML.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = run_live_control(args)
    metrics = compute_tracking_metrics_from_records(records)
    cbf_active_rate = float(np.mean([record["cbf_active"] for record in records])) if records else 0.0

    print(f"Completed {len(records)} live-control steps.")
    print(f"Tracking RMSE: {metrics['rmse']:.3f} m")
    print(f"Max error: {metrics['max_error']:.3f} m")
    print(f"Mean error: {metrics['mean_error']:.3f} m")
    print(f"CBF active rate: {100.0 * cbf_active_rate:.1f}%")


if __name__ == "__main__":
    main()
