from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.compute_metrics import compute_tracking_metrics_from_records
from analysis.logger import save_records_csv
from analysis.plot_tracking import plot_tracking_results
from controllers.ackermann_adapter import AckermannAdapterConfig, UnicycleToAckermannAdapter
from controllers.cbf_filter import CenterCBFSafetyFilter
from controllers.lookahead_cbf_filter import LookaheadCBFSafetyFilter
from controllers.mpc_controller import UnicycleMPC
from controllers.nominal_models import wrap_angle
from envs.mushr_gym_env import MushrMujocoGymEnv
from experiments.run_mpc_mujoco import (
    TRAJECTORY_CHOICES,
    build_initial_pose,
    build_trajectory,
    load_yaml,
)
from trajectories.trajectory_utils import get_reference_window, tracking_error


MODES = ("mpc_only", "mpc_cbf")


def run_obstacle_experiment(
    trajectory_name: str,
    mode: str,
    tracking_config_path: Path,
    cbf_config_path: Path,
    output_prefix: str | None = None,
) -> tuple[dict[str, float], Path, Path]:
    tracking_config = load_yaml(tracking_config_path)
    mpc_config = load_yaml(PROJECT_ROOT / "configs" / "mpc_mujoco.yaml")
    cbf_config = load_yaml(cbf_config_path)

    trajectory = build_trajectory(tracking_config, trajectory_name)
    controller = UnicycleMPC.from_config(mpc_config)
    adapter = UnicycleToAckermannAdapter(
        AckermannAdapterConfig(**tracking_config["adapter"])
    )
    cbf_filter = build_cbf_filter(cbf_config)
    env = MushrMujocoGymEnv(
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

    for step_index, time_value in enumerate(trajectory.time[:-1]):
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

        visible_obstacle_count = _visible_obstacle_count(
            cbf_filter,
            observed_state,
            float(time_value),
        )
        nearest_obstacle_distance = _nearest_obstacle_distance(
            cbf_filter,
            true_state,
            float(time_value),
        )

        if mode == "mpc_cbf":
            cbf_result = cbf_filter.filter(
                observed_state,
                mpc_control,
                time_value=float(time_value),
            )
            safe_unicycle_control = cbf_result.safe_control
        else:
            safe_unicycle_control = mpc_control.copy()
            cbf_result = cbf_filter.filter(
                observed_state,
                mpc_control,
                time_value=float(time_value),
            )
            cbf_result = cbf_result.__class__(
                safe_control=safe_unicycle_control,
                status="disabled",
                active=False,
                intervention_norm=0.0,
                max_slack=0.0,
                min_safety_clearance=float(
                    np.min(cbf_filter.safety_clearances(true_state, time_value=float(time_value)))
                ),
                safety_violation=bool(
                    np.min(cbf_filter.safety_clearances(true_state, time_value=float(time_value))) < 0.0
                ),
                emergency_stop=False,
                omega_desired=float(mpc_control[1]),
                omega_bias=0.0,
            )

        ackermann_command, conversion_info = adapter.convert_with_info(safe_unicycle_control)
        ackermann_action = ackermann_command.as_array()

        safety_clearances = cbf_filter.safety_clearances(
            true_state,
            time_value=float(time_value),
        )
        collision_clearances = cbf_filter.collision_clearances(
            true_state,
            time_value=float(time_value),
        )
        min_safety_clearance = float(np.min(safety_clearances))
        min_collision_clearance = float(np.min(collision_clearances))
        position_error, yaw_error = tracking_error(true_state, reference_state)

        records.append(
            {
                "time": float(time_value),
                "trajectory": trajectory_name,
                "controller": mode,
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
                "raw_steering_angle": conversion_info.raw_steering_angle,
                "speed_saturated": int(conversion_info.speed_saturated),
                "steering_saturated": int(conversion_info.steering_saturated),
                "tracking_error": position_error,
                "yaw_error": yaw_error,
                "mpc_status": mpc_info["status"],
                "mpc_cost": mpc_info["cost"],
                "cbf_status": cbf_result.status,
                "cbf_active": int(cbf_result.active),
                "visible_obstacle_count": int(visible_obstacle_count),
                "nearest_obstacle_distance": float(nearest_obstacle_distance),
                **_nearest_obstacle_state(cbf_filter, true_state, float(time_value)),
                "cbf_intervention_norm": cbf_result.intervention_norm,
                "cbf_max_slack": cbf_result.max_slack,
                "omega_desired": cbf_result.omega_desired,
                "omega_bias": cbf_result.omega_bias,
                "lookahead_min_safety_clearance": _lookahead_min_safety_clearance(
                    cbf_filter,
                    true_state,
                    float(time_value),
                ),
                "emergency_stop": int(cbf_result.emergency_stop),
                "min_safety_clearance": min_safety_clearance,
                "min_collision_clearance": min_collision_clearance,
                "safety_violation": int(min_safety_clearance < 0.0),
                "collision": int(min_collision_clearance < 0.0),
                "next_state_x": np.nan,
                "next_state_y": np.nan,
                "next_state_yaw": np.nan,
            }
        )

        observation, _, _, truncated, info = env.step(ackermann_action)
        true_observation = info["true_observation"]
        records[-1]["next_state_x"] = float(true_observation[0])
        records[-1]["next_state_y"] = float(true_observation[1])
        records[-1]["next_state_yaw"] = float(true_observation[2])
        previous_mpc_control = mpc_control.copy()
        if truncated:
            break

    metrics = compute_tracking_metrics_from_records(records)
    metrics.update(compute_obstacle_metrics(records))

    if output_prefix is None:
        output_prefix = f"{mode}_obstacle"
    log_path = save_records_csv(
        records,
        PROJECT_ROOT / "results" / "logs" / f"{output_prefix}_{trajectory_name}.csv",
    )
    plot_path = plot_tracking_results(
        records,
        PROJECT_ROOT / "results" / "plots" / f"{output_prefix}_{trajectory_name}.png",
        title=f"{mode} obstacle tracking ({trajectory_name})",
        obstacles=cbf_filter.obstacle_plot_configs(),
    )

    return metrics, log_path, plot_path


def compute_obstacle_metrics(records: list[dict]) -> dict[str, float]:
    lookahead_clearances = np.array(
        [
            float(record.get("lookahead_min_safety_clearance", np.nan))
            for record in records
        ],
        dtype=float,
    )
    finite_lookahead_clearances = lookahead_clearances[np.isfinite(lookahead_clearances)]
    return {
        "min_safety_clearance": float(
            np.min([float(record["min_safety_clearance"]) for record in records])
        ),
        "min_collision_clearance": float(
            np.min([float(record["min_collision_clearance"]) for record in records])
        ),
        "safety_violation_count": float(
            np.sum([int(record["safety_violation"]) for record in records])
        ),
        "collision_count": float(np.sum([int(record["collision"]) for record in records])),
        "cbf_active_rate": float(np.mean([int(record["cbf_active"]) for record in records])),
        "detection_active_rate": float(
            np.mean([int(record.get("visible_obstacle_count", 0) > 0) for record in records])
        ),
        "first_detection_time": _first_detection_time(records),
        "stop_count": float(
            np.sum([float(record.get("cbf_v", record.get("mpc_v", 0.0))) <= 0.05 for record in records])
        ),
        "stop_rate": float(
            np.mean([float(record.get("cbf_v", record.get("mpc_v", 0.0))) <= 0.05 for record in records])
        ),
        "emergency_stop_count": float(
            np.sum([int(record["emergency_stop"]) for record in records])
        ),
        "max_cbf_slack": float(np.max([float(record["cbf_max_slack"]) for record in records])),
        "min_lookahead_safety_clearance": (
            float(np.min(finite_lookahead_clearances))
            if finite_lookahead_clearances.size
            else np.nan
        ),
    }


def build_cbf_filter(config: dict):
    filter_type = str(config.get("filter_type", "center")).lower()
    if filter_type == "center":
        return CenterCBFSafetyFilter.from_config(config)
    if filter_type == "lookahead":
        return LookaheadCBFSafetyFilter.from_config(config)
    raise ValueError(f"Unsupported CBF filter_type: {filter_type}")


def _lookahead_min_safety_clearance(
    cbf_filter,
    state: np.ndarray,
    time_value: float,
) -> float:
    if not hasattr(cbf_filter, "lookahead_clearances"):
        return np.nan
    clearances = cbf_filter.lookahead_clearances(state, time_value=time_value)
    return float(np.min(clearances)) if clearances.size else np.nan


def _visible_obstacle_count(cbf_filter, state: np.ndarray, time_value: float) -> int:
    if not hasattr(cbf_filter, "visible_obstacles"):
        return len(getattr(cbf_filter, "obstacles", []))
    return len(cbf_filter.visible_obstacles(state, time_value=time_value))


def _nearest_obstacle_distance(
    cbf_filter,
    state: np.ndarray,
    time_value: float,
) -> float:
    if not hasattr(cbf_filter, "nearest_obstacle_distance"):
        return np.nan
    return float(cbf_filter.nearest_obstacle_distance(state, time_value=time_value))


def _nearest_obstacle_state(
    cbf_filter,
    state: np.ndarray,
    time_value: float,
) -> dict[str, float]:
    obstacles = getattr(cbf_filter, "obstacles", [])
    if not obstacles:
        return {
            "nearest_obstacle_x": np.nan,
            "nearest_obstacle_y": np.nan,
            "nearest_obstacle_vx": np.nan,
            "nearest_obstacle_vy": np.nan,
        }

    vehicle_position = np.asarray(state, dtype=float)[:2]
    nearest_obstacle = min(
        obstacles,
        key=lambda obstacle: float(np.linalg.norm(vehicle_position - obstacle.position_at(time_value))),
    )
    obstacle_position = nearest_obstacle.position_at(time_value)
    return {
        "nearest_obstacle_x": float(obstacle_position[0]),
        "nearest_obstacle_y": float(obstacle_position[1]),
        "nearest_obstacle_vx": float(nearest_obstacle.velocity_x),
        "nearest_obstacle_vy": float(nearest_obstacle.velocity_y),
    }


def _first_detection_time(records: list[dict]) -> float:
    for record in records:
        if int(record.get("visible_obstacle_count", 0)) > 0:
            return float(record["time"])
    return np.nan


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run MPC vs MPC+CBF obstacle experiments.")
    parser.add_argument(
        "--trajectory",
        choices=(*TRAJECTORY_CHOICES, "all"),
        default="lane_change",
        help="Reference trajectory to track.",
    )
    parser.add_argument(
        "--mode",
        choices=(*MODES, "both"),
        default="both",
        help="Controller mode to run.",
    )
    parser.add_argument(
        "--tracking-config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "mujoco_tracking.yaml",
    )
    parser.add_argument(
        "--cbf-config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "cbf.yaml",
    )
    parser.add_argument(
        "--output-prefix",
        default=None,
        help="Prefix for result log/plot filenames and summary table.",
    )
    return parser.parse_args()


def _result_prefix(mode: str, cbf_config_path: Path, output_prefix: str | None) -> str:
    if output_prefix is not None:
        return f"{output_prefix}_{mode}"
    dynamic = "dynamic" in cbf_config_path.stem
    if dynamic and mode == "mpc_cbf":
        return "mpc_cbf_lookahead_dynamic_obstacle"
    if dynamic and mode == "mpc_only":
        return "mpc_only_dynamic_obstacle"
    late_detection = "late" in cbf_config_path.stem or "detection" in cbf_config_path.stem
    if late_detection and mode == "mpc_cbf":
        return "mpc_cbf_lookahead_late_detection_obstacle"
    if late_detection and mode == "mpc_only":
        return "mpc_only_late_detection_obstacle"
    if mode == "mpc_cbf" and "lookahead" in cbf_config_path.stem:
        return "mpc_cbf_lookahead_obstacle"
    if mode == "mpc_cbf" and "bias" in cbf_config_path.stem:
        return "mpc_cbf_omega_bias_obstacle"
    return f"{mode}_obstacle"


def main() -> None:
    args = parse_args()
    trajectory_names = TRAJECTORY_CHOICES if args.trajectory == "all" else (args.trajectory,)
    modes = MODES if args.mode == "both" else (args.mode,)
    summary_rows: list[dict[str, float | str]] = []
    summary_stem = args.output_prefix
    if summary_stem is None:
        if "dynamic" in args.cbf_config.stem:
            summary_stem = "mpc_cbf_lookahead_dynamic_obstacle"
        elif "late" in args.cbf_config.stem or "detection" in args.cbf_config.stem:
            summary_stem = "mpc_cbf_lookahead_late_detection_obstacle"
        elif "lookahead" in args.cbf_config.stem:
            summary_stem = "mpc_cbf_lookahead_obstacle"
        elif "bias" in args.cbf_config.stem:
            summary_stem = "mpc_cbf_omega_bias_obstacle"
        else:
            summary_stem = "mpc_cbf_obstacle"

    for trajectory_name in trajectory_names:
        for mode in modes:
            metrics, log_path, plot_path = run_obstacle_experiment(
                trajectory_name=trajectory_name,
                mode=mode,
                tracking_config_path=args.tracking_config,
                cbf_config_path=args.cbf_config,
                output_prefix=_result_prefix(mode, args.cbf_config, args.output_prefix),
            )
            summary_rows.append(
                {
                    "trajectory": trajectory_name,
                    "controller": mode,
                    **metrics,
                    "log_path": str(log_path),
                    "plot_path": str(plot_path),
                }
            )
            print(
                f"[{mode} | {trajectory_name}] "
                f"RMSE={metrics['rmse']:.3f} m, "
                f"min safety clearance={metrics['min_safety_clearance']:.3f} m, "
                f"violations={int(metrics['safety_violation_count'])}, "
                f"collisions={int(metrics['collision_count'])}, "
                f"CBF active={100.0 * metrics['cbf_active_rate']:.1f}%"
            )
            print(f"Saved plot to {plot_path}")
            print(f"Saved log to {log_path}")

    summary_path = save_records_csv(
        summary_rows,
        PROJECT_ROOT / "results" / "tables" / f"{summary_stem}_summary.csv",
    )
    print(f"Saved summary to {summary_path}")


if __name__ == "__main__":
    main()
