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
from controllers.mpc_controller import UnicycleMPC
from controllers.nominal_models import wrap_angle
from envs.mushr_gym_env import MushrMujocoGymEnv
from trajectories.reference_generator import (
    ReferenceTrajectory,
    generate_circle,
    generate_figure_eight,
    generate_lane_change,
    generate_time_array,
)
from trajectories.trajectory_utils import get_reference_window, tracking_error


TRAJECTORY_CHOICES = ("circle", "figure_eight", "lane_change")


def load_yaml(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as file_handle:
        return yaml.safe_load(file_handle)


def build_trajectory(config: dict, trajectory_name: str) -> ReferenceTrajectory:
    time_values = generate_time_array(
        duration=config["simulation"]["duration"],
        dt=config["simulation"]["dt"],
    )
    trajectory_config = config["trajectories"][trajectory_name]

    if trajectory_name == "circle":
        return generate_circle(time_values, **trajectory_config)
    if trajectory_name == "figure_eight":
        return generate_figure_eight(time_values, **trajectory_config)
    if trajectory_name == "lane_change":
        return generate_lane_change(time_values, **trajectory_config)

    raise ValueError(f"Unsupported trajectory: {trajectory_name}")


def build_initial_pose(config: dict, reference_state: np.ndarray) -> tuple[float, float, float]:
    initial_offset = config["initial_offset"]
    return (
        float(reference_state[0] + initial_offset["x"]),
        float(reference_state[1] + initial_offset["y"]),
        float(wrap_angle(reference_state[2] + initial_offset["yaw"])),
    )


def run_tracking_experiment(
    trajectory_name: str,
    config_path: Path,
    output_prefix: str,
) -> tuple[dict[str, float], Path, Path]:
    tracking_config = load_yaml(config_path)
    mpc_config = load_yaml(PROJECT_ROOT / "configs" / "mpc_mujoco.yaml")

    trajectory = build_trajectory(tracking_config, trajectory_name)
    controller = UnicycleMPC.from_config(mpc_config)
    adapter = UnicycleToAckermannAdapter(
        AckermannAdapterConfig(**tracking_config["adapter"])
    )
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
        ackermann_command, conversion_info = adapter.convert_with_info(mpc_control)
        ackermann_action = ackermann_command.as_array()

        true_state = true_observation[:3].astype(float)
        true_state[2] = wrap_angle(true_state[2])
        position_error, yaw_error = tracking_error(true_state, reference_state)
        records.append(
            {
                "time": float(time_value),
                "trajectory": trajectory_name,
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
                "raw_steering_angle": conversion_info.raw_steering_angle,
                "speed_saturated": int(conversion_info.speed_saturated),
                "steering_saturated": int(conversion_info.steering_saturated),
                "tracking_error": position_error,
                "yaw_error": yaw_error,
                "mpc_status": mpc_info["status"],
                "mpc_cost": mpc_info["cost"],
                "delayed_speed": np.nan,
                "delayed_steering": np.nan,
                "external_force_x": 0.0,
                "external_force_y": 0.0,
                "external_force_z": 0.0,
                "friction_scale": float(tracking_config.get("disturbance", {}).get("friction_scale", 1.0)),
                "next_state_x": np.nan,
                "next_state_y": np.nan,
                "next_state_yaw": np.nan,
            }
        )

        observation, _, _, truncated, info = env.step(ackermann_action)
        true_observation = info["true_observation"]
        records[-1]["delayed_speed"] = float(info["delayed_action"][0])
        records[-1]["delayed_steering"] = float(info["delayed_action"][1])
        records[-1]["external_force_x"] = float(info["external_force"][0])
        records[-1]["external_force_y"] = float(info["external_force"][1])
        records[-1]["external_force_z"] = float(info["external_force"][2])
        records[-1]["next_state_x"] = float(true_observation[0])
        records[-1]["next_state_y"] = float(true_observation[1])
        records[-1]["next_state_yaw"] = float(true_observation[2])
        previous_mpc_control = mpc_control.copy()
        if truncated:
            break

    metrics = compute_tracking_metrics_from_records(records)
    metrics["speed_saturation_rate"] = float(
        np.mean([record["speed_saturated"] for record in records])
    )
    metrics["steering_saturation_rate"] = float(
        np.mean([record["steering_saturated"] for record in records])
    )

    log_path = save_records_csv(
        records,
        PROJECT_ROOT / "results" / "logs" / f"{output_prefix}_{trajectory_name}.csv",
    )
    plot_path = plot_tracking_results(
        records,
        PROJECT_ROOT / "results" / "plots" / f"{output_prefix}_{trajectory_name}.png",
        title=f"MPC → MuSHR MuJoCo Tracking ({trajectory_name})",
    )
    return metrics, log_path, plot_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run MPC tracking on the direct MuSHR MuJoCo env.")
    parser.add_argument(
        "--trajectory",
        choices=(*TRAJECTORY_CHOICES, "all"),
        default="all",
        help="Reference trajectory to track.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "mujoco_tracking.yaml",
        help="MuSHR tracking/disturbance config path.",
    )
    parser.add_argument(
        "--output-prefix",
        default=None,
        help="Prefix for result log/plot filenames.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    trajectory_names = TRAJECTORY_CHOICES if args.trajectory == "all" else (args.trajectory,)
    output_prefix = args.output_prefix
    if output_prefix is None:
        output_prefix = "mpc_mujoco_disturbance" if "disturb" in args.config.stem else "mpc_mujoco"

    for trajectory_name in trajectory_names:
        metrics, log_path, plot_path = run_tracking_experiment(trajectory_name, args.config, output_prefix)
        print(f"[{trajectory_name}] Tracking RMSE: {metrics['rmse']:.3f} m")
        print(f"[{trajectory_name}] Max error: {metrics['max_error']:.3f} m")
        print(f"[{trajectory_name}] Mean error: {metrics['mean_error']:.3f} m")
        print(f"[{trajectory_name}] Steering saturation: {100.0 * metrics['steering_saturation_rate']:.1f}%")
        print(f"[{trajectory_name}] Saved plot to {plot_path}")
        print(f"[{trajectory_name}] Saved log to {log_path}")


if __name__ == "__main__":
    main()
