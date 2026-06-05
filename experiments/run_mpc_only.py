from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.compute_metrics import compute_tracking_metrics_from_records
from analysis.logger import save_tracking_log
from analysis.plot_tracking import plot_tracking_results
from controllers.mpc_controller import UnicycleMPC
from controllers.nominal_models import UnicycleModel, wrap_angle
from trajectories.reference_generator import generate_from_config
from trajectories.trajectory_utils import get_reference_window, tracking_error


def load_yaml(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as file_handle:
        return yaml.safe_load(file_handle)


def build_initial_state(env_config: dict, reference_state: np.ndarray) -> np.ndarray:
    initial_offset = env_config["initial_offset"]
    return np.array(
        [
            reference_state[0] + initial_offset["x"],
            reference_state[1] + initial_offset["y"],
            wrap_angle(reference_state[2] + initial_offset["yaw"]),
        ],
        dtype=float,
    )


def run_experiment() -> tuple[dict[str, float], Path, Path]:
    env_config = load_yaml(PROJECT_ROOT / "configs" / "env.yaml")
    mpc_config = load_yaml(PROJECT_ROOT / "configs" / "mpc.yaml")
    eval_config = load_yaml(PROJECT_ROOT / "configs" / "eval.yaml")

    trajectory = generate_from_config(env_config)
    controller = UnicycleMPC.from_config(mpc_config)
    vehicle = UnicycleModel(
        dt=env_config["simulation"]["dt"],
        initial_state=build_initial_state(env_config, trajectory.states[0]),
    )

    disturbance_config = env_config["disturbance"]
    random_generator = np.random.default_rng(disturbance_config["random_seed"])
    previous_control = None
    records: list[dict] = []

    for step_index, time_value in enumerate(trajectory.time[:-1]):
        true_state = vehicle.state.copy()
        observed_state = true_state + random_generator.normal(
            0.0,
            disturbance_config["observation_noise_std"],
            size=3,
        )
        observed_state[2] = wrap_angle(observed_state[2])

        reference_states, reference_controls = get_reference_window(
            trajectory=trajectory,
            start_index=step_index,
            horizon=controller.horizon,
        )
        control, mpc_info = controller.solve(
            current_state=observed_state,
            reference_states=reference_states,
            reference_controls=reference_controls,
            previous_control=previous_control,
        )

        applied_control = control + random_generator.normal(
            0.0,
            disturbance_config["control_noise_std"],
            size=2,
        )
        applied_control[0] = np.clip(
            applied_control[0],
            controller.constraints.v_min,
            controller.constraints.v_max,
        )
        applied_control[1] = np.clip(
            applied_control[1],
            controller.constraints.omega_min,
            controller.constraints.omega_max,
        )

        reference_state = trajectory.states[step_index]
        position_error, yaw_error = tracking_error(true_state, reference_state)
        records.append(
            {
                "time": time_value,
                "state_x": true_state[0],
                "state_y": true_state[1],
                "state_yaw": true_state[2],
                "reference_x": reference_state[0],
                "reference_y": reference_state[1],
                "reference_yaw": reference_state[2],
                "control_v": applied_control[0],
                "control_omega": applied_control[1],
                "tracking_error": position_error,
                "yaw_error": yaw_error,
                "mpc_status": mpc_info["status"],
                "mpc_cost": mpc_info["cost"],
            }
        )

        vehicle.step(applied_control)
        previous_control = applied_control.copy()

    metrics = compute_tracking_metrics_from_records(records)
    log_path = save_tracking_log(records, PROJECT_ROOT / eval_config["outputs"]["log_path"])
    plot_path = plot_tracking_results(
        records,
        PROJECT_ROOT / eval_config["outputs"]["plot_path"],
        title="MPC-only Circle Tracking",
    )

    return metrics, log_path, plot_path


def main() -> None:
    metrics, log_path, plot_path = run_experiment()
    print(f"Tracking RMSE: {metrics['rmse']:.3f} m")
    print(f"Max error: {metrics['max_error']:.3f} m")
    print(f"Mean error: {metrics['mean_error']:.3f} m")
    print(f"Control effort: {metrics['control_effort']:.3f}")
    print(f"Saved plot to {plot_path}")
    print(f"Saved log to {log_path}")


if __name__ == "__main__":
    main()
