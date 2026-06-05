from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.compute_metrics import compute_tracking_metrics_from_records
from analysis.logger import save_records_csv


TRAJECTORIES = ("circle", "figure_eight", "lane_change")
SCENARIOS = {
    "nominal": "mpc_mujoco_{trajectory}.csv",
    "disturbance": "mpc_mujoco_disturbance_{trajectory}.csv",
}


def read_records(log_path: Path) -> list[dict]:
    with log_path.open("r", newline="", encoding="utf-8") as file_handle:
        return list(csv.DictReader(file_handle))


def compute_extra_metrics(records: list[dict]) -> dict[str, float]:
    steering_saturated = np.array(
        [float(record.get("steering_saturated", 0.0)) for record in records],
        dtype=float,
    )
    speed_saturated = np.array(
        [float(record.get("speed_saturated", 0.0)) for record in records],
        dtype=float,
    )
    delayed_speed = np.array(
        [float(record.get("delayed_speed", record["control_v"])) for record in records],
        dtype=float,
    )
    delayed_steering = np.array(
        [float(record.get("delayed_steering", record["control_omega"])) for record in records],
        dtype=float,
    )
    control_speed = np.array([float(record["control_v"]) for record in records], dtype=float)
    control_steering = np.array([float(record["control_omega"]) for record in records], dtype=float)
    external_force_norm = np.array(
        [
            np.linalg.norm(
                [
                    float(record.get("external_force_x", 0.0)),
                    float(record.get("external_force_y", 0.0)),
                    float(record.get("external_force_z", 0.0)),
                ]
            )
            for record in records
        ],
        dtype=float,
    )

    delayed_action_changed = (
        np.abs(delayed_speed - control_speed) > 1.0e-6
    ) | (
        np.abs(delayed_steering - control_steering) > 1.0e-6
    )

    return {
        "steering_saturation_rate": float(np.mean(steering_saturated)),
        "speed_saturation_rate": float(np.mean(speed_saturated)),
        "delay_changed_rate": float(np.mean(delayed_action_changed)),
        "external_impulse_steps": float(np.count_nonzero(external_force_norm > 1.0e-9)),
    }


def build_comparison_table() -> list[dict[str, float | str]]:
    rows: list[dict[str, float | str]] = []
    for trajectory in TRAJECTORIES:
        for scenario, filename_template in SCENARIOS.items():
            log_path = PROJECT_ROOT / "results" / "logs" / filename_template.format(
                trajectory=trajectory
            )
            if not log_path.exists():
                raise FileNotFoundError(f"Missing log file: {log_path}")

            records = read_records(log_path)
            metrics = compute_tracking_metrics_from_records(records)
            metrics.update(compute_extra_metrics(records))
            rows.append(
                {
                    "trajectory": trajectory,
                    "scenario": scenario,
                    "rmse": metrics["rmse"],
                    "max_error": metrics["max_error"],
                    "mean_error": metrics["mean_error"],
                    "control_effort": metrics["control_effort"],
                    "steering_saturation_rate": metrics["steering_saturation_rate"],
                    "speed_saturation_rate": metrics["speed_saturation_rate"],
                    "delay_changed_rate": metrics["delay_changed_rate"],
                    "external_impulse_steps": metrics["external_impulse_steps"],
                    "log_path": str(log_path),
                }
            )
    return rows


def plot_metric_bars(rows: list[dict[str, float | str]], metric_name: str, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    trajectory_labels = list(TRAJECTORIES)
    x_positions = np.arange(len(trajectory_labels))
    bar_width = 0.36

    nominal_values = [
        _find_metric(rows, trajectory, "nominal", metric_name)
        for trajectory in trajectory_labels
    ]
    disturbance_values = [
        _find_metric(rows, trajectory, "disturbance", metric_name)
        for trajectory in trajectory_labels
    ]

    plt.figure(figsize=(8, 5))
    plt.bar(x_positions - bar_width / 2.0, nominal_values, width=bar_width, label="nominal")
    plt.bar(x_positions + bar_width / 2.0, disturbance_values, width=bar_width, label="disturbance")
    plt.xticks(x_positions, [label.replace("_", "-") for label in trajectory_labels])
    plt.ylabel(_metric_label(metric_name))
    plt.title(f"Nominal vs Disturbed MPC: {_metric_label(metric_name)}")
    plt.grid(True, axis="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()
    return output_path


def _find_metric(
    rows: list[dict[str, float | str]],
    trajectory: str,
    scenario: str,
    metric_name: str,
) -> float:
    for row in rows:
        if row["trajectory"] == trajectory and row["scenario"] == scenario:
            return float(row[metric_name])
    raise ValueError(f"Metric not found for {trajectory}/{scenario}/{metric_name}")


def _metric_label(metric_name: str) -> str:
    labels = {
        "rmse": "RMSE [m]",
        "max_error": "Max Error [m]",
        "mean_error": "Mean Error [m]",
        "steering_saturation_rate": "Steering Saturation Rate",
        "control_effort": "Control Effort",
    }
    return labels.get(metric_name, metric_name.replace("_", " ").title())


def main() -> None:
    rows = build_comparison_table()
    table_path = save_records_csv(
        rows,
        PROJECT_ROOT / "results" / "tables" / "mpc_nominal_vs_disturbance.csv",
    )
    rmse_plot_path = plot_metric_bars(
        rows,
        "rmse",
        PROJECT_ROOT / "results" / "plots" / "mpc_nominal_vs_disturbance_rmse.png",
    )
    saturation_plot_path = plot_metric_bars(
        rows,
        "steering_saturation_rate",
        PROJECT_ROOT / "results" / "plots" / "mpc_nominal_vs_disturbance_steering_saturation.png",
    )
    max_error_plot_path = plot_metric_bars(
        rows,
        "max_error",
        PROJECT_ROOT / "results" / "plots" / "mpc_nominal_vs_disturbance_max_error.png",
    )

    print(f"Saved comparison table to {table_path}")
    print(f"Saved RMSE plot to {rmse_plot_path}")
    print(f"Saved saturation plot to {saturation_plot_path}")
    print(f"Saved max-error plot to {max_error_plot_path}")
    for row in rows:
        print(
            f"{row['scenario']:>11} | {row['trajectory']:<12} | "
            f"RMSE={float(row['rmse']):.3f} m | "
            f"Max={float(row['max_error']):.3f} m | "
            f"SteerSat={100.0 * float(row['steering_saturation_rate']):.1f}%"
        )


if __name__ == "__main__":
    main()
