from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from envs.residual_mpc_env import ResidualMPCEnv


PLOTS_DIR = PROJECT_ROOT / "results" / "plots" / "step15a"
SUMMARY_PATH = PROJECT_ROOT / "results" / "tables" / "obstacle_generalization_summary.csv"
DOC_PATH = PROJECT_ROOT / "docs" / "step15a_plot_summary.md"

SCENARIOS = [
    {
        "step": "14A",
        "folder": "hazard_eval",
        "label": "Single dynamic hazard",
        "cbf_config": PROJECT_ROOT / "configs" / "cbf_lookahead_dynamic.yaml",
        "seed": 11,
    },
    {
        "step": "14B",
        "folder": "mixed_obstacle_eval",
        "label": "Dynamic + static clutter",
        "cbf_config": PROJECT_ROOT / "configs" / "cbf_lookahead_mixed_obstacles.yaml",
        "seed": 11,
    },
    {
        "step": "14C",
        "folder": "multi_dynamic_eval",
        "label": "Two dynamic hazards",
        "cbf_config": PROJECT_ROOT / "configs" / "cbf_lookahead_multi_dynamic.yaml",
        "seed": 11,
        "representative_failure_method": "MPC + Residual SAC + CBF",
    },
]

METHODS = [
    ("MPC-only", "mpc_only", "#d62728", "--"),
    ("MPC + CBF", "mpc_cbf", "#1f77b4", "-"),
    ("MPC + Residual SAC", "residual_sac", "#ff7f0e", ":"),
    ("MPC + Residual SAC + CBF", "residual_sac_cbf", "#2ca02c", "-"),
]


def read_records(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8") as file_handle:
        return list(csv.DictReader(file_handle))


def read_summary_rows() -> list[dict]:
    return read_records(SUMMARY_PATH)


def summary_lookup(rows: list[dict]) -> dict[tuple[str, str], dict]:
    return {(row["step"], row["method"]): row for row in rows}


def scenario_steps() -> list[str]:
    return [str(scenario["step"]) for scenario in SCENARIOS]


def ordered_values(
    rows_by_key: dict[tuple[str, str], dict],
    method: str,
    field: str,
    transform=float,
) -> list:
    values = []
    for step in scenario_steps():
        key = (step, method)
        if key not in rows_by_key:
            raise KeyError(f"Missing summary row for step={step}, method={method}")
        values.append(transform(rows_by_key[key][field]))
    return values


def plot_rmse_bars(rows: list[dict]) -> Path:
    output_path = PLOTS_DIR / "obstacle_generalization_rmse.png"
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    figure, axis = plt.subplots(figsize=(12, 5))
    rows_by_key = summary_lookup(rows)
    scenario_labels = scenario_steps()
    x_positions = np.arange(len(scenario_labels))
    bar_width = 0.20
    offsets = np.linspace(-1.5 * bar_width, 1.5 * bar_width, len(METHODS))

    for offset, (method, _, color, _) in zip(offsets, METHODS):
        values = ordered_values(rows_by_key, method, "rmse_mean")
        errors = ordered_values(rows_by_key, method, "rmse_std")
        axis.bar(
            x_positions + offset,
            values,
            width=bar_width,
            yerr=errors,
            capsize=4,
            label=method,
            color=color,
            alpha=0.82,
        )

    axis.set_xticks(x_positions)
    axis.set_xticklabels(scenario_labels)
    axis.set_ylabel("RMSE [m]")
    axis.set_title("Tracking Error Across Obstacle Generalization Scenarios")
    axis.grid(True, axis="y", alpha=0.3)
    axis.legend(ncols=2, fontsize=9)
    figure.tight_layout()
    figure.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(figure)
    return output_path


def plot_safety_bars(rows: list[dict]) -> Path:
    output_path = PLOTS_DIR / "obstacle_generalization_safety.png"
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    figure, axes = plt.subplots(1, 2, figsize=(13, 5), sharex=True)
    rows_by_key = summary_lookup(rows)
    scenario_labels = scenario_steps()
    x_positions = np.arange(len(scenario_labels))
    bar_width = 0.20
    offsets = np.linspace(-1.5 * bar_width, 1.5 * bar_width, len(METHODS))

    for offset, (method, _, color, _) in zip(offsets, METHODS):
        collision_seed_counts = ordered_values(rows_by_key, method, "collision_seed_count", int)
        collision_totals = ordered_values(rows_by_key, method, "collision_total", int)
        axes[0].bar(
            x_positions + offset,
            collision_seed_counts,
            width=bar_width,
            label=method,
            color=color,
            alpha=0.82,
        )
        axes[1].bar(
            x_positions + offset,
            collision_totals,
            width=bar_width,
            label=method,
            color=color,
            alpha=0.82,
        )

    axes[0].set_ylabel("Collision seeds / 5")
    axes[0].set_ylim(0, 5.5)
    axes[0].set_title("Episode-Level Collision Failures")
    axes[1].set_ylabel("Collision steps")
    axes[1].set_title("Total Collision Timesteps")
    axes[0].set_xticks(x_positions)
    axes[0].set_xticklabels(scenario_labels)
    for axis in axes:
        axis.grid(True, axis="y", alpha=0.3)
    axes[1].legend(ncols=1, fontsize=9)
    figure.tight_layout()
    figure.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(figure)
    return output_path


def plot_cbf_stops(rows: list[dict]) -> Path:
    output_path = PLOTS_DIR / "obstacle_generalization_cbf_stops.png"
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    cbf_methods = ["MPC + CBF", "MPC + Residual SAC + CBF"]
    colors = {"MPC + CBF": "#1f77b4", "MPC + Residual SAC + CBF": "#2ca02c"}
    rows_by_key = summary_lookup(rows)
    scenario_labels = scenario_steps()
    x_positions = np.arange(len(scenario_labels))
    bar_width = 0.32
    offsets = [-0.5 * bar_width, 0.5 * bar_width]

    figure, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True)
    for offset, method in zip(offsets, cbf_methods):
        cbf_active = [
            100.0 * value for value in ordered_values(rows_by_key, method, "cbf_active_rate_mean")
        ]
        stops = ordered_values(rows_by_key, method, "stop_count_mean")
        axes[0].bar(
            x_positions + offset,
            cbf_active,
            width=bar_width,
            label=method,
            color=colors[method],
            alpha=0.82,
        )
        axes[1].bar(
            x_positions + offset,
            stops,
            width=bar_width,
            label=method,
            color=colors[method],
            alpha=0.82,
        )

    axes[0].set_ylabel("CBF active [%]")
    axes[0].set_title("Safety Filter Intervention")
    axes[1].set_ylabel("Mean stop count")
    axes[1].set_title("Emergency / Near-Stop Behavior")
    axes[0].set_xticks(x_positions)
    axes[0].set_xticklabels(scenario_labels)
    for axis in axes:
        axis.grid(True, axis="y", alpha=0.3)
    axes[1].legend(fontsize=9)
    figure.tight_layout()
    figure.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(figure)
    return output_path


def plot_representative_trajectories() -> list[Path]:
    output_paths = []
    for scenario in SCENARIOS:
        output_paths.append(plot_scenario_trajectory(scenario))
    return output_paths


def plot_scenario_trajectory(scenario: dict) -> Path:
    seed = select_representative_seed(scenario)
    output_path = PLOTS_DIR / f"{scenario['folder']}_seed_{seed}_trajectory.png"
    records_by_method = {
        method: read_records(
            PROJECT_ROOT
            / "results"
            / "logs"
            / str(scenario["folder"])
            / f"{log_key}_seed_{seed}.csv"
        )
        for method, log_key, _, _ in METHODS
    }
    obstacle_info = reconstruct_obstacles(scenario, seed)

    figure, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    reference_records = next(iter(records_by_method.values()))
    reference_x = [float(record["reference_x"]) for record in reference_records]
    reference_y = [float(record["reference_y"]) for record in reference_records]
    axes[0].plot(reference_x, reference_y, "k--", linewidth=2.0, label="reference")

    for method, _, color, linestyle in METHODS:
        records = records_by_method[method]
        state_x = [float(record["state_x"]) for record in records]
        state_y = [float(record["state_y"]) for record in records]
        time_values = [float(record["time"]) for record in records]
        tracking_error = [float(record["tracking_error"]) for record in records]
        axes[0].plot(state_x, state_y, color=color, linestyle=linestyle, linewidth=1.8, label=method)
        axes[1].plot(time_values, tracking_error, color=color, linestyle=linestyle, linewidth=1.8, label=method)
        collision_points = [
            (float(record["state_x"]), float(record["state_y"]))
            for record in records
            if int(record["collision"]) > 0
        ]
        if collision_points:
            axes[0].scatter(
                [point[0] for point in collision_points],
                [point[1] for point in collision_points],
                color=color,
                marker="x",
                s=20,
                alpha=0.65,
            )

    add_obstacle_artists(axes[0], obstacle_info, reference_records)
    axes[0].set_aspect("equal", adjustable="box")
    axes[0].set_xlabel("x [m]")
    axes[0].set_ylabel("y [m]")
    axes[0].set_title("Trajectory Overlay")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8, loc="best")

    axes[1].set_xlabel("time [s]")
    axes[1].set_ylabel("tracking error [m]")
    axes[1].set_title("Tracking Error")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8, loc="best")

    figure.suptitle(f"{scenario['step']}: {scenario['label']} (seed {seed})")
    figure.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    figure.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(figure)
    return output_path


def select_representative_seed(scenario: dict) -> int:
    default_seed = int(scenario["seed"])
    failure_method = scenario.get("representative_failure_method")
    if failure_method is None:
        return default_seed

    method_to_log_key = {method: log_key for method, log_key, _, _ in METHODS}
    log_key = method_to_log_key[str(failure_method)]
    log_folder = PROJECT_ROOT / "results" / "logs" / str(scenario["folder"])
    for log_path in sorted(log_folder.glob(f"{log_key}_seed_*.csv")):
        records = read_records(log_path)
        if any(int(record["collision"]) > 0 for record in records):
            return int(log_path.stem.rsplit("_", 1)[-1])
    return default_seed


def reconstruct_obstacles(scenario: dict, seed: int) -> list[dict]:
    env = ResidualMPCEnv.from_config_files(
        residual_config_path=PROJECT_ROOT / "configs" / "residual_rl_hazard_eval.yaml",
        cbf_config_path=scenario["cbf_config"],
        apply_cbf=True,
        enable_randomization=True,
        terminate_on_collision=False,
    )
    _, reset_info = env.reset(seed=seed)
    plot_configs = env.cbf_filter.obstacle_plot_configs()
    randomization_by_name = {
        obstacle["name"]: obstacle for obstacle in reset_info["randomization"].get("obstacles", [])
    }
    merged = []
    for obstacle in plot_configs:
        merged.append({**obstacle, **randomization_by_name.get(obstacle["name"], {})})
    env.close()
    return merged


def add_obstacle_artists(axis, obstacles: list[dict], records: list[dict]) -> None:
    time_values = [float(record["time"]) for record in records]
    start_time = min(time_values)
    end_time = max(time_values)
    for obstacle in obstacles:
        x_start = float(obstacle["x"]) + float(obstacle.get("velocity_x") or 0.0) * start_time
        y_start = float(obstacle["y"]) + float(obstacle.get("velocity_y") or 0.0) * start_time
        x_end = float(obstacle["x"]) + float(obstacle.get("velocity_x") or 0.0) * end_time
        y_end = float(obstacle["y"]) + float(obstacle.get("velocity_y") or 0.0) * end_time
        safety_radius = float(obstacle.get("safety_radius", obstacle["radius"]))
        cbf_radius = float(obstacle.get("cbf_radius", safety_radius))
        is_dynamic = abs(float(obstacle.get("velocity_x") or 0.0)) > 1e-9 or abs(
            float(obstacle.get("velocity_y") or 0.0)
        ) > 1e-9

        if is_dynamic:
            axis.plot([x_start, x_end], [y_start, y_end], color="#7f7f7f", linestyle=":", linewidth=1.8)
            if "target_x" in obstacle and "target_y" in obstacle:
                target_x = float(obstacle["target_x"])
                target_y = float(obstacle["target_y"])
                axis.add_patch(
                    Circle(
                        (target_x, target_y),
                        safety_radius,
                        color="#d62728",
                        fill=False,
                        linestyle="--",
                        linewidth=1.3,
                        alpha=0.65,
                    )
                )
                axis.scatter([target_x], [target_y], color="#d62728", marker="o", s=35, alpha=0.75)
            axis.add_patch(
                Circle((x_start, y_start), float(obstacle["radius"]), color="#d62728", alpha=0.25)
            )
            axis.add_patch(
                Circle((x_end, y_end), float(obstacle["radius"]), color="#d62728", fill=False, linewidth=1.2)
            )
        else:
            axis.add_patch(
                Circle((x_start, y_start), float(obstacle["radius"]), color="#9467bd", alpha=0.30)
            )
            axis.add_patch(
                Circle(
                    (x_start, y_start),
                    safety_radius,
                    color="#9467bd",
                    fill=False,
                    linestyle="--",
                    linewidth=1.3,
                    alpha=0.75,
                )
            )
            axis.add_patch(
                Circle(
                    (x_start, y_start),
                    cbf_radius,
                    color="#8c564b",
                    fill=False,
                    linestyle=":",
                    linewidth=1.2,
                    alpha=0.65,
                )
            )


def save_plot_summary(plot_paths: list[Path]) -> None:
    DOC_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Step 15A Plot Summary",
        "",
        "Report-ready figures generated from the 14A/14B/14C obstacle generalization logs.",
        "",
        "| Figure | Path |",
        "| --- | --- |",
    ]
    for plot_path in plot_paths:
        lines.append(f"| {plot_path.stem} | `{plot_path}` |")
    DOC_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    rows = read_summary_rows()
    plot_paths = [
        plot_rmse_bars(rows),
        plot_safety_bars(rows),
        plot_cbf_stops(rows),
        *plot_representative_trajectories(),
    ]
    save_plot_summary(plot_paths)
    print(f"Saved {len(plot_paths)} plots to {PLOTS_DIR}")
    print(f"Saved plot index to {DOC_PATH}")


if __name__ == "__main__":
    main()
