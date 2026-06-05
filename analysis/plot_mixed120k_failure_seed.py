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


SEED = 31
SCENARIO = "multi_dynamic_eval_mixed_curriculum_scratch_120k"
OUTPUT_DIR = PROJECT_ROOT / "results" / "plots" / "failure_analysis"
DOC_PATH = PROJECT_ROOT / "docs" / "mixed120k_failure_seed_analysis.md"
ROLLING_WINDOW = 8

POLICIES = [
    {
        "label": "MPC + CBF",
        "log_key": "mpc_cbf",
        "color": "#4c566a",
        "linestyle": "--",
        "has_residual": False,
    },
    {
        "label": "Mixed120k SAC + CBF",
        "log_key": "residual_sac_cbf",
        "color": "#2ca02c",
        "linestyle": "-",
        "has_residual": True,
    },
]


def read_records(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as file_handle:
        return list(csv.DictReader(file_handle))


def load_records() -> dict[str, list[dict[str, str]]]:
    records_by_policy = {}
    for policy in POLICIES:
        path = PROJECT_ROOT / "results" / "logs" / SCENARIO / f"{policy['log_key']}_seed_{SEED}.csv"
        records_by_policy[policy["label"]] = read_records(path)
    return records_by_policy


def reconstruct_obstacles() -> list[dict[str, object]]:
    env = ResidualMPCEnv.from_config_files(
        residual_config_path=PROJECT_ROOT / "configs" / "residual_rl_hazard_eval.yaml",
        cbf_config_path=PROJECT_ROOT / "configs" / "cbf_lookahead_multi_dynamic.yaml",
        apply_cbf=True,
        enable_randomization=True,
        terminate_on_collision=False,
    )
    _, reset_info = env.reset(seed=SEED)
    plot_configs = env.cbf_filter.obstacle_plot_configs()
    randomized = reset_info["randomization"]["obstacles"]
    env.close()

    obstacles = []
    for plot_config, randomized_config in zip(plot_configs, randomized):
        obstacle = dict(plot_config)
        obstacle.update(randomized_config)
        obstacles.append(obstacle)
    return obstacles


def values(records: list[dict[str, str]], field: str) -> np.ndarray:
    return np.array([float(record[field]) for record in records], dtype=float)


def flags(records: list[dict[str, str]], field: str) -> np.ndarray:
    return np.array([int(record[field]) for record in records], dtype=int)


def rolling_mean(series: np.ndarray, window: int = ROLLING_WINDOW) -> np.ndarray:
    if window <= 1 or len(series) < window:
        return series
    kernel = np.ones(window, dtype=float) / float(window)
    return np.convolve(series, kernel, mode="same")


def metric_summary(records: list[dict[str, str]]) -> dict[str, float | int]:
    tracking_error = values(records, "tracking_error")
    min_collision_clearance = values(records, "min_collision_clearance")
    collisions = flags(records, "collision")
    safety_violations = flags(records, "safety_violation")
    stopped = flags(records, "stopped")
    return {
        "rmse": float(np.sqrt(np.mean(tracking_error**2))),
        "max_error": float(np.max(tracking_error)),
        "collision_count": int(np.sum(collisions)),
        "safety_violation_count": int(np.sum(safety_violations)),
        "stop_count": int(np.sum(stopped)),
        "cbf_active_count": int(np.sum(flags(records, "cbf_active"))),
        "min_collision_clearance": float(np.min(min_collision_clearance)),
        "time_of_min_clearance": float(values(records, "time")[int(np.argmin(min_collision_clearance))]),
    }


def collision_windows(records: list[dict[str, str]]) -> list[tuple[float, float]]:
    times = values(records, "time")
    collision = flags(records, "collision") > 0
    if not np.any(collision):
        return []
    indices = np.flatnonzero(collision)
    windows = []
    start = indices[0]
    previous = indices[0]
    for index in indices[1:]:
        if index == previous + 1:
            previous = index
            continue
        windows.append((float(times[start]), float(times[previous])))
        start = index
        previous = index
    windows.append((float(times[start]), float(times[previous])))
    return windows


def plot_trajectory(records_by_policy: dict[str, list[dict[str, str]]], obstacles: list[dict[str, object]]) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / f"mixed120k_14c_seed_{SEED}_trajectory.png"
    figure, axis = plt.subplots(figsize=(10.5, 6.5))
    baseline_records = next(iter(records_by_policy.values()))

    axis.plot(
        values(baseline_records, "reference_x"),
        values(baseline_records, "reference_y"),
        color="black",
        linestyle=":",
        linewidth=2.0,
        label="reference",
    )
    for policy in POLICIES:
        records = records_by_policy[policy["label"]]
        axis.plot(
            values(records, "state_x"),
            values(records, "state_y"),
            color=policy["color"],
            linestyle=policy["linestyle"],
            linewidth=2.2,
            label=policy["label"],
        )
        collision = flags(records, "collision") > 0
        if np.any(collision):
            axis.scatter(
                values(records, "state_x")[collision],
                values(records, "state_y")[collision],
                color="#d62728",
                marker="x",
                s=45,
                linewidths=1.4,
                alpha=0.85,
                label=f"{policy['label']} collision samples",
            )
        stopped = flags(records, "stopped") > 0
        if np.any(stopped):
            axis.scatter(
                values(records, "state_x")[stopped],
                values(records, "state_y")[stopped],
                color=policy["color"],
                s=10,
                alpha=0.18,
                label=f"{policy['label']} stopped samples",
            )

    add_obstacles(axis, obstacles, baseline_records)
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("x [m]")
    axis.set_ylabel("y [m]")
    axis.set_title(f"Failure Seed {SEED}: Two Dynamic Obstacles")
    axis.set_xlim(4.0, 10.5)
    axis.set_ylim(-1.8, 2.2)
    axis.grid(True, alpha=0.3)
    axis.legend(fontsize=8, loc="best")
    figure.tight_layout()
    figure.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(figure)
    return output_path


def add_obstacles(axis, obstacles: list[dict[str, object]], records: list[dict[str, str]]) -> None:
    times = values(records, "time")
    start_time = float(np.min(times))
    end_time = float(np.max(times))
    colors = ["#d62728", "#9467bd"]
    for index, obstacle in enumerate(obstacles):
        color = colors[index % len(colors)]
        x0 = float(obstacle["x"])
        y0 = float(obstacle["y"])
        velocity_x = float(obstacle.get("velocity_x") or 0.0)
        velocity_y = float(obstacle.get("velocity_y") or 0.0)
        x_start = x0 + velocity_x * start_time
        y_start = y0 + velocity_y * start_time
        x_end = x0 + velocity_x * end_time
        y_end = y0 + velocity_y * end_time
        target_x = float(obstacle.get("target_x", x0))
        target_y = float(obstacle.get("target_y", y0))
        radius = float(obstacle.get("radius", 0.35))
        safety_radius = float(obstacle.get("safety_radius", radius + 0.45))

        axis.plot(
            [x_start, x_end],
            [y_start, y_end],
            color=color,
            linestyle="--",
            linewidth=1.6,
            alpha=0.8,
            label=f"{obstacle.get('name', f'obstacle {index + 1}')} path",
        )
        axis.add_patch(Circle((target_x, target_y), safety_radius, color=color, fill=False, linestyle="--", alpha=0.6))
        axis.add_patch(Circle((x_start, y_start), radius, color=color, alpha=0.20))
        axis.scatter([target_x], [target_y], color=color, s=35, zorder=5)
        if "t_cross" in obstacle:
            axis.annotate(
                f"t={float(obstacle['t_cross']):.1f}s",
                xy=(target_x, target_y),
                xytext=(8, 8),
                textcoords="offset points",
                fontsize=8,
                color=color,
            )


def plot_time_series(records_by_policy: dict[str, list[dict[str, str]]], obstacles: list[dict[str, object]]) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / f"mixed120k_14c_seed_{SEED}_timeseries.png"
    figure, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)

    mixed_records = records_by_policy["Mixed120k SAC + CBF"]
    for axis in axes:
        add_obstacle_time_markers(axis, obstacles)
        for start, end in collision_windows(mixed_records):
            axis.axvspan(start, end, color="#d62728", alpha=0.12)

    for policy in POLICIES:
        records = records_by_policy[policy["label"]]
        times = values(records, "time")
        axes[0].plot(times, values(records, "tracking_error"), color=policy["color"], linestyle=policy["linestyle"], linewidth=2.0, label=policy["label"])
        axes[1].plot(times, values(records, "min_collision_clearance"), color=policy["color"], linestyle=policy["linestyle"], linewidth=2.0)
        axes[2].plot(times, values(records, "cbf_intervention_norm"), color=policy["color"], linestyle=policy["linestyle"], linewidth=2.0)
        axes[3].plot(times, values(records, "control_v"), color=policy["color"], linestyle=policy["linestyle"], linewidth=2.0)

    axes[1].axhline(0.0, color="black", linestyle=":", linewidth=1.1, label="collision boundary")
    axes[3].axhline(0.05, color="black", linestyle=":", linewidth=1.0, label="stop threshold")
    axes[0].set_ylabel("tracking error [m]")
    axes[1].set_ylabel("collision clearance [m]")
    axes[2].set_ylabel("CBF intervention")
    axes[3].set_ylabel("safe speed [m/s]")
    axes[3].set_xlabel("time [s]")
    axes[0].set_title(f"Failure Seed {SEED}: CBF Burden and Collision Window")
    axes[0].legend(loc="best")
    axes[1].legend(loc="best")
    axes[3].legend(loc="best")
    for axis in axes:
        axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(figure)
    return output_path


def add_obstacle_time_markers(axis, obstacles: list[dict[str, object]]) -> None:
    colors = ["#d62728", "#9467bd"]
    for index, obstacle in enumerate(obstacles):
        if "t_cross" not in obstacle:
            continue
        axis.axvline(
            float(obstacle["t_cross"]),
            color=colors[index % len(colors)],
            linestyle=":",
            linewidth=1.2,
            alpha=0.75,
            label=f"{obstacle.get('name', f'obstacle {index + 1}')} crossing",
        )


def plot_residual_zoom(records_by_policy: dict[str, list[dict[str, str]]], obstacles: list[dict[str, object]]) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / f"mixed120k_14c_seed_{SEED}_residual_zoom.png"
    records = records_by_policy["Mixed120k SAC + CBF"]
    times = values(records, "time")
    collision_times = [time for window in collision_windows(records) for time in window]
    center_time = float(np.mean(collision_times)) if collision_times else float(obstacles[0].get("t_cross", 10.0))
    time_min = center_time - 3.0
    time_max = center_time + 3.0

    figure, axes = plt.subplots(4, 1, figsize=(12, 9), sharex=True)
    for axis in axes:
        add_obstacle_time_markers(axis, obstacles)
        for start, end in collision_windows(records):
            axis.axvspan(start, end, color="#d62728", alpha=0.12)

    residual_v = rolling_mean(values(records, "residual_v"))
    residual_omega = rolling_mean(values(records, "residual_omega"))
    residual_magnitude = rolling_mean(np.abs(values(records, "residual_v")) + np.abs(values(records, "residual_omega")))

    axes[0].plot(times, residual_magnitude, color="#2ca02c", linewidth=2.0)
    axes[1].plot(times, residual_v, color="#2ca02c", linewidth=2.0)
    axes[2].plot(times, residual_omega, color="#2ca02c", linewidth=2.0)
    axes[3].step(times, values(records, "cbf_active"), color="#4c566a", where="post", linewidth=1.8, label="CBF active")
    axes[3].step(times, flags(records, "collision"), color="#d62728", where="post", linewidth=1.8, label="collision")

    axes[1].axhline(0.0, color="black", linewidth=0.8, alpha=0.4)
    axes[2].axhline(0.0, color="black", linewidth=0.8, alpha=0.4)
    axes[0].set_ylabel("|residual|")
    axes[1].set_ylabel("residual v")
    axes[2].set_ylabel("residual omega")
    axes[3].set_ylabel("binary flags")
    axes[3].set_xlabel("time [s]")
    axes[3].set_xlim(time_min, time_max)
    axes[0].set_title(f"Mixed120k Residual Behavior Near Collision Seed {SEED}")
    axes[3].legend(loc="best")
    for axis in axes:
        axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(figure)
    return output_path


def save_summary(records_by_policy: dict[str, list[dict[str, str]]], obstacles: list[dict[str, object]], plot_paths: list[Path]) -> Path:
    DOC_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Mixed120k Failure Seed Analysis",
        "",
        f"Scenario: 14C two dynamic hazards, seed `{SEED}`.",
        "",
        "| Policy | RMSE | Safety Violations | Collisions | Stop Steps | CBF Active Steps | Min Collision Clearance | Time of Min Clearance |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for policy in POLICIES:
        summary = metric_summary(records_by_policy[policy["label"]])
        lines.append(
            f"| {policy['label']} | "
            f"{summary['rmse']:.3f} | "
            f"{summary['safety_violation_count']} | "
            f"{summary['collision_count']} | "
            f"{summary['stop_count']} | "
            f"{summary['cbf_active_count']} | "
            f"{summary['min_collision_clearance']:.3f} | "
            f"{summary['time_of_min_clearance']:.2f}s |"
        )
    lines.extend(["", "## Obstacle Timing", "", "| Obstacle | t_cross | target_x | target_y | velocity_y |", "| --- | ---: | ---: | ---: | ---: |"])
    for obstacle in obstacles:
        lines.append(
            f"| {obstacle.get('name', 'obstacle')} | "
            f"{float(obstacle.get('t_cross', 0.0)):.2f} | "
            f"{float(obstacle.get('target_x', obstacle['x'])):.2f} | "
            f"{float(obstacle.get('target_y', obstacle['y'])):.2f} | "
            f"{float(obstacle.get('velocity_y', 0.0)):.3f} |"
        )
    lines.extend(["", "## Figures", "", "| Figure | Path |", "| --- | --- |"])
    for path in plot_paths:
        lines.append(f"| {path.stem} | `{path}` |")
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Seed 31 is a genuinely hard overlapping-hazard case: both MPC+CBF and Mixed120k+CBF collide, so this is not only an RL failure.",
            "- Mixed120k reduces stop count and RMSE relative to MPC+CBF in this seed, but it still enters the collision boundary when the two obstacle constraints overlap.",
            "- This supports the limitation claim that the current nearest-obstacle residual observation and lookahead CBF are not sufficient for all concurrent dynamic hazards.",
        ]
    )
    DOC_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return DOC_PATH


def main() -> None:
    records_by_policy = load_records()
    obstacles = reconstruct_obstacles()
    plot_paths = [
        plot_trajectory(records_by_policy, obstacles),
        plot_time_series(records_by_policy, obstacles),
        plot_residual_zoom(records_by_policy, obstacles),
    ]
    summary_path = save_summary(records_by_policy, obstacles, plot_paths)
    print(f"Saved failure analysis figures to {OUTPUT_DIR}")
    print(f"Saved summary to {summary_path}")


if __name__ == "__main__":
    main()
