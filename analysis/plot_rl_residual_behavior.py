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


SEED = 13
OUTPUT_DIR = PROJECT_ROOT / "results" / "plots" / "rl_behavior"
DOC_PATH = PROJECT_ROOT / "docs" / "rl_residual_behavior_figures.md"
ARROW_GAIN = 6.0
ROLLING_WINDOW = 10
RESIDUAL_ZOOM_PADDING = 3.0
ZOOM_XLIM = (4.5, 11.5)
ZOOM_YLIM = (-1.45, 2.35)

POLICIES = [
    {
        "label": "MPC + CBF",
        "folder": "hazard_eval",
        "log_key": "mpc_cbf",
        "color": "#4c566a",
        "linestyle": "--",
        "has_residual": False,
    },
    {
        "label": "Old SAC + CBF",
        "folder": "hazard_eval",
        "log_key": "residual_sac_cbf",
        "color": "#d62728",
        "linestyle": "-",
        "has_residual": True,
    },
    {
        "label": "Fine-tuned SAC + CBF",
        "folder": "hazard_eval_ft30k",
        "log_key": "residual_sac_cbf",
        "color": "#1f77b4",
        "linestyle": "-",
        "has_residual": True,
    },
    {
        "label": "Scratch SAC + CBF",
        "folder": "hazard_eval_scratch50k",
        "log_key": "residual_sac_cbf",
        "color": "#2ca02c",
        "linestyle": "-",
        "has_residual": True,
    },
]


def read_records(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8") as file_handle:
        return list(csv.DictReader(file_handle))


def load_policy_records() -> dict[str, list[dict]]:
    records_by_policy = {}
    for policy in POLICIES:
        path = (
            PROJECT_ROOT
            / "results"
            / "logs"
            / policy["folder"]
            / f"{policy['log_key']}_seed_{SEED}.csv"
        )
        records_by_policy[policy["label"]] = read_records(path)
    return records_by_policy


def reconstruct_obstacle() -> dict:
    env = ResidualMPCEnv.from_config_files(
        residual_config_path=PROJECT_ROOT / "configs" / "residual_rl_hazard_eval.yaml",
        cbf_config_path=PROJECT_ROOT / "configs" / "cbf_lookahead_dynamic.yaml",
        apply_cbf=True,
        enable_randomization=True,
        terminate_on_collision=False,
    )
    _, reset_info = env.reset(seed=SEED)
    plot_config = env.cbf_filter.obstacle_plot_configs()[0]
    randomization = reset_info["randomization"]["obstacles"][0]
    env.close()
    return {**plot_config, **randomization}


def metric_summary(records: list[dict]) -> dict[str, float | int]:
    tracking_error = np.array([float(record["tracking_error"]) for record in records], dtype=float)
    return {
        "rmse": float(np.sqrt(np.mean(tracking_error**2))),
        "cbf_active_count": int(sum(int(record["cbf_active"]) for record in records)),
        "stop_count": int(sum(int(record["stopped"]) for record in records)),
        "collision_count": int(sum(int(record["collision"]) for record in records)),
        "mean_abs_residual": float(
            np.mean(
                [
                    abs(float(record["residual_v"])) + abs(float(record["residual_omega"]))
                    for record in records
                ]
            )
        ),
    }


def time_values(records: list[dict]) -> np.ndarray:
    return np.array([float(record["time"]) for record in records], dtype=float)


def values(records: list[dict], field: str) -> np.ndarray:
    return np.array([float(record[field]) for record in records], dtype=float)


def rolling_mean(series: np.ndarray, window: int = ROLLING_WINDOW) -> np.ndarray:
    if window <= 1 or len(series) < window:
        return series
    kernel = np.ones(window, dtype=float) / float(window)
    return np.convolve(series, kernel, mode="same")


def hazard_window(obstacle: dict) -> tuple[float, float, float]:
    t_cross = float(obstacle.get("t_cross", 10.0))
    return t_cross - 1.2, t_cross + 1.2, t_cross


def shade_hazard(axis, obstacle: dict) -> None:
    start, end, t_cross = hazard_window(obstacle)
    axis.axvspan(start, end, color="#d62728", alpha=0.08, label="hazard window")
    axis.axvline(t_cross, color="#d62728", linestyle=":", linewidth=1.2, alpha=0.75)


def plot_residual_actions(records_by_policy: dict[str, list[dict]], obstacle: dict) -> Path:
    output_path = OUTPUT_DIR / f"residual_actions_14a_seed_{SEED}.png"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    _, _, t_cross = hazard_window(obstacle)
    figure, axes = plt.subplots(3, 1, figsize=(12, 8.5), sharex=True)
    for axis in axes:
        shade_hazard(axis, obstacle)

    for policy in POLICIES:
        if not policy["has_residual"]:
            continue
        records = records_by_policy[policy["label"]]
        times = time_values(records)
        residual_v = values(records, "residual_v")
        residual_omega = values(records, "residual_omega")
        residual_magnitude = np.abs(residual_v) + np.abs(residual_omega)
        smoothed_v = rolling_mean(residual_v)
        smoothed_omega = rolling_mean(residual_omega)
        smoothed_magnitude = rolling_mean(residual_magnitude)

        axes[0].plot(
            times,
            residual_magnitude,
            color=policy["color"],
            linewidth=0.8,
            alpha=0.18,
        )
        axes[0].plot(
            times,
            smoothed_magnitude,
            color=policy["color"],
            linestyle=policy["linestyle"],
            linewidth=2.2,
            label=policy["label"],
        )
        axes[1].plot(
            times,
            smoothed_v,
            color=policy["color"],
            linestyle=policy["linestyle"],
            linewidth=2.0,
            label=policy["label"],
        )
        axes[2].plot(
            times,
            smoothed_omega,
            color=policy["color"],
            linestyle=policy["linestyle"],
            linewidth=2.0,
            label=policy["label"],
        )
        add_stop_time_marker(axes, records, policy["color"], policy["label"], t_cross)

    axes[1].axhline(0.0, color="black", linewidth=0.8, alpha=0.4)
    axes[2].axhline(0.0, color="black", linewidth=0.8, alpha=0.4)
    axes[0].set_ylabel("|residual v| + |residual omega|")
    axes[1].set_ylabel("smoothed residual v [m/s]")
    axes[2].set_ylabel("smoothed residual omega [rad/s]")
    axes[2].set_xlabel("time [s]")
    axes[2].set_xlim(t_cross - RESIDUAL_ZOOM_PADDING, t_cross + RESIDUAL_ZOOM_PADDING)
    axes[0].set_title(f"Residual SAC Action Around the Hazard (rolling mean, window={ROLLING_WINDOW} steps)")
    for axis in axes:
        axis.grid(True, alpha=0.3)
    axes[0].legend(loc="best")
    figure.tight_layout()
    figure.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(figure)
    return output_path


def add_stop_time_marker(axes, records: list[dict], color: str, label: str, t_cross: float) -> None:
    stopped = values(records, "stopped") > 0.5
    if not np.any(stopped):
        return

    times = time_values(records)
    first_stop_time = float(times[int(np.flatnonzero(stopped)[0])])
    if not (t_cross - RESIDUAL_ZOOM_PADDING <= first_stop_time <= t_cross + RESIDUAL_ZOOM_PADDING):
        return

    for axis in axes:
        axis.axvline(first_stop_time, color=color, linestyle="--", linewidth=1.0, alpha=0.28)
    axes[0].annotate(
        f"{label} stop",
        xy=(first_stop_time, axes[0].get_ylim()[1]),
        xytext=(5, -12),
        textcoords="offset points",
        fontsize=8,
        color=color,
        rotation=90,
        va="top",
    )


def plot_cbf_intervention(records_by_policy: dict[str, list[dict]], obstacle: dict) -> Path:
    output_path = OUTPUT_DIR / f"cbf_intervention_14a_seed_{SEED}.png"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    figure, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    for axis in axes:
        shade_hazard(axis, obstacle)

    for policy in POLICIES:
        records = records_by_policy[policy["label"]]
        times = time_values(records)
        axes[0].plot(
            times,
            values(records, "cbf_intervention_norm"),
            color=policy["color"],
            linestyle=policy["linestyle"],
            linewidth=2.0,
            label=policy["label"],
        )
        axes[1].step(
            times,
            values(records, "cbf_active"),
            color=policy["color"],
            linestyle=policy["linestyle"],
            linewidth=1.8,
            where="post",
        )
        axes[2].plot(
            times,
            values(records, "control_v"),
            color=policy["color"],
            linestyle=policy["linestyle"],
            linewidth=2.0,
        )

    axes[2].axhline(0.05, color="black", linestyle=":", linewidth=1.0, alpha=0.65, label="stop threshold")
    axes[0].set_ylabel("||u_safe - u_nom||")
    axes[1].set_ylabel("CBF active")
    axes[2].set_ylabel("safe v [m/s]")
    axes[2].set_xlabel("time [s]")
    axes[0].set_title("CBF Intervention and Stop Behavior")
    axes[0].legend(loc="best")
    axes[2].legend(loc="best")
    for axis in axes:
        axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(figure)
    return output_path


def plot_trajectory_residual_arrows(records_by_policy: dict[str, list[dict]], obstacle: dict) -> Path:
    output_path = OUTPUT_DIR / f"trajectory_residual_arrows_14a_seed_{SEED}.png"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    residual_policies = [policy for policy in POLICIES if policy["has_residual"]]
    figure, axes = plt.subplots(1, len(residual_policies), figsize=(17, 5.5), sharex=True, sharey=True)
    baseline_records = records_by_policy["MPC + CBF"]

    for axis, policy in zip(axes, residual_policies):
        records = records_by_policy[policy["label"]]
        add_reference_and_obstacle(axis, baseline_records, obstacle)
        axis.plot(
            values(baseline_records, "state_x"),
            values(baseline_records, "state_y"),
            color="#4c566a",
            linestyle="--",
            linewidth=1.4,
            alpha=0.7,
            label="MPC + CBF path",
        )
        axis.plot(
            values(records, "state_x"),
            values(records, "state_y"),
            color=policy["color"],
            linewidth=2.0,
            label=policy["label"],
        )
        add_residual_arrows(axis, records, obstacle, policy["color"])
        add_stop_markers(axis, records, policy["color"])
        axis.set_aspect("equal", adjustable="box")
        axis.set_title(policy["label"])
        axis.set_xlabel("x [m]")
        axis.set_xlim(*ZOOM_XLIM)
        axis.set_ylim(*ZOOM_YLIM)
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=8, loc="best")

    axes[0].set_ylabel("y [m]")
    figure.suptitle("Residual Motion Arrows Near the Dynamic Hazard")
    figure.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    figure.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(figure)
    return output_path


def add_reference_and_obstacle(axis, records: list[dict], obstacle: dict) -> None:
    axis.plot(
        values(records, "reference_x"),
        values(records, "reference_y"),
        color="black",
        linestyle=":",
        linewidth=1.8,
        label="reference",
    )
    times = time_values(records)
    t_start = float(np.min(times))
    t_end = float(np.max(times))
    velocity_x = float(obstacle.get("velocity_x") or 0.0)
    velocity_y = float(obstacle.get("velocity_y") or 0.0)
    x0 = float(obstacle["x"]) + velocity_x * t_start
    y0 = float(obstacle["y"]) + velocity_y * t_start
    x1 = float(obstacle["x"]) + velocity_x * t_end
    y1 = float(obstacle["y"]) + velocity_y * t_end
    target_x = float(obstacle.get("target_x", float(obstacle["x"])))
    target_y = float(obstacle.get("target_y", float(obstacle["y"])))
    safety_radius = float(obstacle.get("safety_radius", obstacle["radius"]))

    axis.plot([x0, x1], [y0, y1], color="#d62728", linestyle="--", linewidth=1.5, alpha=0.75)
    axis.axvline(target_x, color="#d62728", linestyle=":", linewidth=1.0, alpha=0.45)
    axis.add_patch(Circle((x0, y0), float(obstacle["radius"]), color="#d62728", alpha=0.20))
    axis.add_patch(Circle((target_x, target_y), safety_radius, color="#d62728", fill=False, linestyle="--", alpha=0.65))
    axis.scatter([target_x], [target_y], color="#d62728", marker="o", s=30, alpha=0.8, label="hazard crossing")


def add_residual_arrows(axis, records: list[dict], obstacle: dict, color: str) -> None:
    _, _, t_cross = hazard_window(obstacle)
    pre_cross_indices = [
        index
        for index, record in enumerate(records)
        if t_cross - 3.0 <= float(record["time"]) < t_cross - 0.25
    ]
    near_cross_indices = [
        index
        for index, record in enumerate(records)
        if t_cross - 0.25 <= float(record["time"]) <= t_cross + 1.25
    ]
    add_arrow_subset(
        axis=axis,
        records=records,
        selected_indices=pre_cross_indices[::6],
        color=color,
        alpha=0.95,
        label="pre-cross residual",
        width=0.008,
    )
    add_arrow_subset(
        axis=axis,
        records=records,
        selected_indices=near_cross_indices[::6],
        color="#f2a900",
        alpha=0.65,
        label="near/post-cross residual",
        width=0.006,
    )


def add_arrow_subset(
    axis,
    records: list[dict],
    selected_indices: list[int],
    color: str,
    alpha: float,
    label: str,
    width: float,
) -> None:
    if not selected_indices:
        return

    x_values = []
    y_values = []
    u_values = []
    v_values = []
    for index in selected_indices:
        record = records[index]
        yaw = float(record["state_yaw"])
        heading = np.array([np.cos(yaw), np.sin(yaw)], dtype=float)
        left = np.array([-np.sin(yaw), np.cos(yaw)], dtype=float)
        residual_v = float(record["residual_v"])
        residual_omega = float(record["residual_omega"])
        residual_vector = ARROW_GAIN * (residual_v * heading + 0.35 * residual_omega * left)
        x_values.append(float(record["state_x"]))
        y_values.append(float(record["state_y"]))
        u_values.append(float(residual_vector[0]))
        v_values.append(float(residual_vector[1]))

    axis.quiver(
        x_values,
        y_values,
        u_values,
        v_values,
        angles="xy",
        scale_units="xy",
        scale=0.7,
        color=color,
        width=width,
        alpha=alpha,
        label=label,
    )


def add_stop_markers(axis, records: list[dict], color: str) -> None:
    stopped = values(records, "stopped") > 0.5
    x_values = values(records, "state_x")
    y_values = values(records, "state_y")

    if np.any(stopped):
        axis.scatter(
            x_values[stopped],
            y_values[stopped],
            color="black",
            s=14,
            alpha=0.18,
            label="stopped samples",
            zorder=4,
        )
        first_stop = int(np.flatnonzero(stopped)[0])
        axis.scatter(
            [x_values[first_stop]],
            [y_values[first_stop]],
            color="black",
            marker="X",
            s=90,
            label="stop begins",
            zorder=6,
        )
        axis.annotate(
            "stop",
            xy=(x_values[first_stop], y_values[first_stop]),
            xytext=(8, 12),
            textcoords="offset points",
            fontsize=8,
            color="black",
            arrowprops={"arrowstyle": "->", "color": "black", "linewidth": 0.8},
        )

    axis.scatter(
        [x_values[-1]],
        [y_values[-1]],
        facecolors="white",
        edgecolors=color,
        marker="s",
        s=55,
        linewidths=1.4,
        label="final state",
        zorder=5,
    )


def save_summary(plot_paths: list[Path], records_by_policy: dict[str, list[dict]]) -> Path:
    DOC_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# RL Residual Behavior Figures",
        "",
        f"Representative scenario: 14A single dynamic hazard, seed {SEED}.",
        "",
        "| Policy | RMSE | CBF Active Steps | Stop Steps | Collisions | Mean |u_res| |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for policy in POLICIES:
        summary = metric_summary(records_by_policy[policy["label"]])
        lines.append(
            f"| {policy['label']} | "
            f"{summary['rmse']:.3f} | "
            f"{summary['cbf_active_count']} | "
            f"{summary['stop_count']} | "
            f"{summary['collision_count']} | "
            f"{summary['mean_abs_residual']:.3f} |"
        )
    lines.extend(["", "| Figure | Path |", "| --- | --- |"])
    for path in plot_paths:
        lines.append(f"| {path.stem} | `{path}` |")
    lines.extend(
        [
            "",
            "Suggested captions:",
            "",
            "- Figure 1: Residual SAC commands are shown with a 10-step rolling mean around the dynamic-hazard crossing. The scratch policy's residual magnitude decreases inside the hazard window because it has already repositioned before the most constrained interval, while the old and fine-tuned policies are stop-limited by the CBF.",
            "- Figure 2: CBF intervention, active status, and safe speed show that the scratch policy passes the hazard with only a short CBF correction, whereas MPC+CBF and older residual policies are forced into near-stop behavior.",
            "- Figure 3: Residual direction arrows show the learned residual action in the hazard region; the scratch policy changes the vehicle trajectory before the crossing, reducing later CBF intervention.",
            "",
            "Interpretation:",
            "",
            "- The residual policy changes the MPC command before the CBF layer acts; it is not the hard-safety mechanism.",
            "- The residual-action panel uses a 10-step rolling mean and zooms to the hazard crossing +/- 3 seconds to reduce policy-noise clutter.",
            "- In this representative seed, scratch hazard training keeps the CBF mostly inactive and avoids stop-heavy behavior.",
            "- Old and fine-tuned policies still require long CBF intervention/near-stop periods in this seed, showing the distribution-shift effect.",
            "- The trajectory panel zooms into the hazard region, scales residual arrows by 6x, and marks stopped samples so stopped policies do not look like truncated trajectories.",
            "- Solid policy-colored arrows show pre-crossing residual actions; orange arrows show near/post-crossing residual actions.",
        ]
    )
    DOC_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return DOC_PATH


def main() -> None:
    records_by_policy = load_policy_records()
    obstacle = reconstruct_obstacle()
    plot_paths = [
        plot_residual_actions(records_by_policy, obstacle),
        plot_cbf_intervention(records_by_policy, obstacle),
        plot_trajectory_residual_arrows(records_by_policy, obstacle),
    ]
    summary_path = save_summary(plot_paths, records_by_policy)
    print(f"Saved {len(plot_paths)} RL behavior figures to {OUTPUT_DIR}")
    print(f"Saved summary to {summary_path}")


if __name__ == "__main__":
    main()
