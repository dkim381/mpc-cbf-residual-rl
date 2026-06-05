from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle


def plot_tracking_results(
    records: list[dict],
    output_path: str | Path,
    title: str,
    obstacles: list[dict] | None = None,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    state_x = [float(record["state_x"]) for record in records]
    state_y = [float(record["state_y"]) for record in records]
    reference_x = [float(record["reference_x"]) for record in records]
    reference_y = [float(record["reference_y"]) for record in records]
    time_values = [float(record["time"]) for record in records]
    tracking_error = [float(record["tracking_error"]) for record in records]

    figure, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(reference_x, reference_y, "k--", linewidth=2.0, label="reference")
    axes[0].plot(state_x, state_y, color="#1f77b4", linewidth=2.0, label="actual")
    if obstacles:
        for obstacle in obstacles:
            obstacle_x = float(obstacle["x"])
            obstacle_y = float(obstacle["y"])
            velocity_x = float(obstacle.get("velocity_x") or 0.0)
            velocity_y = float(obstacle.get("velocity_y") or 0.0)
            is_dynamic = abs(velocity_x) > 1.0e-9 or abs(velocity_y) > 1.0e-9
            obstacle_circle = Circle(
                (obstacle_x, obstacle_y),
                float(obstacle["radius"]),
                color="#d62728",
                alpha=0.35,
                label="obstacle start" if is_dynamic else "obstacle",
            )
            safety_circle = Circle(
                (obstacle_x, obstacle_y),
                float(obstacle.get("safety_radius", obstacle["radius"])),
                color="#d62728",
                fill=False,
                linestyle="--",
                linewidth=1.5,
                alpha=0.8,
                label="safety radius",
            )
            axes[0].add_patch(obstacle_circle)
            axes[0].add_patch(safety_circle)
            if "cbf_radius" in obstacle:
                cbf_circle = Circle(
                    (obstacle_x, obstacle_y),
                    float(obstacle["cbf_radius"]),
                    color="#ff7f0e",
                    fill=False,
                    linestyle=":",
                    linewidth=1.5,
                    alpha=0.8,
                    label="CBF buffer",
                )
                axes[0].add_patch(cbf_circle)
            if obstacle.get("detection_range") is not None:
                detection_circle = Circle(
                    (obstacle_x, obstacle_y),
                    float(obstacle["detection_range"]),
                    color="#9467bd",
                    fill=False,
                    linestyle="-.",
                    linewidth=1.2,
                    alpha=0.55,
                    label="detection range",
                )
                axes[0].add_patch(detection_circle)
            if is_dynamic and time_values:
                start_time = min(time_values)
                end_time = max(time_values)
                start_x = obstacle_x + velocity_x * start_time
                start_y = obstacle_y + velocity_y * start_time
                end_x = obstacle_x + velocity_x * end_time
                end_y = obstacle_y + velocity_y * end_time
                axes[0].plot(
                    [start_x, end_x],
                    [start_y, end_y],
                    color="#d62728",
                    linestyle=":",
                    linewidth=2.0,
                    label="obstacle motion",
                )
                end_circle = Circle(
                    (end_x, end_y),
                    float(obstacle["radius"]),
                    color="#d62728",
                    fill=False,
                    linestyle="-",
                    linewidth=1.5,
                    alpha=0.8,
                    label="obstacle end",
                )
                axes[0].add_patch(end_circle)
    axes[0].set_aspect("equal", adjustable="box")
    axes[0].set_xlabel("x [m]")
    axes[0].set_ylabel("y [m]")
    axes[0].set_title("Trajectory")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(time_values, tracking_error, color="#d62728", linewidth=2.0)
    axes[1].set_xlabel("time [s]")
    axes[1].set_ylabel("position error [m]")
    axes[1].set_title("Tracking Error")
    axes[1].grid(True, alpha=0.3)

    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)

    return output_path
