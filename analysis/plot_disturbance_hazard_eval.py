from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


LEVEL_ORDER = ["nominal", "medium", "high"]
METHOD_STYLES = {
    "mpc_cbf": {"label": "MPC + CBF", "color": "#4c566a", "marker": "o"},
    "scratch_sac_cbf": {"label": "Scratch SAC + CBF", "color": "#2ca02c", "marker": "s"},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot disturbance + hazard robustness results.")
    parser.add_argument("--scenario-name", default="disturbance_hazard_eval")
    parser.add_argument("--summary-path", type=Path, default=None)
    return parser.parse_args()


def plot_results(scenario_name: str, summary_path: Path) -> Path:
    rows = read_rows(summary_path)
    output_dir = PROJECT_ROOT / "results" / "plots" / "disturbance_hazard"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{scenario_name}.png"

    figure, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    metric_specs = [
        ("rmse_mean", "RMSE [m]", axes[0, 0]),
        ("stop_count_mean", "Mean stop steps", axes[0, 1]),
        ("cbf_active_rate_mean", "CBF active rate [%]", axes[1, 0]),
    ]

    x_positions = np.arange(len(LEVEL_ORDER), dtype=float)
    for method_key in sorted({row["method_key"] for row in rows}):
        method_rows = rows_for_method(rows, method_key)
        style = METHOD_STYLES.get(method_key, {"label": method_key, "color": "#1f77b4", "marker": "o"})
        for field, _, axis in metric_specs:
            axis.plot(
                x_positions,
                [metric_value(row, field) for row in method_rows],
                color=style["color"],
                marker=style["marker"],
                linewidth=2.0,
                label=style["label"],
            )
        axes[1, 1].plot(
            x_positions,
            [float(row["unsafe_seed_count"]) for row in method_rows],
            color=style["color"],
            marker=style["marker"],
            linewidth=2.0,
            label=f"{style['label']} unsafe",
        )
        axes[1, 1].plot(
            x_positions,
            [float(row["collision_seed_count"]) for row in method_rows],
            color=style["color"],
            marker=style["marker"],
            linestyle="--",
            linewidth=1.8,
            label=f"{style['label']} collision",
        )

    for _, ylabel, axis in metric_specs:
        axis.set_ylabel(ylabel)
        axis.grid(True, alpha=0.3)
        axis.legend(loc="best")
    axes[1, 1].set_ylabel("Unsafe / collision seeds")
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend(loc="best", fontsize=8)

    for axis in axes.flat:
        axis.set_xticks(x_positions)
        axis.set_xticklabels([level.title() for level in LEVEL_ORDER])
    axes[1, 0].set_xlabel("disturbance level")
    axes[1, 1].set_xlabel("disturbance level")
    seed_counts = sorted({int(row["seed_count"]) for row in rows})
    seed_label = f"{seed_counts[0]} seeds" if len(seed_counts) == 1 else "multi-seed"
    figure.suptitle(f"Hazard Robustness Under Disturbances ({seed_label})")
    figure.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    figure.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(figure)
    update_markdown(scenario_name, output_path)
    return output_path


def rows_for_method(rows: list[dict], method_key: str) -> list[dict]:
    method_rows = [row for row in rows if row["method_key"] == method_key]
    by_level = {row["level_key"]: row for row in method_rows}
    return [by_level[level] for level in LEVEL_ORDER if level in by_level]


def metric_value(row: dict, field: str) -> float:
    value = float(row[field])
    if field == "cbf_active_rate_mean":
        return 100.0 * value
    return value


def update_markdown(scenario_name: str, plot_path: Path) -> None:
    doc_path = PROJECT_ROOT / "docs" / f"{scenario_name}.md"
    if not doc_path.exists():
        return
    text = doc_path.read_text(encoding="utf-8")
    plot_line = f"Plot: `{plot_path}`"
    if "Plot: `" in text:
        lines = [plot_line if line.startswith("Plot: `") else line for line in text.splitlines()]
        doc_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return
    doc_path.write_text(text.rstrip() + "\n\n" + plot_line + "\n", encoding="utf-8")


def read_rows(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8") as file_handle:
        return list(csv.DictReader(file_handle))


def main() -> None:
    args = parse_args()
    summary_path = args.summary_path or (
        PROJECT_ROOT / "results" / "tables" / f"{args.scenario_name}_summary.csv"
    )
    output_path = plot_results(args.scenario_name, summary_path)
    print(f"Saved disturbance robustness plot to {output_path}")


if __name__ == "__main__":
    main()
