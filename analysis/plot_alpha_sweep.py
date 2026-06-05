from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


SCENARIO_STYLES = {
    "14A": {"label": "14A single dynamic", "color": "#2ca02c", "marker": "o"},
    "14C": {"label": "14C two dynamic", "color": "#d62728", "marker": "s"},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot residual alpha sweep results.")
    parser.add_argument("--policy", default="scratch50k")
    parser.add_argument(
        "--summary-path",
        type=Path,
        default=None,
    )
    return parser.parse_args()


def plot_alpha_sweep(policy: str, summary_path: Path) -> Path:
    rows = read_rows(summary_path)
    output_dir = PROJECT_ROOT / "results" / "plots" / "alpha_sweep"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"alpha_sweep_{policy}.png"

    figure, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    metric_specs = [
        ("rmse_mean", "RMSE [m]", axes[0, 0]),
        ("stop_count_mean", "Mean stop steps", axes[0, 1]),
        ("cbf_active_rate_mean", "CBF active rate [%]", axes[1, 0]),
    ]

    for scenario_key in sorted({row["scenario_key"] for row in rows}):
        scenario_rows = sorted(
            [row for row in rows if row["scenario_key"] == scenario_key],
            key=lambda row: float(row["alpha"]),
        )
        style = SCENARIO_STYLES.get(
            scenario_key,
            {"label": scenario_key, "color": "#4c566a", "marker": "o"},
        )
        alphas = [float(row["alpha"]) for row in scenario_rows]
        for field, _, axis in metric_specs:
            values = [extract_metric(row, field) for row in scenario_rows]
            axis.plot(
                alphas,
                values,
                color=style["color"],
                marker=style["marker"],
                linewidth=2.0,
                label=style["label"],
            )
        axes[1, 1].plot(
            alphas,
            [float(row["unsafe_seed_count"]) for row in scenario_rows],
            color=style["color"],
            marker=style["marker"],
            linewidth=2.0,
            label=f"{style['label']} unsafe",
        )
        axes[1, 1].plot(
            alphas,
            [float(row["collision_seed_count"]) for row in scenario_rows],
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
    axes[1, 1].set_ylim(-0.1, 5.1)
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend(loc="best", fontsize=8)
    axes[1, 0].set_xlabel("residual authority alpha")
    axes[1, 1].set_xlabel("residual authority alpha")
    seed_counts = sorted({int(row["seed_count"]) for row in rows if "seed_count" in row})
    seed_label = f"{seed_counts[0]} seeds" if len(seed_counts) == 1 else "multi-seed"
    figure.suptitle(f"Residual Authority Ablation ({seed_label})")
    figure.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    figure.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(figure)
    update_markdown(policy, output_path)
    return output_path


def extract_metric(row: dict, field: str) -> float:
    value = float(row[field])
    if field == "cbf_active_rate_mean":
        return 100.0 * value
    return value


def update_markdown(policy: str, plot_path: Path) -> None:
    doc_path = PROJECT_ROOT / "docs" / f"alpha_sweep_{policy}.md"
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
        PROJECT_ROOT / "results" / "tables" / f"alpha_sweep_{args.policy}_summary.csv"
    )
    output_path = plot_alpha_sweep(args.policy, summary_path)
    print(f"Saved alpha sweep plot to {output_path}")


if __name__ == "__main__":
    main()
