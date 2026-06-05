from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


ALPHAS = [0.0, 0.05, 0.10, 0.20, 0.30]
SEEDS = [13, 17]


def read_records(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8") as file_handle:
        return list(csv.DictReader(file_handle))


def values(records: list[dict], field: str) -> np.ndarray:
    return np.array([float(record[field]) for record in records], dtype=float)


def alpha_key(alpha: float) -> str:
    return f"alpha_{alpha:.2f}".replace(".", "p")


def log_path(alpha: float, seed: int) -> Path:
    return (
        PROJECT_ROOT
        / "results"
        / "logs"
        / "alpha_sweep_scratch50k"
        / "14A"
        / f"{alpha_key(alpha)}_seed_{seed}.csv"
    )


def plot_seed(seed: int) -> Path:
    output_dir = PROJECT_ROOT / "results" / "plots" / "alpha_sweep"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"alpha_sweep_14a_seed_{seed}_diagnostic.png"

    figure, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for alpha in ALPHAS:
        records = read_records(log_path(alpha, seed))
        color = plt.cm.viridis(alpha / max(ALPHAS))
        label = f"alpha={alpha:.2f}"
        axes[0].plot(
            values(records, "state_x"),
            values(records, "state_y"),
            color=color,
            linewidth=2.0,
            label=label,
        )
        stopped = values(records, "stopped") > 0.5
        if np.any(stopped):
            axes[0].scatter(
                values(records, "state_x")[stopped],
                values(records, "state_y")[stopped],
                color=color,
                s=12,
                alpha=0.28,
            )
        axes[1].plot(
            values(records, "time"),
            values(records, "control_v"),
            color=color,
            linewidth=2.0,
            label=label,
        )

    records = read_records(log_path(0.0, seed))
    axes[0].plot(
        values(records, "reference_x"),
        values(records, "reference_y"),
        color="black",
        linestyle=":",
        linewidth=1.8,
        label="reference",
    )
    axes[0].set_xlim(6.5, 10.5)
    axes[0].set_ylim(-1.0, 1.2)
    axes[0].set_aspect("equal", adjustable="box")
    axes[0].set_title(f"14A seed {seed}: trajectory near hazard")
    axes[0].set_xlabel("x [m]")
    axes[0].set_ylabel("y [m]")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8, loc="best")

    axes[1].axhline(0.05, color="black", linestyle=":", linewidth=1.0, alpha=0.7)
    axes[1].set_xlim(8.5, 12.5)
    axes[1].set_title(f"14A seed {seed}: safe speed")
    axes[1].set_xlabel("time [s]")
    axes[1].set_ylabel("safe v [m/s]")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8, loc="best")

    figure.tight_layout()
    figure.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(figure)
    return output_path


def save_summary(paths: list[Path]) -> Path:
    output_path = PROJECT_ROOT / "docs" / "alpha_sweep_seed_diagnostics.md"
    lines = [
        "# Alpha Sweep Seed Diagnostics",
        "",
        "14A alpha=0.10 has high mean RMSE because seeds 13 and 17 enter a CBF-induced stop mode, not because every seed degrades.",
        "",
        "| Seed | Alpha | RMSE | Stops | CBF Active | Min Collision Clearance |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for seed in SEEDS:
        for alpha in ALPHAS:
            records = read_records(log_path(alpha, seed))
            tracking_error = values(records, "tracking_error")
            stops = values(records, "stopped")
            cbf_active = values(records, "cbf_active")
            min_collision_clearance = np.min(values(records, "min_collision_clearance"))
            lines.append(
                f"| {seed} | {alpha:.2f} | "
                f"{np.sqrt(np.mean(tracking_error**2)):.3f} | "
                f"{int(np.sum(stops))} | "
                f"{100.0 * np.mean(cbf_active):.1f}% | "
                f"{min_collision_clearance:.3f} |"
            )
    lines.extend(["", "| Diagnostic Plot | Path |", "| --- | --- |"])
    for path in paths:
        lines.append(f"| {path.stem} | `{path}` |")
    lines.extend(
        [
            "",
            "Interpretation:",
            "",
            "- The alpha=0.10 failure is seed-concentrated: seeds 13 and 17 stop safely before the dynamic obstacle and never recover enough speed to rejoin the reference.",
            "- Alpha=0.20 gives enough residual authority to keep moving through the same seeds, so RMSE drops while safety remains intact in 14A.",
            "- Treat this as closed-loop non-monotonicity of the residual-CBF interaction, but do not overclaim it from only five seeds.",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path


def main() -> None:
    paths = [plot_seed(seed) for seed in SEEDS]
    summary_path = save_summary(paths)
    for path in paths:
        print(f"Saved diagnostic plot to {path}")
    print(f"Saved diagnostic summary to {summary_path}")


if __name__ == "__main__":
    main()
