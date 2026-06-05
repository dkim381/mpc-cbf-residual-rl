from __future__ import annotations

import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.logger import save_records_csv


SCENARIOS = [
    ("14A", "Single dynamic hazard", "hazard_eval_summary.csv"),
    ("14B", "Dynamic hazard + static clutter", "mixed_obstacle_eval_summary.csv"),
    ("14C", "Two dynamic hazards", "multi_dynamic_eval_summary.csv"),
]


def read_rows(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8") as file_handle:
        return list(csv.DictReader(file_handle))


def build_rows() -> list[dict]:
    rows = []
    for step, scenario_label, filename in SCENARIOS:
        source_path = PROJECT_ROOT / "results" / "tables" / filename
        for row in read_rows(source_path):
            rows.append(
                {
                    "step": step,
                    "scenario_label": scenario_label,
                    "method": row["method"],
                    "seed_count": int(row["seed_count"]),
                    "rmse_mean": float(row["rmse_mean"]),
                    "rmse_std": float(row["rmse_std"]),
                    "unsafe_seed_count": int(row["unsafe_seed_count"]),
                    "collision_seed_count": int(row["collision_seed_count"]),
                    "collision_total": int(row["collision_total"]),
                    "cbf_active_rate_mean": float(row["cbf_active_rate_mean"]),
                    "stop_count_mean": float(row["stop_count_mean"]),
                    "worst_min_collision_clearance": float(row["worst_min_collision_clearance"]),
                }
            )
    return rows


def save_markdown(rows: list[dict], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Obstacle Generalization Evaluation",
        "",
        "| Step | Scenario | Method | RMSE | Unsafe Seeds | Collision Seeds | Total Collisions | CBF Active | Mean Stops | Worst Collision Clearance |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['step']} | "
            f"{row['scenario_label']} | "
            f"{row['method']} | "
            f"{row['rmse_mean']:.3f} +/- {row['rmse_std']:.3f} | "
            f"{row['unsafe_seed_count']}/{row['seed_count']} | "
            f"{row['collision_seed_count']}/{row['seed_count']} | "
            f"{row['collision_total']} | "
            f"{100.0 * row['cbf_active_rate_mean']:.1f}% | "
            f"{row['stop_count_mean']:.1f} | "
            f"{row['worst_min_collision_clearance']:.3f} |"
        )

    lines.extend(
        [
            "",
            "Interpretation:",
            "",
            "- 14A confirms that hazard-conditioned evaluation reliably exposes no-CBF collisions.",
            "- 14B verifies multi-constraint CBF behavior with one guaranteed dynamic hazard plus two static clutter obstacles.",
            "- 14C is an intentionally hard two-dynamic-obstacle stress test; the current 50k residual SAC checkpoint does not fully generalize there.",
            "- These results motivate hazard-conditioned retraining and stronger recovery/safety settings in the next step.",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    rows = build_rows()
    table_path = save_records_csv(
        rows,
        PROJECT_ROOT / "results" / "tables" / "obstacle_generalization_summary.csv",
    )
    markdown_path = PROJECT_ROOT / "docs" / "obstacle_generalization_eval.md"
    save_markdown(rows, markdown_path)
    print(f"Saved table to {table_path}")
    print(f"Saved markdown to {markdown_path}")


if __name__ == "__main__":
    main()
