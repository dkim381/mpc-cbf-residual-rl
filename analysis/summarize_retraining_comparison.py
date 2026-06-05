from __future__ import annotations

import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.logger import save_records_csv


SCENARIOS = [
    ("14A", "Single dynamic hazard", "hazard_eval"),
    ("14B", "Dynamic hazard + static clutter", "mixed_obstacle_eval"),
    ("14C", "Two dynamic hazards", "multi_dynamic_eval"),
]

POLICIES = [
    ("old_50k", "Old independent-randomization 50k", ""),
    ("ft30k", "Hazard fine-tuned +30k", "_ft30k"),
    ("scratch50k", "Hazard scratch 50k", "_scratch50k"),
]

METHOD = "MPC + Residual SAC + CBF"


def read_rows(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8") as file_handle:
        return list(csv.DictReader(file_handle))


def find_method_row(rows: list[dict], method: str) -> dict:
    for row in rows:
        if row["method"] == method:
            return row
    raise KeyError(f"Missing method row: {method}")


def build_rows() -> list[dict]:
    rows = []
    for step, scenario_label, scenario_prefix in SCENARIOS:
        for policy_key, policy_label, suffix in POLICIES:
            source_path = PROJECT_ROOT / "results" / "tables" / f"{scenario_prefix}{suffix}_summary.csv"
            row = find_method_row(read_rows(source_path), METHOD)
            rows.append(
                {
                    "step": step,
                    "scenario_label": scenario_label,
                    "policy_key": policy_key,
                    "policy_label": policy_label,
                    "method": METHOD,
                    "rmse_mean": float(row["rmse_mean"]),
                    "rmse_std": float(row["rmse_std"]),
                    "unsafe_seed_count": int(row["unsafe_seed_count"]),
                    "collision_seed_count": int(row["collision_seed_count"]),
                    "safety_violation_total": int(row["safety_violation_total"]),
                    "collision_total": int(row["collision_total"]),
                    "cbf_active_rate_mean": float(row["cbf_active_rate_mean"]),
                    "stop_count_mean": float(row["stop_count_mean"]),
                    "worst_min_collision_clearance": float(row["worst_min_collision_clearance"]),
                    "mean_abs_residual_sum": float(row["mean_abs_residual_sum"]),
                    "source_path": str(source_path),
                }
            )
    return rows


def save_markdown(rows: list[dict], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Hazard Retraining Comparison",
        "",
        "Comparison of the safety-filtered residual controller after hazard fine-tuning and hazard scratch training.",
        "",
        "| Step | Scenario | Policy | RMSE | Unsafe Seeds | Collision Seeds | Collisions | CBF Active | Stops | Worst Collision Clearance |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['step']} | "
            f"{row['scenario_label']} | "
            f"{row['policy_label']} | "
            f"{row['rmse_mean']:.3f} +/- {row['rmse_std']:.3f} | "
            f"{row['unsafe_seed_count']}/5 | "
            f"{row['collision_seed_count']}/5 | "
            f"{row['collision_total']} | "
            f"{100.0 * row['cbf_active_rate_mean']:.1f}% | "
            f"{row['stop_count_mean']:.1f} | "
            f"{row['worst_min_collision_clearance']:.3f} |"
        )

    lines.extend(
        [
            "",
            "Key takeaways:",
            "",
            "- Fine-tuning strongly improves the single-dynamic hazard case relative to the old 50k policy.",
            "- Scratch hazard training is best on 14A and reduces CBF stops dramatically there.",
            "- Mixed static clutter remains dominated by CBF constraints, so all safety-filtered residual policies behave similarly.",
            "- Two-dynamic stress testing still exposes failures for both retrained policies; fine-tuning removes collision but keeps a small safety-margin violation, while scratch reduces stops/RMSE but still collides in one seed.",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    rows = build_rows()
    table_path = save_records_csv(
        rows,
        PROJECT_ROOT / "results" / "tables" / "hazard_retraining_comparison.csv",
    )
    markdown_path = PROJECT_ROOT / "docs" / "hazard_retraining_comparison.md"
    save_markdown(rows, markdown_path)
    print(f"Saved table to {table_path}")
    print(f"Saved markdown to {markdown_path}")


if __name__ == "__main__":
    main()
