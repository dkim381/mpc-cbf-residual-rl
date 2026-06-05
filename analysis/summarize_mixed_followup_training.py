from __future__ import annotations

import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.logger import save_records_csv


VARIANTS = [
    (
        "mixed_ft_from_hazard_scratch_50k",
        "Scratch50k -> mixed fine-tune 50k",
        "hazard_eval_mixed_ft_from_hazard_scratch_50k",
        "multi_dynamic_eval_mixed_ft_from_hazard_scratch_50k",
    ),
    (
        "mixed_scratch_120k",
        "Mixed curriculum scratch 120k",
        "hazard_eval_mixed_curriculum_scratch_120k",
        "multi_dynamic_eval_mixed_curriculum_scratch_120k",
    ),
]
SCENARIOS = [
    ("14A", "Single dynamic hazard"),
    ("14C", "Two dynamic hazards"),
]
METHOD = "MPC + Residual SAC + CBF"


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as file_handle:
        return list(csv.DictReader(file_handle))


def find_method_row(rows: list[dict[str, str]], method: str) -> dict[str, str]:
    for row in rows:
        if row["method"] == method:
            return row
    raise KeyError(f"Missing method row: {method}")


def build_rows() -> list[dict[str, object]]:
    rows = []
    for variant_key, variant_label, scenario_14a, scenario_14c in VARIANTS:
        for scenario_key, scenario_label, scenario_prefix in [
            (*SCENARIOS[0], scenario_14a),
            (*SCENARIOS[1], scenario_14c),
        ]:
            source_path = PROJECT_ROOT / "results" / "tables" / f"{scenario_prefix}_summary.csv"
            row = find_method_row(read_rows(source_path), METHOD)
            rows.append(
                {
                    "variant_key": variant_key,
                    "variant_label": variant_label,
                    "scenario_key": scenario_key,
                    "scenario_label": scenario_label,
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


def save_markdown(rows: list[dict[str, object]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Mixed Curriculum Follow-Up Training",
        "",
        "This table compares the two overnight follow-up policies on 20 hazard-conditioned seeds.",
        "",
        "| Variant | Scenario | RMSE | Unsafe Seeds | Collision Seeds | Collisions | CBF Active | Stops | Worst Collision Clearance |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['variant_label']} | "
            f"{row['scenario_key']} {row['scenario_label']} | "
            f"{row['rmse_mean']:.3f} +/- {row['rmse_std']:.3f} | "
            f"{row['unsafe_seed_count']}/20 | "
            f"{row['collision_seed_count']}/20 | "
            f"{row['collision_total']} | "
            f"{100.0 * row['cbf_active_rate_mean']:.1f}% | "
            f"{row['stop_count_mean']:.1f} | "
            f"{row['worst_min_collision_clearance']:.3f} |"
        )
    lines.extend(
        [
            "",
            "Interpretation guide:",
            "",
            "- Fine-tune success means the original single-hazard policy can absorb multi-hazard experience without losing its learned tracking behavior.",
            "- Scratch-120k success means mixed curriculum mainly needed more optimization time.",
            "- If both remain weak on 14A or 14C, the next lever is reward/observation design rather than more timesteps.",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    rows = build_rows()
    table_path = save_records_csv(
        rows,
        PROJECT_ROOT / "results" / "tables" / "mixed_followup_training_comparison.csv",
    )
    markdown_path = PROJECT_ROOT / "docs" / "mixed_followup_training_comparison.md"
    save_markdown(rows, markdown_path)
    print(f"Saved table to {table_path}")
    print(f"Saved markdown to {markdown_path}")


if __name__ == "__main__":
    main()
