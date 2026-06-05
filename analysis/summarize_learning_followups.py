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
        "cbf_burden_ft_mixed120k_50k",
        "Mixed120k -> CBF-burden fine-tune 50k",
        "hazard_eval_cbf_burden_ft_mixed120k_50k",
        "multi_dynamic_eval_cbf_burden_ft_mixed120k_50k",
    ),
    (
        "mixed120k_ft_14a_30k",
        "Mixed120k -> 14A fine-tune 30k",
        "hazard_eval_mixed120k_ft_14a_30k",
        "multi_dynamic_eval_mixed120k_ft_14a_30k",
    ),
    (
        "top2_mixed_scratch_80k",
        "Top-2 obstacle mixed scratch 80k",
        "hazard_eval_top2_mixed_scratch_80k",
        "multi_dynamic_eval_top2_mixed_scratch_80k",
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
            if not source_path.exists():
                continue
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
        "# Learning Follow-Up Experiments",
        "",
        "This table compares two additional learning experiments evaluated on 20 hazard-conditioned seeds.",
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
            "- CBF-burden fine-tune succeeds if it lowers CBF active rate, intervention-driven stops, and collision severity without increasing RMSE too much.",
            "- 14A fine-tune succeeds if it recovers single-hazard behavior while preserving acceptable 14C performance.",
            "- Top-2 obstacle scratch succeeds if it lowers 14C collision frequency or severity compared with nearest-obstacle Mixed120k.",
            "- If all variants are worse than Mixed120k at alpha 0.20, the next useful change is CBF formulation or longer curriculum rather than more ad-hoc fine-tuning.",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    rows = build_rows()
    table_path = save_records_csv(
        rows,
        PROJECT_ROOT / "results" / "tables" / "learning_followups_comparison.csv",
    )
    markdown_path = PROJECT_ROOT / "docs" / "learning_followups_comparison.md"
    save_markdown(rows, markdown_path)
    print(f"Saved table to {table_path}")
    print(f"Saved markdown to {markdown_path}")


if __name__ == "__main__":
    main()
