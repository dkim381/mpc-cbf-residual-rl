from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.logger import save_records_csv

EVAL_RUNS = [
    ("fixed", "MPC-only", "mpc_only_final_eval_lane_change_fixed.csv"),
    ("fixed", "MPC + CBF", "mpc_cbf_final_eval_lane_change_fixed.csv"),
    ("fixed", "MPC + Residual SAC", "residual_sac_50k_no_cbf_final_eval_lane_change_fixed.csv"),
    ("fixed", "MPC + Residual SAC + CBF", "residual_sac_50k_cbf_final_eval_lane_change_fixed.csv"),
    ("randomized", "MPC-only", "mpc_only_final_eval_lane_change_randomized.csv"),
    ("randomized", "MPC + CBF", "mpc_cbf_final_eval_lane_change_randomized.csv"),
    ("randomized", "MPC + Residual SAC", "residual_sac_50k_no_cbf_final_eval_lane_change_randomized.csv"),
    ("randomized", "MPC + Residual SAC + CBF", "residual_sac_50k_cbf_final_eval_lane_change_randomized.csv"),
]


def read_records(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8") as file_handle:
        return list(csv.DictReader(file_handle))


def summarize_log(scenario: str, method: str, log_path: Path) -> dict[str, float | str]:
    records = read_records(log_path)
    tracking_errors = np.array([float(record["tracking_error"]) for record in records], dtype=float)
    rewards = np.array([float(record["reward"]) for record in records], dtype=float)
    safety_violations = np.array([int(record["safety_violation"]) for record in records], dtype=int)
    collisions = np.array([int(record["collision"]) for record in records], dtype=int)
    cbf_active = np.array([int(record["cbf_active"]) for record in records], dtype=int)
    stops = np.array([int(record["stopped"]) for record in records], dtype=int)
    residual_abs = np.array(
        [
            abs(float(record.get("residual_v", 0.0)))
            + abs(float(record.get("residual_omega", 0.0)))
            for record in records
        ],
        dtype=float,
    )

    return {
        "scenario": scenario,
        "method": method,
        "steps": len(records),
        "rmse": float(np.sqrt(np.mean(tracking_errors**2))),
        "mean_error": float(np.mean(tracking_errors)),
        "max_error": float(np.max(tracking_errors)),
        "mean_reward": float(np.mean(rewards)),
        "safety_violation_count": int(np.sum(safety_violations)),
        "collision_count": int(np.sum(collisions)),
        "cbf_active_rate": float(np.mean(cbf_active)),
        "stop_count": int(np.sum(stops)),
        "mean_abs_residual_sum": float(np.mean(residual_abs)),
        "log_path": str(log_path),
    }


def build_summary() -> list[dict[str, float | str]]:
    rows = []
    for scenario, method, filename in EVAL_RUNS:
        log_path = PROJECT_ROOT / "results" / "logs" / filename
        if not log_path.exists():
            raise FileNotFoundError(f"Missing evaluation log: {log_path}")
        rows.append(summarize_log(scenario, method, log_path))
    return rows


def save_markdown(rows: list[dict[str, float | str]], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Final Evaluation Matrix",
        "",
        "| Scenario | Method | RMSE | Mean Reward | Safety Violations | Collisions | CBF Active | Stops |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['scenario']} | {row['method']} | "
            f"{float(row['rmse']):.3f} | "
            f"{float(row['mean_reward']):.3f} | "
            f"{int(row['safety_violation_count'])} | "
            f"{int(row['collision_count'])} | "
            f"{100.0 * float(row['cbf_active_rate']):.1f}% | "
            f"{int(row['stop_count'])} |"
        )

    lines.extend(
        [
            "",
            "Selected policy checkpoint: `results/models/residual_sac_50k.zip`.",
            "",
            "Key interpretation:",
            "",
            "- CBF is required for hard safety: residual SAC without CBF can still violate safety.",
            "- Residual SAC + CBF strongly improves randomized performance relative to MPC + CBF.",
            "- Fixed nominal evaluation remains best for MPC + CBF because the residual policy is trained for randomized robustness.",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path


def main() -> None:
    rows = build_summary()
    table_path = save_records_csv(
        rows,
        PROJECT_ROOT / "results" / "tables" / "final_evaluation_matrix.csv",
    )
    markdown_path = save_markdown(
        rows,
        PROJECT_ROOT / "docs" / "final_evaluation_matrix.md",
    )
    print(f"Saved table to {table_path}")
    print(f"Saved markdown to {markdown_path}")
    for row in rows:
        print(
            f"{row['scenario']:<10} | {row['method']:<26} | "
            f"RMSE={float(row['rmse']):.3f} | "
            f"reward={float(row['mean_reward']):.3f} | "
            f"viol={int(row['safety_violation_count'])} | "
            f"coll={int(row['collision_count'])} | "
            f"CBF={100.0 * float(row['cbf_active_rate']):.1f}% | "
            f"stops={int(row['stop_count'])}"
        )


if __name__ == "__main__":
    main()
