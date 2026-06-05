from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.logger import save_records_csv
from rl.evaluate_residual_sac import evaluate


METHODS = [
    {
        "key": "mpc_only",
        "method": "MPC-only",
        "zero_policy": True,
        "disable_cbf": True,
    },
    {
        "key": "mpc_cbf",
        "method": "MPC + CBF",
        "zero_policy": True,
        "disable_cbf": False,
    },
    {
        "key": "residual_sac",
        "method": "MPC + Residual SAC",
        "zero_policy": False,
        "disable_cbf": True,
    },
    {
        "key": "residual_sac_cbf",
        "method": "MPC + Residual SAC + CBF",
        "zero_policy": False,
        "disable_cbf": False,
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run hazard-conditioned multi-seed evaluation.")
    parser.add_argument("--scenario-name", default="hazard_eval")
    parser.add_argument("--seeds", default="11,13,17,19,23")
    parser.add_argument("--trajectory", choices=("circle", "figure_eight", "lane_change"), default="lane_change")
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument(
        "--model-path",
        type=Path,
        default=PROJECT_ROOT / "results" / "models" / "residual_sac_50k.zip",
    )
    parser.add_argument(
        "--tracking-config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "mujoco_tracking.yaml",
    )
    parser.add_argument(
        "--mpc-config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "mpc_mujoco.yaml",
    )
    parser.add_argument(
        "--residual-config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "residual_rl_hazard_eval.yaml",
    )
    parser.add_argument(
        "--cbf-config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "cbf_lookahead_dynamic.yaml",
    )
    return parser.parse_args()


def run_matrix(args: argparse.Namespace) -> tuple[list[dict], list[dict]]:
    seeds = [int(seed.strip()) for seed in args.seeds.split(",") if seed.strip()]
    per_run_rows = []

    for seed in seeds:
        for method_config in METHODS:
            log_path = (
                PROJECT_ROOT
                / "results"
                / "logs"
                / args.scenario_name
                / f"{method_config['key']}_seed_{seed}.csv"
            )
            if not args.skip_existing or not log_path.exists():
                print(f"Running {method_config['method']} seed={seed}")
                evaluate(
                    SimpleNamespace(
                        trajectory=args.trajectory,
                        seed=seed,
                        max_steps=args.max_steps,
                        deterministic=True,
                        zero_policy=method_config["zero_policy"],
                        disable_cbf=method_config["disable_cbf"],
                        disable_cbf_config=False,
                        enable_randomization=True,
                        no_terminate_on_collision=True,
                        model_path=args.model_path,
                        tracking_config=args.tracking_config,
                        mpc_config=args.mpc_config,
                        residual_config=args.residual_config,
                        cbf_config=args.cbf_config,
                        output_path=log_path,
                    )
                )

            per_run_rows.append(summarize_log(args.scenario_name, seed, method_config["method"], log_path))

    aggregate_rows = aggregate_by_method(per_run_rows)
    save_outputs(args.scenario_name, per_run_rows, aggregate_rows, args.model_path)
    return per_run_rows, aggregate_rows


def summarize_log(scenario: str, seed: int, method: str, log_path: Path) -> dict:
    records = read_records(log_path)
    tracking_errors = np.array([float(record["tracking_error"]) for record in records], dtype=float)
    rewards = np.array([float(record["reward"]) for record in records], dtype=float)
    safety_violations = np.array([int(record["safety_violation"]) for record in records], dtype=int)
    collisions = np.array([int(record["collision"]) for record in records], dtype=int)
    cbf_active = np.array([int(record["cbf_active"]) for record in records], dtype=int)
    stops = np.array([int(record["stopped"]) for record in records], dtype=int)
    min_safety_clearances = np.array([float(record["min_safety_clearance"]) for record in records], dtype=float)
    min_collision_clearances = np.array([float(record["min_collision_clearance"]) for record in records], dtype=float)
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
        "seed": seed,
        "method": method,
        "steps": len(records),
        "rmse": float(np.sqrt(np.mean(tracking_errors**2))),
        "mean_error": float(np.mean(tracking_errors)),
        "max_error": float(np.max(tracking_errors)),
        "mean_reward": float(np.mean(rewards)),
        "safety_violation_count": int(np.sum(safety_violations)),
        "collision_count": int(np.sum(collisions)),
        "unsafe_episode": int(np.sum(safety_violations) > 0),
        "collision_episode": int(np.sum(collisions) > 0),
        "cbf_active_rate": float(np.mean(cbf_active)),
        "stop_count": int(np.sum(stops)),
        "min_safety_clearance": float(np.min(min_safety_clearances)),
        "min_collision_clearance": float(np.min(min_collision_clearances)),
        "mean_abs_residual_sum": float(np.mean(residual_abs)),
        "log_path": str(log_path),
    }


def read_records(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8") as file_handle:
        return list(csv.DictReader(file_handle))


def aggregate_by_method(rows: list[dict]) -> list[dict]:
    aggregate_rows = []
    methods = list(dict.fromkeys(row["method"] for row in rows))
    for method in methods:
        method_rows = [row for row in rows if row["method"] == method]
        aggregate_rows.append(
            {
                "scenario": str(method_rows[0]["scenario"]),
                "method": method,
                "seed_count": len(method_rows),
                "rmse_mean": mean(method_rows, "rmse"),
                "rmse_std": std(method_rows, "rmse"),
                "mean_reward": mean(method_rows, "mean_reward"),
                "unsafe_seed_count": int(sum(row["unsafe_episode"] for row in method_rows)),
                "collision_seed_count": int(sum(row["collision_episode"] for row in method_rows)),
                "safety_violation_total": int(sum(row["safety_violation_count"] for row in method_rows)),
                "collision_total": int(sum(row["collision_count"] for row in method_rows)),
                "cbf_active_rate_mean": mean(method_rows, "cbf_active_rate"),
                "stop_count_mean": mean(method_rows, "stop_count"),
                "worst_min_safety_clearance": min(float(row["min_safety_clearance"]) for row in method_rows),
                "worst_min_collision_clearance": min(float(row["min_collision_clearance"]) for row in method_rows),
                "mean_abs_residual_sum": mean(method_rows, "mean_abs_residual_sum"),
            }
        )
    return aggregate_rows


def mean(rows: list[dict], field: str) -> float:
    return float(np.mean([float(row[field]) for row in rows]))


def std(rows: list[dict], field: str) -> float:
    return float(np.std([float(row[field]) for row in rows], ddof=0))


def save_outputs(
    scenario: str,
    per_run_rows: list[dict],
    aggregate_rows: list[dict],
    model_path: Path,
) -> None:
    save_records_csv(per_run_rows, PROJECT_ROOT / "results" / "tables" / f"{scenario}_runs.csv")
    save_records_csv(aggregate_rows, PROJECT_ROOT / "results" / "tables" / f"{scenario}_summary.csv")
    save_markdown(scenario, aggregate_rows, PROJECT_ROOT / "docs" / f"{scenario}_matrix.md", model_path)


def save_markdown(scenario: str, rows: list[dict], output_path: Path, model_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    title = scenario.replace("_", " ").title()
    lines = [
        f"# {title} Multi-Seed Evaluation",
        "",
        "Obstacle initialization is conditioned on a sampled crossing time so the dynamic obstacle intersects the reference lane-change path for every seed.",
        "",
        "| Method | Seeds | RMSE Mean | RMSE Std | Unsafe Seeds | Collision Seeds | Total Collisions | CBF Active | Mean Stops | Worst Collision Clearance |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['method']} | "
            f"{int(row['seed_count'])} | "
            f"{float(row['rmse_mean']):.3f} | "
            f"{float(row['rmse_std']):.3f} | "
            f"{int(row['unsafe_seed_count'])} | "
            f"{int(row['collision_seed_count'])} | "
            f"{int(row['collision_total'])} | "
            f"{100.0 * float(row['cbf_active_rate_mean']):.1f}% | "
            f"{float(row['stop_count_mean']):.1f} | "
            f"{float(row['worst_min_collision_clearance']):.3f} |"
        )

    lines.extend(
        [
            "",
            f"Selected policy checkpoint: `{model_path}`.",
            "",
            "Use this table as an evaluation-only benchmark; `configs/residual_rl.yaml` remains the training randomization config.",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    _, aggregate_rows = run_matrix(parse_args())
    for row in aggregate_rows:
        print(
            f"{row['method']:<26} | "
            f"RMSE={float(row['rmse_mean']):.3f}±{float(row['rmse_std']):.3f} | "
            f"unsafe={int(row['unsafe_seed_count'])}/{int(row['seed_count'])} | "
            f"collision_seeds={int(row['collision_seed_count'])}/{int(row['seed_count'])} | "
            f"collisions={int(row['collision_total'])} | "
            f"CBF={100.0 * float(row['cbf_active_rate_mean']):.1f}% | "
            f"stops={float(row['stop_count_mean']):.1f}"
        )


if __name__ == "__main__":
    main()
