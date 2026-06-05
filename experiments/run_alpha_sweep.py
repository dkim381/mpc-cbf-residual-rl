from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.logger import save_records_csv
from rl.evaluate_residual_sac import evaluate


POLICIES = {
    "old50k": {
        "label": "Old independent-randomization 50k",
        "model_path": PROJECT_ROOT / "results" / "models" / "residual_sac_50k.zip",
    },
    "ft30k": {
        "label": "Hazard fine-tuned +30k",
        "model_path": PROJECT_ROOT / "results" / "models" / "residual_sac_hazard_ft_30k.zip",
    },
    "scratch50k": {
        "label": "Hazard scratch 50k",
        "model_path": PROJECT_ROOT / "results" / "models" / "residual_sac_hazard_scratch_50k.zip",
    },
    "mixed120k": {
        "label": "Mixed curriculum scratch 120k",
        "model_path": PROJECT_ROOT / "results" / "models" / "residual_sac_mixed_curriculum_scratch_120k.zip",
    },
}

SCENARIOS = {
    "14A": {
        "label": "Single dynamic hazard",
        "cbf_config": PROJECT_ROOT / "configs" / "cbf_lookahead_dynamic.yaml",
    },
    "14C": {
        "label": "Two dynamic hazards",
        "cbf_config": PROJECT_ROOT / "configs" / "cbf_lookahead_multi_dynamic.yaml",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate residual authority alpha sweep.")
    parser.add_argument("--policy", choices=tuple(POLICIES), default="scratch50k")
    parser.add_argument("--scenarios", default="14A,14C")
    parser.add_argument("--alphas", default="0.0,0.05,0.1,0.2,0.3")
    parser.add_argument("--seeds", default="11,13,17,19,23")
    parser.add_argument("--trajectory", choices=("circle", "figure_eight", "lane_change"), default="lane_change")
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--skip-existing", action="store_true")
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
        "--base-residual-config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "residual_rl_hazard_eval.yaml",
    )
    return parser.parse_args()


def run_sweep(args: argparse.Namespace) -> tuple[list[dict], list[dict]]:
    policy = POLICIES[args.policy]
    alphas = parse_float_list(args.alphas)
    seeds = parse_int_list(args.seeds)
    scenario_keys = [key.strip() for key in args.scenarios.split(",") if key.strip()]
    validate_requested_scenarios(scenario_keys)

    per_run_rows = []
    for scenario_key in scenario_keys:
        scenario = SCENARIOS[scenario_key]
        for alpha in alphas:
            residual_config = write_alpha_config(args.base_residual_config, args.policy, alpha)
            alpha_key = format_alpha(alpha)
            for seed in seeds:
                log_path = (
                    PROJECT_ROOT
                    / "results"
                    / "logs"
                    / f"alpha_sweep_{args.policy}"
                    / scenario_key
                    / f"{alpha_key}_seed_{seed}.csv"
                )
                if not args.skip_existing or not log_path.exists():
                    print(f"Running {args.policy} {scenario_key} alpha={alpha:.3f} seed={seed}")
                    evaluate(
                        SimpleNamespace(
                            trajectory=args.trajectory,
                            seed=seed,
                            max_steps=args.max_steps,
                            deterministic=True,
                            zero_policy=alpha == 0.0,
                            disable_cbf=False,
                            disable_cbf_config=False,
                            enable_randomization=True,
                            no_terminate_on_collision=True,
                            model_path=policy["model_path"],
                            tracking_config=args.tracking_config,
                            mpc_config=args.mpc_config,
                            residual_config=residual_config,
                            cbf_config=scenario["cbf_config"],
                            output_path=log_path,
                        )
                    )

                per_run_rows.append(
                    summarize_log(
                        policy_key=args.policy,
                        policy_label=policy["label"],
                        scenario_key=scenario_key,
                        scenario_label=scenario["label"],
                        alpha=alpha,
                        seed=seed,
                        log_path=log_path,
                    )
                )

    aggregate_rows = aggregate_rows_by_alpha(per_run_rows)
    save_outputs(args.policy, per_run_rows, aggregate_rows)
    return per_run_rows, aggregate_rows


def write_alpha_config(base_path: Path, policy_key: str, alpha: float) -> Path:
    config = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    config["residual_scale"] = float(alpha)
    output_path = (
        PROJECT_ROOT
        / "results"
        / "configs"
        / "alpha_sweep"
        / policy_key
        / f"residual_rl_hazard_eval_{format_alpha(alpha)}.yaml"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return output_path


def summarize_log(
    policy_key: str,
    policy_label: str,
    scenario_key: str,
    scenario_label: str,
    alpha: float,
    seed: int,
    log_path: Path,
) -> dict:
    records = read_records(log_path)
    tracking_errors = np.array([float(record["tracking_error"]) for record in records], dtype=float)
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
        "policy_key": policy_key,
        "policy_label": policy_label,
        "scenario_key": scenario_key,
        "scenario_label": scenario_label,
        "alpha": float(alpha),
        "seed": seed,
        "steps": len(records),
        "rmse": float(np.sqrt(np.mean(tracking_errors**2))),
        "mean_error": float(np.mean(tracking_errors)),
        "max_error": float(np.max(tracking_errors)),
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


def aggregate_rows_by_alpha(rows: list[dict]) -> list[dict]:
    aggregate_rows = []
    groups = sorted(
        {(row["policy_key"], row["scenario_key"], float(row["alpha"])) for row in rows},
        key=lambda group: (group[0], group[1], group[2]),
    )
    for policy_key, scenario_key, alpha in groups:
        group_rows = [
            row
            for row in rows
            if row["policy_key"] == policy_key
            and row["scenario_key"] == scenario_key
            and float(row["alpha"]) == alpha
        ]
        aggregate_rows.append(
            {
                "policy_key": policy_key,
                "policy_label": str(group_rows[0]["policy_label"]),
                "scenario_key": scenario_key,
                "scenario_label": str(group_rows[0]["scenario_label"]),
                "alpha": alpha,
                "seed_count": len(group_rows),
                "rmse_mean": mean(group_rows, "rmse"),
                "rmse_std": std(group_rows, "rmse"),
                "unsafe_seed_count": int(sum(row["unsafe_episode"] for row in group_rows)),
                "collision_seed_count": int(sum(row["collision_episode"] for row in group_rows)),
                "safety_violation_total": int(sum(row["safety_violation_count"] for row in group_rows)),
                "collision_total": int(sum(row["collision_count"] for row in group_rows)),
                "cbf_active_rate_mean": mean(group_rows, "cbf_active_rate"),
                "stop_count_mean": mean(group_rows, "stop_count"),
                "worst_min_safety_clearance": min(float(row["min_safety_clearance"]) for row in group_rows),
                "worst_min_collision_clearance": min(float(row["min_collision_clearance"]) for row in group_rows),
                "mean_abs_residual_sum": mean(group_rows, "mean_abs_residual_sum"),
            }
        )
    return aggregate_rows


def save_outputs(policy_key: str, per_run_rows: list[dict], aggregate_rows: list[dict]) -> None:
    save_records_csv(per_run_rows, PROJECT_ROOT / "results" / "tables" / f"alpha_sweep_{policy_key}_runs.csv")
    save_records_csv(aggregate_rows, PROJECT_ROOT / "results" / "tables" / f"alpha_sweep_{policy_key}_summary.csv")
    save_markdown(policy_key, aggregate_rows, PROJECT_ROOT / "docs" / f"alpha_sweep_{policy_key}.md")


def save_markdown(policy_key: str, rows: list[dict], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    policy_label = POLICIES[policy_key]["label"]
    lines = [
        f"# Residual Authority Alpha Sweep ({policy_label})",
        "",
        "Evaluation-only ablation for `u_total = u_MPC + alpha * u_RL`, with the CBF layer enabled.",
        "",
        "| Scenario | Alpha | RMSE | Unsafe Seeds | Collision Seeds | Collisions | CBF Active | Stops | Worst Collision Clearance | Mean |u_res| |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['scenario_key']} {row['scenario_label']} | "
            f"{float(row['alpha']):.2f} | "
            f"{float(row['rmse_mean']):.3f} +/- {float(row['rmse_std']):.3f} | "
            f"{int(row['unsafe_seed_count'])}/{int(row['seed_count'])} | "
            f"{int(row['collision_seed_count'])}/{int(row['seed_count'])} | "
            f"{int(row['collision_total'])} | "
            f"{100.0 * float(row['cbf_active_rate_mean']):.1f}% | "
            f"{float(row['stop_count_mean']):.1f} | "
            f"{float(row['worst_min_collision_clearance']):.3f} | "
            f"{float(row['mean_abs_residual_sum']):.3f} |"
        )
    lines.extend(
        [
            "",
            "Key takeaways:",
            "",
            "- `alpha = 0` is the MPC+CBF equivalent baseline with zero residual authority.",
            "- The alpha effect is not monotonic because residual commands and the CBF QP interact through the closed-loop vehicle state.",
            "- Compare RMSE, stop count, unsafe seeds, and collision severity together; the best alpha is scenario-dependent.",
            "- Larger alpha gives the residual policy more authority, but the CBF layer can still override unsafe actions.",
            "- For the report, use alpha as the safety-performance authority knob rather than claiming one coefficient is universally optimal.",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_records(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8") as file_handle:
        return list(csv.DictReader(file_handle))


def parse_float_list(raw: str) -> list[float]:
    return [float(value.strip()) for value in raw.split(",") if value.strip()]


def parse_int_list(raw: str) -> list[int]:
    return [int(value.strip()) for value in raw.split(",") if value.strip()]


def validate_requested_scenarios(scenario_keys: list[str]) -> None:
    missing = [key for key in scenario_keys if key not in SCENARIOS]
    if missing:
        raise ValueError(f"Unknown scenario key(s): {', '.join(missing)}")


def format_alpha(alpha: float) -> str:
    return f"alpha_{alpha:.2f}".replace(".", "p")


def mean(rows: list[dict], field: str) -> float:
    return float(np.mean([float(row[field]) for row in rows]))


def std(rows: list[dict], field: str) -> float:
    return float(np.std([float(row[field]) for row in rows], ddof=0))


def main() -> None:
    _, aggregate_rows = run_sweep(parse_args())
    for row in aggregate_rows:
        print(
            f"{row['scenario_key']} alpha={float(row['alpha']):.2f} | "
            f"RMSE={float(row['rmse_mean']):.3f}+/-{float(row['rmse_std']):.3f} | "
            f"unsafe={int(row['unsafe_seed_count'])}/{int(row['seed_count'])} | "
            f"collision={int(row['collision_seed_count'])}/{int(row['seed_count'])} | "
            f"CBF={100.0 * float(row['cbf_active_rate_mean']):.1f}% | "
            f"stops={float(row['stop_count_mean']):.1f}"
        )


if __name__ == "__main__":
    main()
