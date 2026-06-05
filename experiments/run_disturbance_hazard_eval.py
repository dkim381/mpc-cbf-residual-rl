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


DISTURBANCE_LEVELS = {
    "nominal": {
        "label": "Nominal hazard",
        "friction_scale": 1.00,
        "obs_noise_std": 0.00,
        "action_noise_std": 0.00,
    },
    "medium": {
        "label": "Medium disturbance",
        "friction_scale": 0.85,
        "obs_noise_std": 0.01,
        "action_noise_std": 0.01,
    },
    "high": {
        "label": "High disturbance",
        "friction_scale": 0.70,
        "obs_noise_std": 0.02,
        "action_noise_std": 0.02,
    },
}

METHODS = [
    {
        "key": "mpc_cbf",
        "label": "MPC + CBF",
        "zero_policy": True,
        "disable_cbf": False,
    },
    {
        "key": "scratch_sac_cbf",
        "label": "MPC + Scratch SAC + CBF",
        "zero_policy": False,
        "disable_cbf": False,
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate hazard tracking under fixed disturbance levels.")
    parser.add_argument("--scenario-name", default="disturbance_hazard_eval")
    parser.add_argument("--levels", default="nominal,medium,high")
    parser.add_argument("--seeds", default="11,13,17,19,23,29,31,37,41,43")
    parser.add_argument("--trajectory", choices=("circle", "figure_eight", "lane_change"), default="lane_change")
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument(
        "--model-path",
        type=Path,
        default=PROJECT_ROOT / "results" / "models" / "residual_sac_hazard_scratch_50k.zip",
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
        "--base-residual-config",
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
    seeds = parse_int_list(args.seeds)
    level_keys = [level.strip() for level in args.levels.split(",") if level.strip()]
    validate_levels(level_keys)

    per_run_rows = []
    for level_key in level_keys:
        level = DISTURBANCE_LEVELS[level_key]
        residual_config = write_disturbance_config(args.base_residual_config, level_key, level)
        for method in METHODS:
            for seed in seeds:
                log_path = (
                    PROJECT_ROOT
                    / "results"
                    / "logs"
                    / args.scenario_name
                    / level_key
                    / f"{method['key']}_seed_{seed}.csv"
                )
                if not args.skip_existing or not log_path.exists():
                    print(f"Running {level_key} {method['label']} seed={seed}")
                    evaluate(
                        SimpleNamespace(
                            trajectory=args.trajectory,
                            seed=seed,
                            max_steps=args.max_steps,
                            deterministic=True,
                            zero_policy=method["zero_policy"],
                            disable_cbf=method["disable_cbf"],
                            disable_cbf_config=False,
                            enable_randomization=True,
                            no_terminate_on_collision=True,
                            model_path=args.model_path,
                            tracking_config=args.tracking_config,
                            mpc_config=args.mpc_config,
                            residual_config=residual_config,
                            cbf_config=args.cbf_config,
                            output_path=log_path,
                        )
                    )

                per_run_rows.append(
                    summarize_log(
                        scenario=args.scenario_name,
                        level_key=level_key,
                        level_label=level["label"],
                        friction_scale=level["friction_scale"],
                        obs_noise_std=level["obs_noise_std"],
                        action_noise_std=level["action_noise_std"],
                        method_key=method["key"],
                        method_label=method["label"],
                        seed=seed,
                        log_path=log_path,
                    )
                )

    aggregate = aggregate_by_method(per_run_rows)
    save_outputs(args.scenario_name, per_run_rows, aggregate)
    return per_run_rows, aggregate


def write_disturbance_config(base_path: Path, level_key: str, level: dict) -> Path:
    config = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    disturbance_config = config.setdefault("randomization", {}).setdefault("disturbance", {})
    disturbance_config["enabled"] = True
    disturbance_config["friction_scale_range"] = fixed_range(level["friction_scale"])
    disturbance_config["obs_noise_std_range"] = fixed_range(level["obs_noise_std"])
    disturbance_config["action_noise_std_range"] = fixed_range(level["action_noise_std"])

    output_path = (
        PROJECT_ROOT
        / "results"
        / "configs"
        / "disturbance_hazard"
        / f"residual_rl_hazard_eval_{level_key}.yaml"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return output_path


def fixed_range(value: float) -> list[float]:
    value = float(value)
    return [value, value]


def summarize_log(
    scenario: str,
    level_key: str,
    level_label: str,
    friction_scale: float,
    obs_noise_std: float,
    action_noise_std: float,
    method_key: str,
    method_label: str,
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

    return {
        "scenario": scenario,
        "level_key": level_key,
        "level_label": level_label,
        "friction_scale": float(friction_scale),
        "obs_noise_std": float(obs_noise_std),
        "action_noise_std": float(action_noise_std),
        "method_key": method_key,
        "method": method_label,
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
        "log_path": str(log_path),
    }


def aggregate_by_method(rows: list[dict]) -> list[dict]:
    aggregate = []
    groups = sorted(
        {(row["level_key"], row["method_key"]) for row in rows},
        key=lambda group: (level_order(group[0]), group[1]),
    )
    for level_key, method_key in groups:
        group_rows = [
            row for row in rows if row["level_key"] == level_key and row["method_key"] == method_key
        ]
        aggregate.append(
            {
                "level_key": level_key,
                "level_label": group_rows[0]["level_label"],
                "friction_scale": group_rows[0]["friction_scale"],
                "obs_noise_std": group_rows[0]["obs_noise_std"],
                "action_noise_std": group_rows[0]["action_noise_std"],
                "method_key": method_key,
                "method": group_rows[0]["method"],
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
            }
        )
    return aggregate


def save_outputs(scenario: str, per_run_rows: list[dict], aggregate_rows: list[dict]) -> None:
    save_records_csv(per_run_rows, PROJECT_ROOT / "results" / "tables" / f"{scenario}_runs.csv")
    save_records_csv(aggregate_rows, PROJECT_ROOT / "results" / "tables" / f"{scenario}_summary.csv")
    save_markdown(scenario, aggregate_rows, per_run_rows, PROJECT_ROOT / "docs" / f"{scenario}.md")


def save_markdown(
    scenario: str,
    rows: list[dict],
    per_run_rows: list[dict],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Disturbance + Hazard Robustness Evaluation",
        "",
        "Single-dynamic hazard evaluation with fixed disturbance levels and residual authority alpha=0.20. Obstacle crossing remains seed-randomized, while friction/noise are fixed by level.",
        "",
        "| Disturbance | Method | Seeds | RMSE | Unsafe Seeds | Collision Seeds | Collisions | CBF Active | Stops | Worst Collision Clearance |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['level_label']} | "
            f"{row['method']} | "
            f"{int(row['seed_count'])} | "
            f"{float(row['rmse_mean']):.3f} +/- {float(row['rmse_std']):.3f} | "
            f"{int(row['unsafe_seed_count'])}/{int(row['seed_count'])} | "
            f"{int(row['collision_seed_count'])}/{int(row['seed_count'])} | "
            f"{int(row['collision_total'])} | "
            f"{100.0 * float(row['cbf_active_rate_mean']):.1f}% | "
            f"{float(row['stop_count_mean']):.1f} | "
            f"{float(row['worst_min_collision_clearance']):.3f} |"
        )
    lines.extend(
        [
            "",
            "Key takeaways:",
            "",
            "- Scratch SAC+CBF reduces RMSE and CBF stop burden relative to MPC+CBF at all tested disturbance levels.",
            "- Both controllers avoid collisions in this 14A single-dynamic hazard matrix; the residual policy mainly improves efficiency rather than acting as the hard safety layer.",
            "- Performance is not strictly monotonic with disturbance severity because friction/noise also changes the closed-loop timing relative to the crossing obstacle.",
            "- The medium/high standard deviations are driven by a small number of seed-level CBF stop-mode episodes rather than uniform degradation across all seeds.",
            "",
            "Disturbance levels:",
            "",
            "- Nominal: friction=1.00, obs_noise=0.00, action_noise=0.00.",
            "- Medium: friction=0.85, obs_noise=0.01, action_noise=0.01.",
            "- High: friction=0.70, obs_noise=0.02, action_noise=0.02.",
            "",
            "Outlier seeds:",
            "",
            "| Disturbance | Method | Seed | RMSE | Stops | CBF Active | Unsafe | Collisions |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in sorted(
        per_run_rows,
        key=lambda item: (level_order(str(item["level_key"])), str(item["method"]), int(item["seed"])),
    ):
        if float(row["rmse"]) <= 1.0 and int(row["stop_count"]) <= 50 and int(row["unsafe_episode"]) == 0:
            continue
        lines.append(
            f"| {row['level_label']} | "
            f"{row['method']} | "
            f"{int(row['seed'])} | "
            f"{float(row['rmse']):.3f} | "
            f"{int(row['stop_count'])} | "
            f"{100.0 * float(row['cbf_active_rate']):.1f}% | "
            f"{int(row['unsafe_episode'])} | "
            f"{int(row['collision_count'])} |"
        )
    lines.extend(
        [
            "",
            "Interpretation guide:",
            "",
            "- MPC+CBF measures safety-filtered model-based robustness under the same randomized hazards.",
            "- Scratch SAC+CBF measures whether residual learning reduces CBF stop burden and tracking error under combined hazard and model/noise disturbance.",
            "- Do not interpret the lower high-disturbance RMSE as disturbance helping control; it reflects altered hazard approach timing and fewer CBF stop-mode seeds in this finite seed set.",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_records(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8") as file_handle:
        return list(csv.DictReader(file_handle))


def parse_int_list(raw: str) -> list[int]:
    return [int(value.strip()) for value in raw.split(",") if value.strip()]


def validate_levels(level_keys: list[str]) -> None:
    missing = [level for level in level_keys if level not in DISTURBANCE_LEVELS]
    if missing:
        raise ValueError(f"Unknown disturbance level(s): {', '.join(missing)}")


def level_order(level_key: str) -> int:
    return list(DISTURBANCE_LEVELS).index(level_key)


def mean(rows: list[dict], field: str) -> float:
    return float(np.mean([float(row[field]) for row in rows]))


def std(rows: list[dict], field: str) -> float:
    return float(np.std([float(row[field]) for row in rows], ddof=0))


def main() -> None:
    _, aggregate = run_matrix(parse_args())
    for row in aggregate:
        print(
            f"{row['level_key']:<8} {row['method']:<24} | "
            f"RMSE={float(row['rmse_mean']):.3f}+/-{float(row['rmse_std']):.3f} | "
            f"unsafe={int(row['unsafe_seed_count'])}/{int(row['seed_count'])} | "
            f"collision={int(row['collision_seed_count'])}/{int(row['seed_count'])} | "
            f"CBF={100.0 * float(row['cbf_active_rate_mean']):.1f}% | "
            f"stops={float(row['stop_count_mean']):.1f}"
        )


if __name__ == "__main__":
    main()
