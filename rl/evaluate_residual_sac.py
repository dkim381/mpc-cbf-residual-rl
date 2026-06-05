from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.compute_metrics import compute_tracking_metrics_from_records
from analysis.logger import save_records_csv
from envs.residual_mpc_env import ResidualMPCEnv


def evaluate(args: argparse.Namespace) -> tuple[dict[str, float], Path]:
    env = ResidualMPCEnv.from_config_files(
        tracking_config_path=args.tracking_config,
        mpc_config_path=args.mpc_config,
        residual_config_path=args.residual_config,
        cbf_config_path=None if args.disable_cbf_config else args.cbf_config,
        trajectory_name=args.trajectory,
        apply_cbf=not args.disable_cbf,
        enable_randomization=args.enable_randomization,
        terminate_on_collision=not args.no_terminate_on_collision,
    )
    model = None if args.zero_policy else _load_model(args.model_path, env)

    observation, _ = env.reset(seed=args.seed)
    records: list[dict] = []

    for _ in range(args.max_steps):
        if args.zero_policy:
            action = np.zeros(env.action_space.shape, dtype=np.float32)
        else:
            action, _ = model.predict(observation, deterministic=args.deterministic)

        observation, reward, terminated, truncated, info = env.step(action)
        true_observation = info["true_observation"]
        disturbance_info = info.get("randomization", {}).get("disturbance", {})
        obs_noise_std = disturbance_info.get("obs_noise_std", [0.0, 0.0, 0.0])
        if isinstance(obs_noise_std, (list, tuple)):
            obs_noise_value = float(np.mean(obs_noise_std)) if obs_noise_std else 0.0
        else:
            obs_noise_value = float(obs_noise_std)
        records.append(
            {
                "time": float(info["time"]),
                "trajectory": args.trajectory,
                "controller": "residual_sac_cbf" if not args.disable_cbf else "residual_sac",
                "state_x": float(true_observation[0]),
                "state_y": float(true_observation[1]),
                "state_yaw": float(true_observation[2]),
                "reference_x": float(env.trajectory.states[env.step_index][0]),
                "reference_y": float(env.trajectory.states[env.step_index][1]),
                "reference_yaw": float(env.trajectory.states[env.step_index][2]),
                "control_v": float(info["safe_v"]),
                "control_omega": float(info["safe_omega"]),
                "mpc_v": float(info["mpc_v"]),
                "mpc_omega": float(info["mpc_omega"]),
                "residual_v": float(info["residual_v"]),
                "residual_omega": float(info["residual_omega"]),
                "tracking_error": float(info["tracking_error"]),
                "yaw_error": float(info["yaw_error"]),
                "reward": float(reward),
                "cbf_active": int(info["cbf_active"]),
                "cbf_intervention_norm": float(info["cbf_intervention_norm"]),
                "min_safety_clearance": float(info["min_safety_clearance"]),
                "min_collision_clearance": float(info["min_collision_clearance"]),
                "safety_violation": int(info["safety_violation"]),
                "collision": int(info["collision"]),
                "stopped": int(info["stopped"]),
                "friction_scale": float(disturbance_info.get("friction_scale", 1.0)),
                "obs_noise_std": obs_noise_value,
                "action_noise_std": float(disturbance_info.get("action_noise_std", 0.0)),
            }
        )

        if terminated or truncated:
            break

    log_path = save_records_csv(records, _resolve_output_path(args))
    metrics = _compute_eval_metrics(records)
    env.close()
    return metrics, log_path


def _load_model(model_path: Path, env: ResidualMPCEnv):
    if importlib.util.find_spec("stable_baselines3") is None:
        raise ImportError("stable-baselines3 is missing. Install with: py -m pip install -r requirements.txt")
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    from stable_baselines3 import SAC

    return SAC.load(model_path, env=env)


def _compute_eval_metrics(records: list[dict]) -> dict[str, float]:
    metrics = compute_tracking_metrics_from_records(records)
    metrics.update(
        {
            "safety_violation_count": float(np.sum([int(record["safety_violation"]) for record in records])),
            "collision_count": float(np.sum([int(record["collision"]) for record in records])),
            "cbf_active_rate": float(np.mean([int(record["cbf_active"]) for record in records])),
            "stop_count": float(np.sum([int(record["stopped"]) for record in records])),
            "mean_reward": float(np.mean([float(record["reward"]) for record in records])),
        }
    )
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained residual SAC policy.")
    parser.add_argument("--trajectory", choices=("circle", "figure_eight", "lane_change"), default="lane_change")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--deterministic", action="store_true", default=True)
    parser.add_argument("--zero-policy", action="store_true", help="Evaluate zero residual action without loading SAC.")
    parser.add_argument("--disable-cbf", action="store_true")
    parser.add_argument("--disable-cbf-config", action="store_true")
    parser.add_argument("--enable-randomization", action="store_true", help="Enable reset-time randomization during evaluation.")
    parser.add_argument("--no-terminate-on-collision", action="store_true", help="Keep evaluating after collisions to count full-episode safety metrics.")
    parser.add_argument(
        "--model-path",
        type=Path,
        default=PROJECT_ROOT / "results" / "models" / "residual_sac_dynamic.zip",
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
        default=PROJECT_ROOT / "configs" / "residual_rl.yaml",
    )
    parser.add_argument(
        "--cbf-config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "cbf_lookahead_dynamic.yaml",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=None,
    )
    return parser.parse_args()


def _resolve_output_path(args: argparse.Namespace) -> Path:
    if args.output_path is not None:
        return args.output_path
    controller_name = "zero_residual" if args.zero_policy else "residual_sac"
    if not args.disable_cbf:
        controller_name = f"{controller_name}_cbf"
    randomization_suffix = "_randomized" if args.enable_randomization else ""
    return (
        PROJECT_ROOT
        / "results"
        / "logs"
        / f"{controller_name}_eval_{args.trajectory}{randomization_suffix}.csv"
    )


def main() -> None:
    metrics, log_path = evaluate(parse_args())
    print(f"Saved evaluation log to {log_path}")
    print(f"RMSE: {metrics['rmse']:.3f} m")
    print(f"Mean reward: {metrics['mean_reward']:.3f}")
    print(f"Safety violations: {int(metrics['safety_violation_count'])}")
    print(f"Collisions: {int(metrics['collision_count'])}")
    print(f"CBF active: {100.0 * metrics['cbf_active_rate']:.1f}%")
    print(f"Stops: {int(metrics['stop_count'])}")


if __name__ == "__main__":
    main()
