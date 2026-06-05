from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from envs.residual_mpc_env import ResidualMPCEnv


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as file_handle:
        return yaml.safe_load(file_handle)


def make_residual_env(args: argparse.Namespace) -> ResidualMPCEnv:
    return ResidualMPCEnv.from_config_files(
        tracking_config_path=args.tracking_config,
        mpc_config_path=args.mpc_config,
        residual_config_path=args.residual_config,
        cbf_config_path=None if args.disable_cbf_config else args.cbf_config,
        trajectory_name=args.trajectory,
        apply_cbf=not args.disable_cbf,
        enable_randomization=None if not args.disable_randomization else False,
    )


def train(args: argparse.Namespace) -> Path:
    _require_rl_dependencies()

    from stable_baselines3 import SAC
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.utils import set_random_seed

    residual_config = load_yaml(args.residual_config)
    training_config = dict(residual_config.get("training", {}))
    total_timesteps = args.total_timesteps or int(training_config.get("total_timesteps", 100000))

    if args.smoke:
        total_timesteps = args.total_timesteps or 16
        training_config["learning_starts"] = max(
            int(training_config.get("learning_starts", 5000)),
            total_timesteps + 1,
        )
    if args.learning_starts is not None:
        training_config["learning_starts"] = args.learning_starts
    if args.batch_size is not None:
        training_config["batch_size"] = args.batch_size
    if args.buffer_size is not None:
        training_config["buffer_size"] = args.buffer_size

    args.log_dir.mkdir(parents=True, exist_ok=True)
    args.model_dir.mkdir(parents=True, exist_ok=True)
    set_random_seed(args.seed)

    env = Monitor(
        make_residual_env(args),
        filename=str(args.log_dir / f"{args.run_name}_monitor.csv"),
    )

    if args.load_model is not None:
        if not args.load_model.exists():
            raise FileNotFoundError(f"Cannot resume; model not found: {args.load_model}")
        model = SAC.load(
            args.load_model,
            env=env,
            tensorboard_log=str(args.tensorboard_dir),
            verbose=args.verbose,
        )
        model.set_random_seed(args.seed)
        print(f"Loaded residual SAC model from {args.load_model}")
    else:
        model = SAC(
            "MlpPolicy",
            env,
            learning_rate=float(training_config.get("learning_rate", 3.0e-4)),
            buffer_size=int(training_config.get("buffer_size", 200000)),
            learning_starts=int(training_config.get("learning_starts", 5000)),
            batch_size=int(training_config.get("batch_size", 256)),
            gamma=float(training_config.get("gamma", 0.99)),
            tau=float(training_config.get("tau", 0.005)),
            train_freq=1,
            gradient_steps=1,
            verbose=args.verbose,
            seed=args.seed,
            tensorboard_log=str(args.tensorboard_dir),
        )
    model.learn(
        total_timesteps=total_timesteps,
        log_interval=args.log_interval,
        progress_bar=args.progress_bar,
        tb_log_name=args.run_name,
        reset_num_timesteps=args.load_model is None,
    )

    model_path = args.model_dir / f"{args.run_name}.zip"
    model.save(model_path)
    env.close()
    print(f"Saved residual SAC model to {model_path}")
    return model_path


def check_dependencies() -> None:
    dependencies = ("torch", "stable_baselines3")
    missing = [dependency for dependency in dependencies if importlib.util.find_spec(dependency) is None]
    if missing:
        print(f"Missing RL dependencies: {', '.join(missing)}")
        print("Install them with: py -m pip install -r requirements.txt")
        raise SystemExit(1)
    print("RL dependencies are installed.")


def _require_rl_dependencies() -> None:
    try:
        check_dependencies()
    except SystemExit as exc:
        if exc.code:
            raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train residual SAC on top of the MPC controller.")
    parser.add_argument("--trajectory", choices=("circle", "figure_eight", "lane_change"), default="lane_change")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--run-name", default="residual_sac_dynamic")
    parser.add_argument("--total-timesteps", type=int, default=None)
    parser.add_argument("--load-model", type=Path, default=None, help="Resume training from a saved SB3 model.")
    parser.add_argument("--learning-starts", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--buffer-size", type=int, default=None)
    parser.add_argument("--smoke", action="store_true", help="Run a tiny dependency/env integration check.")
    parser.add_argument("--disable-cbf", action="store_true", help="Train residual MPC without applying CBF.")
    parser.add_argument("--disable-cbf-config", action="store_true", help="Train without loading obstacle/CBF config.")
    parser.add_argument("--disable-randomization", action="store_true", help="Disable reset-time obstacle/disturbance randomization.")
    parser.add_argument("--progress-bar", action="store_true")
    parser.add_argument("--log-interval", type=int, default=4)
    parser.add_argument("--verbose", type=int, default=1)
    parser.add_argument("--check-deps", action="store_true", help="Only check whether torch/SB3 are installed.")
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
        "--model-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "models",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "logs" / "rl",
    )
    parser.add_argument(
        "--tensorboard-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "tensorboard",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.check_deps:
        check_dependencies()
        return
    train(args)


if __name__ == "__main__":
    main()
