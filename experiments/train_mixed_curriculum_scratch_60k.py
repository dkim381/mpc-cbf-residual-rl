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
from rl.train_residual_sac import check_dependencies


CURRICULUM_ENVS = [
    ("14a_single_dynamic", PROJECT_ROOT / "configs" / "cbf_lookahead_dynamic.yaml"),
    ("14c_two_dynamic", PROJECT_ROOT / "configs" / "cbf_lookahead_multi_dynamic.yaml"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train residual SAC on a mixed 14A/14C curriculum.")
    parser.add_argument("--total-timesteps", type=int, default=60000)
    parser.add_argument("--seed", type=int, default=61)
    parser.add_argument("--run-name", default="residual_sac_mixed_curriculum_scratch_60k")
    parser.add_argument("--progress-bar", action="store_true")
    parser.add_argument("--log-interval", type=int, default=4)
    parser.add_argument("--verbose", type=int, default=1)
    parser.add_argument(
        "--residual-config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "residual_rl_mixed_curriculum_train.yaml",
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


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file_handle:
        return yaml.safe_load(file_handle)


def make_env(args: argparse.Namespace, curriculum_name: str, cbf_config: Path, rank: int):
    from stable_baselines3.common.monitor import Monitor

    def _init() -> Monitor:
        env = ResidualMPCEnv.from_config_files(
            tracking_config_path=args.tracking_config,
            mpc_config_path=args.mpc_config,
            residual_config_path=args.residual_config,
            cbf_config_path=cbf_config,
            trajectory_name="lane_change",
            apply_cbf=True,
            enable_randomization=None,
        )
        monitor_path = args.log_dir / f"{args.run_name}_{rank}_{curriculum_name}_monitor.csv"
        return Monitor(env, filename=str(monitor_path))

    return _init


def train(args: argparse.Namespace) -> Path:
    check_dependencies()
    if importlib.util.find_spec("stable_baselines3") is None:
        raise ImportError("stable-baselines3 is missing. Install with: py -m pip install -r requirements.txt")

    from stable_baselines3 import SAC
    from stable_baselines3.common.utils import set_random_seed
    from stable_baselines3.common.vec_env import DummyVecEnv

    residual_config = load_yaml(args.residual_config)
    training_config = dict(residual_config.get("training", {}))
    total_timesteps = args.total_timesteps or int(training_config.get("total_timesteps", 120000))

    args.log_dir.mkdir(parents=True, exist_ok=True)
    args.model_dir.mkdir(parents=True, exist_ok=True)
    set_random_seed(args.seed)

    env = DummyVecEnv(
        [
            make_env(args, curriculum_name, cbf_config, rank)
            for rank, (curriculum_name, cbf_config) in enumerate(CURRICULUM_ENVS)
        ]
    )
    model = SAC(
        "MlpPolicy",
        env,
        learning_rate=float(training_config.get("learning_rate", 3.0e-4)),
        buffer_size=int(training_config.get("buffer_size", 250000)),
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
        reset_num_timesteps=True,
    )

    model_path = args.model_dir / f"{args.run_name}.zip"
    model.save(model_path)
    env.close()
    print(f"Saved residual SAC model to {model_path}")
    return model_path


def main() -> None:
    train(parse_args())


if __name__ == "__main__":
    main()
