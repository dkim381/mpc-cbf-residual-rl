from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.train_mixed_curriculum_scratch_60k import CURRICULUM_ENVS, load_yaml, make_env
from rl.train_residual_sac import check_dependencies


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune an existing residual SAC policy on the mixed 14A/14C curriculum."
    )
    parser.add_argument("--total-timesteps", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--run-name", default="residual_sac_mixed_ft_from_hazard_scratch_50k")
    parser.add_argument(
        "--load-model",
        type=Path,
        default=PROJECT_ROOT / "results" / "models" / "residual_sac_hazard_scratch_50k.zip",
    )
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


def train(args: argparse.Namespace) -> Path:
    check_dependencies()
    if importlib.util.find_spec("stable_baselines3") is None:
        raise ImportError("stable-baselines3 is missing. Install with: py -m pip install -r requirements.txt")
    if not args.load_model.exists():
        raise FileNotFoundError(f"Cannot fine-tune; model not found: {args.load_model}")

    from stable_baselines3 import SAC
    from stable_baselines3.common.utils import set_random_seed
    from stable_baselines3.common.vec_env import DummyVecEnv

    residual_config = load_yaml(args.residual_config)
    training_config = dict(residual_config.get("training", {}))
    total_timesteps = args.total_timesteps or int(training_config.get("total_timesteps", 50000))

    args.log_dir.mkdir(parents=True, exist_ok=True)
    args.model_dir.mkdir(parents=True, exist_ok=True)
    set_random_seed(args.seed)

    env = DummyVecEnv(
        [
            make_env(args, curriculum_name, cbf_config, rank)
            for rank, (curriculum_name, cbf_config) in enumerate(CURRICULUM_ENVS)
        ]
    )
    model = SAC.load(
        args.load_model,
        env=env,
        tensorboard_log=str(args.tensorboard_dir),
        verbose=args.verbose,
    )
    model.set_random_seed(args.seed)
    model.learn(
        total_timesteps=total_timesteps,
        log_interval=args.log_interval,
        progress_bar=args.progress_bar,
        tb_log_name=args.run_name,
        reset_num_timesteps=False,
    )

    model_path = args.model_dir / f"{args.run_name}.zip"
    model.save(model_path)
    env.close()
    print(f"Loaded residual SAC model from {args.load_model}")
    print(f"Saved fine-tuned residual SAC model to {model_path}")
    return model_path


def main() -> None:
    train(parse_args())


if __name__ == "__main__":
    main()
