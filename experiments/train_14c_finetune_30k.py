from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rl.train_residual_sac import train


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune an existing residual SAC policy on two-dynamic 14C episodes.")
    parser.add_argument("--total-timesteps", type=int, default=30000)
    parser.add_argument("--seed", type=int, default=59)
    parser.add_argument("--run-name", default="residual_sac_14c_ft_from_hazard_scratch_30k")
    parser.add_argument(
        "--load-model",
        type=Path,
        default=PROJECT_ROOT / "results" / "models" / "residual_sac_hazard_scratch_50k.zip",
    )
    parser.add_argument("--progress-bar", action="store_true")
    parser.add_argument("--verbose", type=int, default=1)
    return parser.parse_args()


def build_train_args(args: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(
        trajectory="lane_change",
        seed=args.seed,
        run_name=args.run_name,
        total_timesteps=args.total_timesteps,
        load_model=args.load_model,
        learning_starts=None,
        batch_size=None,
        buffer_size=None,
        smoke=False,
        disable_cbf=False,
        disable_cbf_config=False,
        disable_randomization=False,
        progress_bar=args.progress_bar,
        log_interval=4,
        verbose=args.verbose,
        check_deps=False,
        tracking_config=PROJECT_ROOT / "configs" / "mujoco_tracking.yaml",
        mpc_config=PROJECT_ROOT / "configs" / "mpc_mujoco.yaml",
        residual_config=PROJECT_ROOT / "configs" / "residual_rl_14c_train.yaml",
        cbf_config=PROJECT_ROOT / "configs" / "cbf_lookahead_multi_dynamic.yaml",
        model_dir=PROJECT_ROOT / "results" / "models",
        log_dir=PROJECT_ROOT / "results" / "logs" / "rl",
        tensorboard_dir=PROJECT_ROOT / "results" / "tensorboard",
    )


def main() -> None:
    train(build_train_args(parse_args()))


if __name__ == "__main__":
    main()
