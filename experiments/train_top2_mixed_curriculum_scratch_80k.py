from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.train_mixed_curriculum_scratch_60k import train


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train residual SAC from scratch with top-2 obstacle observations.")
    parser.add_argument("--total-timesteps", type=int, default=80000)
    parser.add_argument("--seed", type=int, default=109)
    parser.add_argument("--run-name", default="residual_sac_top2_mixed_scratch_80k")
    parser.add_argument("--progress-bar", action="store_true")
    parser.add_argument("--log-interval", type=int, default=4)
    parser.add_argument("--verbose", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.residual_config = PROJECT_ROOT / "configs" / "residual_rl_top2_mixed_train.yaml"
    args.tracking_config = PROJECT_ROOT / "configs" / "mujoco_tracking.yaml"
    args.mpc_config = PROJECT_ROOT / "configs" / "mpc_mujoco.yaml"
    args.model_dir = PROJECT_ROOT / "results" / "models"
    args.log_dir = PROJECT_ROOT / "results" / "logs" / "rl"
    args.tensorboard_dir = PROJECT_ROOT / "results" / "tensorboard"
    train(args)


if __name__ == "__main__":
    main()
