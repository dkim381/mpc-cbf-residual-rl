from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.train_mixed_curriculum_finetune_50k import train


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune Mixed120k on the mixed curriculum with stronger CBF-burden reward penalties."
    )
    parser.add_argument("--total-timesteps", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=97)
    parser.add_argument("--run-name", default="residual_sac_cbf_burden_ft_mixed120k_50k")
    parser.add_argument(
        "--load-model",
        type=Path,
        default=PROJECT_ROOT / "results" / "models" / "residual_sac_mixed_curriculum_scratch_120k.zip",
    )
    parser.add_argument("--progress-bar", action="store_true")
    parser.add_argument("--log-interval", type=int, default=4)
    parser.add_argument("--verbose", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.residual_config = PROJECT_ROOT / "configs" / "residual_rl_cbf_burden_mixed_train.yaml"
    args.tracking_config = PROJECT_ROOT / "configs" / "mujoco_tracking.yaml"
    args.mpc_config = PROJECT_ROOT / "configs" / "mpc_mujoco.yaml"
    args.model_dir = PROJECT_ROOT / "results" / "models"
    args.log_dir = PROJECT_ROOT / "results" / "logs" / "rl"
    args.tensorboard_dir = PROJECT_ROOT / "results" / "tensorboard"
    train(args)


if __name__ == "__main__":
    main()
