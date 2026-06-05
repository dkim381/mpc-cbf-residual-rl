from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from envs.residual_mpc_env import OBSERVATION_FIELDS, ResidualMPCEnv


def run_smoke_test(args: argparse.Namespace) -> None:
    env = ResidualMPCEnv.from_config_files(
        tracking_config_path=args.tracking_config,
        mpc_config_path=args.mpc_config,
        residual_config_path=args.residual_config,
        cbf_config_path=None if args.disable_cbf_config else args.cbf_config,
        trajectory_name=args.trajectory,
        apply_cbf=not args.disable_cbf,
        enable_randomization=None if not args.disable_randomization else False,
    )
    observation, info = env.reset(seed=args.seed)
    _assert_observation(env, observation)
    print(f"Observation shape: {observation.shape}")
    print(f"Observation fields: {', '.join(OBSERVATION_FIELDS)}")
    print(f"Initial MPC: {info['mpc_control']}")
    print(f"Apply CBF: {info['apply_cbf']}")
    print(f"Randomization: {info['randomization']}")

    total_reward = 0.0
    cbf_active_count = 0
    collision_count = 0
    safety_violation_count = 0

    for step_index in range(args.steps):
        action = np.zeros(env.action_space.shape, dtype=np.float32) if args.zero_action else env.action_space.sample()
        observation, reward, terminated, truncated, info = env.step(action)
        _assert_observation(env, observation)
        if not np.isfinite(reward):
            raise RuntimeError(f"Non-finite reward at step {step_index}: {reward}")

        total_reward += reward
        cbf_active_count += int(info["cbf_active"])
        collision_count += int(info["collision"])
        safety_violation_count += int(info["safety_violation"])

        if step_index % max(1, args.print_every) == 0:
            print(
                f"step={step_index:03d} "
                f"reward={reward:7.3f} "
                f"err={info['tracking_error']:.3f} "
                f"res=({info['residual_v']:.3f}, {info['residual_omega']:.3f}) "
                f"mpc=({info['mpc_v']:.3f}, {info['mpc_omega']:.3f}) "
                f"safe=({info['safe_v']:.3f}, {info['safe_omega']:.3f}) "
                f"cbf={info['cbf_status']}"
            )

        if terminated or truncated:
            print(f"Episode ended at step {step_index}: terminated={terminated}, truncated={truncated}")
            break

    print(f"Total reward: {total_reward:.3f}")
    print(f"CBF active steps: {cbf_active_count}")
    print(f"Safety violations: {safety_violation_count}")
    print(f"Collisions: {collision_count}")
    env.close()


def _assert_observation(env: ResidualMPCEnv, observation: np.ndarray) -> None:
    if observation.shape != env.observation_space.shape:
        raise RuntimeError(
            f"Unexpected observation shape: {observation.shape}, expected {env.observation_space.shape}"
        )
    if not np.all(np.isfinite(observation)):
        raise RuntimeError(f"Observation contains non-finite values: {observation}")
    if not env.observation_space.contains(observation):
        raise RuntimeError(f"Observation is outside the declared observation space: {observation}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke-test the residual MPC Gymnasium environment.")
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--print-every", type=int, default=5)
    parser.add_argument("--trajectory", choices=("circle", "figure_eight", "lane_change"), default="lane_change")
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
    parser.add_argument("--disable-cbf", action="store_true", help="Keep obstacle metrics but do not apply CBF.")
    parser.add_argument("--disable-cbf-config", action="store_true", help="Run without loading any obstacle/CBF config.")
    parser.add_argument("--disable-randomization", action="store_true", help="Disable reset-time randomization.")
    parser.add_argument("--zero-action", action="store_true", help="Use zero residual actions instead of random actions.")
    return parser.parse_args()


def main() -> None:
    run_smoke_test(parse_args())


if __name__ == "__main__":
    main()
