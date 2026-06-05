from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from envs.mushr_gym_env import MushrMujocoGymEnv


def main() -> None:
    env = MushrMujocoGymEnv(episode_duration=1.0)
    observation, info = env.reset(options={"initial_pose": (0.0, 0.0, 0.0)})
    print(f"Initial observation: {np.array2string(observation, precision=3)}")
    print(f"Initial info: {info}")

    for step_index in range(5):
        observation, reward, terminated, truncated, info = env.step(
            np.array([1.0, 0.1], dtype=np.float32)
        )
        print(
            f"step={step_index + 1}, "
            f"obs={np.array2string(observation, precision=3)}, "
            f"reward={reward:.3f}, "
            f"terminated={terminated}, truncated={truncated}"
        )

    print("MuSHR Gymnasium wrapper smoke test passed.")


if __name__ == "__main__":
    main()
