from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from controllers.ackermann_adapter import UnicycleToAckermannAdapter
from envs.mushr_gym_env import MushrMujocoGymEnv


def main() -> None:
    adapter = UnicycleToAckermannAdapter()
    sample_controls = [
        np.array([1.0, 0.0]),
        np.array([1.0, 0.8]),
        np.array([2.0, -0.8]),
        np.array([0.05, 2.5]),
    ]

    for unicycle_control in sample_controls:
        ackermann_action = adapter.convert_array(unicycle_control)
        print(
            f"unicycle [v, omega]={np.array2string(unicycle_control, precision=3)} "
            f"-> mushr [speed, steer]={np.array2string(ackermann_action, precision=3)}"
        )

    env = MushrMujocoGymEnv(episode_duration=0.5)
    observation, _ = env.reset()
    print(f"initial obs={np.array2string(observation, precision=3)}")

    for step_index in range(5):
        unicycle_control = np.array([1.0, 0.8], dtype=float)
        action = adapter.convert_array(unicycle_control)
        observation, _, _, _, info = env.step(action)
        print(
            f"step={step_index + 1}, "
            f"action={np.array2string(action, precision=3)}, "
            f"obs={np.array2string(observation, precision=3)}, "
            f"yaw={info['yaw']:.3f}"
        )

    print("Unicycle-to-Ackermann adapter smoke test passed.")


if __name__ == "__main__":
    main()
