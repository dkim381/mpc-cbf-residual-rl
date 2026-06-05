from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from envs.mushr_mujoco_direct import DEFAULT_MODEL_PATH, MushrMujocoDirect, MushrState


class MushrMujocoGymEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        car_name: str = "buddy",
        frame_skip: int = 5,
        episode_duration: float = 20.0,
        speed_range: tuple[float, float] = (0.0, 3.0),
        steering_range: tuple[float, float] = (-0.38, 0.38),
        initial_pose: tuple[float, float, float] = (0.0, 0.0, 0.0),
        position_limit: float = 50.0,
        disturbance_config: dict[str, Any] | None = None,
    ):
        super().__init__()
        self.direct_env = MushrMujocoDirect(
            model_path=model_path,
            car_name=car_name,
            frame_skip=frame_skip,
        )
        self.episode_duration = float(episode_duration)
        self.initial_pose = tuple(float(value) for value in initial_pose)
        self.elapsed_time = 0.0
        self.disturbance_config = self._normalize_disturbance_config(disturbance_config)
        self.action_delay_steps = int(self.disturbance_config["actuator_delay_steps"])
        self.action_delay_buffer: list[np.ndarray] = []
        self.direct_env.set_friction_scale(self.disturbance_config["friction_scale"])

        self.action_space = spaces.Box(
            low=np.array([speed_range[0], steering_range[0]], dtype=np.float32),
            high=np.array([speed_range[1], steering_range[1]], dtype=np.float32),
            dtype=np.float32,
        )
        self.observation_space = spaces.Box(
            low=np.array(
                [-position_limit, -position_limit, -np.pi, speed_range[0], steering_range[0]],
                dtype=np.float32,
            ),
            high=np.array(
                [position_limit, position_limit, np.pi, speed_range[1], steering_range[1]],
                dtype=np.float32,
            ),
            dtype=np.float32,
        )

    @property
    def dt(self) -> float:
        return self.direct_env.dt

    def set_disturbance_config(self, disturbance_config: dict[str, Any] | None) -> None:
        self.disturbance_config = self._normalize_disturbance_config(disturbance_config)
        self.action_delay_steps = int(self.disturbance_config["actuator_delay_steps"])
        self.direct_env.set_friction_scale(self.disturbance_config["friction_scale"])

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        pose = self.initial_pose
        if options is not None and "initial_pose" in options:
            pose = tuple(float(value) for value in options["initial_pose"])

        self.elapsed_time = 0.0
        self.action_delay_buffer = [
            np.zeros(self.action_space.shape, dtype=np.float32)
            for _ in range(self.action_delay_steps)
        ]
        self.direct_env.set_friction_scale(self.disturbance_config["friction_scale"])
        state = self.direct_env.reset(*pose)
        true_observation = self._state_to_obs(state)
        noisy_observation = self._apply_observation_noise(true_observation)
        return noisy_observation, self._build_info(state, true_observation, noisy_observation)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        clipped_action = np.clip(action, self.action_space.low, self.action_space.high)
        noisy_action = self._apply_action_noise(clipped_action.astype(np.float32))
        delayed_action = self._apply_actuator_delay(noisy_action.astype(np.float32))
        external_force = self._external_force_for_current_step()
        state = self.direct_env.step(delayed_action, external_force=external_force)
        self.elapsed_time += self.dt

        true_observation = self._state_to_obs(state)
        observation = self._apply_observation_noise(true_observation)
        reward = 0.0
        terminated = False
        truncated = self.elapsed_time >= self.episode_duration
        info = self._build_info(state, true_observation, observation)
        info["raw_action"] = np.asarray(action, dtype=np.float32)
        info["applied_action"] = clipped_action.astype(np.float32)
        info["noisy_action"] = noisy_action.astype(np.float32)
        info["delayed_action"] = delayed_action.astype(np.float32)
        info["external_force"] = external_force.astype(np.float32)
        info["friction_scale"] = self.disturbance_config["friction_scale"]

        return observation, reward, terminated, truncated, info

    def _state_to_obs(self, state: MushrState) -> np.ndarray:
        return state.as_array().astype(np.float32)

    def _build_info(
        self,
        state: MushrState,
        true_observation: np.ndarray,
        noisy_observation: np.ndarray,
    ) -> dict[str, Any]:
        return {
            "time": self.elapsed_time,
            "x_position": state.x_position,
            "y_position": state.y_position,
            "yaw": state.yaw,
            "speed_command": state.speed_command,
            "steering_command": state.steering_command,
            "true_observation": true_observation.copy(),
            "noisy_observation": noisy_observation.copy(),
        }

    def _apply_actuator_delay(self, action: np.ndarray) -> np.ndarray:
        if self.action_delay_steps <= 0:
            return action.copy()

        self.action_delay_buffer.append(action.copy())
        return self.action_delay_buffer.pop(0)

    def _apply_action_noise(self, action: np.ndarray) -> np.ndarray:
        action_noise_std = self.disturbance_config["action_noise_std"]
        if not np.any(action_noise_std > 0.0):
            return action.copy()

        noisy_action = action.copy()
        noisy_action += self.np_random.normal(0.0, action_noise_std, size=2).astype(np.float32)
        return np.clip(noisy_action, self.action_space.low, self.action_space.high).astype(np.float32)

    def _apply_observation_noise(self, observation: np.ndarray) -> np.ndarray:
        noisy_observation = observation.copy()
        noise_std = self.disturbance_config["obs_noise_std"]
        if np.any(noise_std > 0.0):
            noisy_observation[:3] += self.np_random.normal(0.0, noise_std, size=3).astype(np.float32)
            noisy_observation[2] = (noisy_observation[2] + np.pi) % (2.0 * np.pi) - np.pi
        return noisy_observation.astype(np.float32)

    def _external_force_for_current_step(self) -> np.ndarray:
        impulse_config = self.disturbance_config["external_impulse"]
        if not impulse_config["enabled"]:
            return np.zeros(3, dtype=float)

        impulse_start = float(impulse_config["start_time"])
        impulse_end = impulse_start + float(impulse_config["duration"])
        if not (impulse_start <= self.elapsed_time < impulse_end):
            return np.zeros(3, dtype=float)

        current_yaw = self.direct_env.get_state().yaw
        lateral_direction = np.array([-np.sin(current_yaw), np.cos(current_yaw), 0.0], dtype=float)
        sign = float(impulse_config["direction_sign"])
        return lateral_direction * sign * float(impulse_config["force"])

    @staticmethod
    def _normalize_disturbance_config(config: dict[str, Any] | None) -> dict[str, Any]:
        config = {} if config is None else dict(config)
        obs_noise_std = config.get("obs_noise_std", [0.0, 0.0, 0.0])
        if isinstance(obs_noise_std, (int, float)):
            obs_noise_std = [float(obs_noise_std)] * 3
        action_noise_std = config.get("action_noise_std", [0.0, 0.0])
        if isinstance(action_noise_std, (int, float)):
            action_noise_std = [float(action_noise_std)] * 2

        external_impulse_config = dict(config.get("external_impulse", {}))
        normalized_impulse = {
            "enabled": bool(external_impulse_config.get("enabled", False)),
            "start_time": float(external_impulse_config.get("start_time", 8.0)),
            "duration": float(external_impulse_config.get("duration", 0.2)),
            "force": float(external_impulse_config.get("force", 0.0)),
            "direction_sign": float(external_impulse_config.get("direction_sign", 1.0)),
        }

        return {
            "obs_noise_std": np.asarray(obs_noise_std, dtype=np.float32),
            "action_noise_std": np.asarray(action_noise_std, dtype=np.float32),
            "actuator_delay_steps": int(config.get("actuator_delay_steps", 0)),
            "friction_scale": float(config.get("friction_scale", 1.0)),
            "external_impulse": normalized_impulse,
        }
