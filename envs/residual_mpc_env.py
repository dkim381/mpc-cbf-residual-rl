from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import yaml
from gymnasium import spaces

from controllers.ackermann_adapter import AckermannAdapterConfig, UnicycleToAckermannAdapter
from controllers.cbf_filter import CenterCBFSafetyFilter
from controllers.lookahead_cbf_filter import LookaheadCBFSafetyFilter
from controllers.mpc_controller import UnicycleMPC
from controllers.nominal_models import wrap_angle
from envs.mushr_gym_env import MushrMujocoGymEnv
from envs.mushr_mujoco_direct import DEFAULT_MODEL_PATH
from trajectories.reference_generator import (
    ReferenceTrajectory,
    generate_circle,
    generate_figure_eight,
    generate_lane_change,
    generate_time_array,
)
from trajectories.trajectory_utils import get_reference_window, tracking_error


PROJECT_ROOT = Path(__file__).resolve().parents[1]

OBSERVATION_FIELDS = (
    "body_x_error",
    "body_y_error",
    "yaw_error",
    "speed_command",
    "steering_command",
    "mpc_v",
    "mpc_omega",
    "nearest_obstacle_body_x",
    "nearest_obstacle_body_y",
    "nearest_obstacle_distance",
    "previous_residual_v",
    "previous_residual_omega",
    "previous_cbf_active",
    "previous_cbf_intervention",
)

BASE_OBSERVATION_FIELDS = (
    "body_x_error",
    "body_y_error",
    "yaw_error",
    "speed_command",
    "steering_command",
    "mpc_v",
    "mpc_omega",
)
PREVIOUS_OBSERVATION_FIELDS = (
    "previous_residual_v",
    "previous_residual_omega",
    "previous_cbf_active",
    "previous_cbf_intervention",
)


class ResidualMPCEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        tracking_config: dict[str, Any],
        mpc_config: dict[str, Any],
        residual_config: dict[str, Any],
        cbf_config: dict[str, Any] | None = None,
        trajectory_name: str = "lane_change",
        apply_cbf: bool = True,
        enable_randomization: bool | None = None,
        terminate_on_collision: bool | None = None,
        model_path: str | Path = DEFAULT_MODEL_PATH,
    ):
        super().__init__()
        self.tracking_config = copy.deepcopy(tracking_config)
        self.mpc_config = mpc_config
        self.residual_config = self._normalize_residual_config(residual_config)
        if terminate_on_collision is not None:
            self.residual_config["terminate_on_collision"] = bool(terminate_on_collision)
        self.base_cbf_config = copy.deepcopy(cbf_config)
        self.base_disturbance_config = copy.deepcopy(tracking_config.get("disturbance", {}))
        self.trajectory_name = trajectory_name
        self.apply_cbf = bool(apply_cbf)
        self.enable_randomization = (
            bool(self.residual_config["randomization"]["enabled"])
            if enable_randomization is None
            else bool(enable_randomization)
        )
        self.current_randomization: dict[str, Any] = {}

        self.trajectory = self._build_trajectory(self.tracking_config, trajectory_name)
        self.controller = UnicycleMPC.from_config(mpc_config)
        self.adapter = UnicycleToAckermannAdapter(
            AckermannAdapterConfig(**self.tracking_config["adapter"])
        )
        self.cbf_filter = _build_cbf_filter(self.base_cbf_config)
        self.base_env = MushrMujocoGymEnv(
            model_path=model_path,
            car_name=self.tracking_config["mujoco"]["car_name"],
            frame_skip=self.tracking_config["mujoco"]["frame_skip"],
            episode_duration=self.tracking_config["mujoco"]["episode_duration"],
            speed_range=(
                self.tracking_config["adapter"]["speed_min"],
                self.tracking_config["adapter"]["speed_max"],
            ),
            steering_range=(
                self.tracking_config["adapter"]["steering_min"],
                self.tracking_config["adapter"]["steering_max"],
            ),
            disturbance_config=self.base_disturbance_config,
        )

        self.action_space = spaces.Box(
            low=-np.ones(2, dtype=np.float32),
            high=np.ones(2, dtype=np.float32),
            dtype=np.float32,
        )
        self.obstacle_observation_count = int(self.residual_config["obstacle_observation_count"])
        self.observation_fields = _build_observation_fields(self.obstacle_observation_count)
        self.observation_space = _build_observation_space(self.obstacle_observation_count)

        self.step_index = 0
        self.previous_mpc_control: np.ndarray | None = None
        self.previous_residual_control = np.zeros(2, dtype=float)
        self.previous_cbf_active = 0.0
        self.previous_cbf_intervention = 0.0
        self.current_observation: np.ndarray | None = None
        self.current_true_observation: np.ndarray | None = None
        self.current_mpc_control: np.ndarray | None = None
        self.current_mpc_info: dict[str, Any] = {"status": "not_solved", "cost": np.nan}

    @classmethod
    def from_config_files(
        cls,
        tracking_config_path: str | Path = PROJECT_ROOT / "configs" / "mujoco_tracking.yaml",
        mpc_config_path: str | Path = PROJECT_ROOT / "configs" / "mpc_mujoco.yaml",
        residual_config_path: str | Path = PROJECT_ROOT / "configs" / "residual_rl.yaml",
        cbf_config_path: str | Path | None = PROJECT_ROOT / "configs" / "cbf_lookahead_dynamic.yaml",
        trajectory_name: str = "lane_change",
        apply_cbf: bool = True,
        enable_randomization: bool | None = None,
        terminate_on_collision: bool | None = None,
        model_path: str | Path = DEFAULT_MODEL_PATH,
    ) -> "ResidualMPCEnv":
        cbf_config = None if cbf_config_path is None else _load_yaml(cbf_config_path)
        return cls(
            tracking_config=_load_yaml(tracking_config_path),
            mpc_config=_load_yaml(mpc_config_path),
            residual_config=_load_yaml(residual_config_path),
            cbf_config=cbf_config,
            trajectory_name=trajectory_name,
            apply_cbf=apply_cbf,
            enable_randomization=enable_randomization,
            terminate_on_collision=terminate_on_collision,
            model_path=model_path,
        )

    @property
    def dt(self) -> float:
        return self.base_env.dt

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        initial_pose = self._initial_pose()
        if options is not None and "initial_pose" in options:
            initial_pose = tuple(float(value) for value in options["initial_pose"])

        self.step_index = 0
        self.previous_mpc_control = None
        self.previous_residual_control = np.zeros(2, dtype=float)
        self.previous_cbf_active = 0.0
        self.previous_cbf_intervention = 0.0
        self._apply_episode_randomization()

        observation, base_info = self.base_env.reset(seed=seed, options={"initial_pose": initial_pose})
        self.current_observation = observation
        self.current_true_observation = base_info["true_observation"]
        self._update_current_mpc_control()

        residual_observation = self._build_residual_observation()
        return residual_observation, self._build_reset_info(base_info)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self.current_observation is None or self.current_true_observation is None:
            raise RuntimeError("Call reset() before step().")
        if self.current_mpc_control is None:
            self._update_current_mpc_control()

        normalized_residual = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        residual_control = self._scale_residual_action(normalized_residual)
        nominal_control = self.current_mpc_control + residual_control
        nominal_control = self._clip_unicycle_control(nominal_control)

        current_time = float(self.trajectory.time[self.step_index])
        cbf_result = None
        safe_unicycle_control = nominal_control.copy()
        if self.apply_cbf and self.cbf_filter is not None:
            cbf_result = self.cbf_filter.filter(
                self.current_observation[:3].astype(float),
                nominal_control,
                time_value=current_time,
            )
            safe_unicycle_control = cbf_result.safe_control

        ackermann_command, conversion_info = self.adapter.convert_with_info(safe_unicycle_control)
        next_observation, _, base_terminated, base_truncated, base_info = self.base_env.step(
            ackermann_command.as_array()
        )

        next_step_index = min(self.step_index + 1, len(self.trajectory.time) - 1)
        next_time = float(self.trajectory.time[next_step_index])
        next_true_observation = base_info["true_observation"]
        reward, reward_info = self._compute_reward(
            true_observation=next_true_observation,
            reference_state=self.trajectory.states[next_step_index],
            residual_control=residual_control,
            safe_unicycle_control=safe_unicycle_control,
            cbf_result=cbf_result,
            time_value=next_time,
        )
        terminated = bool(base_terminated or reward_info["collision"])
        if not self.residual_config["terminate_on_collision"]:
            terminated = bool(base_terminated)
        truncated = bool(base_truncated or next_step_index >= len(self.trajectory.time) - 1)

        info = self._build_step_info(
            base_info=base_info,
            normalized_residual=normalized_residual,
            residual_control=residual_control,
            nominal_control=nominal_control,
            safe_unicycle_control=safe_unicycle_control,
            cbf_result=cbf_result,
            conversion_info=conversion_info,
            reward_info=reward_info,
            time_value=current_time,
            next_time=next_time,
        )

        self.previous_mpc_control = self.current_mpc_control.copy()
        self.previous_residual_control = residual_control.copy()
        self.previous_cbf_active = float(info["cbf_active"])
        self.previous_cbf_intervention = float(info["cbf_intervention_norm"])
        self.step_index = next_step_index
        self.current_observation = next_observation
        self.current_true_observation = next_true_observation
        self._update_current_mpc_control()

        return self._build_residual_observation(), float(reward), terminated, truncated, info

    def close(self) -> None:
        return None

    def _update_current_mpc_control(self) -> None:
        if self.current_observation is None:
            return

        observed_state = self.current_observation[:3].astype(float)
        observed_state[2] = wrap_angle(observed_state[2])
        reference_states, reference_controls = get_reference_window(
            trajectory=self.trajectory,
            start_index=self.step_index,
            horizon=self.controller.horizon,
        )
        self.current_mpc_control, self.current_mpc_info = self.controller.solve(
            current_state=observed_state,
            reference_states=reference_states,
            reference_controls=reference_controls,
            previous_control=self.previous_mpc_control,
        )

    def _build_residual_observation(self) -> np.ndarray:
        if self.current_observation is None or self.current_mpc_control is None:
            raise RuntimeError("Current observation and MPC control must be available.")

        observed_state = self.current_observation[:3].astype(float)
        observed_state[2] = wrap_angle(observed_state[2])
        reference_state = self.trajectory.states[self.step_index]
        body_x_error, body_y_error = _body_frame_position_error(observed_state, reference_state)
        yaw_error = wrap_angle(reference_state[2] - observed_state[2])
        obstacle_features = self._obstacle_features(observed_state)
        obstacle_values = [
            value
            for obstacle in obstacle_features
            for value in (obstacle["body_x"], obstacle["body_y"], obstacle["distance"])
        ]

        observation = np.array(
            [
                body_x_error,
                body_y_error,
                yaw_error,
                float(self.current_observation[3]),
                float(self.current_observation[4]),
                float(self.current_mpc_control[0]),
                float(self.current_mpc_control[1]),
                *obstacle_values,
                float(self.previous_residual_control[0]),
                float(self.previous_residual_control[1]),
                self.previous_cbf_active,
                self.previous_cbf_intervention,
            ],
            dtype=np.float32,
        )
        return np.clip(observation, self.observation_space.low, self.observation_space.high)

    def _obstacle_features(self, state: np.ndarray) -> list[dict[str, float]]:
        feature_count = int(self.residual_config["obstacle_observation_count"])
        fallback = {"body_x": 50.0, "body_y": 0.0, "distance": 50.0}
        if self.cbf_filter is None or not getattr(self.cbf_filter, "obstacles", []):
            return [dict(fallback) for _ in range(feature_count)]

        time_value = float(self.trajectory.time[self.step_index])
        obstacles = getattr(self.cbf_filter, "obstacles", [])
        if self.residual_config["observe_only_visible_obstacles"] and hasattr(self.cbf_filter, "visible_obstacles"):
            visible_obstacles = self.cbf_filter.visible_obstacles(state, time_value=time_value)
            obstacles = visible_obstacles
        if not obstacles:
            return [dict(fallback) for _ in range(feature_count)]

        vehicle_position = state[:2]
        sorted_obstacles = sorted(
            obstacles,
            key=lambda obstacle: float(np.linalg.norm(vehicle_position - obstacle.position_at(time_value))),
        )
        features = []
        for obstacle in sorted_obstacles[:feature_count]:
            obstacle_position = obstacle.position_at(time_value)
            body_x, body_y = _body_frame_vector(state, obstacle_position - vehicle_position)
            distance = float(np.linalg.norm(vehicle_position - obstacle_position))
            features.append({"body_x": float(body_x), "body_y": float(body_y), "distance": distance})

        while len(features) < feature_count:
            features.append(dict(fallback))
        return features

    def _scale_residual_action(self, normalized_residual: np.ndarray) -> np.ndarray:
        residual_scale = float(self.residual_config["residual_scale"])
        residual_limits = np.asarray(self.residual_config["residual_action_scale"], dtype=float)
        return residual_scale * residual_limits * normalized_residual

    def _clip_unicycle_control(self, control: np.ndarray) -> np.ndarray:
        clipped = np.asarray(control, dtype=float).copy()
        constraints = self.controller.constraints
        clipped[0] = np.clip(clipped[0], constraints.v_min, constraints.v_max)
        clipped[1] = np.clip(clipped[1], constraints.omega_min, constraints.omega_max)
        return clipped

    def _compute_reward(
        self,
        true_observation: np.ndarray,
        reference_state: np.ndarray,
        residual_control: np.ndarray,
        safe_unicycle_control: np.ndarray,
        cbf_result,
        time_value: float,
    ) -> tuple[float, dict[str, float | bool]]:
        true_state = true_observation[:3].astype(float)
        true_state[2] = wrap_angle(true_state[2])
        position_error, yaw_error = tracking_error(true_state, reference_state)
        safety_clearance, collision_clearance = self._safety_metrics(true_state, time_value)
        safety_violation = bool(safety_clearance < 0.0)
        collision = bool(collision_clearance < 0.0)
        cbf_active = bool(cbf_result.active) if cbf_result is not None else False
        cbf_intervention = float(cbf_result.intervention_norm) if cbf_result is not None else 0.0
        stopped = bool(abs(safe_unicycle_control[0]) <= self.residual_config["stop_speed_threshold"])

        weights = self.residual_config["reward"]
        reward = (
            -weights["tracking_error"] * position_error
            -weights["yaw_error"] * abs(yaw_error)
            -weights["control_effort"] * float(np.sum(safe_unicycle_control**2))
            -weights["residual_action"] * float(np.sum(residual_control**2))
            -weights["cbf_active"] * float(cbf_active)
            -weights["cbf_intervention"] * cbf_intervention
            -weights["safety_violation"] * float(safety_violation)
            -weights["collision"] * float(collision)
            -weights["stop"] * float(stopped)
        )
        return reward, {
            "tracking_error": position_error,
            "yaw_error": yaw_error,
            "min_safety_clearance": safety_clearance,
            "min_collision_clearance": collision_clearance,
            "safety_violation": safety_violation,
            "collision": collision,
            "cbf_active": cbf_active,
            "cbf_intervention_norm": cbf_intervention,
            "stopped": stopped,
        }

    def _safety_metrics(self, state: np.ndarray, time_value: float) -> tuple[float, float]:
        if self.cbf_filter is None or not getattr(self.cbf_filter, "obstacles", []):
            return np.inf, np.inf
        safety_clearances = self.cbf_filter.safety_clearances(state, time_value=time_value)
        collision_clearances = self.cbf_filter.collision_clearances(state, time_value=time_value)
        return float(np.min(safety_clearances)), float(np.min(collision_clearances))

    def _build_reset_info(self, base_info: dict[str, Any]) -> dict[str, Any]:
        return {
            **base_info,
            "observation_fields": self.observation_fields,
            "trajectory": self.trajectory_name,
            "apply_cbf": self.apply_cbf,
            "randomization": self.current_randomization,
            "mpc_control": self.current_mpc_control.copy(),
            "mpc_status": self.current_mpc_info["status"],
        }

    def _build_step_info(
        self,
        base_info: dict[str, Any],
        normalized_residual: np.ndarray,
        residual_control: np.ndarray,
        nominal_control: np.ndarray,
        safe_unicycle_control: np.ndarray,
        cbf_result,
        conversion_info,
        reward_info: dict[str, float | bool],
        time_value: float,
        next_time: float,
    ) -> dict[str, Any]:
        cbf_active = bool(cbf_result.active) if cbf_result is not None else False
        cbf_status = str(cbf_result.status) if cbf_result is not None else "disabled"
        cbf_intervention = float(cbf_result.intervention_norm) if cbf_result is not None else 0.0
        cbf_slack = float(cbf_result.max_slack) if cbf_result is not None else 0.0
        visible_obstacle_count = 0
        if self.cbf_filter is not None and hasattr(self.cbf_filter, "visible_obstacles"):
            visible_obstacle_count = len(
                self.cbf_filter.visible_obstacles(
                    self.current_observation[:3].astype(float),
                    time_value=time_value,
                )
            )

        return {
            **base_info,
            **reward_info,
            "time": time_value,
            "next_time": next_time,
            "step_index": self.step_index,
            "trajectory": self.trajectory_name,
            "apply_cbf": self.apply_cbf,
            "randomization": self.current_randomization,
            "normalized_residual_v": float(normalized_residual[0]),
            "normalized_residual_omega": float(normalized_residual[1]),
            "residual_v": float(residual_control[0]),
            "residual_omega": float(residual_control[1]),
            "mpc_v": float(self.current_mpc_control[0]),
            "mpc_omega": float(self.current_mpc_control[1]),
            "mpc_status": self.current_mpc_info["status"],
            "mpc_cost": float(self.current_mpc_info["cost"]),
            "nominal_v": float(nominal_control[0]),
            "nominal_omega": float(nominal_control[1]),
            "safe_v": float(safe_unicycle_control[0]),
            "safe_omega": float(safe_unicycle_control[1]),
            "ackermann_speed": float(conversion_info.raw_speed),
            "ackermann_steering": float(conversion_info.raw_steering_angle),
            "speed_saturated": int(conversion_info.speed_saturated),
            "steering_saturated": int(conversion_info.steering_saturated),
            "cbf_status": cbf_status,
            "cbf_active": int(cbf_active),
            "cbf_intervention_norm": cbf_intervention,
            "cbf_max_slack": cbf_slack,
            "visible_obstacle_count": int(visible_obstacle_count),
        }

    def _initial_pose(self) -> tuple[float, float, float]:
        reference_state = self.trajectory.states[0]
        initial_offset = self.tracking_config["initial_offset"]
        return (
            float(reference_state[0] + initial_offset["x"]),
            float(reference_state[1] + initial_offset["y"]),
            float(wrap_angle(reference_state[2] + initial_offset["yaw"])),
        )

    @staticmethod
    def _build_trajectory(config: dict[str, Any], trajectory_name: str) -> ReferenceTrajectory:
        time_values = generate_time_array(
            duration=config["simulation"]["duration"],
            dt=config["simulation"]["dt"],
        )
        trajectory_config = config["trajectories"][trajectory_name]

        if trajectory_name == "circle":
            return generate_circle(time_values, **trajectory_config)
        if trajectory_name == "figure_eight":
            return generate_figure_eight(time_values, **trajectory_config)
        if trajectory_name == "lane_change":
            return generate_lane_change(time_values, **trajectory_config)

        raise ValueError(f"Unsupported trajectory: {trajectory_name}")

    @staticmethod
    def _normalize_residual_config(config: dict[str, Any]) -> dict[str, Any]:
        reward_defaults = {
            "tracking_error": 2.0,
            "yaw_error": 0.3,
            "control_effort": 0.02,
            "residual_action": 0.10,
            "cbf_active": 0.5,
            "cbf_intervention": 0.5,
            "safety_violation": 10.0,
            "collision": 50.0,
            "stop": 0.2,
        }
        reward_config = dict(reward_defaults)
        reward_config.update(config.get("reward", {}))
        randomization_config = _normalize_randomization_config(config.get("randomization", {}))

        return {
            "residual_scale": float(config.get("residual_scale", 0.2)),
            "residual_action_scale": list(config.get("residual_action_scale", [1.0, 1.2])),
            "observe_only_visible_obstacles": bool(config.get("observe_only_visible_obstacles", False)),
            "obstacle_observation_count": max(1, int(config.get("obstacle_observation_count", 1))),
            "terminate_on_collision": bool(config.get("terminate_on_collision", True)),
            "stop_speed_threshold": float(config.get("stop_speed_threshold", 0.05)),
            "reward": reward_config,
            "randomization": randomization_config,
        }

    def _apply_episode_randomization(self) -> None:
        randomized_cbf_config = copy.deepcopy(self.base_cbf_config)
        randomized_disturbance_config = copy.deepcopy(self.base_disturbance_config)
        self.current_randomization = {"enabled": bool(self.enable_randomization)}

        if self.enable_randomization:
            randomization_config = self.residual_config["randomization"]
            randomized_cbf_config, obstacle_info = self._randomize_obstacles(
                randomized_cbf_config,
                randomization_config,
            )
            randomized_disturbance_config, disturbance_info = self._randomize_disturbance(
                randomized_disturbance_config,
                randomization_config,
            )
            self.current_randomization.update(
                {
                    "obstacles": obstacle_info,
                    "disturbance": disturbance_info,
                }
            )

        self.cbf_filter = _build_cbf_filter(randomized_cbf_config)
        self.base_env.set_disturbance_config(randomized_disturbance_config)

    def _randomize_obstacles(
        self,
        cbf_config: dict[str, Any] | None,
        randomization_config: dict[str, Any],
    ) -> tuple[dict[str, Any] | None, list[dict[str, float | str]]]:
        if cbf_config is None:
            return None, []

        obstacle_randomization = randomization_config["obstacles"]
        if not obstacle_randomization["enabled"]:
            return cbf_config, []

        obstacle_infos = []
        for obstacle in cbf_config.get("obstacles", []):
            if not obstacle.get("enabled", True):
                continue

            obstacle_info: dict[str, float | str] = {}
            if obstacle.get("randomize", True):
                if obstacle_randomization["mode"] == "independent":
                    self._apply_independent_obstacle_randomization(obstacle, obstacle_randomization)
                elif obstacle_randomization["mode"] == "t_cross_conditioned":
                    obstacle_info = self._apply_t_cross_conditioned_obstacle_randomization(
                        obstacle,
                        obstacle_randomization,
                    )
                else:
                    raise ValueError(f"Unsupported obstacle randomization mode: {obstacle_randomization['mode']}")

            obstacle_infos.append(
                {
                    "name": str(obstacle.get("name", "obstacle")),
                    "x": float(obstacle["x"]),
                    "y": float(obstacle["y"]),
                    "velocity_x": float(obstacle.get("velocity_x", obstacle.get("vx", 0.0))),
                    "velocity_y": float(obstacle.get("velocity_y", obstacle.get("vy", 0.0))),
                    **obstacle_info,
                }
            )

        return cbf_config, obstacle_infos

    def _apply_independent_obstacle_randomization(
        self,
        obstacle: dict[str, Any],
        obstacle_randomization: dict[str, Any],
    ) -> None:
        if obstacle_randomization["x_range"] is not None:
            obstacle["x"] = self._uniform_from_range(obstacle_randomization["x_range"])
        if obstacle_randomization["y_range"] is not None:
            obstacle["y"] = self._uniform_from_range(obstacle_randomization["y_range"])
        if obstacle_randomization["velocity_x_range"] is not None:
            obstacle["velocity_x"] = self._uniform_from_range(obstacle_randomization["velocity_x_range"])
        if obstacle_randomization["velocity_y_range"] is not None:
            obstacle["velocity_y"] = self._uniform_from_range(obstacle_randomization["velocity_y_range"])

    def _apply_t_cross_conditioned_obstacle_randomization(
        self,
        obstacle: dict[str, Any],
        obstacle_randomization: dict[str, Any],
    ) -> dict[str, float | str]:
        if obstacle_randomization["t_cross_range"] is None:
            raise ValueError("t_cross_conditioned obstacle randomization requires t_cross_range.")

        t_cross = self._uniform_from_range(obstacle_randomization["t_cross_range"])
        trajectory_index = int(np.argmin(np.abs(self.trajectory.time - t_cross)))
        target_position = self.trajectory.states[trajectory_index, :2].astype(float)
        velocity_x = float(obstacle.get("velocity_x", obstacle.get("vx", 0.0)))
        velocity_y = float(obstacle.get("velocity_y", obstacle.get("vy", 0.0)))

        if obstacle_randomization["velocity_x_range"] is not None:
            velocity_x = self._uniform_from_range(obstacle_randomization["velocity_x_range"])
        if obstacle_randomization["velocity_y_range"] is not None:
            velocity_y = self._uniform_from_range(obstacle_randomization["velocity_y_range"])

        x_offset = self._uniform_from_optional_range(obstacle_randomization["x_offset_range"])
        y_offset = self._uniform_from_optional_range(obstacle_randomization["y_offset_range"])
        target_x = float(target_position[0] + x_offset)
        target_y = float(target_position[1] + y_offset)

        obstacle["x"] = target_x - velocity_x * t_cross
        obstacle["y"] = target_y - velocity_y * t_cross
        obstacle["velocity_x"] = velocity_x
        obstacle["velocity_y"] = velocity_y

        return {
            "mode": "t_cross_conditioned",
            "t_cross": float(t_cross),
            "target_x": target_x,
            "target_y": target_y,
        }

    def _randomize_disturbance(
        self,
        disturbance_config: dict[str, Any],
        randomization_config: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, float | list[float]]]:
        disturbance_randomization = randomization_config["disturbance"]
        if not disturbance_randomization["enabled"]:
            return disturbance_config, {}

        if disturbance_randomization["friction_scale_range"] is not None:
            disturbance_config["friction_scale"] = self._uniform_from_range(
                disturbance_randomization["friction_scale_range"]
            )

        if disturbance_randomization["obs_noise_std_range"] is not None:
            sampled_noise_std = self._uniform_from_range(disturbance_randomization["obs_noise_std_range"])
            disturbance_config["obs_noise_std"] = [sampled_noise_std, sampled_noise_std, sampled_noise_std]

        if disturbance_randomization["action_noise_std_range"] is not None:
            sampled_action_noise = self._uniform_from_range(disturbance_randomization["action_noise_std_range"])
            disturbance_config["action_noise_std"] = sampled_action_noise

        return disturbance_config, {
            "friction_scale": float(disturbance_config.get("friction_scale", 1.0)),
            "obs_noise_std": list(disturbance_config.get("obs_noise_std", [0.0, 0.0, 0.0])),
            "action_noise_std": float(disturbance_config.get("action_noise_std", 0.0)),
        }

    def _uniform_from_range(self, value_range: list[float] | tuple[float, float]) -> float:
        return float(self.np_random.uniform(float(value_range[0]), float(value_range[1])))

    def _uniform_from_optional_range(self, value_range: list[float] | tuple[float, float] | None) -> float:
        if value_range is None:
            return 0.0
        return self._uniform_from_range(value_range)


def _body_frame_position_error(state: np.ndarray, reference_state: np.ndarray) -> tuple[float, float]:
    error_vector = reference_state[:2] - state[:2]
    return _body_frame_vector(state, error_vector)


def _body_frame_vector(state: np.ndarray, vector: np.ndarray) -> tuple[float, float]:
    yaw = float(state[2])
    cos_yaw = np.cos(yaw)
    sin_yaw = np.sin(yaw)
    return (
        float(cos_yaw * vector[0] + sin_yaw * vector[1]),
        float(-sin_yaw * vector[0] + cos_yaw * vector[1]),
    )


def _build_observation_fields(obstacle_count: int) -> tuple[str, ...]:
    obstacle_fields = tuple(
        field
        for index in range(obstacle_count)
        for field in (
            f"obstacle_{index + 1}_body_x",
            f"obstacle_{index + 1}_body_y",
            f"obstacle_{index + 1}_distance",
        )
    )
    if obstacle_count == 1:
        obstacle_fields = (
            "nearest_obstacle_body_x",
            "nearest_obstacle_body_y",
            "nearest_obstacle_distance",
        )
    return (*BASE_OBSERVATION_FIELDS, *obstacle_fields, *PREVIOUS_OBSERVATION_FIELDS)


def _build_observation_space(obstacle_count: int) -> spaces.Box:
    low_values = [-50.0, -50.0, -np.pi, 0.0, -0.8, 0.0, -3.0]
    high_values = [50.0, 50.0, np.pi, 5.0, 0.8, 5.0, 3.0]
    for _ in range(obstacle_count):
        low_values.extend([-50.0, -50.0, 0.0])
        high_values.extend([50.0, 50.0, 100.0])
    low_values.extend([-3.0, -3.0, 0.0, 0.0])
    high_values.extend([3.0, 3.0, 1.0, 10.0])
    return spaces.Box(
        low=np.array(low_values, dtype=np.float32),
        high=np.array(high_values, dtype=np.float32),
        dtype=np.float32,
    )


def _build_cbf_filter(config: dict[str, Any] | None):
    if config is None:
        return None
    filter_type = str(config.get("filter_type", "center")).lower()
    if filter_type == "center":
        return CenterCBFSafetyFilter.from_config(config)
    if filter_type == "lookahead":
        return LookaheadCBFSafetyFilter.from_config(config)
    raise ValueError(f"Unsupported CBF filter_type: {filter_type}")


def _load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as file_handle:
        return yaml.safe_load(file_handle)


def _normalize_randomization_config(config: dict[str, Any]) -> dict[str, Any]:
    obstacle_config = dict(config.get("obstacles", {}))
    disturbance_config = dict(config.get("disturbance", {}))
    return {
        "enabled": bool(config.get("enabled", False)),
        "obstacles": {
            "enabled": bool(obstacle_config.get("enabled", False)),
            "mode": str(obstacle_config.get("mode", "independent")).lower(),
            "x_range": _optional_range(obstacle_config.get("x_range")),
            "y_range": _optional_range(obstacle_config.get("y_range")),
            "x_offset_range": _optional_range(
                obstacle_config.get("x_offset_range", _symmetric_range(obstacle_config.get("x_noise")))
            ),
            "y_offset_range": _optional_range(
                obstacle_config.get("y_offset_range", _symmetric_range(obstacle_config.get("y_noise")))
            ),
            "t_cross_range": _optional_range(obstacle_config.get("t_cross_range")),
            "velocity_x_range": _optional_range(obstacle_config.get("velocity_x_range")),
            "velocity_y_range": _optional_range(obstacle_config.get("velocity_y_range")),
        },
        "disturbance": {
            "enabled": bool(disturbance_config.get("enabled", False)),
            "friction_scale_range": _optional_range(disturbance_config.get("friction_scale_range")),
            "obs_noise_std_range": _optional_range(disturbance_config.get("obs_noise_std_range")),
            "action_noise_std_range": _optional_range(disturbance_config.get("action_noise_std_range")),
        },
    }


def _optional_range(value: Any) -> list[float] | None:
    if value is None:
        return None
    if len(value) != 2:
        raise ValueError(f"Expected [min, max] range, got: {value}")
    return [float(value[0]), float(value[1])]


def _symmetric_range(value: Any) -> list[float] | None:
    if value is None:
        return None
    value = float(value)
    return [-value, value]
