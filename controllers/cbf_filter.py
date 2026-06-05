from __future__ import annotations

from dataclasses import dataclass

import cvxpy as cp
import numpy as np


@dataclass(frozen=True)
class CircularObstacle:
    name: str
    x_position: float
    y_position: float
    radius: float
    safety_margin: float | None = None
    cbf_margin: float | None = None
    detection_range: float | None = None
    reveal_time: float | None = None
    velocity_x: float = 0.0
    velocity_y: float = 0.0

    @classmethod
    def from_config(cls, config: dict) -> "CircularObstacle":
        return cls(
            name=str(config.get("name", "obstacle")),
            x_position=float(config["x"]),
            y_position=float(config["y"]),
            radius=float(config["radius"]),
            safety_margin=(
                None
                if config.get("safety_margin") is None
                else float(config["safety_margin"])
            ),
            cbf_margin=(
                None
                if config.get("cbf_margin") is None
                else float(config["cbf_margin"])
            ),
            detection_range=(
                None
                if config.get("detection_range") is None
                else float(config["detection_range"])
            ),
            reveal_time=(
                None
                if config.get("reveal_time") is None
                else float(config["reveal_time"])
            ),
            velocity_x=float(config.get("velocity_x", config.get("vx", 0.0))),
            velocity_y=float(config.get("velocity_y", config.get("vy", 0.0))),
        )

    @property
    def position(self) -> np.ndarray:
        return np.array([self.x_position, self.y_position], dtype=float)

    @property
    def velocity(self) -> np.ndarray:
        return np.array([self.velocity_x, self.velocity_y], dtype=float)

    def position_at(self, time_value: float | None) -> np.ndarray:
        if time_value is None:
            return self.position
        return self.position + self.velocity * float(time_value)


@dataclass(frozen=True)
class CenterCBFConfig:
    dt: float
    gamma: float = 0.6
    robot_radius: float = 0.25
    safety_margin: float = 0.20
    slack_penalty: float = 10000.0
    v_weight: float = 1.0
    omega_weight: float = 0.2
    slack_linear_penalty: float = 10.0
    v_min: float = 0.0
    v_max: float = 2.0
    omega_min: float = -1.2
    omega_max: float = 1.2
    emergency_stop_on_failure: bool = True
    active_tolerance: float = 1.0e-4
    omega_bias_enabled: bool = False
    omega_bias_gain: float = 0.0
    omega_bias_activation_distance: float = 1.5
    omega_bias_max: float = 0.8
    omega_bias_lateral_epsilon: float = 0.05
    omega_bias_front_only: bool = True

    @classmethod
    def from_config(cls, config: dict) -> "CenterCBFConfig":
        return cls(**config)


@dataclass(frozen=True)
class CBFResult:
    safe_control: np.ndarray
    status: str
    active: bool
    intervention_norm: float
    max_slack: float
    min_safety_clearance: float
    safety_violation: bool
    emergency_stop: bool
    omega_desired: float
    omega_bias: float


class CenterCBFSafetyFilter:
    def __init__(self, config: CenterCBFConfig, obstacles: list[CircularObstacle]):
        self.config = config
        self.obstacles = obstacles

    @classmethod
    def from_config(cls, config: dict) -> "CenterCBFSafetyFilter":
        cbf_config = CenterCBFConfig.from_config(config["cbf"])
        obstacles = [
            CircularObstacle.from_config(obstacle_config)
            for obstacle_config in config.get("obstacles", [])
            if obstacle_config.get("enabled", True)
        ]
        return cls(config=cbf_config, obstacles=obstacles)

    def filter(
        self,
        state: np.ndarray,
        nominal_control: np.ndarray,
        time_value: float | None = None,
    ) -> CBFResult:
        state = np.asarray(state, dtype=float)
        nominal_control = np.asarray(nominal_control, dtype=float)
        visible_obstacles = self.visible_obstacles(state, time_value)

        if not visible_obstacles:
            safe_control = self._clip_control(nominal_control)
            return self._build_result(
                safe_control=safe_control,
                nominal_control=nominal_control,
                status="no_visible_obstacles" if self.obstacles else "no_obstacles",
                slack_values=np.array([], dtype=float),
                emergency_stop=False,
                state=state,
                time_value=time_value,
            )

        control = cp.Variable(2)
        slack = cp.Variable(len(visible_obstacles), nonneg=True)

        constraints = [
            control[0] >= self.config.v_min,
            control[0] <= self.config.v_max,
            control[1] >= self.config.omega_min,
            control[1] <= self.config.omega_max,
        ]
        constraints.extend(
            self._cbf_constraints(
                state,
                control,
                slack,
                visible_obstacles,
                time_value=time_value,
            )
        )
        desired_control = self._desired_control(state, nominal_control, visible_obstacles)

        objective = cp.Minimize(
            self.config.v_weight * cp.square(control[0] - nominal_control[0])
            + self.config.omega_weight * cp.square(control[1] - desired_control[1])
            + self.config.slack_penalty * cp.sum_squares(slack)
            + self.config.slack_linear_penalty * cp.sum(slack)
        )
        problem = cp.Problem(objective, constraints)

        try:
            problem.solve(solver=cp.OSQP, warm_start=True, verbose=False)
        except cp.SolverError:
            problem.solve(warm_start=True, verbose=False)

        if control.value is None or problem.status not in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}:
            safe_control = self._emergency_control(nominal_control)
            return self._build_result(
                safe_control=safe_control,
                nominal_control=nominal_control,
                status=f"fallback_{problem.status}",
                slack_values=np.array([], dtype=float),
                emergency_stop=True,
                state=state,
                time_value=time_value,
                desired_control=desired_control,
            )

        safe_control = self._clip_control(np.asarray(control.value, dtype=float))
        slack_values = np.asarray(slack.value, dtype=float)
        return self._build_result(
            safe_control=safe_control,
            nominal_control=nominal_control,
            status=str(problem.status),
            slack_values=slack_values,
            emergency_stop=False,
            state=state,
            time_value=time_value,
            desired_control=desired_control,
        )

    def _cbf_constraints(
        self,
        state: np.ndarray,
        control: cp.Variable,
        slack: cp.Variable,
        obstacles: list[CircularObstacle] | None = None,
        time_value: float | None = None,
    ) -> list:
        x_position, y_position, yaw = state
        heading = np.array([np.cos(yaw), np.sin(yaw)], dtype=float)
        constraints = []
        obstacles = self.obstacles if obstacles is None else obstacles

        for obstacle_index, obstacle in enumerate(obstacles):
            obstacle_position = obstacle.position_at(time_value)
            relative_position = np.array(
                [
                    x_position - obstacle_position[0],
                    y_position - obstacle_position[1],
                ],
                dtype=float,
            )
            cbf_radius = self._cbf_radius(obstacle)
            h_value = float(relative_position @ relative_position - cbf_radius**2)
            approach_projection = float(relative_position @ heading)
            obstacle_velocity_term = float(
                -2.0 * self.config.dt * (relative_position @ obstacle.velocity)
            )

            constraints.append(
                2.0 * self.config.dt * approach_projection * control[0]
                + obstacle_velocity_term
                + self.config.gamma * h_value
                + slack[obstacle_index]
                >= 0.0
            )

        return constraints

    def _build_result(
        self,
        safe_control: np.ndarray,
        nominal_control: np.ndarray,
        status: str,
        slack_values: np.ndarray,
        emergency_stop: bool,
        state: np.ndarray,
        time_value: float | None = None,
        desired_control: np.ndarray | None = None,
    ) -> CBFResult:
        if desired_control is None:
            desired_control = self._clip_control(nominal_control)
        clearances = self.safety_clearances(state, time_value=time_value)
        min_clearance = float(np.min(clearances)) if clearances.size else np.inf
        max_slack = float(np.max(slack_values)) if slack_values.size else 0.0
        intervention_norm = float(np.linalg.norm(safe_control - self._clip_control(nominal_control)))
        active = (
            intervention_norm > self.config.active_tolerance
            or max_slack > self.config.active_tolerance
            or emergency_stop
        )
        return CBFResult(
            safe_control=safe_control,
            status=status,
            active=active,
            intervention_norm=intervention_norm,
            max_slack=max_slack,
            min_safety_clearance=min_clearance,
            safety_violation=bool(min_clearance < 0.0),
            emergency_stop=emergency_stop,
            omega_desired=float(desired_control[1]),
            omega_bias=float(desired_control[1] - nominal_control[1]),
        )

    def _desired_control(
        self,
        state: np.ndarray,
        nominal_control: np.ndarray,
        obstacles: list[CircularObstacle] | None = None,
    ) -> np.ndarray:
        desired_control = self._clip_control(nominal_control)
        if not self.config.omega_bias_enabled or self.config.omega_bias_gain <= 0.0:
            return desired_control

        omega_bias = self._omega_bias(state, nominal_control, obstacles)
        desired_control[1] = np.clip(
            nominal_control[1] + omega_bias,
            self.config.omega_min,
            self.config.omega_max,
        )
        return desired_control

    def _omega_bias(
        self,
        state: np.ndarray,
        nominal_control: np.ndarray,
        obstacles: list[CircularObstacle] | None = None,
    ) -> float:
        x_position, y_position, yaw = state
        vehicle_position = np.array([x_position, y_position], dtype=float)
        heading = np.array([np.cos(yaw), np.sin(yaw)], dtype=float)
        left_normal = np.array([-np.sin(yaw), np.cos(yaw)], dtype=float)
        total_bias = 0.0
        obstacles = self.obstacles if obstacles is None else obstacles

        for obstacle in obstacles:
            obstacle_relative = obstacle.position - vehicle_position
            longitudinal_distance = float(obstacle_relative @ heading)
            lateral_distance = float(obstacle_relative @ left_normal)

            if self.config.omega_bias_front_only and longitudinal_distance < 0.0:
                continue

            distance_to_cbf_buffer = float(
                np.linalg.norm(obstacle_relative) - self._cbf_radius(obstacle)
            )
            influence = np.clip(
                1.0 - distance_to_cbf_buffer / self.config.omega_bias_activation_distance,
                0.0,
                1.0,
            )
            if influence <= 0.0:
                continue

            if abs(lateral_distance) > self.config.omega_bias_lateral_epsilon:
                avoid_direction = -np.sign(lateral_distance)
            elif abs(nominal_control[1]) > self.config.omega_bias_lateral_epsilon:
                avoid_direction = -np.sign(nominal_control[1])
            else:
                avoid_direction = 1.0

            total_bias += self.config.omega_bias_gain * influence * avoid_direction

        return float(np.clip(total_bias, -self.config.omega_bias_max, self.config.omega_bias_max))

    def safety_clearances(
        self,
        state: np.ndarray,
        time_value: float | None = None,
    ) -> np.ndarray:
        state = np.asarray(state, dtype=float)
        vehicle_position = state[:2]
        return np.array(
            [
                np.linalg.norm(vehicle_position - obstacle.position_at(time_value))
                - self._safety_radius(obstacle)
                for obstacle in self.obstacles
            ],
            dtype=float,
        )

    def collision_clearances(
        self,
        state: np.ndarray,
        time_value: float | None = None,
    ) -> np.ndarray:
        state = np.asarray(state, dtype=float)
        vehicle_position = state[:2]
        return np.array(
            [
                np.linalg.norm(vehicle_position - obstacle.position_at(time_value))
                - (self.config.robot_radius + obstacle.radius)
                for obstacle in self.obstacles
            ],
            dtype=float,
        )

    def obstacle_plot_configs(self) -> list[dict[str, float | str]]:
        return [
            {
                "name": obstacle.name,
                "x": obstacle.x_position,
                "y": obstacle.y_position,
                "radius": obstacle.radius,
                "safety_radius": self._safety_radius(obstacle),
                "cbf_radius": self._cbf_radius(obstacle),
                "detection_range": obstacle.detection_range,
                "reveal_time": obstacle.reveal_time,
                "velocity_x": obstacle.velocity_x,
                "velocity_y": obstacle.velocity_y,
            }
            for obstacle in self.obstacles
        ]

    def visible_obstacles(
        self,
        state: np.ndarray,
        time_value: float | None = None,
    ) -> list[CircularObstacle]:
        state = np.asarray(state, dtype=float)
        return [
            obstacle
            for obstacle in self.obstacles
            if self._is_visible(obstacle, state, time_value)
        ]

    def nearest_obstacle_distance(
        self,
        state: np.ndarray,
        time_value: float | None = None,
    ) -> float:
        if not self.obstacles:
            return np.inf
        state = np.asarray(state, dtype=float)
        vehicle_position = state[:2]
        return float(
            np.min(
                [
                    np.linalg.norm(vehicle_position - obstacle.position_at(time_value))
                    for obstacle in self.obstacles
                ]
            )
        )

    def _is_visible(
        self,
        obstacle: CircularObstacle,
        state: np.ndarray,
        time_value: float | None,
    ) -> bool:
        if obstacle.reveal_time is not None:
            if time_value is None or time_value < obstacle.reveal_time:
                return False
        if obstacle.detection_range is not None:
            vehicle_position = state[:2]
            obstacle_distance = np.linalg.norm(
                vehicle_position - obstacle.position_at(time_value)
            )
            return bool(obstacle_distance <= obstacle.detection_range)
        return True

    def _safety_radius(self, obstacle: CircularObstacle) -> float:
        safety_margin = (
            self.config.safety_margin
            if obstacle.safety_margin is None
            else obstacle.safety_margin
        )
        return self.config.robot_radius + obstacle.radius + safety_margin

    def _cbf_radius(self, obstacle: CircularObstacle) -> float:
        cbf_margin = (
            self.config.safety_margin
            if obstacle.cbf_margin is None
            else obstacle.cbf_margin
        )
        return self.config.robot_radius + obstacle.radius + cbf_margin

    def _clip_control(self, control: np.ndarray) -> np.ndarray:
        clipped_control = np.asarray(control, dtype=float).copy()
        clipped_control[0] = np.clip(clipped_control[0], self.config.v_min, self.config.v_max)
        clipped_control[1] = np.clip(
            clipped_control[1],
            self.config.omega_min,
            self.config.omega_max,
        )
        return clipped_control

    def _emergency_control(self, nominal_control: np.ndarray) -> np.ndarray:
        if self.config.emergency_stop_on_failure:
            return np.array([0.0, 0.0], dtype=float)
        return self._clip_control(nominal_control)
