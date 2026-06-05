from __future__ import annotations

from dataclasses import dataclass

import cvxpy as cp
import numpy as np

from controllers.nominal_models import wrap_angle


@dataclass(frozen=True)
class MPCConstraints:
    v_min: float
    v_max: float
    omega_min: float
    omega_max: float


@dataclass(frozen=True)
class MPCWeights:
    position: float
    yaw: float
    terminal_position: float
    terminal_yaw: float
    control_deviation_v: float
    control_deviation_omega: float
    control_rate_v: float
    control_rate_omega: float


class UnicycleMPC:
    def __init__(
        self,
        horizon: int,
        dt: float,
        weights: MPCWeights,
        constraints: MPCConstraints,
    ):
        self.horizon = int(horizon)
        self.dt = float(dt)
        self.weights = weights
        self.constraints = constraints

    @classmethod
    def from_config(cls, config: dict) -> "UnicycleMPC":
        return cls(
            horizon=config["horizon"],
            dt=config["dt"],
            weights=MPCWeights(**config["weights"]),
            constraints=MPCConstraints(**config["constraints"]),
        )

    def solve(
        self,
        current_state: np.ndarray,
        reference_states: np.ndarray,
        reference_controls: np.ndarray,
        previous_control: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict]:
        current_state = np.asarray(current_state, dtype=float)
        reference_states = np.asarray(reference_states, dtype=float)
        reference_controls = np.asarray(reference_controls, dtype=float)
        previous_control = (
            reference_controls[0].copy()
            if previous_control is None
            else np.asarray(previous_control, dtype=float)
        )

        state_error_initial = current_state - reference_states[0]
        state_error_initial[2] = wrap_angle(state_error_initial[2])

        state_error = cp.Variable((self.horizon + 1, 3))
        control_delta = cp.Variable((self.horizon, 2))

        constraints = [state_error[0, :] == state_error_initial]
        objective_terms = []

        for step_index in range(self.horizon):
            reference_velocity = reference_controls[step_index, 0]
            reference_yaw = reference_states[step_index, 2]
            system_matrix, input_matrix = self._linearized_error_dynamics(
                reference_velocity=reference_velocity,
                reference_yaw=reference_yaw,
            )

            constraints.append(
                state_error[step_index + 1, :]
                == system_matrix @ state_error[step_index, :]
                + input_matrix @ control_delta[step_index, :]
            )

            absolute_control = reference_controls[step_index] + control_delta[step_index, :]
            constraints.extend(
                [
                    absolute_control[0] >= self.constraints.v_min,
                    absolute_control[0] <= self.constraints.v_max,
                    absolute_control[1] >= self.constraints.omega_min,
                    absolute_control[1] <= self.constraints.omega_max,
                ]
            )

            objective_terms.append(
                self.weights.position
                * cp.sum_squares(state_error[step_index, 0:2])
                + self.weights.yaw * cp.square(state_error[step_index, 2])
                + self.weights.control_deviation_v
                * cp.square(control_delta[step_index, 0])
                + self.weights.control_deviation_omega
                * cp.square(control_delta[step_index, 1])
            )

            previous_absolute_control = (
                previous_control
                if step_index == 0
                else reference_controls[step_index - 1] + control_delta[step_index - 1, :]
            )
            control_rate = absolute_control - previous_absolute_control
            objective_terms.append(
                self.weights.control_rate_v * cp.square(control_rate[0])
                + self.weights.control_rate_omega * cp.square(control_rate[1])
            )

        objective_terms.append(
            self.weights.terminal_position
            * cp.sum_squares(state_error[self.horizon, 0:2])
            + self.weights.terminal_yaw * cp.square(state_error[self.horizon, 2])
        )

        problem = cp.Problem(cp.Minimize(cp.sum(objective_terms)), constraints)

        try:
            problem.solve(solver=cp.OSQP, warm_start=True, verbose=False)
        except cp.SolverError:
            problem.solve(warm_start=True, verbose=False)

        if control_delta.value is None:
            fallback_control = self._clip_control(reference_controls[0])
            return fallback_control, {"status": "fallback", "cost": np.nan}

        optimized_control = reference_controls[0] + control_delta.value[0]
        optimized_control = self._clip_control(optimized_control)

        return optimized_control, {
            "status": problem.status,
            "cost": float(problem.value) if problem.value is not None else np.nan,
        }

    def _linearized_error_dynamics(
        self,
        reference_velocity: float,
        reference_yaw: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        system_matrix = np.eye(3)
        system_matrix[0, 2] = -self.dt * reference_velocity * np.sin(reference_yaw)
        system_matrix[1, 2] = self.dt * reference_velocity * np.cos(reference_yaw)

        input_matrix = np.zeros((3, 2))
        input_matrix[0, 0] = self.dt * np.cos(reference_yaw)
        input_matrix[1, 0] = self.dt * np.sin(reference_yaw)
        input_matrix[2, 1] = self.dt

        return system_matrix, input_matrix

    def _clip_control(self, control: np.ndarray) -> np.ndarray:
        clipped_control = np.asarray(control, dtype=float).copy()
        clipped_control[0] = np.clip(
            clipped_control[0],
            self.constraints.v_min,
            self.constraints.v_max,
        )
        clipped_control[1] = np.clip(
            clipped_control[1],
            self.constraints.omega_min,
            self.constraints.omega_max,
        )
        return clipped_control
