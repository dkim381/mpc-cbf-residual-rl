from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def wrap_angle(angle_radians: float | np.ndarray) -> float | np.ndarray:
    return (angle_radians + np.pi) % (2.0 * np.pi) - np.pi


@dataclass
class UnicycleState:
    x_position: float
    y_position: float
    yaw: float

    def as_array(self) -> np.ndarray:
        return np.array([self.x_position, self.y_position, self.yaw], dtype=float)


class UnicycleModel:
    def __init__(self, dt: float, initial_state: np.ndarray | UnicycleState):
        self.dt = float(dt)
        if isinstance(initial_state, UnicycleState):
            self.state = initial_state.as_array()
        else:
            self.state = np.asarray(initial_state, dtype=float).copy()
        self.state[2] = wrap_angle(self.state[2])

    def reset(self, initial_state: np.ndarray | UnicycleState) -> np.ndarray:
        if isinstance(initial_state, UnicycleState):
            self.state = initial_state.as_array()
        else:
            self.state = np.asarray(initial_state, dtype=float).copy()
        self.state[2] = wrap_angle(self.state[2])
        return self.state.copy()

    def step(self, control: np.ndarray) -> np.ndarray:
        velocity_command, yaw_rate_command = np.asarray(control, dtype=float)
        yaw_angle = self.state[2]

        self.state[0] += self.dt * velocity_command * np.cos(yaw_angle)
        self.state[1] += self.dt * velocity_command * np.sin(yaw_angle)
        self.state[2] = wrap_angle(self.state[2] + self.dt * yaw_rate_command)

        return self.state.copy()
