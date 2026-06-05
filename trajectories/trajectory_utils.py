from __future__ import annotations

import numpy as np

from controllers.nominal_models import wrap_angle
from trajectories.reference_generator import ReferenceTrajectory


def get_reference_window(
    trajectory: ReferenceTrajectory,
    start_index: int,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray]:
    states = trajectory.states
    controls = trajectory.controls
    indices = np.arange(start_index, start_index + horizon + 1)
    indices = np.clip(indices, 0, len(trajectory.time) - 1)

    reference_states = states[indices].copy()
    reference_controls = controls[indices[:-1]].copy()
    reference_states[:, 2] = np.unwrap(reference_states[:, 2])
    reference_states[:, 2] = reference_states[:, 2] - 2.0 * np.pi * np.round(
        (reference_states[0, 2] - states[start_index, 2]) / (2.0 * np.pi)
    )

    return reference_states, reference_controls


def tracking_error(state: np.ndarray, reference_state: np.ndarray) -> tuple[float, float]:
    position_error = float(np.linalg.norm(state[:2] - reference_state[:2]))
    yaw_error = float(wrap_angle(state[2] - reference_state[2]))
    return position_error, yaw_error
