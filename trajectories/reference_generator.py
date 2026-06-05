from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from controllers.nominal_models import wrap_angle


@dataclass(frozen=True)
class ReferenceTrajectory:
    time: np.ndarray
    x_position: np.ndarray
    y_position: np.ndarray
    yaw: np.ndarray
    velocity: np.ndarray
    yaw_rate: np.ndarray

    @property
    def states(self) -> np.ndarray:
        return np.column_stack((self.x_position, self.y_position, self.yaw))

    @property
    def controls(self) -> np.ndarray:
        return np.column_stack((self.velocity, self.yaw_rate))


def generate_time_array(duration: float, dt: float) -> np.ndarray:
    step_count = int(np.floor(duration / dt)) + 1
    return np.arange(step_count, dtype=float) * dt


def generate_circle(
    time: np.ndarray,
    radius: float = 3.0,
    angular_rate: float = 0.35,
    initial_phase: float = 0.0,
) -> ReferenceTrajectory:
    phase = initial_phase + angular_rate * time
    x_positions = radius * np.cos(phase)
    y_positions = radius * np.sin(phase)
    yaw_angles = wrap_angle(phase + np.sign(angular_rate) * np.pi / 2.0)
    velocities = np.full_like(time, abs(radius * angular_rate), dtype=float)
    yaw_rates = np.full_like(time, angular_rate, dtype=float)
    return ReferenceTrajectory(time, x_positions, y_positions, yaw_angles, velocities, yaw_rates)


def generate_figure_eight(
    time: np.ndarray,
    amplitude_x: float = 3.0,
    amplitude_y: float = 1.6,
    angular_rate: float = 0.35,
) -> ReferenceTrajectory:
    phase = angular_rate * time
    x_positions = amplitude_x * np.sin(phase)
    y_positions = amplitude_y * np.sin(2.0 * phase)
    x_velocities = amplitude_x * angular_rate * np.cos(phase)
    y_velocities = 2.0 * amplitude_y * angular_rate * np.cos(2.0 * phase)
    return _trajectory_from_xy_velocity(time, x_positions, y_positions, x_velocities, y_velocities)


def generate_lane_change(
    time: np.ndarray,
    forward_speed: float = 1.0,
    lateral_amplitude: float = 1.5,
    sharpness: float = 0.7,
    center_time: float = 10.0,
) -> ReferenceTrajectory:
    shifted_time = time - center_time
    x_positions = forward_speed * time
    y_positions = lateral_amplitude * np.tanh(sharpness * shifted_time)
    x_velocities = np.full_like(time, forward_speed, dtype=float)
    y_velocities = (
        lateral_amplitude
        * sharpness
        * (1.0 / np.cosh(sharpness * shifted_time)) ** 2
    )
    return _trajectory_from_xy_velocity(time, x_positions, y_positions, x_velocities, y_velocities)


def generate_from_config(config: dict) -> ReferenceTrajectory:
    simulation_config = config["simulation"]
    trajectory_config = config["trajectory"]
    time = generate_time_array(
        duration=simulation_config["duration"],
        dt=simulation_config["dt"],
    )

    trajectory_type = trajectory_config["type"]
    if trajectory_type == "circle":
        return generate_circle(time, **trajectory_config["circle"])
    if trajectory_type == "figure_eight":
        return generate_figure_eight(time, **trajectory_config["figure_eight"])
    if trajectory_type == "lane_change":
        return generate_lane_change(time, **trajectory_config["lane_change"])

    raise ValueError(f"Unsupported trajectory type: {trajectory_type}")


def plot_reference_trajectory(
    trajectory: ReferenceTrajectory,
    output_path: str | Path | None = None,
    title: str = "Reference Trajectory",
) -> None:
    plt.figure(figsize=(7, 6))
    plt.plot(trajectory.x_position, trajectory.y_position, linewidth=2.0, label="reference")
    plt.axis("equal")
    plt.xlabel("x [m]")
    plt.ylabel("y [m]")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=180, bbox_inches="tight")
    else:
        plt.show()
    plt.close()


def _trajectory_from_xy_velocity(
    time: np.ndarray,
    x_positions: np.ndarray,
    y_positions: np.ndarray,
    x_velocities: np.ndarray,
    y_velocities: np.ndarray,
) -> ReferenceTrajectory:
    yaw_unwrapped = np.unwrap(np.arctan2(y_velocities, x_velocities))
    yaw_angles = wrap_angle(yaw_unwrapped)
    velocities = np.sqrt(x_velocities**2 + y_velocities**2)
    yaw_rates = np.gradient(yaw_unwrapped, time)
    return ReferenceTrajectory(time, x_positions, y_positions, yaw_angles, velocities, yaw_rates)


def main() -> None:
    output_directory = Path("results/plots")
    time = generate_time_array(duration=24.0, dt=0.05)
    trajectories = {
        "circle": generate_circle(time),
        "figure_eight": generate_figure_eight(time),
        "lane_change": generate_lane_change(time),
    }

    for trajectory_name, trajectory in trajectories.items():
        output_path = output_directory / f"{trajectory_name}_reference.png"
        plot_reference_trajectory(
            trajectory,
            output_path=output_path,
            title=f"{trajectory_name.replace('_', ' ').title()} Reference",
        )
        print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
