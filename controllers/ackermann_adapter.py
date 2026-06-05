from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AckermannAdapterConfig:
    wheelbase: float = 0.2965
    speed_min: float = 0.0
    speed_max: float = 3.0
    steering_min: float = -0.38
    steering_max: float = 0.38
    min_turning_speed: float = 1.0e-3


@dataclass(frozen=True)
class AckermannCommand:
    speed: float
    steering_angle: float

    def as_array(self) -> np.ndarray:
        return np.array([self.speed, self.steering_angle], dtype=float)


@dataclass(frozen=True)
class AckermannConversionInfo:
    raw_speed: float
    raw_steering_angle: float
    speed_saturated: bool
    steering_saturated: bool


class UnicycleToAckermannAdapter:
    def __init__(self, config: AckermannAdapterConfig | None = None):
        self.config = config or AckermannAdapterConfig()

    def convert(self, unicycle_control: np.ndarray | list[float] | tuple[float, float]) -> AckermannCommand:
        command, _ = self.convert_with_info(unicycle_control)
        return command

    def convert_with_info(
        self,
        unicycle_control: np.ndarray | list[float] | tuple[float, float],
    ) -> tuple[AckermannCommand, AckermannConversionInfo]:
        velocity, yaw_rate = np.asarray(unicycle_control, dtype=float)
        raw_speed = float(velocity)
        speed_command = float(np.clip(raw_speed, self.config.speed_min, self.config.speed_max))

        steering_denominator = max(abs(raw_speed), self.config.min_turning_speed)
        raw_steering_angle = float(
            np.arctan(self.config.wheelbase * float(yaw_rate) / steering_denominator)
        )
        steering_angle = float(
            np.clip(
                raw_steering_angle,
                self.config.steering_min,
                self.config.steering_max,
            )
        )

        command = AckermannCommand(speed=speed_command, steering_angle=steering_angle)
        info = AckermannConversionInfo(
            raw_speed=raw_speed,
            raw_steering_angle=raw_steering_angle,
            speed_saturated=not np.isclose(speed_command, raw_speed),
            steering_saturated=not np.isclose(steering_angle, raw_steering_angle),
        )
        return command, info

    def convert_array(self, unicycle_control: np.ndarray | list[float] | tuple[float, float]) -> np.ndarray:
        return self.convert(unicycle_control).as_array()


def unicycle_to_ackermann(
    unicycle_control: np.ndarray | list[float] | tuple[float, float],
    wheelbase: float = 0.2965,
    speed_limits: tuple[float, float] = (0.0, 3.0),
    steering_limits: tuple[float, float] = (-0.38, 0.38),
    min_turning_speed: float = 1.0e-3,
) -> np.ndarray:
    adapter = UnicycleToAckermannAdapter(
        AckermannAdapterConfig(
            wheelbase=wheelbase,
            speed_min=speed_limits[0],
            speed_max=speed_limits[1],
            steering_min=steering_limits[0],
            steering_max=steering_limits[1],
            min_turning_speed=min_turning_speed,
        )
    )
    return adapter.convert_array(unicycle_control)
