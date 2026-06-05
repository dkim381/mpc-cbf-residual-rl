from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = (
    PROJECT_ROOT
    / "envs"
    / "mujoco_assets"
    / "mushr"
    / "models"
    / "direct_one_car.xml"
)


@dataclass(frozen=True)
class MushrState:
    x_position: float
    y_position: float
    yaw: float
    speed_command: float
    steering_command: float

    def as_array(self) -> np.ndarray:
        return np.array(
            [
                self.x_position,
                self.y_position,
                self.yaw,
                self.speed_command,
                self.steering_command,
            ],
            dtype=float,
        )


class MushrMujocoDirect:
    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        car_name: str = "buddy",
        frame_skip: int = 5,
    ):
        try:
            import mujoco
        except ImportError as exc:
            raise ImportError(
                "The direct MuSHR environment requires `mujoco`. "
                "Install it with `py -m pip install mujoco` or `pip install -r requirements.txt`."
            ) from exc

        self.mujoco = mujoco
        self.model_path = Path(model_path)
        self.car_name = car_name
        self.frame_skip = int(frame_skip)

        self.model = mujoco.MjModel.from_xml_path(str(self.model_path))
        self.data = mujoco.MjData(self.model)
        self.base_geom_friction = self.model.geom_friction.copy()

        self.car_body_id = self._name_to_id(mujoco.mjtObj.mjOBJ_BODY, car_name)
        self.speed_actuator_id = self._name_to_id(
            mujoco.mjtObj.mjOBJ_ACTUATOR,
            f"{car_name}_throttle_velocity",
        )
        self.steering_actuator_id = self._name_to_id(
            mujoco.mjtObj.mjOBJ_ACTUATOR,
            f"{car_name}_steering_pos",
        )

        self.last_speed_command = 0.0
        self.last_steering_command = 0.0

    @property
    def dt(self) -> float:
        return float(self.model.opt.timestep * self.frame_skip)

    def reset(self, x_position: float = 0.0, y_position: float = 0.0, yaw: float = 0.0) -> MushrState:
        self.mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0:3] = np.array([x_position, y_position, 0.0], dtype=float)
        self.data.qpos[3:7] = self._yaw_to_quaternion(yaw)
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0
        self.last_speed_command = 0.0
        self.last_steering_command = 0.0
        self.mujoco.mj_forward(self.model, self.data)
        return self.get_state()

    def step(
        self,
        action: np.ndarray | list[float] | tuple[float, float],
        external_force: np.ndarray | list[float] | tuple[float, float, float] | None = None,
    ) -> MushrState:
        speed_command, steering_command = np.asarray(action, dtype=float)
        self.data.ctrl[self.speed_actuator_id] = speed_command
        self.data.ctrl[self.steering_actuator_id] = steering_command

        if external_force is not None:
            force_vector = np.asarray(external_force, dtype=float)
            self.data.xfrc_applied[self.car_body_id, 0:3] = force_vector

        for _ in range(self.frame_skip):
            self.mujoco.mj_step(self.model, self.data)

        self.data.xfrc_applied[self.car_body_id, :] = 0.0
        self.last_speed_command = float(speed_command)
        self.last_steering_command = float(steering_command)
        return self.get_state()

    def set_friction_scale(self, friction_scale: float) -> None:
        self.model.geom_friction[:] = self.base_geom_friction * float(friction_scale)

    def get_state(self) -> MushrState:
        car_position = self.data.xpos[self.car_body_id]
        car_quaternion = self.data.xquat[self.car_body_id]
        return MushrState(
            x_position=float(car_position[0]),
            y_position=float(car_position[1]),
            yaw=float(self._quaternion_to_yaw(car_quaternion)),
            speed_command=self.last_speed_command,
            steering_command=self.last_steering_command,
        )

    def _name_to_id(self, object_type, name: str) -> int:
        object_id = self.mujoco.mj_name2id(self.model, object_type, name)
        if object_id < 0:
            raise ValueError(f"MuJoCo object not found: {name}")
        return int(object_id)

    @staticmethod
    def _yaw_to_quaternion(yaw: float) -> np.ndarray:
        half_yaw = 0.5 * yaw
        return np.array([np.cos(half_yaw), 0.0, 0.0, np.sin(half_yaw)], dtype=float)

    @staticmethod
    def _quaternion_to_yaw(quaternion: np.ndarray) -> float:
        qw, qx, qy, qz = quaternion
        return float(np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy**2 + qz**2)))
