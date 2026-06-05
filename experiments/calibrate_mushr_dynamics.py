from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.logger import save_records_csv
from envs.mushr_mujoco_direct import MushrMujocoDirect


def load_yaml(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as file_handle:
        return yaml.safe_load(file_handle)


def run_constant_command(
    env: MushrMujocoDirect,
    speed_command: float,
    steering_command: float,
    duration: float,
    initial_pose: tuple[float, float, float],
    sweep_name: str,
) -> list[dict[str, float | str]]:
    state = env.reset(*initial_pose)
    records = [_record(0.0, state, sweep_name, speed_command, steering_command)]
    step_count = int(np.round(duration / env.dt))

    for step_index in range(step_count):
        state = env.step([speed_command, steering_command])
        records.append(
            _record(
                (step_index + 1) * env.dt,
                state,
                sweep_name,
                speed_command,
                steering_command,
            )
        )

    return records


def compute_steady_metrics(
    records: list[dict[str, float | str]],
    warmup: float,
    nominal_wheelbase: float,
) -> dict[str, float | str]:
    time_values = np.array([float(record["time"]) for record in records], dtype=float)
    x_values = np.array([float(record["x_position"]) for record in records], dtype=float)
    y_values = np.array([float(record["y_position"]) for record in records], dtype=float)
    yaw_values = np.unwrap(np.array([float(record["yaw"]) for record in records], dtype=float))
    speed_command = float(records[0]["speed_command"])
    steering_command = float(records[0]["steering_command"])
    sweep_name = str(records[0]["sweep"])

    dt_values = np.diff(time_values)
    dx_values = np.diff(x_values)
    dy_values = np.diff(y_values)
    yaw_delta = np.diff(yaw_values)
    midpoint_time = 0.5 * (time_values[:-1] + time_values[1:])
    midpoint_yaw = 0.5 * (yaw_values[:-1] + yaw_values[1:])

    world_vx = dx_values / dt_values
    world_vy = dy_values / dt_values
    forward_speed = world_vx * np.cos(midpoint_yaw) + world_vy * np.sin(midpoint_yaw)
    speed_norm = np.sqrt(world_vx**2 + world_vy**2)
    yaw_rate = yaw_delta / dt_values

    steady_mask = midpoint_time >= warmup
    steady_forward_speed = forward_speed[steady_mask]
    steady_speed_norm = speed_norm[steady_mask]
    steady_yaw_rate = yaw_rate[steady_mask]

    mean_forward_speed = _safe_mean(steady_forward_speed)
    mean_yaw_rate = _safe_mean(steady_yaw_rate)
    ideal_yaw_rate = (
        mean_forward_speed * np.tan(steering_command) / nominal_wheelbase
        if abs(steering_command) > 1.0e-6
        else np.nan
    )
    effective_wheelbase = (
        mean_forward_speed * np.tan(steering_command) / mean_yaw_rate
        if abs(steering_command) > 1.0e-6 and abs(mean_yaw_rate) > 1.0e-6
        else np.nan
    )

    return {
        "sweep": sweep_name,
        "speed_command": speed_command,
        "steering_command": steering_command,
        "mean_forward_speed": mean_forward_speed,
        "median_forward_speed": _safe_median(steady_forward_speed),
        "std_forward_speed": _safe_std(steady_forward_speed),
        "mean_speed_norm": _safe_mean(steady_speed_norm),
        "mean_yaw_rate": mean_yaw_rate,
        "median_yaw_rate": _safe_median(steady_yaw_rate),
        "std_yaw_rate": _safe_std(steady_yaw_rate),
        "speed_gain": mean_forward_speed / speed_command if abs(speed_command) > 1.0e-6 else np.nan,
        "ideal_yaw_rate_nominal_L": ideal_yaw_rate,
        "yaw_rate_gain_vs_nominal": mean_yaw_rate / ideal_yaw_rate if abs(ideal_yaw_rate) > 1.0e-6 else np.nan,
        "effective_wheelbase": effective_wheelbase,
    }


def plot_speed_sweep(summary_records: list[dict[str, float | str]], output_path: Path) -> Path:
    speed_records = [record for record in summary_records if record["sweep"] == "speed"]
    commands = np.array([float(record["speed_command"]) for record in speed_records])
    measured = np.array([float(record["mean_forward_speed"]) for record in speed_records])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 5))
    plt.plot(commands, measured, "o-", linewidth=2.0, label="measured")
    plt.plot(commands, commands, "k--", linewidth=1.5, label="ideal y=x")
    plt.xlabel("speed command")
    plt.ylabel("steady forward speed [m/s]")
    plt.title("MuSHR Speed Command Calibration")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()
    return output_path


def plot_steering_sweep(summary_records: list[dict[str, float | str]], output_path: Path) -> Path:
    steering_records = [record for record in summary_records if record["sweep"] == "steering"]
    commands = np.array([float(record["steering_command"]) for record in steering_records])
    yaw_rates = np.array([float(record["mean_yaw_rate"]) for record in steering_records])
    ideal_yaw_rates = np.array(
        [float(record["ideal_yaw_rate_nominal_L"]) for record in steering_records],
        dtype=float,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 5))
    plt.plot(commands, yaw_rates, "o-", linewidth=2.0, label="measured")
    plt.plot(commands, ideal_yaw_rates, "k--", linewidth=1.5, label="nominal bicycle")
    plt.xlabel("steering command [rad]")
    plt.ylabel("steady yaw rate [rad/s]")
    plt.title("MuSHR Steering Command Calibration")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()
    return output_path


def build_summary_record(summary_records: list[dict[str, float | str]]) -> dict[str, float]:
    speed_records = [
        record
        for record in summary_records
        if record["sweep"] == "speed" and float(record["speed_command"]) > 1.0e-6
    ]
    steering_records = [
        record
        for record in summary_records
        if record["sweep"] == "steering" and abs(float(record["steering_command"])) > 1.0e-6
    ]

    speed_gains = np.array([float(record["speed_gain"]) for record in speed_records], dtype=float)
    wheelbases = np.array([float(record["effective_wheelbase"]) for record in steering_records], dtype=float)
    yaw_rate_gains = np.array([float(record["yaw_rate_gain_vs_nominal"]) for record in steering_records], dtype=float)

    median_speed_gain = _safe_median(speed_gains[np.isfinite(speed_gains)])
    median_effective_wheelbase = _safe_median(wheelbases[np.isfinite(wheelbases)])

    return {
        "mean_speed_gain": _safe_mean(speed_gains[np.isfinite(speed_gains)]),
        "median_speed_gain": median_speed_gain,
        "recommended_speed_command_scale": 1.0 / median_speed_gain if median_speed_gain > 1.0e-6 else np.nan,
        "mean_effective_wheelbase": _safe_mean(wheelbases[np.isfinite(wheelbases)]),
        "median_effective_wheelbase": median_effective_wheelbase,
        "recommended_adapter_wheelbase": median_effective_wheelbase,
        "mean_yaw_rate_gain_vs_nominal": _safe_mean(yaw_rate_gains[np.isfinite(yaw_rate_gains)]),
        "median_yaw_rate_gain_vs_nominal": _safe_median(yaw_rate_gains[np.isfinite(yaw_rate_gains)]),
    }


def _record(
    time_value: float,
    state,
    sweep_name: str,
    speed_command: float,
    steering_command: float,
) -> dict[str, float | str]:
    return {
        "sweep": sweep_name,
        "time": float(time_value),
        "x_position": state.x_position,
        "y_position": state.y_position,
        "yaw": state.yaw,
        "speed_command": float(speed_command),
        "steering_command": float(steering_command),
    }


def _safe_mean(values: np.ndarray) -> float:
    return float(np.mean(values)) if values.size else np.nan


def _safe_median(values: np.ndarray) -> float:
    return float(np.median(values)) if values.size else np.nan


def _safe_std(values: np.ndarray) -> float:
    return float(np.std(values)) if values.size else np.nan


def main() -> None:
    config = load_yaml(PROJECT_ROOT / "configs" / "mushr_calibration.yaml")
    env = MushrMujocoDirect(
        car_name=config["mujoco"]["car_name"],
        frame_skip=config["mujoco"]["frame_skip"],
    )
    duration = float(config["experiment"]["duration"])
    warmup = float(config["experiment"]["warmup"])
    initial_pose = tuple(float(value) for value in config["experiment"]["initial_pose"])
    nominal_wheelbase = float(config["vehicle"]["nominal_wheelbase"])

    sample_records: list[dict[str, float | str]] = []
    summary_records: list[dict[str, float | str]] = []

    for speed_command in config["speed_sweep"]["speed_commands"]:
        records = run_constant_command(
            env=env,
            speed_command=float(speed_command),
            steering_command=float(config["speed_sweep"]["steering_command"]),
            duration=duration,
            initial_pose=initial_pose,
            sweep_name="speed",
        )
        sample_records.extend(records)
        summary_records.append(compute_steady_metrics(records, warmup, nominal_wheelbase))

    for steering_command in config["steering_sweep"]["steering_commands"]:
        records = run_constant_command(
            env=env,
            speed_command=float(config["steering_sweep"]["speed_command"]),
            steering_command=float(steering_command),
            duration=duration,
            initial_pose=initial_pose,
            sweep_name="steering",
        )
        sample_records.extend(records)
        summary_records.append(compute_steady_metrics(records, warmup, nominal_wheelbase))

    summary_record = build_summary_record(summary_records)

    samples_path = save_records_csv(
        sample_records,
        PROJECT_ROOT / "results" / "logs" / "mushr_calibration_samples.csv",
    )
    speed_summary_path = save_records_csv(
        [record for record in summary_records if record["sweep"] == "speed"],
        PROJECT_ROOT / "results" / "tables" / "mushr_speed_sweep.csv",
    )
    steering_summary_path = save_records_csv(
        [record for record in summary_records if record["sweep"] == "steering"],
        PROJECT_ROOT / "results" / "tables" / "mushr_steering_sweep.csv",
    )
    overall_summary_path = save_records_csv(
        [summary_record],
        PROJECT_ROOT / "results" / "tables" / "mushr_calibration_summary.csv",
    )
    speed_plot_path = plot_speed_sweep(
        summary_records,
        PROJECT_ROOT / "results" / "plots" / "mushr_speed_calibration.png",
    )
    steering_plot_path = plot_steering_sweep(
        summary_records,
        PROJECT_ROOT / "results" / "plots" / "mushr_steering_calibration.png",
    )

    print(f"Mean speed gain: {summary_record['mean_speed_gain']:.3f}")
    print(f"Median effective wheelbase: {summary_record['median_effective_wheelbase']:.3f} m")
    print(f"Median yaw-rate gain vs nominal: {summary_record['median_yaw_rate_gain_vs_nominal']:.3f}")
    print(f"Saved raw samples to {samples_path}")
    print(f"Saved speed summary to {speed_summary_path}")
    print(f"Saved steering summary to {steering_summary_path}")
    print(f"Saved overall summary to {overall_summary_path}")
    print(f"Saved speed plot to {speed_plot_path}")
    print(f"Saved steering plot to {steering_plot_path}")


if __name__ == "__main__":
    main()
