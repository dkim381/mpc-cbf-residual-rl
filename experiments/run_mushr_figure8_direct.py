from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from envs.mushr_mujoco_direct import MushrMujocoDirect


FIGURE8_INITIAL_POSE = (0.0, 0.0, 0.785)
FIGURE8_COMMANDS = (
    [(2.0, 0.09, 1.0)] * 11
    + [(2.0, -0.09, 1.0)] * 11
    + [(0.0, -0.09, 1.0)]
)


def run_figure8_plan(live: bool = False, realtime_speed: float = 1.0) -> list[dict[str, float]]:
    env = MushrMujocoDirect(frame_skip=5)
    state = env.reset(*FIGURE8_INITIAL_POSE)
    records = [_record(0.0, state)]
    time_value = 0.0

    viewer_context = _launch_viewer(env) if live else None
    viewer = None
    start_wall_time = time.perf_counter()
    if viewer_context is not None:
        viewer = viewer_context.__enter__()
        viewer.sync()

    try:
        for speed_command, steering_command, duration in FIGURE8_COMMANDS:
            step_count = int(np.round(duration / env.dt))
            for _ in range(step_count):
                if viewer is not None and not viewer.is_running():
                    return records
                state = env.step([speed_command, steering_command])
                time_value += env.dt
                records.append(_record(time_value, state))
                if viewer is not None:
                    viewer.sync()
                    _sleep_to_realtime(start_wall_time, time_value, realtime_speed)
    finally:
        if viewer_context is not None:
            viewer_context.__exit__(None, None, None)

    return records


def _launch_viewer(env: MushrMujocoDirect):
    import mujoco.viewer

    return mujoco.viewer.launch_passive(env.model, env.data)


def _sleep_to_realtime(start_wall_time: float, simulated_time: float, realtime_speed: float) -> None:
    target_wall_time = start_wall_time + simulated_time / max(realtime_speed, 1.0e-6)
    sleep_duration = target_wall_time - time.perf_counter()
    if sleep_duration > 0.0:
        time.sleep(sleep_duration)


def save_records(records: list[dict[str, float]], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as file_handle:
        writer = csv.DictWriter(file_handle, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    return output_path


def plot_records(records: list[dict[str, float]], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    x_values = [record["x_position"] for record in records]
    y_values = [record["y_position"] for record in records]

    plt.figure(figsize=(7, 6))
    plt.plot(x_values, y_values, linewidth=2.0, color="#1f77b4")
    plt.scatter([x_values[0]], [y_values[0]], color="green", label="start")
    plt.scatter([x_values[-1]], [y_values[-1]], color="red", label="end")
    plt.axis("equal")
    plt.xlabel("x [m]")
    plt.ylabel("y [m]")
    plt.title("Direct MuJoCo MuSHR Figure-8 Command Replay")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()
    return output_path


def _record(time_value: float, state) -> dict[str, float]:
    return {
        "time": float(time_value),
        "x_position": state.x_position,
        "y_position": state.y_position,
        "yaw": state.yaw,
        "speed_command": state.speed_command,
        "steering_command": state.steering_command,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the MuSHR tutorial-style figure-8 command sequence in MuJoCo.")
    parser.add_argument("--live", action="store_true", help="Open the native MuJoCo viewer while running.")
    parser.add_argument("--dry-run", action="store_true", help="Accepted for launcher compatibility; runs headless.")
    parser.add_argument("--realtime-speed", type=float, default=1.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = run_figure8_plan(live=bool(args.live and not args.dry_run), realtime_speed=args.realtime_speed)
    log_path = save_records(records, PROJECT_ROOT / "results" / "logs" / "mushr_direct_figure8.csv")
    plot_path = plot_records(records, PROJECT_ROOT / "results" / "plots" / "mushr_direct_figure8.png")
    final_state = records[-1]
    print(f"Saved log to {log_path}")
    print(f"Saved plot to {plot_path}")
    print(
        "Final pose: "
        f"x={final_state['x_position']:.3f}, "
        f"y={final_state['y_position']:.3f}, "
        f"yaw={final_state['yaw']:.3f}"
    )


if __name__ == "__main__":
    main()
