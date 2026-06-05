from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.logger import save_records_csv


COMPARISONS = [
    {
        "scenario": "static_known",
        "controller": "MPC-only",
        "version": "baseline",
        "log": "mpc_only_obstacle_lane_change.csv",
        "known_from_start": True,
    },
    {
        "scenario": "static_known",
        "controller": "Center CBF",
        "version": "v1",
        "log": "mpc_cbf_obstacle_lane_change.csv",
        "known_from_start": True,
    },
    {
        "scenario": "static_known",
        "controller": "Center CBF + omega bias",
        "version": "v1.5",
        "log": "mpc_cbf_omega_bias_obstacle_lane_change.csv",
        "known_from_start": True,
    },
    {
        "scenario": "static_known",
        "controller": "Lookahead CBF",
        "version": "v2",
        "log": "mpc_cbf_lookahead_obstacle_lane_change.csv",
        "known_from_start": True,
    },
    {
        "scenario": "late_detection",
        "controller": "MPC-only",
        "version": "baseline",
        "log": "mpc_only_late_detection_obstacle_lane_change.csv",
        "known_from_start": False,
    },
    {
        "scenario": "late_detection",
        "controller": "Lookahead CBF",
        "version": "v3",
        "log": "mpc_cbf_lookahead_late_detection_obstacle_lane_change.csv",
        "known_from_start": False,
    },
    {
        "scenario": "dynamic_obstacle",
        "controller": "MPC-only",
        "version": "baseline",
        "log": "mpc_only_dynamic_obstacle_lane_change.csv",
        "known_from_start": True,
    },
    {
        "scenario": "dynamic_obstacle",
        "controller": "Lookahead CBF",
        "version": "v4",
        "log": "mpc_cbf_lookahead_dynamic_obstacle_lane_change.csv",
        "known_from_start": True,
    },
]


def read_records(log_path: Path) -> list[dict]:
    with log_path.open("r", newline="", encoding="utf-8") as file_handle:
        return list(csv.DictReader(file_handle))


def compute_row(comparison: dict, logs_dir: Path) -> dict[str, float | str]:
    log_path = logs_dir / str(comparison["log"])
    if not log_path.exists():
        raise FileNotFoundError(f"Missing log file: {log_path}")

    records = read_records(log_path)
    tracking_error = _column(records, "tracking_error")
    control_v = _column(records, "control_v")
    control_omega = _column(records, "control_omega")
    cbf_v = _column(records, "cbf_v", fallback="mpc_v", default=control_v)
    visible_obstacle_count = _column(
        records,
        "visible_obstacle_count",
        default=1.0 if comparison["known_from_start"] else 0.0,
    )

    safety_violation = _binary_column_from_records(
        records,
        "safety_violation",
        fallback_metric="min_safety_clearance",
    )
    collision = _binary_column_from_records(
        records,
        "collision",
        fallback_metric="min_collision_clearance",
    )
    cbf_active = _column(records, "cbf_active", default=0.0)
    cbf_slack = _column(records, "cbf_max_slack", default=0.0)
    speed_saturated = _column(records, "speed_saturated", default=0.0)
    steering_saturated = _column(records, "steering_saturated", default=0.0)

    return {
        "scenario": comparison["scenario"],
        "controller": comparison["controller"],
        "version": comparison["version"],
        "trajectory": _first_value(records, "trajectory", "lane_change"),
        "rmse": _rmse(tracking_error),
        "max_error": _nanmax(tracking_error),
        "mean_error": _nanmean(tracking_error),
        "control_effort": _nanmean(control_v**2 + control_omega**2),
        "min_safety_clearance": _nanmin(_column(records, "min_safety_clearance", default=np.nan)),
        "min_collision_clearance": _nanmin(_column(records, "min_collision_clearance", default=np.nan)),
        "safety_violation_count": float(np.nansum(safety_violation)),
        "collision_count": float(np.nansum(collision)),
        "cbf_active_rate": _nanmean(cbf_active),
        "detection_active_rate": _nanmean((visible_obstacle_count > 0.0).astype(float)),
        "first_detection_time": _first_detection_time(records, visible_obstacle_count, comparison),
        "stop_count": float(np.nansum((cbf_v <= 0.05).astype(float))),
        "stop_rate": _nanmean((cbf_v <= 0.05).astype(float)),
        "max_cbf_slack": _nanmax(cbf_slack),
        "speed_saturation_rate": _nanmean(speed_saturated),
        "steering_saturation_rate": _nanmean(steering_saturated),
        "log_path": str(log_path),
    }


def build_comparison_rows(logs_dir: Path) -> list[dict[str, float | str]]:
    return [compute_row(comparison, logs_dir) for comparison in COMPARISONS]


def save_markdown_summary(rows: list[dict[str, float | str]], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# CBF Safety Comparison",
        "",
        "| Scenario | Controller | Version | RMSE [m] | Min safety [m] | Violations | Collisions | CBF active | Stops |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for row in rows:
        lines.append(
            "| "
            f"{row['scenario']} | "
            f"{row['controller']} | "
            f"{row['version']} | "
            f"{float(row['rmse']):.3f} | "
            f"{float(row['min_safety_clearance']):.3f} | "
            f"{int(float(row['safety_violation_count']))} | "
            f"{int(float(row['collision_count']))} | "
            f"{100.0 * float(row['cbf_active_rate']):.1f}% | "
            f"{int(float(row['stop_count']))} |"
        )

    lines.extend(
        [
            "",
            "Key interpretation:",
            "",
            "- Center CBF is safe but conservative because it mostly slows/stops.",
            "- The v1.5 active rate includes omega-bias objective changes, not only hard safety-constraint binding.",
            "- Lookahead CBF preserves safety with much lower tracking error by steering around the obstacle.",
            "- Late detection remains safe but becomes conservative because the controller has too little preview.",
            "- Dynamic lookahead CBF stays smooth because obstacle motion is predicted in the CBF constraint.",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path


def plot_comparison(rows: list[dict[str, float | str]], output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        _plot_horizontal_metric(
            rows,
            metric_name="rmse",
            output_path=output_dir / "cbf_safety_comparison_rmse.png",
            x_label="RMSE [m]",
            title="Tracking Error Across CBF Variants",
        ),
        _plot_count_metrics(
            rows,
            output_path=output_dir / "cbf_safety_comparison_violations_collisions.png",
        ),
        _plot_activity_metrics(
            rows,
            output_path=output_dir / "cbf_safety_comparison_activity_stops.png",
        ),
    ]
    return paths


def _plot_horizontal_metric(
    rows: list[dict[str, float | str]],
    metric_name: str,
    output_path: Path,
    x_label: str,
    title: str,
) -> Path:
    labels = [_row_label(row) for row in rows]
    values = [float(row[metric_name]) for row in rows]
    colors = [_scenario_color(str(row["scenario"])) for row in rows]
    y_positions = np.arange(len(rows))

    plt.figure(figsize=(10, 6))
    plt.barh(y_positions, values, color=colors)
    plt.yticks(y_positions, labels)
    plt.xlabel(x_label)
    plt.title(title)
    plt.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()
    return output_path


def _plot_count_metrics(rows: list[dict[str, float | str]], output_path: Path) -> Path:
    labels = [_row_label(row) for row in rows]
    y_positions = np.arange(len(rows))
    bar_height = 0.36
    violations = [float(row["safety_violation_count"]) for row in rows]
    collisions = [float(row["collision_count"]) for row in rows]

    plt.figure(figsize=(10, 6))
    plt.barh(y_positions - bar_height / 2.0, violations, height=bar_height, label="safety violations")
    plt.barh(y_positions + bar_height / 2.0, collisions, height=bar_height, label="collisions")
    plt.yticks(y_positions, labels)
    plt.xlabel("Count")
    plt.title("Safety Violations and Collisions")
    plt.grid(True, axis="x", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()
    return output_path


def _plot_activity_metrics(rows: list[dict[str, float | str]], output_path: Path) -> Path:
    labels = [_row_label(row) for row in rows]
    y_positions = np.arange(len(rows))
    cbf_active = [100.0 * float(row["cbf_active_rate"]) for row in rows]
    stops = [float(row["stop_count"]) for row in rows]

    figure, axes = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
    axes[0].barh(y_positions, cbf_active, color="#ff7f0e")
    axes[0].set_yticks(y_positions)
    axes[0].set_yticklabels(labels)
    axes[0].set_xlabel("CBF active [%]")
    axes[0].set_title("CBF Intervention Rate")
    axes[0].grid(True, axis="x", alpha=0.3)

    axes[1].barh(y_positions, stops, color="#d62728")
    axes[1].set_xlabel("Stop count")
    axes[1].set_title("Stop Behavior")
    axes[1].grid(True, axis="x", alpha=0.3)

    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return output_path


def _column(
    records: list[dict],
    field_name: str,
    fallback: str | None = None,
    default: float | np.ndarray = np.nan,
) -> np.ndarray:
    values = []
    default_array = np.asarray(default, dtype=float) if isinstance(default, np.ndarray) else None
    for index, record in enumerate(records):
        raw_value = record.get(field_name)
        if raw_value in (None, "") and fallback is not None:
            raw_value = record.get(fallback)
        if raw_value in (None, ""):
            if default_array is not None:
                values.append(float(default_array[index]))
            else:
                values.append(float(default))
        else:
            values.append(float(raw_value))
    return np.asarray(values, dtype=float)


def _binary_column_from_records(
    records: list[dict],
    field_name: str,
    fallback_metric: str,
) -> np.ndarray:
    values = []
    for record in records:
        raw_value = record.get(field_name)
        if raw_value not in (None, ""):
            values.append(float(raw_value))
            continue
        metric_value = record.get(fallback_metric)
        if metric_value in (None, ""):
            values.append(0.0)
        else:
            values.append(float(float(metric_value) < 0.0))
    return np.asarray(values, dtype=float)


def _first_detection_time(
    records: list[dict],
    visible_obstacle_count: np.ndarray,
    comparison: dict,
) -> float:
    if "visible_obstacle_count" not in records[0]:
        return 0.0 if comparison["known_from_start"] else np.nan

    for record, visible_count in zip(records, visible_obstacle_count):
        if visible_count > 0.0:
            return float(record["time"])
    return np.nan


def _first_value(records: list[dict], field_name: str, default: str) -> str:
    if not records:
        return default
    return str(records[0].get(field_name, default) or default)


def _row_label(row: dict[str, float | str]) -> str:
    return f"{row['scenario']} / {row['version']} {row['controller']}"


def _scenario_color(scenario: str) -> str:
    colors = {
        "static_known": "#1f77b4",
        "late_detection": "#9467bd",
        "dynamic_obstacle": "#2ca02c",
    }
    return colors.get(scenario, "#7f7f7f")


def _rmse(values: np.ndarray) -> float:
    return float(np.sqrt(np.nanmean(values**2)))


def _nanmean(values: np.ndarray) -> float:
    if np.all(np.isnan(values)):
        return np.nan
    return float(np.nanmean(values))


def _nanmin(values: np.ndarray) -> float:
    if np.all(np.isnan(values)):
        return np.nan
    return float(np.nanmin(values))


def _nanmax(values: np.ndarray) -> float:
    if np.all(np.isnan(values)):
        return np.nan
    return float(np.nanmax(values))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build paper-ready CBF safety comparison tables and plots.")
    parser.add_argument(
        "--logs-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "logs",
    )
    parser.add_argument(
        "--table-path",
        type=Path,
        default=PROJECT_ROOT / "results" / "tables" / "cbf_safety_comparison.csv",
    )
    parser.add_argument(
        "--markdown-path",
        type=Path,
        default=PROJECT_ROOT / "docs" / "cbf_safety_comparison.md",
    )
    parser.add_argument(
        "--plots-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "plots",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = build_comparison_rows(args.logs_dir)
    table_path = save_records_csv(rows, args.table_path)
    markdown_path = save_markdown_summary(rows, args.markdown_path)
    plot_paths = plot_comparison(rows, args.plots_dir)

    print(f"Saved comparison table to {table_path}")
    print(f"Saved markdown summary to {markdown_path}")
    for plot_path in plot_paths:
        print(f"Saved plot to {plot_path}")
    for row in rows:
        print(
            f"{row['scenario']:<16} | {row['version']:<8} | "
            f"{row['controller']:<24} | "
            f"RMSE={float(row['rmse']):.3f} m | "
            f"violations={int(float(row['safety_violation_count'])):2d} | "
            f"collisions={int(float(row['collision_count'])):2d} | "
            f"CBF={100.0 * float(row['cbf_active_rate']):4.1f}% | "
            f"stops={int(float(row['stop_count']))}"
        )


if __name__ == "__main__":
    main()
