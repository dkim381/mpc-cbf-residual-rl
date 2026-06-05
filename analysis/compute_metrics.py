from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


def compute_tracking_metrics_from_records(records: list[dict]) -> dict[str, float]:
    tracking_errors = np.array([float(record["tracking_error"]) for record in records], dtype=float)
    control_values = np.array(
        [
            [float(record["control_v"]), float(record["control_omega"])]
            for record in records
        ],
        dtype=float,
    )

    return {
        "rmse": float(np.sqrt(np.mean(tracking_errors**2))),
        "max_error": float(np.max(tracking_errors)),
        "mean_error": float(np.mean(tracking_errors)),
        "control_effort": float(np.mean(np.sum(control_values**2, axis=1))),
    }


def compute_tracking_metrics_from_csv(log_path: str | Path) -> dict[str, float]:
    with Path(log_path).open("r", newline="", encoding="utf-8") as file_handle:
        records = list(csv.DictReader(file_handle))
    return compute_tracking_metrics_from_records(records)
