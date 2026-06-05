from __future__ import annotations

import csv
from pathlib import Path


FIELDNAMES = [
    "time",
    "state_x",
    "state_y",
    "state_yaw",
    "reference_x",
    "reference_y",
    "reference_yaw",
    "control_v",
    "control_omega",
    "tracking_error",
    "yaw_error",
    "mpc_status",
    "mpc_cost",
]


def save_tracking_log(records: list[dict], output_path: str | Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="", encoding="utf-8") as file_handle:
        writer = csv.DictWriter(file_handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        for record in records:
            writer.writerow({field_name: record.get(field_name, "") for field_name in FIELDNAMES})

    return output_path


def save_records_csv(
    records: list[dict],
    output_path: str | Path,
    fieldnames: list[str] | None = None,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not records:
        raise ValueError("Cannot save an empty record list.")

    if fieldnames is None:
        fieldnames = list(records[0].keys())

    with output_path.open("w", newline="", encoding="utf-8") as file_handle:
        writer = csv.DictWriter(file_handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow({field_name: record.get(field_name, "") for field_name in fieldnames})

    return output_path
