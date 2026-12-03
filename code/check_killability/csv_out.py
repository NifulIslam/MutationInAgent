from __future__ import annotations

import csv
import math
from pathlib import Path

CSV_FIELDS = (
    "operator_name",
    "operator_value",
    "decision",
    "original_score",
    "mutated_score",
    "semantic_killed",
    "effect_size_semantic",
    "p_value_semantic",
    "error",
)


def format_cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if math.isnan(value):
            return ""
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        return f"{value:.6g}"
    return str(value)


def write_operator_csv(csv_path: Path, rows: list[dict]) -> Path:
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: format_cell(row.get(key, "")) for key in CSV_FIELDS})
    return csv_path
