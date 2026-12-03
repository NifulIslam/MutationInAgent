# not a part of the agent tests.
from __future__ import annotations

import json
import logging
import math
import statistics

logger = logging.getLogger(__name__)

MAD_SCALE = 1.4826
MEAN_AD_SCALE = 1.2533
MIN_PRESENT = 5
STD_SENTINEL = 999


def _numbers(pairs: list[tuple]) -> list[tuple]:
    kept = []
    for run_id, value in pairs:
        if isinstance(value, bool) or value is None:
            continue
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if isinstance(value, float) and math.isnan(value):
                continue
            kept.append((run_id, float(value) if isinstance(value, float) else value))
    return kept


# Fit one numeric metric from every original value.
def robust_fit(pairs: list[tuple]) -> dict:
    n_total = len(pairs)
    present = _numbers(pairs)
    n_present = len(present)
    base = {
        "kind": "N",
        "n_total": n_total,
        "n_present": n_present,
        "n_dropped": 0,
        "n_kept": 0,
        "dropped_run_ids": [],
        "median": None,
        "mad": None,
        "scale": None,
        "mean": None,
        "std": None,
        "raw_min": None,
        "raw_max": None,
        "label": "",
    }
    if n_present < MIN_PRESENT:
        base["label"] = "insufficient"
        logger.info("numeric fit insufficient: %s present of %s", n_present, n_total)
        return base
    values = [value for _, value in present]
    median = statistics.median(values)
    deviations = [abs(value - median) for value in values]
    mad = statistics.median(deviations)
    if mad == 0:
        scale = MEAN_AD_SCALE * (sum(deviations) / len(deviations))
    else:
        scale = MAD_SCALE * mad
    kept = values
    mean = statistics.fmean(kept)
    std = statistics.stdev(kept) if len(kept) >= 2 else 0.0
    base.update(
        {
            "n_dropped": 0,
            "n_kept": len(kept),
            "dropped_run_ids": [],
            "median": median,
            "mad": mad,
            "scale": scale,
            "mean": mean,
            "std": std,
            "raw_min": min(values),
            "raw_max": max(values),
            "label": "",
        }
    )
    return base


def frequency_table(pairs: list[tuple]) -> dict:
    counts: dict[str, int] = {}
    for _, value in pairs:
        if value is None:
            key = None
        else:
            key = value if isinstance(value, str) else json.dumps(value, sort_keys=True, default=str)
        counts[key] = counts.get(key, 0) + 1
    anomalies = [key for key, count in counts.items() if count == 1]
    return {
        "kind": "C",
        "n_total": len(pairs),
        "counts": counts,
        "anomalies": anomalies,
        "label": "",
    }


def invariant_table(pairs: list[tuple]) -> dict:
    values = [value for _, value in pairs]
    nonzero = [value for value in values if value not in (0, None)]
    return {
        "kind": "I",
        "n_total": len(pairs),
        "values": values,
        "label": "baseline nonzero" if nonzero else "",
    }


def z_score(value, mean, std):
    if value is None or mean is None:
        return None
    if std is None or std == 0:
        if value == mean:
            return 0
        return STD_SENTINEL if value > mean else -STD_SENTINEL
    return (value - mean) / std


def outside_minmax(value, raw_min, raw_max):
    if value is None or raw_min is None or raw_max is None:
        return None
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    return value < raw_min or value > raw_max


def score_n(value, fit: dict) -> dict:
    if fit.get("label") == "insufficient":
        return {"z": None, "outside_minmax": None, "label": "insufficient"}
    mostly_present = fit["n_present"] * 2 >= fit["n_total"]
    if value is None:
        if mostly_present:
            return {"z": None, "outside_minmax": None, "label": "missing"}
        return {"z": None, "outside_minmax": None, "label": ""}
    if not mostly_present:
        return {"z": None, "outside_minmax": outside_minmax(value, fit["raw_min"], fit["raw_max"]), "label": "unexpected"}
    return {
        "z": z_score(value, fit["mean"], fit["std"]),
        "outside_minmax": outside_minmax(value, fit["raw_min"], fit["raw_max"]),
        "label": fit.get("label") or "",
    }


def score_c(value, table: dict) -> dict:
    key = None if value is None else value if isinstance(value, str) else json.dumps(value, sort_keys=True, default=str)
    count = table["counts"].get(key, 0)
    n_total = table["n_total"]
    return {"k_of_20": f"{count} of {n_total}", "k": count, "label": ""}


def score_i(value, table: dict) -> dict:
    return {"violations": value, "baseline_label": table.get("label") or "", "label": ""}


def _numeric_values(values: list):
    found = []
    for value in values:
        if isinstance(value, bool) or value is None:
            continue
        if isinstance(value, (int, float)) and not (isinstance(value, float) and math.isnan(value)):
            found.append(value)
    return found


def spread_n(baseline_values: list, mutant_values: list) -> dict:
    base = _numeric_values(baseline_values)
    mutant = _numeric_values(mutant_values)
    base_std = statistics.stdev(base) if len(base) >= 2 else 0.0
    mutant_std = statistics.stdev(mutant) if len(mutant) >= 2 else 0.0
    if base_std == 0:
        return {"mutant_std": mutant_std, "ratio": None, "label": "baseline constant"}
    return {"mutant_std": mutant_std, "ratio": mutant_std / base_std, "label": ""}


def spread_c(baseline_values: list, mutant_values: list) -> dict:
    base = frequency_table([(index, value) for index, value in enumerate(baseline_values)])
    mutant = frequency_table([(index, value) for index, value in enumerate(mutant_values)])
    keys = set(base["counts"]) | set(mutant["counts"])
    base_total = sum(base["counts"].values()) or 1
    mutant_total = sum(mutant["counts"].values()) or 1
    distance = 0.5 * sum(
        abs(base["counts"].get(key, 0) / base_total - mutant["counts"].get(key, 0) / mutant_total)
        for key in keys
    )
    return {"total_variation": distance, "label": ""}
