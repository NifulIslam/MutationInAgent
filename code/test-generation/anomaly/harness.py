from __future__ import annotations
# not part of the evaluation flow
import csv
import json
import logging
from collections import defaultdict
from pathlib import Path

logger = logging.getLogger(__name__)

from anomaly.checkers import Context, build_context, run_values
from anomaly.neutral import observation_from
from anomaly.stats import frequency_table, invariant_table, robust_fit, score_c, score_i, score_n, spread_c, spread_n

RUN_FIELDS = [
    "input_id",
    "config",
    "run_id",
    "run_status",
    "checker",
    "metric",
    "kind",
    "value",
    "null_reason",
    "z",
    "k_of_20",
    "violations",
    "outside_minmax",
    "label",
]
BASELINE_FIELDS = [
    "input_id",
    "checker",
    "metric",
    "kind",
    "n_total",
    "n_present",
    "n_dropped",
    "n_kept",
    "dropped_run_ids",
    "median",
    "mad",
    "scale",
    "mean",
    "std",
    "raw_min",
    "raw_max",
    "counts",
    "anomalies",
    "baseline_values",
    "label",
]
SPREAD_FIELDS = [
    "input_id",
    "config",
    "checker",
    "metric",
    "kind",
    "ratio",
    "mutant_std",
    "total_variation",
    "label",
]


def _cell(value):
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True, default=str)
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return format(value, ".10g")
    return value


def write_table(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _cell(row.get(key)) for key in fields})


def _blank_score() -> dict:
    return {"z": None, "k_of_20": None, "violations": None, "outside_minmax": None, "label": ""}


def rows_for_run(input_id, config, run_id, value, context: Context | None = None, leave_out: bool = False) -> tuple[list[dict], list[str]]:
    if isinstance(value, dict) and value.get("status") in {"crashed", "timeout", "error"}:
        obs = observation_from(value)
    else:
        obs = observation_from(value)
    if obs.status != "ok":
        return [
            {
                "input_id": input_id,
                "config": config,
                "run_id": run_id,
                "run_status": obs.status,
                "checker": "",
                "metric": "",
                "kind": "",
                "value": None,
                "null_reason": obs.error or obs.status,
                **_blank_score(),
            }
        ], obs.format_notes
    metrics = run_values(obs, context, run_id=run_id, leave_out=leave_out)
    rows = []
    for metric in metrics:
        rows.append(
            {
                "input_id": input_id,
                "config": config,
                "run_id": run_id,
                "run_status": "ok",
                "checker": metric["checker"],
                "metric": metric["metric"],
                "kind": metric["kind"],
                "value": metric["value"],
                "null_reason": metric["null_reason"],
                **_blank_score(),
            }
        )
    return rows, obs.format_notes


# Build the baseline table from (run_id, saved value or live steps).
def collect_baseline(input_id: str, runs: list[tuple[object, object]]) -> tuple[list[dict], list[dict], Context, list[str]]:
    observations = []
    notes = []
    for run_id, value in runs:
        obs = observation_from(value)
        observations.append((run_id, obs))
        for note in obs.format_notes:
            if note not in notes:
                notes.append(note)
    context = build_context(observations)
    rows = []
    for run_id, obs in observations:
        if obs.status != "ok":
            rows.append(
                {
                    "input_id": input_id,
                    "config": "baseline",
                    "run_id": run_id,
                    "run_status": obs.status,
                    "checker": "",
                    "metric": "",
                    "kind": "",
                    "value": None,
                    "null_reason": obs.error or obs.status,
                    **_blank_score(),
                }
            )
            continue
        for metric in run_values(obs, context, run_id=run_id, leave_out=True):
            rows.append(
                {
                    "input_id": input_id,
                    "config": "baseline",
                    "run_id": run_id,
                    "run_status": "ok",
                    "checker": metric["checker"],
                    "metric": metric["metric"],
                    "kind": metric["kind"],
                    "value": metric["value"],
                    "null_reason": metric["null_reason"],
                    **_blank_score(),
                }
            )
    _fill_absent_chunks(rows)
    stats = fit_stats(input_id, rows)
    logger.info("baseline input %s: %s runs, %s metric rows", input_id, len(runs), len(rows))
    return rows, stats, context, notes


def _fill_absent_chunks(rows: list[dict]) -> None:
    present = defaultdict(set)
    runs = set()
    for row in rows:
        if row["run_status"] != "ok":
            continue
        runs.add(row["run_id"])
        if str(row["metric"]).startswith("T5:chunk:") and row["value"] == "yes":
            present[row["metric"]].add(row["run_id"])
    if not present:
        return
    sample = next(row for row in rows if row["run_status"] == "ok")
    existing = {(row["run_id"], row["metric"]) for row in rows}
    for metric, seen in present.items():
        for run_id in runs:
            if run_id in seen or (run_id, metric) in existing:
                continue
            rows.append(
                {
                    "input_id": sample["input_id"],
                    "config": sample["config"],
                    "run_id": run_id,
                    "run_status": "ok",
                    "checker": "T5",
                    "metric": metric,
                    "kind": "C",
                    "value": "no",
                    "null_reason": None,
                    **_blank_score(),
                }
            )


def fit_stats(input_id: str, rows: list[dict]) -> list[dict]:
    grouped = defaultdict(list)
    meta = {}
    for row in rows:
        if row["run_status"] != "ok" or not row["metric"]:
            continue
        grouped[(row["metric"], row["kind"])].append((row["run_id"], row["value"]))
        meta[(row["metric"], row["kind"])] = row["checker"]
    stats = []
    for (metric, kind), pairs in sorted(grouped.items()):
        checker = meta[(metric, kind)]
        if kind == "N":
            fit = robust_fit(pairs)
        elif kind == "C":
            fit = frequency_table(pairs)
        else:
            fit = invariant_table(pairs)
        stats.append({"input_id": input_id, "checker": checker, "metric": metric, **fit})
    return stats


def _index_stats(stats: list[dict]) -> dict:
    return {(row["metric"], row["kind"]): row for row in stats}


def _zero_fit(n_total: int) -> dict:
    return {
        "kind": "N",
        "n_total": n_total,
        "n_present": n_total,
        "n_dropped": 0,
        "n_kept": n_total,
        "mean": 0,
        "std": 0,
        "raw_min": 0,
        "raw_max": 0,
        "label": "",
    }


def score_rows(rows: list[dict], stats: list[dict]) -> list[dict]:
    indexed = _index_stats(stats)
    n_total = 0
    for row in stats:
        if row.get("n_total"):
            n_total = row["n_total"]
            break
    scored = []
    for row in rows:
        item = dict(row)
        if row["run_status"] != "ok" or not row["metric"]:
            scored.append(item)
            continue
        fit = indexed.get((row["metric"], row["kind"]))
        if fit is None and str(row["metric"]).startswith("T2:") and row["kind"] == "N":
            fit = _zero_fit(n_total or 20)
        if fit is None:
            item["label"] = "no baseline"
            scored.append(item)
            continue
        if row["kind"] == "N":
            item.update(score_n(row["value"], fit))
        elif row["kind"] == "C":
            item.update(score_c(row["value"], fit))
        else:
            item.update(score_i(row["value"], fit))
        scored.append(item)
    return scored


def spread_table(input_id: str, config: str, baseline_rows: list[dict], mutant_rows: list[dict], stats: list[dict]) -> list[dict]:
    base_values = defaultdict(list)
    mutant_values = defaultdict(list)
    kinds = {}
    checkers = {}
    for row in baseline_rows:
        if row["run_status"] != "ok" or not row["metric"] or row["kind"] not in {"N", "C"}:
            continue
        base_values[row["metric"]].append(row["value"])
        kinds[row["metric"]] = row["kind"]
        checkers[row["metric"]] = row["checker"]
    for row in mutant_rows:
        if row["run_status"] != "ok" or not row["metric"] or row["kind"] not in {"N", "C"}:
            continue
        mutant_values[row["metric"]].append(row["value"])
        kinds.setdefault(row["metric"], row["kind"])
        checkers.setdefault(row["metric"], row["checker"])
    rows = []
    for metric in sorted(set(base_values) | set(mutant_values)):
        kind = kinds[metric]
        if kind == "N":
            result = spread_n(base_values[metric], mutant_values[metric])
            rows.append(
                {
                    "input_id": input_id,
                    "config": config,
                    "checker": checkers[metric],
                    "metric": metric,
                    "kind": kind,
                    "ratio": result["ratio"],
                    "mutant_std": result["mutant_std"],
                    "total_variation": None,
                    "label": result["label"],
                }
            )
        else:
            result = spread_c(base_values[metric], mutant_values[metric])
            rows.append(
                {
                    "input_id": input_id,
                    "config": config,
                    "checker": checkers[metric],
                    "metric": metric,
                    "kind": kind,
                    "ratio": None,
                    "mutant_std": None,
                    "total_variation": result["total_variation"],
                    "label": result["label"],
                }
            )
    return rows


def report_labels(stats: list[dict]) -> dict:
    insufficient = [row["metric"] for row in stats if row.get("label") == "insufficient"]
    unstable = [row["metric"] for row in stats if row.get("label") == "unstable"]
    anomalies = []
    for row in stats:
        for value in row.get("anomalies") or []:
            anomalies.append(f"{row['metric']}={value}")
        if row.get("label") == "baseline nonzero":
            anomalies.append(f"{row['metric']} baseline was not all zero")
    return {"insufficient": insufficient, "unstable": unstable, "anomalies": anomalies}
