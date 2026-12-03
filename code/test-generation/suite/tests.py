from __future__ import annotations

import json
import logging
import re
import statistics
from collections import defaultdict

from anomaly.checkers import build_context, run_values
from anomaly.neutral import observation_from

logger = logging.getLogger(__name__)

TEST_NAMES = [
    "P1",
    "P2",
    "P3",
    "P4",
    "P5",
    "T1",
    "T2",
    "T3",
    "T4",
    "T5",
    "M1",
    "M2",
    "M3",
    "M4",
    "M5",
]
MANUAL_TEST = "manual"
ALL_TESTS = TEST_NAMES + [MANUAL_TEST]
RANGE_MULTIPLIER = 3


def observation_of(payload: dict):
    if payload.get("status") == "ok":
        return observation_from(payload.get("steps") or [])
    return observation_from(payload)


def final_answer(obs) -> str:
    for message in reversed(obs.final):
        if message.get("type") == "ai" and not message.get("tool_calls"):
            return message.get("content") or ""
    for message in reversed(obs.final):
        if message.get("type") == "ai":
            return message.get("content") or ""
    return ""


def _numeric(values: list):
    found = []
    for value in values:
        if isinstance(value, bool) or value is None:
            continue
        if isinstance(value, (int, float)):
            found.append(float(value))
    return found


def _category(value):
    if value is None:
        return "null"
    if isinstance(value, str):
        return value
    return json.dumps(value, sort_keys=True, default=str)


def _mean(values: list) -> float | None:
    nums = _numeric(values)
    if not nums:
        return None
    return statistics.fmean(nums)


def _std(values: list) -> float | None:
    nums = _numeric(values)
    if len(nums) < 2:
        return 0.0 if nums else None
    return statistics.stdev(nums)

# One value per run, kept in run order, for every metric.
def collect_metrics(payloads: list[dict], context) -> tuple[dict, int, list[str]]:
    answers = []
    ok_runs = 0
    rows_by_run = []
    for payload in payloads:
        obs = observation_of(payload)
        answers.append(final_answer(obs) if obs.status == "ok" else "")
        if obs.status != "ok":
            rows_by_run.append({})
            continue
        ok_runs += 1
        rows_by_run.append({row["metric"]: row for row in run_values(obs, context, run_id="score", leave_out=False)})
    grouped: dict[str, dict] = {}
    count = len(payloads)
    for rows in rows_by_run:
        for metric, row in rows.items():
            if metric not in grouped:
                grouped[metric] = {
                    "checker": row["checker"],
                    "kind": row["kind"],
                    "values": [None] * count,
                    "present": [False] * count,
                }
    for index, rows in enumerate(rows_by_run):
        for metric, row in rows.items():
            grouped[metric]["values"][index] = row["value"]
            grouped[metric]["present"][index] = True
    return grouped, ok_runs, answers


def _present_values(info: dict) -> list:
    return [value for value, present in zip(info["values"], info["present"]) if present]


# Mean, standard deviation, and category labels use every original run.
def fit_ranges(grouped: dict) -> dict:
    ranges = {}
    for metric, info in grouped.items():
        kind = info["kind"]
        present = _present_values(info)
        if kind in {"N", "I"}:
            mean = _mean(present)
            std = _std(present)
            if mean is None or std is None:
                continue
            ranges[metric] = {
                "checker": info["checker"],
                "kind": kind,
                "mean": mean,
                "std": std,
                "low": mean - RANGE_MULTIPLIER * std,
                "high": mean + RANGE_MULTIPLIER * std,
                "n": len(_numeric(present)),
            }
        else:
            keys = [_category(value) for value in present]
            if not keys:
                continue
            ranges[metric] = {
                "checker": info["checker"],
                "kind": "C",
                "allowed": sorted(set(keys)),
                "n": len(keys),
            }
    logger.info("fitted %s metric ranges", len(ranges))
    return ranges

#Pass or fail one run. A missing value is not outside the range.
# N- Numaric, I- Invariant, C- Category
def _judge_run(spec: dict | None, kind: str, present: bool, value) -> dict:
    if kind in {"N", "I"}:
        number = None if not present else _mean([value])
        if spec is None:
            if number is None or number == 0:
                return {"passed": True, "reason": "no baseline", "value": number}
            return {"passed": False, "reason": "value with no baseline", "value": number, "low": 0, "high": 0}
        if number is None:
            return {"passed": True, "reason": "no value", "low": spec["low"], "high": spec["high"]}
        passed = spec["low"] <= number <= spec["high"]
        return {
            "passed": passed,
            "reason": "" if passed else "outside mean ± 3 std",
            "value": number,
            "low": spec["low"],
            "high": spec["high"],
        }
    if not present or spec is None:
        return {"passed": True, "reason": "no value" if not present else "no baseline", "value": None if not present else _category(value)}
    label = _category(value)
    passed = label in spec["allowed"]
    return {
        "passed": passed,
        "reason": "" if passed else "category not in the original runs",
        "value": label,
        "allowed": spec["allowed"],
    }


def _runs_verdict(run_rows: list[dict]) -> dict:
    failed = [row["index"] for row in run_rows if not row["passed"]]
    return {
        "failed_runs": failed,
        "runs_passed": len(run_rows) - len(failed),
        "runs_failed": len(failed),
        "runs": run_rows,
    }


# Count how many runs pass and fail each of the 15 tests. One run does not fail the others.
def score_measurement(grouped: dict, ranges: dict, ok_runs: int, run_count: int) -> dict:
    if ok_runs == 0:
        failed = list(range(run_count))
        return {
            name: {
                "reason": "no successful run",
                "failed_runs": failed,
                "runs_passed": 0,
                "runs_failed": run_count,
                "metrics": {},
            }
            for name in TEST_NAMES
        }
    by_checker: dict[str, list[str]] = defaultdict(list)
    names = set(ranges) | set(grouped)
    for metric in names:
        checker = ranges[metric]["checker"] if metric in ranges else grouped[metric]["checker"]
        by_checker[checker].append(metric)
        run_count = max(run_count, len(grouped.get(metric, {}).get("values", [])))
    scored = {}
    for name in TEST_NAMES:
        metrics = {}
        run_failed = [False] * run_count
        for metric in sorted(by_checker.get(name, [])):
            info = grouped.get(metric, {"values": [None] * run_count, "present": [False] * run_count})
            kind = ranges[metric]["kind"] if metric in ranges else info["kind"]
            run_rows = []
            for index, (present, value) in enumerate(zip(info["present"], info["values"])):
                verdict = _judge_run(ranges.get(metric), kind, present, value)
                verdict["index"] = index
                run_rows.append(verdict)
                if not verdict["passed"]:
                    run_failed[index] = True
            metrics[metric] = _runs_verdict(run_rows)
        failed_runs = [index for index, failed in enumerate(run_failed) if failed]
        scored[name] = {
            "failed_runs": failed_runs,
            "runs_passed": run_count - len(failed_runs),
            "runs_failed": len(failed_runs),
            "metrics": metrics,
        }
    return scored


# Check the manual regex against each run's final answer.
def score_manual(pattern: str, answers: list[str]) -> dict:
    try:
        compiled = re.compile(pattern, re.DOTALL)
    except re.error as exc:
        logger.warning("manual regex did not compile: %s", exc)
        return {"passed": False, "reason": f"invalid regex: {exc}", "pattern": pattern}
    matched = [compiled.search(answer) is not None for answer in answers]
    failed_runs = [index for index, ok in enumerate(matched) if not ok]
    return {
        "reason": "" if not failed_runs else "answer did not match",
        "pattern": pattern,
        "matched": sum(matched),
        "failed_runs": failed_runs,
        "runs_passed": len(matched) - len(failed_runs),
        "runs_failed": len(failed_runs),
        "runs": len(answers),
    }
