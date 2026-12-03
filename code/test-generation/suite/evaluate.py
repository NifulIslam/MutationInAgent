from __future__ import annotations

import hashlib
import re
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TESTGEN = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(TESTGEN) not in sys.path:
    sys.path.insert(0, str(TESTGEN))

from anomaly.checkers import build_context
from generate_inputs import generate_for_program
from suite.discover import find_programs
from suite.execute import run_program
from suite.tests import (
    ALL_TESTS,
    MANUAL_TEST,
    collect_metrics,
    final_answer,
    fit_ranges,
    observation_of,
    score_manual,
    score_measurement,
)

logger = logging.getLogger(__name__)

RUNS_PER_INPUT = 20  # runs per input
# must have the virtual envrionment ready (with the name .venv) if dirrent name, change the code
# also make sure the .env file is present in the same directory as the run_fixed.py file (with the correct credentials)


def _configure_logging(log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    if not any(isinstance(handler, logging.StreamHandler) for handler in root.handlers):
        stream = logging.StreamHandler()
        stream.setFormatter(formatter)
        root.addHandler(stream)
    if not any(
        isinstance(handler, logging.FileHandler)
        and Path(handler.baseFilename) == log_path
        for handler in root.handlers
    ):
        handle = logging.FileHandler(log_path)
        handle.setFormatter(formatter)
        root.addHandler(handle)


# if the test input already generated, use the existing ones, otherwise generate new ones
def _inputs(folder: Path, original: Path, regenerate_test_input: bool) -> list[str]:
    path = folder / "tests" / "inputs.json"
    if path.is_file() and not regenerate_test_input:
        logger.info("using existing inputs %s", path)
        return json.loads(path.read_text())["inputs"]
    logger.info(
        "generating inputs regenerate_test_input=%s exists=%s",
        regenerate_test_input,
        path.is_file(),
    )
    try:
        payload = generate_for_program(original, path)  # input generator
    except SystemExit as exc:
        logger.warning("input generation stopped: %s", exc)
        if not path.is_file():
            raise
        payload = json.loads(path.read_text())
        payload["failures"] = [str(exc)]
    else:
        if payload.get("failures"):
            logger.warning("input gates: %s", "; ".join(payload["failures"]))
    return json.loads(path.read_text())["inputs"]


def _follow_ups(folder: Path, count: int) -> list[list[str]]:
    raw = json.loads((folder / "tests" / "inputs.json").read_text())
    rows = raw.get("follow_ups", [[] for _ in raw["inputs"]])
    if (
        not isinstance(rows, list)
        or len(rows) != len(raw["inputs"])
        or any(
            not isinstance(row, list)
            or any(not isinstance(t, str) or not t.strip() for t in row)
            for row in rows
        )
    ):
        raise ValueError(
            "follow_ups must contain one list of nonempty questions per input"
        )
    return rows[:count]


def _turn_patterns(folder: Path, follow_ups: list[list[str]]) -> list[list[str]]:
    path = folder / "tests" / "manual_regex.json"
    raw = json.loads(path.read_text())
    rows = []
    for index, questions in enumerate(follow_ups):
        item = raw[str(index)]
        patterns = (
            [item]
            if isinstance(item, str)
            else [item["initial"]] + item.get("follow_ups", [])
        )
        if len(patterns) != 1 + len(questions):
            raise ValueError(
                f"{path}: input {index} needs initial and {len(questions)} follow-up regexes; use {{'initial': regex, 'follow_ups': [regex, ...]}}"
            )
        for pattern in patterns:
            re.compile(pattern, re.DOTALL)
        rows.append(patterns)
    return rows


def _manual_patterns(folder: Path, count: int) -> dict[str, str]:
    return {
        str(i): row[0]
        for i, row in enumerate(_turn_patterns(folder, _follow_ups(folder, count)))
    }


def _execution_path(folder: Path, name: str, input_index: int, run_index: int) -> Path:
    safe = name.replace("/", "__")
    return (
        folder
        / "tests"
        / "executions"
        / safe
        / f"{input_index:02d}"
        / f"{run_index:02d}.json"
    )


# reuse if existing execution exists, otherwise run the program
def _load_or_run(
    folder: Path,
    program: Path,
    name: str,
    text: str,
    input_index: int,
    run_index: int,
    follow_ups: list[str] | None = None,
) -> tuple[dict, str]:
    if follow_ups:
        signature = hashlib.sha256(
            program.read_bytes()
            + json.dumps([text, follow_ups, "conversation-v1"]).encode()
        ).hexdigest()[:20]
        name = name + "__conversation_" + signature
    path = _execution_path(folder, name, input_index, run_index)
    if path.is_file():
        logger.info("reuse %s input %s run %s", name, input_index, run_index)
        return json.loads(path.read_text()), str(path)
    payload = run_program(folder, program, text, follow_ups)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))
    return payload, str(path)


# A crashed run fails the measurement tests. The other runs stay as they are.
def _mark_crashed_runs(tests: dict, crashed: list[int], run_count: int) -> None:
    for name in tests:
        if name == MANUAL_TEST:
            continue
        failed = set(tests[name].get("failed_runs") or [])
        failed.update(crashed)
        tests[name]["failed_runs"] = sorted(failed)
        tests[name]["runs_failed"] = len(failed)
        tests[name]["runs_passed"] = run_count - len(failed)


# Pass or fail each run, then count the passes and failures for this input.
def _program_result(
    payloads: list[dict], paths: list[str], context, ranges: dict, pattern: str
) -> dict:
    grouped, ok_runs, answers = collect_metrics(payloads, context)
    run_count = len(payloads)
    tests = score_measurement(grouped, ranges, ok_runs, run_count)
    tests[MANUAL_TEST] = score_manual(pattern, answers)
    crashed = [
        index for index, payload in enumerate(payloads) if payload.get("status") != "ok"
    ]
    _mark_crashed_runs(tests, crashed, run_count)
    runs = []
    for index, payload in enumerate(payloads):
        failed_tests = [
            name for name in ALL_TESTS if index in tests[name].get("failed_runs", [])
        ]
        runs.append(
            {
                "index": index,
                "status": payload.get("status"),
                "passed": not failed_tests,
                "failed_tests": failed_tests,
                "path": paths[index],
                "error": payload.get("error", ""),
            }
        )
    runs_passed = sum(1 for row in runs if row["passed"])
    return {
        "runs_passed": runs_passed,
        "runs_failed": run_count - runs_passed,
        "runs_total": run_count,
        "ok_runs": ok_runs,
        "tests": tests,
        "runs": runs,
    }


def _combine_turns(rows: list[dict]) -> dict:
    if len(rows) == 1:
        return rows[0]
    result = dict(rows[0])
    result["turn_results"] = rows
    result["tests"] = {}
    for name in ALL_TESTS:
        failed = sorted(
            {i for row in rows for i in row["tests"][name].get("failed_runs", [])}
        )
        result["tests"][name] = {
            "failed_runs": failed,
            "runs_failed": len(failed),
            "runs_passed": result["runs_total"] - len(failed),
        }
    result["runs"] = []
    for i in range(result["runs_total"]):
        turns = [row["runs"][i] for row in rows]
        failed = sorted({test for t in turns for test in t["failed_tests"]})
        result["runs"].append(
            {
                **turns[0],
                "passed": not failed,
                "status": (
                    "ok" if all(t["status"] == "ok" for t in turns) else "crashed"
                ),
                "failed_tests": failed,
                "turns": turns,
                "error": next((t["error"] for t in turns if t["error"]), ""),
            }
        )
    result["runs_passed"] = sum(r["passed"] for r in result["runs"])
    result["runs_failed"] = result["runs_total"] - result["runs_passed"]
    result["ok_runs"] = sum(
        all(row["runs"][i]["status"] == "ok" for row in rows)
        for i in range(result["runs_total"])
    )
    return result


# Run only the original. Saved executions are reused later when the mutants run.
def execute_original(
    folder: str | Path,
    regenerate_test_input: bool = False,
    runs_per_input: int = RUNS_PER_INPUT,
    input_limit: int | None = None,
) -> Path:
    folder = Path(folder).resolve()
    _configure_logging(folder / "tests" / "evaluation.log")
    original, _mutants = find_programs(folder)
    texts = _inputs(folder, original, regenerate_test_input)
    if input_limit is not None:
        texts = texts[:input_limit]
    follow_ups = _follow_ups(folder, len(texts))
    logger.info("original only: %s inputs x %s runs", len(texts), runs_per_input)
    rows = []
    for input_index, text in enumerate(texts):
        answers = []
        for run_index in range(runs_per_input):
            payload, path = _load_or_run(
                folder,
                original,
                "original",
                text,
                input_index,
                run_index,
                follow_ups[input_index],
            )
            answer = ""
            if payload.get("status") == "ok":
                answer = final_answer(observation_of(payload))
            answers.append(
                {
                    "run": run_index,
                    "status": payload.get("conversation_status", payload.get("status")),
                    "answer": answer,
                    "path": path,
                    "turns": [
                        {
                            "input": t.get("input"),
                            "status": t.get("status"),
                            "answer": (
                                final_answer(observation_of(t))
                                if t.get("status") == "ok"
                                else ""
                            ),
                            "error": t.get("error", ""),
                        }
                        for t in payload.get("turns", [payload])
                    ],
                }
            )
        rows.append({"input_index": input_index, "input": text, "answers": answers})
        logger.info("original input %s finished", input_index)
    out = folder / "tests" / "original_answers.json"
    out.write_text(json.dumps(rows, indent=2) + "\n")
    logger.info("wrote %s", out)
    return out


# starting the test.
# Run the original and every mutant, then store executions and test results
def evaluate_agent(
    folder: str | Path,
    regenerate_test_input: bool = False,
    runs_per_input: int = RUNS_PER_INPUT,
    input_limit: int | None = None,
) -> Path:

    folder = Path(folder).resolve()
    log_path = folder / "tests" / "evaluation.log"
    _configure_logging(log_path)
    original, mutants = find_programs(folder)
    texts = _inputs(folder, original, regenerate_test_input)
    if input_limit is not None:
        texts = texts[:input_limit]
    follow_ups = _follow_ups(folder, len(texts))
    patterns = _turn_patterns(folder, follow_ups)
    programs = [{"name": "original", "directories": [], "path": original}] + mutants
    logger.info(
        "evaluating %s inputs x %s runs x %s programs",
        len(texts),
        runs_per_input,
        len(programs),
    )

    stored: dict[str, list[list[dict]]] = {}
    stored_paths: dict[str, list[list[str]]] = {}
    for program in programs:
        stored[program["name"]] = []
        stored_paths[program["name"]] = []
        for input_index, text in enumerate(texts):
            payloads = []
            paths = []
            for run_index in range(runs_per_input):
                payload, path = _load_or_run(
                    folder,
                    program["path"],
                    program["name"],
                    text,
                    input_index,
                    run_index,
                    follow_ups[input_index],
                )
                payloads.append(payload)
                paths.append(path)
            stored[program["name"]].append(payloads)
            stored_paths[program["name"]].append(paths)

    per_input = []
    for input_index, text in enumerate(texts):
        turn_results = {p["name"]: [] for p in programs}
        turn_ranges = []
        for turn_index in range(1 + len(follow_ups[input_index])):

            def turn_payloads(name):
                return [
                    (
                        p.get("turns", [p])[turn_index]
                        if turn_index < len(p.get("turns", [p]))
                        else {
                            "status": "blocked",
                            "error": p.get("error", "Conversation did not complete"),
                        }
                    )
                    for p in stored[name][input_index]
                ]

            original_payloads = turn_payloads("original")
            context = build_context(
                [(i, observation_of(p)) for i, p in enumerate(original_payloads)]
            )
            grouped, _ok, _answers = collect_metrics(original_payloads, context)
            ranges = fit_ranges(grouped)
            turn_ranges.append(ranges)
            for program in programs:
                name = program["name"]
                turn_results[name].append(
                    _program_result(
                        turn_payloads(name),
                        stored_paths[name][input_index],
                        context,
                        ranges,
                        patterns[input_index][turn_index],
                    )
                )
        program_results = {
            name: _combine_turns(rows) for name, rows in turn_results.items()
        }
        ranges = turn_ranges[0]
        per_input.append(
            {
                "input_index": input_index,
                "input": text,
                "ranges": ranges,
                "follow_ups": follow_ups[input_index],
                "turn_ranges": turn_ranges,
                "programs": program_results,
            }
        )

    summary = {}
    for program in programs:
        name = program["name"]
        runs_passed = sum(item["programs"][name]["runs_passed"] for item in per_input)
        runs_failed = sum(item["programs"][name]["runs_failed"] for item in per_input)
        runs_total = runs_passed + runs_failed
        summary[name] = {
            "runs_passed": runs_passed,
            "runs_failed": runs_failed,
            "runs_total": runs_total,
            "directories": program["directories"],
            "path": str(program["path"]),
        }
        logger.info("%s runs passed %s/%s", name, runs_passed, runs_total)

    results = {
        "folder": str(folder),
        "runs_per_input": runs_per_input,
        "tests_per_input": len(ALL_TESTS),
        "tests_per_turn": len(ALL_TESTS),
        "tests": ALL_TESTS,
        "inputs": texts,
        "follow_ups": follow_ups,
        "sample_unit": "conversation repeat; all turns must pass",
        "programs": [
            {
                "name": program["name"],
                "directories": program["directories"],
                "path": str(program["path"]),
            }
            for program in programs
        ],
        "summary": summary,
        "per_input": per_input,
    }
    out = folder / "tests" / "evaluation.json"
    out.write_text(json.dumps(results, indent=2))
    logger.info("wrote %s", out)
    return out
