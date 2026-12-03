

from __future__ import annotations

import csv
import json
from pathlib import Path

from execute import spectrum
from scores import rank_operators, score_steps


def _cases(per_input: list[dict], program: str, tests: list[str]) -> dict[str, bool]:
    cases: dict[str, bool] = {}
    for item in per_input:
        block = item["programs"][program]
        index = item["input_index"]
        for test in tests:
            failed = set(block["tests"][test].get("failed_runs") or [])
            for run in range(block["runs_total"]):
                cases[f"{index}:{test}:{run}"] = run not in failed
    return cases


def _operator(row: dict) -> str:
    directories = row.get("directories") or []
    if directories:
        return str(directories[0])
    return str(row["mutant"]).split("/")[0]


def localize(agent: Path, *, out: Path | None = None) -> Path:
    agent = agent.resolve()
    kill_path = agent / "tests" / "killability.json"
    evaluation_path = agent / "tests" / "evaluation.json"
    if not kill_path.is_file():
        raise SystemExit(f"missing killability: {kill_path}")
    if not evaluation_path.is_file():
        raise SystemExit(f"missing evaluation: {evaluation_path}")
    killability = json.loads(kill_path.read_text())
    evaluation = json.loads(evaluation_path.read_text())
    tests = list(evaluation["tests"])
    if len(tests) != 16:
        raise SystemExit(f"{agent.name} has {len(tests)} tests, expected 15 checkers plus the manual regex")
    per_input = evaluation["per_input"]
    original_cases = _cases(per_input, "original", tests)
    killed = [row for row in killability["results"] if row.get("killed")]
    print(
        f"{agent.name}: {len(tests)} tests, {len(killability['results'])} mutants, {len(killed)} killed",
        flush=True,
    )
    mutant_rows = []
    for row in killed:
        name = row["mutant"]
        if name not in per_input[0]["programs"]:
            print(f"  skip {name}: not in the evaluation", flush=True)
            continue
        mutant_cases = _cases(per_input, name, tests)
        failed, passed, total_failed, total_passed = spectrum(
            original_cases,
            mutant_cases,
            0,
            0,
            0,
            0,
        )
        scores = score_steps(failed, passed, total_failed, total_passed)
        print(
            f"  {name} repaired={failed}/{total_failed} broken={passed}/{total_passed} "
            f"tarantula={scores['tarantula']:.4f} ochiai={scores['ochiai']:.4f} "
            f"scaled={scores['scaled_score']:.4f}",
            flush=True,
        )
        mutant_rows.append(
            {
                "instance": agent.name,
                "operator": _operator(row),
                "mutant": name,
                "killed": True,
                "failed": failed,
                "passed": passed,
                "total_failed": total_failed,
                "total_passed": total_passed,
                **scores,
            }
        )
    operators = rank_operators(mutant_rows)
    for operator in operators:
        operator["instance"] = agent.name
    classification = {row["operator"]: row["classification"] for row in operators}
    ranks = {row["operator"]: row["rank"] for row in operators}
    for row in mutant_rows:
        row["classification"] = classification.get(row["operator"], "not faulty")
        row["rank"] = ranks.get(row["operator"], "")

    destination = out.resolve() if out is not None else Path(__file__).resolve().parent / "runs" / agent.name
    destination.mkdir(parents=True, exist_ok=True)
    operator_fields = [
        "instance",
        "rank",
        "operator",
        "classification",
        "failed",
        "total_failed",
        "failed_ratio",
        "passed",
        "total_passed",
        "passed_ratio",
        "tarantula_denominator",
        "tarantula",
        "ochiai_covered",
        "ochiai_denominator",
        "ochiai",
        "scaled_score",
        "mutant_count",
        "mutant",
    ]
    csv_path = destination / "faulty_operators.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=operator_fields, extrasaction="ignore")
        writer.writeheader()
        for row in operators:
            writer.writerow(row)
    detail_path = destination / "mutant_scores.csv"
    detail_fields = [
        "instance",
        "rank",
        "operator",
        "classification",
        "mutant",
        "killed",
        "failed",
        "total_failed",
        "failed_ratio",
        "passed",
        "total_passed",
        "passed_ratio",
        "tarantula_denominator",
        "tarantula",
        "ochiai_covered",
        "ochiai_denominator",
        "ochiai",
        "scaled_score",
    ]
    with detail_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=detail_fields, extrasaction="ignore")
        writer.writeheader()
        for row in mutant_rows:
            writer.writerow(row)
    winners = [row["operator"] for row in operators if row["classification"] == "faulty"]
    print("\n=== operator ranking ===", flush=True)
    for row in operators:
        print(
            f"  {row['rank']}. {row['operator']} {row['classification']} "
            f"tarantula={row['tarantula']:.4f} ochiai={row['ochiai']:.4f} "
            f"scaled={row['scaled_score']:.4f}",
            flush=True,
        )
    print("faulty:", ", ".join(winners) if winners else "(none)", flush=True)
    print(f"csv: {csv_path}", flush=True)
    return csv_path
