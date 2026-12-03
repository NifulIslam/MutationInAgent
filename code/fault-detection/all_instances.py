from __future__ import annotations

import argparse
import csv
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import run

DATASET = ROOT / "dataset"
RUNS = Path(__file__).resolve().parent / "runs"
SKIP = {"agent_4", "agent_21", "agent_28"}
PROGRAMS = ("run_buggy.py", "run_fixed.py")

OPERATOR_FIELDS = [
    "instance",
    "program",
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
    "rank",
    "mutant_count",
    "mutant",
    "line",
    "current",
    "replacement",
]
MUTANT_FIELDS = [
    "instance",
    "program",
    "operator",
    "classification",
    "mutant",
    "line",
    "current",
    "replacement",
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
    "timed_out",
]
SUMMARY_FIELDS = [
    "instance",
    "program",
    "status",
    "faulty",
    "operators_csv",
    "mutants_csv",
    "error",
]


def instances(dataset: Path) -> list[Path]:
    found = []
    for path in sorted(dataset.iterdir()):
        if path.is_dir() and path.name not in SKIP and not path.name.startswith("."):
            found.append(path)
    return found


def _append(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    new_file = not path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _one(instance: Path, program_name: str, timeout: int, summary_path: Path) -> None:
    program = "buggy" if program_name == "run_buggy.py" else "fixed"
    source = instance / program_name
    out = RUNS / instance.name / program
    print(f"\n######## {instance.name} {program_name} ########", flush=True)
    if not source.is_file():
        _append(
            summary_path,
            SUMMARY_FIELDS,
            [
                {
                    "instance": instance.name,
                    "program": program,
                    "status": "missing",
                    "faulty": "",
                    "operators_csv": "",
                    "mutants_csv": "",
                    "error": f"missing {source}",
                }
            ],
        )
        return
    try:
        run(source, out=out, timeout=timeout)
    except KeyboardInterrupt:
        raise
    except BaseException as exc:
        trace = traceback.format_exc()
        (out / "error.txt").parent.mkdir(parents=True, exist_ok=True)
        (out / "error.txt").write_text(trace)
        print(trace, flush=True)
        _append(
            summary_path,
            SUMMARY_FIELDS,
            [
                {
                    "instance": instance.name,
                    "program": program,
                    "status": "failed",
                    "faulty": "",
                    "operators_csv": "",
                    "mutants_csv": "",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            ],
        )
        return
    operators_csv = out / "faulty_operators.csv"
    mutants_csv = out / "mutant_scores.csv"
    operator_rows = _read_csv(operators_csv)
    mutant_rows = _read_csv(mutants_csv)
    for row in operator_rows:
        row["program"] = program
    for row in mutant_rows:
        row["program"] = program
    _append(RUNS / "all_operators.csv", OPERATOR_FIELDS, operator_rows)
    _append(RUNS / "all_mutants.csv", MUTANT_FIELDS, mutant_rows)
    faulty = [row["operator"] for row in operator_rows if row.get("classification") == "faulty"]
    _append(
        summary_path,
        SUMMARY_FIELDS,
        [
            {
                "instance": instance.name,
                "program": program,
                "status": "ok",
                "faulty": ", ".join(faulty),
                "operators_csv": str(operators_csv),
                "mutants_csv": str(mutants_csv),
                "error": "",
            }
        ],
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run fault detection on every dataset instance except agent_4, "
            "agent_21, and agent_28. Each instance is run on run_buggy.py, then run_fixed.py."
        )
    )
    parser.add_argument("--timeout", type=int, default=1800, help="Seconds allowed for one test run.")
    args = parser.parse_args(argv)
    RUNS.mkdir(parents=True, exist_ok=True)
    summary_path = RUNS / "summary.csv"
    chosen = instances(DATASET)
    print(f"{len(chosen)} instances", flush=True)
    for instance in chosen:
        for program_name in PROGRAMS:
            _one(instance, program_name, args.timeout, summary_path)
    print(f"summary: {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
