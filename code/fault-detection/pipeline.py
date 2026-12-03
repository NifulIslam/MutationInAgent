from __future__ import annotations

import csv
import shutil
from pathlib import Path

from execute import (
    copy_instance,
    instance_dir,
    program_file,
    run_tests,
    spectrum,
    test_mode,
    venv_python,
)
from generate import generate_mutants
from scores import rank_operators, score_steps

DATASET = Path(__file__).resolve().parent.parent / "dataset"


def _guard(out: Path, source: Path) -> None:
    destination = out.resolve()
    dataset = DATASET.resolve()
    resolved = source.resolve()
    if destination == dataset or dataset in destination.parents or destination in dataset.parents:
        raise SystemExit(f"refusing to write inside the dataset ({dataset})")
    if resolved == destination or destination in resolved.parents or resolved in destination.parents:
        raise SystemExit(f"output directory {destination} overlaps the source {resolved}")


def _place(mutant_file: Path, program: Path, workspace: Path, instance: Path) -> None:
    relative = program.relative_to(instance)
    target = workspace / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(mutant_file, target)


def _operator_rows(mutant_rows: list[dict]) -> list[dict]:
    return rank_operators(mutant_rows)


def run(
    source: Path,
    *,
    out: Path,
    timeout: int = 1800,
) -> Path:
    source = source.resolve()
    program = program_file(source)
    instance = instance_dir(program)
    out = out.resolve()
    _guard(out, instance)
    out.mkdir(parents=True, exist_ok=True)
    mode = test_mode(program)
    python = venv_python(instance)
    print(f"instance: {instance}", flush=True)
    print(f"program: {program.name} (tests: {mode})", flush=True)
    print(f"python: {python}", flush=True)
    print(f"output: {out}", flush=True)

    print("\n=== generate mutants ===", flush=True)
    mutants = generate_mutants(program, out)
    if not mutants:
        raise SystemExit("no mutants were produced for this program")

    logs = out / "logs"
    work_root = out / "workspaces"
    original_workspace = work_root / "original"
    print("\n=== original tests ===", flush=True)
    copy_instance(instance, original_workspace)
    original = run_tests(
        original_workspace,
        python,
        program.name,
        mode,
        timeout=timeout,
        log_path=logs / "original.txt",
    )
    print(
        f"original: passed={original['passed']} failed={original['failed']} "
        f"cases={len(original['cases'])}",
        flush=True,
    )

    print("\n=== mutant tests ===", flush=True)
    mutant_rows = []
    for index, mutant in enumerate(mutants, start=1):
        workspace = work_root / f"mutant-{index}"
        copy_instance(instance, workspace)
        _place(Path(mutant["file"]), program, workspace, instance)
        print(
            f"[{index}/{len(mutants)}] {mutant['operator']} -> {mutant['replacement']}",
            flush=True,
        )
        outcome = run_tests(
            workspace,
            python,
            program.name,
            mode,
            timeout=timeout,
            log_path=logs / f"mutant-{index}.txt",
        )
        failed, passed, total_failed, total_passed = spectrum(
            original["cases"],
            outcome["cases"],
            original["passed"],
            original["failed"],
            outcome["passed"],
            outcome["failed"],
        )
        scores = score_steps(failed, passed, total_failed, total_passed)
        print(
            f"  killed repaired={failed}/{total_failed} broken={passed}/{total_passed} "
            f"starantula={scores['tarantula']:.4f} sochiai={scores['ochiai']:.4f} "
            f"scaled={scores['scaled_score']:.4f}",
            flush=True,
        )
        mutant_rows.append(
            {
                "instance": instance.name,
                "operator": mutant["operator"],
                "mutant": index,
                "line": mutant["line"],
                "current": mutant["current"],
                "replacement": mutant["replacement"],
                "failed": failed,
                "passed": passed,
                "total_failed": total_failed,
                "total_passed": total_passed,
                **scores,
                "timed_out": outcome["timed_out"],
            }
        )

    operators = _operator_rows(mutant_rows)
    classification = {row["operator"]: row["classification"] for row in operators}
    for row in mutant_rows:
        row["classification"] = classification.get(row["operator"], "not faulty")
    csv_path = out / "faulty_operators.csv"
    fieldnames = [
        "instance",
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
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in operators:
            writer.writerow(row)
    detail_path = out / "mutant_scores.csv"
    detail_fields = [
        "instance",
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
    with detail_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=detail_fields)
        writer.writeheader()
        for row in mutant_rows:
            writer.writerow(row)

    winners = [row["operator"] for row in operators if row["classification"] == "faulty"]
    print("\n=== faulty operator ===", flush=True)
    print(", ".join(winners) if winners else "(none)", flush=True)
    print(f"csv: {csv_path}", flush=True)
    return csv_path
