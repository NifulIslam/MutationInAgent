from __future__ import annotations

import hashlib
import csv
import json
import shutil
import time
import sys
from pathlib import Path

from mutation_apply.apply import apply_decision, snapshot
from mutation_apply.compile_check import classify, judge
from mutation_apply.decide import decide, _needs_model, LLM_OPERATORS
from mutation_apply.locate import collect_python_files, locate
from mutation_apply.ollama_client import (
    ensure_gpu_host,
    ensure_model,
    gpu_report,
    ollama_ps,
)
from mutation_apply.schema import OperatorSpec

DATASET = Path(__file__).resolve().parent.parent / "dataset"


def _print(title: str) -> None:
    print(f"\n=== {title} ===", flush=True)


def _dump(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {path}", flush=True)


def _slug(text: str) -> str:
    return "".join(char.lower() if char.isalnum() else "-" for char in text).strip("-")


def _write_times(path: Path, records: list[dict]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "operator",
                "variant",
                "status",
                "build_seconds",
                "llm_calls",
                "directory",
            ],
        )
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "operator": record["operator"],
                    "variant": record.get("variant") or "",
                    "status": _mutant_status(record),
                    "build_seconds": record.get("build_seconds", ""),
                    "llm_calls": record.get("llm_calls", 0),
                    "directory": record["directory"],
                }
            )
    print(f"wrote {path}", flush=True)


def _mutant_status(record: dict) -> str:
    if record["apply"]["status"] == "written" and record.get("compile", {}).get(
        "passed"
    ):
        return "accepted"
    if record["apply"]["status"] == "written":
        return "compile failed"
    return record["apply"]["status"]


def _guard(out: Path, files: list[Path]) -> None:
    destination = out.resolve()
    dataset = DATASET.resolve()
    if (
        destination == dataset
        or dataset in destination.parents
        or destination in dataset.parents
    ):
        raise SystemExit(f"refusing to write inside the dataset ({dataset})")
    for path in files:
        resolved = path.resolve()
        if resolved == destination or destination in resolved.parents:
            raise SystemExit(
                f"output directory {destination} overlaps the source {resolved}"
            )


def _mutant_program_dirs(destination: Path) -> list[Path]:
    if not destination.is_dir():
        return []
    found = []
    for name in ("run_fixed.py", "run_buggy.py"):
        for path in destination.rglob(name):
            if "_run" in path.relative_to(destination).parts:
                continue
            found.append(path.parent)
    # De-dupe while keeping stable order (a folder may contain both names).
    seen = set()
    ordered = []
    for folder in found:
        key = str(folder)
        if key in seen:
            continue
        seen.add(key)
        ordered.append(folder)
    return ordered


def _remove_empty_dirs(destination: Path) -> int:
    removed = 0
    directories = [path for path in destination.rglob("*") if path.is_dir()]
    for path in sorted(directories, key=lambda item: len(item.parts), reverse=True):
        if "_run" in path.relative_to(destination).parts or any(path.iterdir()):
            continue
        path.rmdir()
        removed += 1
    return removed


def run(
    source: Path,
    specs: list[OperatorSpec],
    ranges: dict[str, str],
    *,
    out: Path | None = None,
    model: str,
    explicit: bool,
    rewrite: bool = True,
) -> Path:
    source = source.resolve()
    root = source if source.is_dir() else source.parent
    destination = (out if out is not None else root / "mutants").resolve()
    files = collect_python_files(source)
    _guard(destination, files)
    if not rewrite and _mutant_program_dirs(destination):
        print(f"mutants already in {destination}; rewrite=False", flush=True)
        return destination
    destination.mkdir(parents=True, exist_ok=True)
    steps = destination / "_run" / "steps"
    steps.mkdir(parents=True, exist_ok=True)
    print(f"source (read only): {source}", flush=True)
    print(f"output: {destination}", flush=True)
    print("the dataset is not modified", flush=True)

    _print("step 1: operator schema")
    schema_rows = []
    for spec in specs:
        if spec.name in ranges:
            mode = "user"
        elif spec.name in LLM_OPERATORS and model:
            mode = "llm"
        else:
            mode = "rules-only" if not model else "schema"
        schema_rows.append(
            {
                "operator": spec.name,
                "kind": spec.kind,
                "role": spec.role,
                "range": spec.range_text,
                "domain": list(spec.domain),
                "open_ended": spec.open_ended,
                "requested_value": ranges.get(spec.name),
                "value_source": mode,
            }
        )
        print(
            f"  {spec.name}: {mode}"
            + (f" = {ranges[spec.name]}" if spec.name in ranges else ""),
            flush=True,
        )
    _dump(steps / "01_schema.json", schema_rows)

    _print("step 2: locate sites")
    explicit_names = {spec.name for spec in specs} if explicit else set()
    sites, parse_errors = locate(files, root, specs, explicit_names)
    by_operator: dict[str, list[dict]] = {spec.name: [] for spec in specs}
    for site in sites:
        by_operator.setdefault(site["operator"], []).append(site)
    absent = []
    for spec in specs:
        found = by_operator[spec.name]
        if found:
            print(f"  {spec.name}: {len(found)} site(s)", flush=True)
            for site in found:
                current = site["current"].replace("\n", "\\n")
                if site["role"] == "omitted":
                    current = f"{site['keyword']}={current} (omitted default)"
                if len(current) > 120:
                    current = current[:120] + " ..."
                print(f"    {site['relative']}:{site['line']} {current}", flush=True)
        else:
            absent.append(spec.name)
    if absent:
        print(f"  no site ({len(absent)}): {', '.join(absent)}", flush=True)
    for error in parse_errors:
        print(f"  parse error: {error['path']}: {error['error']}", flush=True)
    _dump(steps / "02_candidates.json", {"sites": sites, "parse_errors": parse_errors})

    needs_model = bool(model) and any(
        _needs_model(
            spec,
            [
                site
                for site in by_operator[spec.name]
                if not site.get("extension_replacements")
            ],
            ranges.get(spec.name),
        )
        and by_operator[spec.name]
        for spec in specs
    )
    if needs_model:
        _print("model runtime")
        gpu = gpu_report()
        host = ensure_gpu_host()
        print(f"  model: {model}", flush=True)
        print(f"  ollama: {host}", flush=True)
        print(
            f"  num_gpu: {gpu['num_gpu']} (all layers requested on the GPU)", flush=True
        )
        print(f"  cuda: {gpu.get('cuda_device') or gpu.get('nvidia_smi')}", flush=True)
        ensure_model(model)
        _dump(steps / "00_runtime.json", {"model": model, "gpu": gpu, "ollama": host})

    _print("step 3: decide replacements")
    decisions = []
    absent = []
    for spec in specs:
        chosen = by_operator[spec.name]
        started = time.perf_counter()
        batch = decide(
            spec,
            chosen,
            ranges.get(spec.name),
            model=model,
            explicit=explicit and spec.name in explicit_names,
            files=files,
            root=root,
        )
        elapsed = round(time.perf_counter() - started, 3)
        ready_count = sum(1 for item in batch if item["status"] == "ready")
        share = round(elapsed / ready_count, 3) if ready_count else elapsed
        for decision in batch:
            decision["decide_seconds"] = (
                share if decision["status"] == "ready" else elapsed
            )
            decisions.append(decision)
        if not chosen and batch[0]["reason"] == "not present in the code":
            absent.append(spec.name)
            continue
        print(f"  {spec.name}", flush=True)
        for decision in batch:
            if decision["status"] == "ready":
                site = decision["site"]
                shown = decision["new_code"]
                if shown and len(shown) > 180:
                    shown = shown[:180] + " ..."
                print(
                    f"    {decision['source']}: {site['relative']}:{site['line']} "
                    f"{site['current'][:120]} -> {shown}",
                    flush=True,
                )
            else:
                print(f"    skipped: {decision['reason']}", flush=True)
    if absent:
        print(f"  not in this code ({len(absent)}): {', '.join(absent)}", flush=True)
    _dump(steps / "03_decisions.json", decisions)

    _print("step 4: apply")
    if rewrite:
        if explicit:
            # Only clear the operators that were requested, leave the others alone.
            removed = []
            for spec in specs:
                operator_root = destination / _slug(spec.name)
                if operator_root.is_dir():
                    shutil.rmtree(operator_root)
                    removed.append(operator_root)
        else:
            removed = _mutant_program_dirs(destination)
            for folder in removed:
                if folder.resolve() == destination.resolve():
                    continue
                shutil.rmtree(folder)
        emptied = _remove_empty_dirs(destination)
        if removed or emptied:
            print(
                f"  removed {len(removed)} existing mutant(s) and {emptied} empty folder(s)",
                flush=True,
            )
    original_dir = destination / "_run" / "original"
    snapshot(source, files, original_dir)
    print(f"  copied originals to {original_dir}", flush=True)
    applied = []
    ready = [item for item in decisions if item["status"] == "ready"]
    spec_by_name = {spec.name: spec for spec in specs}
    used_names: dict[tuple[str, str], int] = {}
    for decision in ready:
        spec = spec_by_name[decision["operator"]]
        operator_dir = _slug(spec.name)
        variant = _slug(decision.get("variant") or decision["new_code"])[:48] or "value"
        used_names[(operator_dir, variant)] = (
            used_names.get((operator_dir, variant), 0) + 1
        )
        occurrence = used_names[(operator_dir, variant)]
        folder = variant if occurrence == 1 else f"{variant}-{occurrence}"
        mutant_dir = destination / operator_dir / folder
        started = time.perf_counter()
        snapshot(source, files, mutant_dir)
        result = apply_decision(spec, decision, source, mutant_dir)
        apply_seconds = round(time.perf_counter() - started, 3)
        record = {
            **decision,
            "apply": result,
            "directory": str(mutant_dir),
            "apply_seconds": apply_seconds,
            "build_seconds": round(decision["decide_seconds"] + apply_seconds, 3),
        }
        applied.append(record)
        print(
            f"  {spec.name}: {result['status']}"
            + (f" ({result['reason']})" if result.get("reason") else ""),
            flush=True,
        )
        if result.get("diff"):
            print(result["diff"], flush=True)
    _dump(steps / "04_apply.json", applied)

    _print("step 5: compile check")
    accepted = []
    original_status = {}
    validation_python = root / ".venv" / "bin" / "python"
    if not validation_python.is_file():
        validation_python = Path(sys.executable)
    for path in files:
        original_status[str(path)] = classify(
            path.read_text(), python=validation_python, cwd=root
        )
        print(
            f"  original {path.name}: {original_status[str(path)]['class']} — {original_status[str(path)]['detail']}",
            flush=True,
        )
    checked = []
    for record in applied:
        result = record["apply"]
        if result["status"] != "written":
            record["compile"] = {
                "passed": False,
                "rule": "no mutant was written",
                "original": {},
                "mutant": {},
            }
            checked.append(record)
            continue
        mutant_file = Path(result["file"])
        original = original_status[record["site"]["path"]]
        mutant = classify(mutant_file.read_text(), python=validation_python, cwd=root)
        verdict = judge(original, mutant)
        record["compile"] = verdict
        checked.append(record)
        if verdict["passed"]:
            accepted.append(f"{record['operator']}/{record.get('variant')}")
            meta = Path(record["directory"]) / "meta.json"
            meta.write_text(
                json.dumps(
                    {
                        "operator": record["operator"],
                        "decision": record["source"],
                        "compile": record["compile"],
                        "diff": record["apply"]["diff"],
                    },
                    indent=2,
                )
                + "\n"
            )
        else:
            note = Path(record["directory"]) / "note.txt"
            note.write_text(
                "compile failed.\n"
                f"{verdict['rule']}\n"
                f"original: {original['class']} — {original['detail']}\n"
                f"mutant: {mutant['class']} — {mutant['detail']}\n"
            )
        print(
            f"  {record['operator']}: original {original['class']}, mutant {mutant['class']}, "
            f"{'accepted' if verdict['passed'] else 'compile failed (saved)'}",
            flush=True,
        )
        print(f"    {verdict['rule']}", flush=True)
    _dump(steps / "05_compile.json", checked)
    gpu_after = ""
    if needs_model:
        gpu_after = ollama_ps(ensure_gpu_host())
        print("  ollama ps:", flush=True)
        print(gpu_after, flush=True)

    report = {
        "source": str(source),
        "source_sha256": (
            hashlib.sha256(source.read_bytes()).hexdigest()
            if source.is_file()
            else None
        ),
        "output": str(destination),
        "dataset_modified": False,
        "model": model,
        "operators": [spec.name for spec in specs],
        "ranges": ranges,
        "accepted": accepted,
        "build_seconds": round(
            sum(record.get("build_seconds") or 0 for record in checked), 3
        ),
        "llm_calls": sum(record.get("llm_calls") or 0 for record in checked),
        "ollama_ps": gpu_after,
        "mutants": [
            {
                "operator": record["operator"],
                "variant": record.get("variant"),
                "status": _mutant_status(record),
                "build_seconds": record.get("build_seconds"),
                "llm_calls": record.get("llm_calls", 0),
                "directory": record["directory"],
                "reason": record["apply"].get("reason")
                or record.get("compile", {}).get("rule"),
            }
            for record in checked
        ],
    }
    _dump(destination / "report.json", report)
    times = destination / "mutants.csv"
    _write_times(times, checked)
    _print("done")
    print(f"accepted: {', '.join(accepted) if accepted else '(none)'}", flush=True)
    print(f"report: {destination / 'report.json'}", flush=True)
    print(f"times: {times}", flush=True)
    return destination
