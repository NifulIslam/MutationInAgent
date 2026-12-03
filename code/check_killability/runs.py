from __future__ import annotations

import json
from pathlib import Path

from check_killability.csv_out import write_operator_csv
from check_killability.killability import (
    ALPHA,
    BETA,
    AgentRunBundle,
    check_killability,
)
from check_killability.pipeline import load_bundle_from_code_path

RUN_SUFFIX = "-run-fixed-py"
CSV_NAME = "killability.csv"


def extract_instance_id(folder_name: str) -> str:
    name = folder_name
    if name.endswith(RUN_SUFFIX):
        name = name[: -len(RUN_SUFFIX)]
    parts = name.split("-")
    if (
        len(parts) >= 3
        and len(parts[0]) == 8
        and parts[0].isdigit()
        and len(parts[1]) == 6
        and parts[1].isdigit()
    ):
        return "-".join(parts[2:])
    return name


def mutants_ready(run_dir: Path) -> bool:
    mutants = Path(run_dir) / "mutants"
    if not mutants.is_dir():
        return False
    for operator_dir in mutants.iterdir():
        if not operator_dir.is_dir():
            continue
        for value_dir in operator_dir.iterdir():
            if value_dir.is_dir() and any(value_dir.glob("*.py")):
                return True
    return False


def resolve_source(instance_id: str, run_dirs: list[Path], dataset: Path) -> Path:
    for run_dir in run_dirs:
        report = Path(run_dir) / "report.json"
        if not report.is_file():
            continue
        try:
            payload = json.loads(report.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        source = payload.get("source")
        if source and Path(source).exists():
            return Path(source)
    names = [instance_id, instance_id.replace("-", "_")]
    for name in names:
        candidate = dataset / name / "run_fixed.py"
        if candidate.is_file():
            return candidate
    for name in names:
        candidate = dataset / name
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(
        f"no source for id {instance_id!r} under {dataset} "
        "(expected dataset/<id>/run_fixed.py)"
    )


def generate_mutants(source: Path, out: Path, model: str) -> Path:
    from mutation_apply.ollama_client import DEFAULT_MODEL
    from mutation_apply.pipeline import run as apply_mutations
    from mutation_apply.schema import parse_operator_list

    print(f"generating mutants from {source}", flush=True)
    return apply_mutations(
        Path(source),
        parse_operator_list(None),
        {},
        out=Path(out),
        model=model or DEFAULT_MODEL,
        explicit=False,
    )


def select_runs(
    root: Path,
    instance_id: str | None = None,
    *,
    dataset: Path | None = None,
    model: str | None = None,
) -> list[Path]:
    from mutation_apply.ollama_client import DEFAULT_MODEL

    root = Path(root)
    dataset = Path(dataset) if dataset is not None else root.parent / "dataset"
    chosen_model = model or DEFAULT_MODEL
    grouped: dict[str, list[Path]] = {}
    try:
        pairs = find_runs(root, instance_id)
    except FileNotFoundError:
        if instance_id is None:
            raise
        pairs = []
    for extracted, path in pairs:
        grouped.setdefault(extracted, []).append(path)
    if instance_id is not None and instance_id not in grouped:
        grouped[instance_id] = []

    selected: list[Path] = []
    for extracted, paths in grouped.items():
        ready = [path for path in paths if mutants_ready(path)]
        if ready:
            chosen = ready[-1]
            print(f"using existing mutants: {chosen}", flush=True)
            selected.append(chosen)
            continue
        source = resolve_source(extracted, paths, dataset)
        print(f"mutants not generated for {extracted}; running mutation_apply", flush=True)
        selected.append(generate_mutants(source, root, chosen_model))
    return selected


def find_runs(root: Path, instance_id: str | None = None) -> list[tuple[str, Path]]:
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"mutation-apply root not found: {root}")
    found: list[tuple[str, Path]] = []
    for path in sorted(root.iterdir()):
        if not path.is_dir() or not path.name.endswith(RUN_SUFFIX):
            continue
        extracted = extract_instance_id(path.name)
        if instance_id is not None and extracted != instance_id:
            continue
        found.append((extracted, path))
    if instance_id is not None and not found:
        raise FileNotFoundError(
            f"no run folder with id {instance_id!r} under {root} "
            f"(expected *-{instance_id}{RUN_SUFFIX})"
        )
    return found


def _python_file(directory: Path) -> Path | None:
    files = sorted(path for path in directory.glob("*.py") if path.is_file())
    if not files:
        return None
    for name in ("run_fixed.py", "agent.py"):
        for path in files:
            if path.name == name:
                return path
    return files[0]


def _blank_row(operator_name: str, operator_value: str, error: str) -> dict:
    return {
        "operator_name": operator_name,
        "operator_value": operator_value,
        "error": error,
    }


def _metric_row(
    operator_name: str,
    operator_value: str,
    original: AgentRunBundle,
    mutated: AgentRunBundle,
    *,
    agent_type: str | None,
    alpha: float,
    beta: float,
) -> dict:
    decision = check_killability(
        original,
        mutated,
        agent_type=agent_type,
        alpha=alpha,
        beta=beta,
    )
    original_score = sum(original.performance_scores) / len(original.performance_scores)
    mutated_score = sum(mutated.performance_scores) / len(mutated.performance_scores)
    return {
        "operator_name": operator_name,
        "operator_value": operator_value,
        "decision": decision.decision,
        "original_score": original_score,
        "mutated_score": mutated_score,
        "semantic_killed": decision.semantic_killed,
        "effect_size_semantic": decision.effect_size_semantic,
        "p_value_semantic": decision.p_value_semantic,
        "error": "",
    }


def evaluate_run(
    run_dir: Path,
    *,
    agent_type: str | None = None,
    alpha: float = ALPHA,
    beta: float = BETA,
) -> list[Path]:
    run_dir = Path(run_dir)
    mutants_root = run_dir / "mutants"
    if not mutants_root.is_dir():
        return []

    original_dir = run_dir / "original"
    original_code = _python_file(original_dir) if original_dir.is_dir() else None
    original_bundle: AgentRunBundle | None = None
    original_error = ""
    if original_code is None:
        original_error = f"no original python file in {original_dir}"
    else:
        try:
            original_bundle = load_bundle_from_code_path(
                original_code,
                agent_type=agent_type,
            )
        except Exception as exc:
            original_error = f"{type(exc).__name__}: {exc}"

    rows: list[dict] = []
    operator_dirs = sorted(
        path for path in mutants_root.iterdir() if path.is_dir()
    )
    for operator_dir in operator_dirs:
        operator_name = operator_dir.name.replace("-", " ")
        value_dirs = sorted(path for path in operator_dir.iterdir() if path.is_dir())
        for value_dir in value_dirs:
            operator_value = value_dir.name
            if original_bundle is None:
                rows.append(_blank_row(operator_name, operator_value, original_error))
                continue
            mutated_code = _python_file(value_dir)
            if mutated_code is None:
                rows.append(
                    _blank_row(
                        operator_name,
                        operator_value,
                        f"no python file in {value_dir}",
                    )
                )
                continue
            try:
                mutated_bundle = load_bundle_from_code_path(
                    mutated_code,
                    agent_type=agent_type,
                )
                rows.append(
                    _metric_row(
                        operator_name,
                        operator_value,
                        original_bundle,
                        mutated_bundle,
                        agent_type=agent_type,
                        alpha=alpha,
                        beta=beta,
                    )
                )
            except Exception as exc:
                rows.append(
                    _blank_row(operator_name, operator_value, f"{type(exc).__name__}: {exc}")
                )
    if not rows:
        return []
    return [write_operator_csv(run_dir / CSV_NAME, rows)]


def evaluate_mutation_apply(
    root: Path,
    *,
    instance_id: str | None = None,
    agent_type: str | None = None,
    alpha: float = ALPHA,
    beta: float = BETA,
    dataset: Path | None = None,
    model: str | None = None,
) -> list[Path]:
    written: list[Path] = []
    for run_dir in select_runs(root, instance_id, dataset=dataset, model=model):
        written.extend(
            evaluate_run(
                run_dir,
                agent_type=agent_type,
                alpha=alpha,
                beta=beta,
            )
        )
    return written
