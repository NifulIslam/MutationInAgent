from __future__ import annotations

from pathlib import Path
from typing import Sequence

from check_killability.capture import ensure_output_log
from check_killability.killability import (
    ALPHA,
    BETA,
    AgentRunBundle,
    KillDecision,
    QuantMetrics,
    check_killability,
)
from check_killability.log_parser import (
    bundle_from_logs,
    discover_log_path,
    parse_agent_log,
)


def _resolve_logs(
    code_path: Path,
    explicit_log: Path | Sequence[Path] | None,
) -> list[Path]:
    if explicit_log is not None:
        if isinstance(explicit_log, (str, Path)):
            path = Path(explicit_log)
            if not path.is_file():
                raise FileNotFoundError(f"log not found: {path}")
            return [path]
        paths = [Path(p) for p in explicit_log]
        missing = [str(p) for p in paths if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"log(s) not found: {missing}")
        return paths

    found = discover_log_path(code_path)
    if found is None:
        found = ensure_output_log(code_path)
    return [found]


def load_bundle_from_code_path(
    code_path: Path,
    *,
    log_path: Path | Sequence[Path] | None = None,
    scores: Sequence[float] | None = None,
    agent_type: str | None = None,
    write_annotated_log: Path | None = None,
) -> AgentRunBundle:
    code_path = Path(code_path)
    logs = _resolve_logs(code_path, log_path)
    force_available = None
    if agent_type is not None and agent_type.strip().lower() in {
        "rag",
        "map-reduce",
        "map_reduce",
        "mapreduce",
        "retrieval",
        "retriever",
    }:
        force_available = False

    perf, quants, parsed = bundle_from_logs(
        logs,
        force_quant_available=force_available,
    )
    if scores is not None:
        perf = [float(x) for x in scores]
        if len(perf) != len(quants) and quants:
            if len(quants) == 1 and len(perf) > 1:
                quants = [quants[0] for _ in perf]
            elif len(perf) == 1 and len(quants) > 1:
                perf = perf * len(quants)
            else:
                raise ValueError(
                    f"scores length ({len(perf)}) does not match log test count ({len(quants)})"
                )

    if write_annotated_log is not None:
        annotated = "\n\n".join(
            f"<<<TEST id={idx + 1}>>>\n{item.annotated_text}"
            for idx, item in enumerate(parsed)
        )
        out = Path(write_annotated_log)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(annotated + "\n", encoding="utf-8")

    return AgentRunBundle(performance_scores=perf, quant_per_test=quants)


def evaluate_pair(
    original_path: str | Path,
    mutated_path: str | Path,
    *,
    original_log: Path | Sequence[Path] | None = None,
    mutated_log: Path | Sequence[Path] | None = None,
    original_scores: Sequence[float] | None = None,
    mutated_scores: Sequence[float] | None = None,
    agent_type: str | None = None,
    alpha: float = ALPHA,
    beta: float = BETA,
    annotated_dir: Path | None = None,
) -> KillDecision:
    original_path = Path(original_path).resolve()
    mutated_path = Path(mutated_path).resolve()

    annotated_original = None
    annotated_mutated = None
    if annotated_dir is not None:
        annotated_dir = Path(annotated_dir)
        annotated_dir.mkdir(parents=True, exist_ok=True)
        annotated_original = annotated_dir / f"{original_path.stem}.annotated.log"
        annotated_mutated = annotated_dir / f"{mutated_path.stem}.annotated.log"

    original_bundle = load_bundle_from_code_path(
        original_path,
        log_path=original_log,
        scores=original_scores,
        agent_type=agent_type,
        write_annotated_log=annotated_original,
    )
    mutated_bundle = load_bundle_from_code_path(
        mutated_path,
        log_path=mutated_log,
        scores=mutated_scores,
        agent_type=agent_type,
        write_annotated_log=annotated_mutated,
    )
    return check_killability(
        original_bundle,
        mutated_bundle,
        agent_type=agent_type,
        alpha=alpha,
        beta=beta,
    )


def evaluate_from_bundles(
    original: AgentRunBundle,
    mutated: AgentRunBundle,
    *,
    agent_type: str | None = None,
    alpha: float = ALPHA,
    beta: float = BETA,
) -> KillDecision:
    return check_killability(
        original,
        mutated,
        agent_type=agent_type,
        alpha=alpha,
        beta=beta,
    )


def bundle_from_metric_table(
    performance_scores: Sequence[float],
    *,
    loop_counts: Sequence[float] | None = None,
    loop_lengths: Sequence[float] | None = None,
    token_lengths: Sequence[float] | None = None,
    tool_call_counts: Sequence[float] | None = None,
    available: bool = True,
) -> AgentRunBundle:
    n = len(performance_scores)
    zeros = [0.0] * n

    def take(series: Sequence[float] | None) -> list[float]:
        if series is None:
            return list(zeros)
        if len(series) != n:
            raise ValueError("metric series length must match performance_scores")
        return [float(x) for x in series]

    lc = take(loop_counts)
    ll = take(loop_lengths)
    tl = take(token_lengths)
    tc = take(tool_call_counts)
    quants = [
        QuantMetrics(
            loop_count=lc[i],
            loop_length=ll[i],
            token_length=tl[i],
            tool_call_count=tc[i],
            available=available,
        )
        for i in range(n)
    ]
    return AgentRunBundle(
        performance_scores=[float(x) for x in performance_scores],
        quant_per_test=quants,
    )


parse_log_text = parse_agent_log
