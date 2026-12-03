from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from check_killability.stats import cohens_d, p_value, signed_cohens_d

ALPHA = 0.05
BETA = 0.5

STATE_LOOP_COUNT = "loop_count"
STATE_LOOP_LENGTH = "loop_length"
STATE_TOKEN_LENGTH = "token_length"
STATE_TOOL_CALL_COUNT = "tool_call_count"

QUANT_STATES = (
    STATE_LOOP_COUNT,
    STATE_LOOP_LENGTH,
    STATE_TOKEN_LENGTH,
    STATE_TOOL_CALL_COUNT,
)

RAG_LIKE_AGENT_TYPES = frozenset(
    {
        "rag",
        "map-reduce",
        "map_reduce",
        "mapreduce",
        "retrieval",
        "retriever",
    }
)


@dataclass
class QuantMetrics:
    loop_count: float = 0.0
    loop_length: float = 0.0
    token_length: float = 0.0
    tool_call_count: float = 0.0
    available: bool = True

    def as_dict(self) -> dict[str, float]:
        return {
            STATE_LOOP_COUNT: float(self.loop_count),
            STATE_LOOP_LENGTH: float(self.loop_length),
            STATE_TOKEN_LENGTH: float(self.token_length),
            STATE_TOOL_CALL_COUNT: float(self.tool_call_count),
        }


@dataclass
class AgentRunBundle:
    performance_scores: list[float] = field(default_factory=list)
    quant_per_test: list[QuantMetrics] = field(default_factory=list)

    def quant_series(self, state: str) -> list[float]:
        return [float(m.as_dict()[state]) for m in self.quant_per_test]

    def quant_available(self) -> bool:
        return bool(self.quant_per_test) and all(m.available for m in self.quant_per_test)

    def composite_quant_scores(self) -> list[float]:
        out: list[float] = []
        for metrics in self.quant_per_test:
            values = list(metrics.as_dict().values())
            out.append(sum(values) / len(values))
        return out


@dataclass
class KillDecision:
    killed: bool
    decision: str
    semantic_killed: bool
    quantitative_killed: bool | None
    effect_size_semantic: float
    p_value_semantic: float
    d_quant: float | None
    p_value_quantitative: float | None
    used_quantitative: bool
    alpha: float = ALPHA
    beta: float = BETA
    reason: str = ""

    def to_row(self, original_path: str, mutated_path: str) -> dict[str, str]:
        return {
            "original_path": original_path,
            "mutated_path": mutated_path,
            "decision": self.decision,
        }


def is_killed_semantic(
    scores_original: Sequence[float],
    scores_mutated: Sequence[float],
    *,
    alpha: float = ALPHA,
    beta: float = BETA,
) -> tuple[bool, float, float]:
    effect = cohens_d(scores_original, scores_mutated)
    pv = p_value(scores_original, scores_mutated)
    return (effect >= beta and pv < alpha), effect, pv


def quant_state_parts(
    original: AgentRunBundle,
    mutated: AgentRunBundle,
) -> dict[str, tuple[float, float]]:
    parts: dict[str, tuple[float, float]] = {}
    for state in QUANT_STATES:
        left = original.quant_series(state)
        right = mutated.quant_series(state)
        parts[state] = (signed_cohens_d(left, right), p_value(left, right))
    return parts


def d_quant(
    original: AgentRunBundle,
    mutated: AgentRunBundle,
) -> float:
    terms = [effect for effect, _pv in quant_state_parts(original, mutated).values()]
    if not terms:
        return 0.0
    return abs(sum(terms) / len(terms))


def is_killed_quantitative(
    original: AgentRunBundle,
    mutated: AgentRunBundle,
    *,
    alpha: float = ALPHA,
    beta: float = BETA,
) -> tuple[bool, float, float]:
    effect = d_quant(original, mutated)
    pv = p_value(
        original.composite_quant_scores(),
        mutated.composite_quant_scores(),
    )
    return (effect >= beta and pv < alpha), effect, pv


def should_use_quantitative(
    agent_type: str | None,
    original: AgentRunBundle,
    mutated: AgentRunBundle,
) -> bool:
    if agent_type is not None and agent_type.strip().lower() in RAG_LIKE_AGENT_TYPES:
        return False
    return original.quant_available() and mutated.quant_available()


def check_killability(
    original: AgentRunBundle,
    mutated: AgentRunBundle,
    *,
    agent_type: str | None = None,
    alpha: float = ALPHA,
    beta: float = BETA,
) -> KillDecision:
    if len(original.performance_scores) != len(mutated.performance_scores):
        raise ValueError(
            "original and mutated performance score vectors must have equal length "
            f"(got {len(original.performance_scores)} vs {len(mutated.performance_scores)})"
        )
    if not original.performance_scores:
        raise ValueError("performance_scores must be non-empty (need TestS outcomes)")

    semantic_killed, effect_sem, p_sem = is_killed_semantic(
        original.performance_scores,
        mutated.performance_scores,
        alpha=alpha,
        beta=beta,
    )
    reason = (
        "killed by the semantic test"
        if semantic_killed
        else "survived: semantic test not satisfied"
    )

    return KillDecision(
        killed=semantic_killed,
        decision="killed" if semantic_killed else "survived",
        semantic_killed=semantic_killed,
        quantitative_killed=None,
        effect_size_semantic=effect_sem,
        p_value_semantic=p_sem,
        d_quant=None,
        p_value_quantitative=None,
        used_quantitative=False,
        alpha=alpha,
        beta=beta,
        reason=reason,
    )
