from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from check_killability.killability import QuantMetrics

_RE_THOUGHT = re.compile(
    r"^\s*(?:Thought|Thinking)\s*:\s*(.*)$",
    re.IGNORECASE,
)
_RE_ACTION = re.compile(
    r"^\s*Action\s*:\s*(.*)$",
    re.IGNORECASE,
)
_RE_ACTION_INPUT = re.compile(
    r"^\s*Action\s*Input\s*:\s*(.*)$",
    re.IGNORECASE,
)
_RE_OBSERVATION = re.compile(
    r"^\s*Observation\s*:\s*(.*)$",
    re.IGNORECASE,
)
_RE_FINAL = re.compile(
    r"^\s*Final\s*Answer\s*:\s*(.*)$",
    re.IGNORECASE,
)
_RE_CHAIN_ENTER = re.compile(
    r">\s*Entering new .*chain",
    re.IGNORECASE,
)
_RE_CHAIN_EXIT = re.compile(
    r">\s*Finished chain",
    re.IGNORECASE,
)

_RE_LOOP_START = re.compile(r"<<<LOOP(?:\s+id=(\d+))?>>>", re.IGNORECASE)
_RE_LOOP_END = re.compile(r"<<<END_LOOP(?:\s+id=(\d+))?>>>", re.IGNORECASE)

_RE_SCORE = re.compile(
    r"(?:performance[_\s-]*score|score)\s*[:=]\s*([+-]?\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_RE_PASSED = re.compile(r"^\s*passed\s*$", re.IGNORECASE)
_RE_FAILED = re.compile(r"^\s*failed\s*$", re.IGNORECASE)

_RE_TOKEN_USAGE = re.compile(
    r"(?:total_?tokens|token_?length|prompt_?tokens\s*\+\s*completion_?tokens)"
    r"\s*[:=]\s*(\d+)",
    re.IGNORECASE,
)
_RE_PROMPT_TOKENS = re.compile(r"prompt_?tokens\s*[:=]\s*(\d+)", re.IGNORECASE)
_RE_COMPLETION_TOKENS = re.compile(
    r"(?:completion_?tokens|completion_tokens)\s*[:=]\s*(\d+)",
    re.IGNORECASE,
)

_RE_TEST_SPLIT = re.compile(
    r"(?m)^(?:={10,}|---+ .*? ---+|<<<TEST(?:\s+id=\S+)?>>>|input_\d+)\s*$"
)


@dataclass
class LoopSegment:
    loop_id: int
    thought: str = ""
    action: str = ""
    action_input: str = ""
    observation: str = ""
    raw_lines: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(self.raw_lines)

    @property
    def length_chars(self) -> int:
        return len(self.text)

    @property
    def length_tokens_est(self) -> int:
        return max(1, len(self.text.split())) if self.text.strip() else 0

    @property
    def is_tool_call(self) -> bool:
        action = self.action.strip()
        if not action:
            return False
        return action.lower() not in {"final answer", "finish", "n/a", "none"}


@dataclass
class ParsedLog:
    loops: list[LoopSegment] = field(default_factory=list)
    final_answer: str = ""
    raw_text: str = ""
    performance_score: float | None = None
    token_length_reported: int | None = None
    annotated_text: str = ""

    def quant_metrics(self) -> QuantMetrics:
        if not self.loops and not self.raw_text.strip():
            return QuantMetrics(available=False)

        loop_count = float(len(self.loops))
        if self.loops:
            lengths = [float(loop.length_chars) for loop in self.loops]
            loop_length = sum(lengths) / len(lengths)
        else:
            loop_length = 0.0

        if self.token_length_reported is not None:
            token_length = float(self.token_length_reported)
        else:
            token_length = float(max(1, len(self.raw_text.split()))) if self.raw_text.strip() else 0.0

        tool_call_count = float(sum(1 for loop in self.loops if loop.is_tool_call))

        available = bool(self.loops) or self.token_length_reported is not None
        return QuantMetrics(
            loop_count=loop_count,
            loop_length=loop_length,
            token_length=token_length,
            tool_call_count=tool_call_count,
            available=available,
        )


def _estimate_tokens_from_usage_lines(text: str) -> int | None:
    match = _RE_TOKEN_USAGE.search(text)
    if match:
        return int(match.group(1))
    prompts = [int(m.group(1)) for m in _RE_PROMPT_TOKENS.finditer(text)]
    completions = [int(m.group(1)) for m in _RE_COMPLETION_TOKENS.finditer(text)]
    if prompts or completions:
        return sum(prompts) + sum(completions)
    return None


def _extract_performance_score(text: str) -> float | None:
    scores = [float(m.group(1)) for m in _RE_SCORE.finditer(text)]
    if scores:
        return scores[-1]
    last: float | None = None
    for line in text.splitlines():
        if _RE_PASSED.match(line):
            last = 1.0
        elif _RE_FAILED.match(line):
            last = 0.0
    return last


def annotate_loops(loops: Iterable[LoopSegment], final_answer: str = "") -> str:
    chunks: list[str] = []
    for loop in loops:
        chunks.append(f"<<<LOOP id={loop.loop_id}>>>")
        if loop.thought:
            chunks.append(f"Thought: {loop.thought}")
        if loop.action:
            chunks.append(f"Action: {loop.action}")
        if loop.action_input:
            chunks.append(f"Action Input: {loop.action_input}")
        if loop.observation:
            chunks.append(f"Observation: {loop.observation}")
        known = {
            f"Thought: {loop.thought}" if loop.thought else "",
            f"Action: {loop.action}" if loop.action else "",
            f"Action Input: {loop.action_input}" if loop.action_input else "",
            f"Observation: {loop.observation}" if loop.observation else "",
        }
        for line in loop.raw_lines:
            if line.strip() and line not in known and not line.startswith("<<<"):
                chunks.append(line)
        chunks.append(f"<<<END_LOOP id={loop.loop_id}>>>")
    if final_answer:
        chunks.append(f"Final Answer: {final_answer}")
    return "\n".join(chunks)


def parse_agent_log(text: str) -> ParsedLog:
    text = text or ""
    if _RE_LOOP_START.search(text):
        return _parse_marked_log(text)

    loops: list[LoopSegment] = []
    current: LoopSegment | None = None
    final_answer = ""
    loop_id = 0

    def close() -> None:
        nonlocal current
        if current is not None and (
            current.thought or current.action or current.observation or current.raw_lines
        ):
            loops.append(current)
        current = None

    def ensure() -> LoopSegment:
        nonlocal current, loop_id
        if current is None:
            loop_id += 1
            current = LoopSegment(loop_id=loop_id)
        return current

    for raw_line in text.splitlines():
        line = raw_line.rstrip("\n")
        if _RE_CHAIN_ENTER.search(line) or _RE_CHAIN_EXIT.search(line):
            continue

        m_final = _RE_FINAL.match(line)
        if m_final:
            close()
            final_answer = m_final.group(1).strip()
            continue

        m_thought = _RE_THOUGHT.match(line)
        if m_thought:
            if current is not None and (current.action or current.observation):
                close()
            seg = ensure()
            seg.thought = (seg.thought + "\n" + m_thought.group(1)).strip() if seg.thought else m_thought.group(1).strip()
            seg.raw_lines.append(line)
            continue

        m_action = _RE_ACTION.match(line)
        if m_action and not _RE_ACTION_INPUT.match(line):
            action_text = m_action.group(1).strip()
            if current is not None and current.observation:
                close()
            seg = ensure()
            seg.action = action_text
            seg.raw_lines.append(line)
            continue

        m_ain = _RE_ACTION_INPUT.match(line)
        if m_ain:
            seg = ensure()
            seg.action_input = (
                (seg.action_input + "\n" + m_ain.group(1)).strip()
                if seg.action_input
                else m_ain.group(1).strip()
            )
            seg.raw_lines.append(line)
            continue

        m_obs = _RE_OBSERVATION.match(line)
        if m_obs:
            seg = ensure()
            seg.observation = (
                (seg.observation + "\n" + m_obs.group(1)).strip()
                if seg.observation
                else m_obs.group(1).strip()
            )
            seg.raw_lines.append(line)
            continue

        if current is not None:
            if current.observation:
                current.observation = (current.observation + "\n" + line).rstrip()
            elif current.action_input and not current.observation:
                current.action_input = (current.action_input + "\n" + line).rstrip()
            elif current.thought and not current.action:
                current.thought = (current.thought + "\n" + line).rstrip()
            current.raw_lines.append(line)

    close()

    parsed = ParsedLog(
        loops=loops,
        final_answer=final_answer,
        raw_text=text,
        performance_score=_extract_performance_score(text),
        token_length_reported=_estimate_tokens_from_usage_lines(text),
    )
    parsed.annotated_text = annotate_loops(parsed.loops, parsed.final_answer)
    return parsed


def _parse_marked_log(text: str) -> ParsedLog:
    loops: list[LoopSegment] = []
    final_answer = ""
    current: LoopSegment | None = None
    buf: list[str] = []
    loop_id = 0

    def flush_into(seg: LoopSegment, lines: list[str]) -> None:
        for line in lines:
            m_thought = _RE_THOUGHT.match(line)
            m_action = _RE_ACTION.match(line)
            m_ain = _RE_ACTION_INPUT.match(line)
            m_obs = _RE_OBSERVATION.match(line)
            if m_thought:
                seg.thought = m_thought.group(1).strip()
            elif m_ain:
                seg.action_input = m_ain.group(1).strip()
            elif m_action:
                seg.action = m_action.group(1).strip()
            elif m_obs:
                seg.observation = m_obs.group(1).strip()
            seg.raw_lines.append(line)

    for raw_line in text.splitlines():
        line = raw_line.rstrip("\n")
        m_start = _RE_LOOP_START.search(line)
        if m_start:
            if current is not None:
                flush_into(current, buf)
                loops.append(current)
                buf = []
            loop_id = int(m_start.group(1)) if m_start.group(1) else loop_id + 1
            current = LoopSegment(loop_id=loop_id)
            continue
        m_end = _RE_LOOP_END.search(line)
        if m_end and current is not None:
            flush_into(current, buf)
            loops.append(current)
            current = None
            buf = []
            continue
        m_final = _RE_FINAL.match(line)
        if m_final and current is None:
            final_answer = m_final.group(1).strip()
            continue
        if current is not None:
            buf.append(line)

    if current is not None:
        flush_into(current, buf)
        loops.append(current)

    parsed = ParsedLog(
        loops=loops,
        final_answer=final_answer,
        raw_text=text,
        performance_score=_extract_performance_score(text),
        token_length_reported=_estimate_tokens_from_usage_lines(text),
    )
    parsed.annotated_text = annotate_loops(parsed.loops, parsed.final_answer)
    return parsed


def split_multi_test_log(text: str) -> list[str]:
    text = text or ""
    parts = _RE_TEST_SPLIT.split(text)
    chunks = [p.strip() for p in parts if p and p.strip()]
    return chunks if chunks else ([text] if text.strip() else [])


def parse_log_file(path: Path) -> list[ParsedLog]:
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    return [parse_agent_log(chunk) for chunk in split_multi_test_log(text)]


def discover_log_path(code_path: Path) -> Path | None:
    code_path = Path(code_path).resolve()
    stem = code_path.stem
    parent = code_path.parent if code_path.is_file() else code_path
    candidates = [
        Path(str(code_path) + ".log"),
        parent / f"{stem}.log",
        parent / "logs" / f"{stem}.log",
        parent / "output" / f"{stem}.log",
        parent / "run.log",
        parent / "output.log",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def bundle_from_logs(
    log_paths: list[Path] | Path,
    *,
    default_score: float | None = None,
    force_quant_available: bool | None = None,
) -> tuple[list[float], list[QuantMetrics], list[ParsedLog]]:
    paths = [Path(log_paths)] if isinstance(log_paths, (str, Path)) else list(log_paths)
    parsed_all: list[ParsedLog] = []
    for path in paths:
        parsed_all.extend(parse_log_file(Path(path)))

    scores: list[float] = []
    quants: list[QuantMetrics] = []
    for parsed in parsed_all:
        if parsed.performance_score is not None:
            scores.append(float(parsed.performance_score))
        elif default_score is not None:
            scores.append(float(default_score))
        else:
            scores.append(1.0 if parsed.final_answer else 0.0)

        metrics = parsed.quant_metrics()
        if force_quant_available is not None:
            metrics.available = force_quant_available
        quants.append(metrics)

    return scores, quants, parsed_all
