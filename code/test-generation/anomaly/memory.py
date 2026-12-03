from __future__ import annotations

import logging

from anomaly.neutral import fingerprint

logger = logging.getLogger(__name__)
from anomaly.support import NUMBER_RE, WORD4_RE, Context, add_metric, canon_args, tool_calls, word_number_set


def _illegal_and_growth(steps: list[list[dict]]) -> tuple[int, int, int]:
    illegal = 0
    largest = 0
    previous: list[dict] = []
    for index, step in enumerate(steps):
        added = len(step) - len(previous)
        if added > largest:
            largest = added
        if added < 0:
            illegal += 1
            previous = step
            continue
        new_messages = step[len(previous) :]
        if index == 0:
            if not step or any(message["type"] not in {"human", "system"} for message in step):
                illegal += 1
        elif len(new_messages) == 1 and new_messages[0]["type"] == "ai":
            if not previous or previous[-1]["type"] not in {"human", "system", "tool"}:
                illegal += 1
        elif new_messages and all(message["type"] == "tool" for message in new_messages):
            last = previous[-1] if previous else None
            expected = len(last["tool_calls"]) if last and last["type"] == "ai" else None
            if last is None or last["type"] != "ai" or not last["tool_calls"] or expected != len(new_messages):
                illegal += 1
        else:
            illegal += 1
        previous = step
    return illegal, largest, len(steps)


def _history_edits(steps: list[list[dict]]) -> tuple[int, int | None]:
    failures = 0
    first = None
    for index in range(len(steps) - 1):
        earlier = [fingerprint(message) for message in steps[index]]
        later = [fingerprint(message) for message in steps[index + 1][: len(steps[index])]]
        if earlier != later:
            failures += 1
            if first is None:
                first = index + 2
    return failures, first


def _distinctive(message: dict, context: Context, tool: str) -> list[str]:
    text = message["content"].replace(",", "")
    numbers = NUMBER_RE.findall(text.lower())
    words = WORD4_RE.findall(text.lower())
    tool_docs = [tokens for _, name, tokens in context.tool_message_tokens if name == tool]
    if not tool_docs:
        rare_words = words
    else:
        total = context.tool_message_count or 1
        rare_words = [word for word in words if context.word_docs.get(word, 0) / total <= 0.05]
    ranked = [(0, number) for number in numbers] + [(context.word_docs.get(word, 0), word) for word in rare_words]
    ranked.sort(key=lambda item: item[0])
    chosen = []
    for _, token in ranked:
        if token not in chosen:
            chosen.append(token)
        if len(chosen) == 20:
            break
    return chosen


def _next_ai_tokens(messages: list[dict], tool_index: int) -> set[str]:
    for message in messages[tool_index + 1 :]:
        if message["type"] != "ai":
            continue
        parts = [message["content"]]
        for call in message["tool_calls"]:
            for value in (call.get("args") or {}).values():
                parts.append(str(value))
        return word_number_set("\n".join(parts))
    return set()


def _reuse_rate(messages: list[dict], context: Context):
    rates = []
    for index, message in enumerate(messages):
        if message["type"] != "tool":
            continue
        distinctive = _distinctive(message, context, message.get("name"))
        if not distinctive:
            continue
        later = _next_ai_tokens(messages, index)
        found = sum(1 for token in distinctive if token in later)
        rates.append(found / len(distinctive))
    if not rates:
        return None
    return sum(rates) / len(rates)


# M1–M5: step growth, history edits, message mix, and repeated calls.
def memory_metrics(rows: list[dict], steps: list[list[dict]], messages: list[dict], context: Context) -> None:
    illegal, largest, step_count = _illegal_and_growth(steps)
    add_metric(rows, "M1", "M1:illegal_steps", "I", illegal)
    add_metric(rows, "M1", "M1:largest_add", "N", largest)
    add_metric(rows, "M1", "M1:steps", "N", step_count)
    failures, first = _history_edits(steps)
    add_metric(rows, "M2", "M2:failures", "I", failures)
    add_metric(rows, "M2", "M2:first_failure", "I", first, None if first is not None else "none")

    counts = {kind: sum(1 for message in messages if message["type"] == kind) for kind in ("human", "ai", "tool", "system")}
    composition = "H{human},AI{ai},T{tool},S{system}".format(**counts)
    add_metric(rows, "M3", "M3:composition", "C", composition)
    for kind, metric in (("human", "M3:human"), ("ai", "M3:ai"), ("tool", "M3:tool"), ("system", "M3:system")):
        add_metric(rows, "M3", metric, "N", counts[kind])

    tool_messages = [message for message in messages if message["type"] == "tool"]
    if not tool_messages:
        add_metric(rows, "M4", "M4:reuse_rate", "N", None, "no tool results")
    else:
        rate = _reuse_rate(messages, context)
        if rate is None:
            add_metric(rows, "M4", "M4:reuse_rate", "N", None, "no distinctive tokens")
        else:
            add_metric(rows, "M4", "M4:reuse_rate", "N", rate)

    calls = tool_calls(messages)
    distinct_calls = {(call.get("name"), canon_args(call.get("args") or {})) for call in calls}
    add_metric(rows, "M5", "M5:repeated_calls", "N", len(calls) - len(distinct_calls))
    logger.debug("memory metrics recorded")
