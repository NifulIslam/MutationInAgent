from __future__ import annotations

import logging

from anomaly.support import add_metric, ai_messages

logger = logging.getLogger(__name__)


def _thought_text(message: dict) -> str:
    return "\n".join(
        part.strip()
        for part in (str(message.get("content") or ""), str(message.get("thinking") or ""))
        if part and str(part).strip()
    )


# One loop is a thought and then a tool call. A tool call with no thought is not a loop.
def _loop_count(messages: list[dict]) -> int:
    count = 0
    pending = False
    for message in messages:
        if message.get("type") != "ai":
            continue
        thought = bool(_thought_text(message))
        calls = bool(message.get("tool_calls"))
        if thought and calls:
            count += 1
            pending = False
        elif thought:
            pending = True
        elif calls and pending:
            count += 1
            pending = False
    return count


# P1–P5: tokens, thought-then-tool-call loops, and the finish-reason pattern.
def planning_metrics(rows: list[dict], messages: list[dict]) -> None:
    ais = ai_messages(messages)
    if not ais:
        add_metric(rows, "P1", "P1:output_tokens", "N", None, "no AI message")
    else:
        first = ais[0]
        if first["output_tokens"] is None:
            add_metric(rows, "P1", "P1:output_tokens", "N", None, "missing output_tokens")
        else:
            add_metric(rows, "P1", "P1:output_tokens", "N", first["output_tokens"])
    add_metric(rows, "P2", "P2:loop_count", "N", _loop_count(messages))
    if ais and any(message["output_tokens"] is None for message in ais):
        add_metric(rows, "P3", "P3:output_tokens", "N", None, "missing output_tokens")
    else:
        add_metric(rows, "P3", "P3:output_tokens", "N", sum(message["output_tokens"] or 0 for message in ais))
    add_metric(rows, "P3", "P3:ai_messages", "N", len(ais))
    last = ais[-1] if ais else None
    if last is None or last["tool_calls"]:
        add_metric(rows, "P4", "P4:output_tokens", "N", None, "no clean final answer")
    else:
        if last["output_tokens"] is None:
            add_metric(rows, "P4", "P4:output_tokens", "N", None, "missing output_tokens")
        else:
            add_metric(rows, "P4", "P4:output_tokens", "N", last["output_tokens"])
    if not ais:
        add_metric(rows, "P5", "P5:pattern", "C", None, "no AI message")
    else:
        pattern = ">".join(message["finish_reason"] or "missing" for message in ais)
        add_metric(rows, "P5", "P5:pattern", "C", pattern)
    logger.debug("planning metrics recorded")
