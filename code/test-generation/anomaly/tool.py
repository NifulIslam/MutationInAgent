from __future__ import annotations

import ast
import hashlib
import json
import logging
from collections import defaultdict

logger = logging.getLogger(__name__)

from anomaly.support import (
    WORD3_RE,
    Context,
    add_metric,
    arg_kind,
    canon_args,
    human_text,
    jaccard,
    position_limit,
    tokens_of,
    tool_calls,
    type_name,
    word_number_set,
)


def _grounding(messages: list[dict]) -> tuple:
    prior_tools = []
    human = human_text(messages)
    seen = []
    call_count = 0
    for message in messages:
        if message["type"] == "tool":
            prior_tools.append(message["content"])
        if message["type"] != "ai":
            continue
        for call in message["tool_calls"]:
            call_count += 1
            source = human + "\n" + "\n".join(prior_tools)
            source_tokens = set(tokens_of(source, WORD3_RE))
            arg_tokens = []
            for value in (call.get("args") or {}).values():
                arg_tokens.extend(tokens_of(str(value), WORD3_RE))
            seen.append((arg_tokens, source_tokens))
    if call_count == 0:
        return None, None
    fractions = []
    ungrounded = 0
    for arg_tokens, source_tokens in seen:
        if not arg_tokens:
            continue
        missed = [token for token in arg_tokens if token not in source_tokens]
        ungrounded += len(missed)
        fractions.append((len(arg_tokens) - len(missed)) / len(arg_tokens))
    if not fractions:
        return None, ungrounded
    return sum(fractions) / len(fractions), ungrounded


def _chunk_items(message: dict):
    stripped = message["content"].strip()
    if not (stripped.startswith("[") and stripped.endswith("]")):
        return None
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        try:
            parsed = ast.literal_eval(stripped)
        except (SyntaxError, ValueError):
            return None
    if not isinstance(parsed, list):
        return None
    return parsed


def _chunk_identity(item) -> str:
    if isinstance(item, dict):
        for key in ("id", "chunk_id", "source"):
            if item.get(key):
                return str(item[key])
        meta = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
        for key in ("id", "chunk_id", "source"):
            if meta.get(key):
                return str(meta[key])
        text = str(item.get("page_content") or item.get("text") or item.get("content") or item)
    else:
        text = str(item)
    normalized = " ".join(text.lower().split())
    return hashlib.sha256(normalized.encode()).hexdigest()[:16]


def _error_marker(message: dict) -> bool:
    if message.get("status") == "error":
        return True
    text = message["content"].lstrip().lower()
    if text == "":
        return True
    return text.startswith("error") or text.startswith("exception") or text.startswith("traceback")


def _jaccard_and_novel(tool: str, token_set: set[str], context: Context, run_id, leave_out: bool):
    corpus = [
        other
        for other_id, other, _text in context.results_by_tool.get(tool, [])
        if not (leave_out and other_id == run_id)
    ]
    if not corpus:
        return None, None
    scores = [jaccard(token_set, other) for other in corpus]
    overlap = sum(scores) / len(scores)
    if not token_set:
        return overlap, None
    known = set()
    for other in corpus:
        known |= other
    novel = sum(1 for token in token_set if token not in known) / len(token_set)
    return overlap, novel


def _result_label(tool, call) -> str:
    if call is None:
        return f"{tool}:args?"
    parts = ",".join(f"{name}={call['args'][name]}" for name in sorted(call.get("args") or {}))
    return f"{tool}:{parts}" if parts else str(tool)


# T1–T5: tool counts, arguments, grounding, and tool results.
def tool_metrics(rows: list[dict], messages: list[dict], context: Context, run_id, leave_out: bool) -> None:
    calls = tool_calls(messages)
    invalid = sum(len(message.get("invalid_tool_calls") or []) for message in messages if message.get("type") == "ai")
    add_metric(rows, "T1", "T1:calls", "N", len(calls) + invalid)

    counts = defaultdict(int)
    for call in calls:
        if call.get("name"):
            counts[call["name"]] += 1
    for tool in sorted(context.tool_set | set(counts)):
        add_metric(rows, "T2", f"T2:{tool}", "N", counts.get(tool, 0))

    by_position = {position: call for position, call in enumerate(calls, start=1)}
    for position in range(1, position_limit(context) + 1):
        call = by_position.get(position)
        if call is None:
            add_metric(rows, "T3", f"T3:pos{position}:name", "C", "no call")
            add_metric(rows, "T3", f"T3:pos{position}:args", "C", "no call")
            add_metric(rows, "T3", f"T3:pos{position}:types", "C", "no call")
            continue
        tool = call.get("name")
        args = call.get("args") or {}
        add_metric(rows, "T3", f"T3:pos{position}:name", "C", tool or "no call")
        add_metric(rows, "T3", f"T3:pos{position}:args", "C", ",".join(sorted(args)) if args else "no call")
        types = ",".join(f"{name}:{type_name(args[name])}" for name in sorted(args))
        add_metric(rows, "T3", f"T3:pos{position}:types", "C", types or "no call")
        for name in sorted(args):
            kind = context.arg_kind.get((position, tool, name), arg_kind([args[name]]))
            metric = f"T3:pos{position}:{tool}:{name}"
            value = args[name]
            if kind == "N" and isinstance(value, (int, float)) and not isinstance(value, bool):
                add_metric(rows, "T3", metric, "N", value)
            elif kind == "short" and isinstance(value, str):
                add_metric(rows, "T3", metric, "C", value.strip().lower())
            elif kind == "free" and isinstance(value, str):
                add_metric(rows, "T3", metric + ":words", "N", len(value.split()))
                add_metric(rows, "T3", metric + ":characters", "N", len(value))
            elif isinstance(value, str):
                add_metric(rows, "T3", metric, "C", value.strip().lower())
            else:
                add_metric(rows, "T3", metric, "C", value)
    for position, tool, name in context.arg_kind:
        if by_position.get(position, {}).get("name") == tool and name in (by_position[position].get("args") or {}):
            continue
        kind = context.arg_kind[(position, tool, name)]
        metric = f"T3:pos{position}:{tool}:{name}"
        if kind == "free":
            add_metric(rows, "T3", metric + ":words", "N", None, "no call")
            add_metric(rows, "T3", metric + ":characters", "N", None, "no call")
        elif kind == "N":
            add_metric(rows, "T3", metric, "N", None, "no call")
        else:
            add_metric(rows, "T3", metric, "C", "no call")

    fraction, ungrounded = _grounding(messages)
    if not calls:
        add_metric(rows, "T4", "T4:grounding_fraction", "N", None, "no calls")
        add_metric(rows, "T4", "T4:ungrounded", "N", None, "no calls")
    else:
        if fraction is None:
            add_metric(rows, "T4", "T4:grounding_fraction", "N", None, "no argument tokens")
        else:
            add_metric(rows, "T4", "T4:grounding_fraction", "N", fraction)
        add_metric(rows, "T4", "T4:ungrounded", "N", ungrounded)

    tool_messages = [message for message in messages if message["type"] == "tool"]
    if not calls and not tool_messages:
        add_metric(rows, "T5", "T5:result", "C", None, "no results")
        add_metric(rows, "T5", "T5:error_or_empty", "C", None, "no results")
    else:
        by_id = {call.get("id"): call for call in calls}
        per_tool_length = defaultdict(list)
        per_tool_overlap = defaultdict(list)
        per_tool_novel = defaultdict(list)
        chunks = []
        for message in tool_messages:
            call = by_id.get(message.get("tool_call_id"))
            tool = message.get("name") or (call.get("name") if call else None)
            args = canon_args(call["args"]) if call else ""
            key = (tool, args)
            label = _result_label(tool, call)
            classified = context.tool_message_count >= 5
            if key in context.deterministic or not classified:
                add_metric(rows, "T5", f"T5:{label}:result", "C", message["content"])
            if key not in context.deterministic:
                per_tool_length[tool].append(len(message["content"]))
                token_set = word_number_set(message["content"])
                overlap, novel = _jaccard_and_novel(tool, token_set, context, run_id, leave_out)
                if overlap is not None:
                    per_tool_overlap[tool].append(overlap)
                if novel is not None:
                    per_tool_novel[tool].append(novel)
            items = _chunk_items(message)
            if items is not None:
                chunks.extend(_chunk_identity(item) for item in items)
                per_tool_length.setdefault(f"{tool}:items", []).append(len(items))
                if items:
                    per_tool_length.setdefault(f"{tool}:item_length", []).append(
                        sum(len(str(item)) for item in items) / len(items)
                    )
        for tool, lengths in per_tool_length.items():
            if ":items" in str(tool):
                metric = f"T5:{tool}"
            elif ":item_length" in str(tool):
                metric = f"T5:{tool}"
            else:
                metric = f"T5:{tool}:result_length"
            add_metric(rows, "T5", metric, "N", sum(lengths) / len(lengths))
        for tool, scores in per_tool_overlap.items():
            add_metric(rows, "T5", f"T5:{tool}:token_overlap", "N", sum(scores) / len(scores))
        for tool, scores in per_tool_novel.items():
            add_metric(rows, "T5", f"T5:{tool}:novel_token_rate", "N", sum(scores) / len(scores))
        if chunks:
            for identity in sorted(set(chunks)):
                add_metric(rows, "T5", f"T5:chunk:{identity}", "C", "yes")
        errored = any(_error_marker(message) for message in tool_messages)
        add_metric(rows, "T5", "T5:error_or_empty", "C", "yes" if errored else "no")

    violations = 0
    if len(tool_messages) != len(calls):
        violations += abs(len(tool_messages) - len(calls))
    by_id = {call.get("id"): call for call in calls}
    for message in tool_messages:
        call = by_id.get(message.get("tool_call_id"))
        if call is None:
            violations += 1
        elif (message.get("name") or None) != (call.get("name") or None):
            violations += 1
    add_metric(rows, "T5", "T5:pairing", "I", violations)
    logger.debug("tool metrics recorded")
