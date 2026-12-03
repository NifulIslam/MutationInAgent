from __future__ import annotations

import ast
import json
import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, SystemMessage, ToolMessage

# map the execution into readable format
MESSAGE_NS = {
    "HumanMessage": HumanMessage,
    "AIMessage": AIMessage,
    "AIMessageChunk": AIMessageChunk,
    "ToolMessage": ToolMessage,
    "SystemMessage": SystemMessage,
}

TYPE_BY_CLASS = {
    "HumanMessage": "human",
    "HumanMessageChunk": "human",
    "AIMessage": "ai",
    "AIMessageChunk": "ai",
    "ToolMessage": "tool",
    "ToolMessageChunk": "tool",
    "SystemMessage": "system",
    "SystemMessageChunk": "system",
}


@dataclass
class Observation:
    status: str
    steps: list[list[dict]] = field(default_factory=list)
    error: str = ""
    format_notes: list[str] = field(default_factory=list)

    @property
    def final(self) -> list[dict]:
        if not self.steps:
            return []
        return self.steps[-1]


def content_text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                parts.append(str(block.get("text") or block.get("content") or ""))
            else:
                parts.append(str(getattr(block, "text", "") or ""))
        return "".join(parts)
    return str(content)


def parse_args(args) -> dict:
    if isinstance(args, dict):
        return args
    if isinstance(args, str):
        try:
            parsed = json.loads(args)
        except json.JSONDecodeError:
            return {"_raw": args}
        if isinstance(parsed, dict):
            return parsed
        return {"_raw": args}
    if args is None:
        return {}
    return {"_raw": str(args)}


def _call_record(raw) -> dict:
    if not isinstance(raw, dict):
        raw = {
            "name": getattr(raw, "name", None),
            "args": getattr(raw, "args", None),
            "id": getattr(raw, "id", None),
            "error": getattr(raw, "error", None),
        }
    return {
        "name": raw.get("name"),
        "args": parse_args(raw.get("args")),
        "id": raw.get("id"),
        "error": raw.get("error"),
    }


def _output_tokens(message) -> int | None:
    usage = getattr(message, "usage_metadata", None) or {}
    if isinstance(usage, dict) and usage.get("output_tokens") is not None:
        return int(usage["output_tokens"])
    raw = getattr(message, "response_metadata", None) or {}
    token_usage = raw.get("token_usage") if isinstance(raw, dict) else None
    if isinstance(token_usage, dict) and token_usage.get("completion_tokens") is not None:
        return int(token_usage["completion_tokens"])
    return None


def _finish_reason(message):
    raw = getattr(message, "response_metadata", None) or {}
    if isinstance(raw, dict):
        return raw.get("finish_reason")
    return None


def _usage(message):
    usage = getattr(message, "usage_metadata", None)
    if isinstance(usage, dict):
        return dict(usage)
    return None


def _thinking_text(message) -> str:
    parts = []
    extra = getattr(message, "additional_kwargs", None) or {}
    if isinstance(extra, dict):
        for key in ("thinking", "reasoning", "reasoning_content"):
            value = extra.get(key)
            if isinstance(value, str) and value.strip():
                parts.append(value.strip())
    direct = getattr(message, "thinking", None)
    if isinstance(direct, str) and direct.strip():
        parts.append(direct.strip())
    content = getattr(message, "content", None)
    if isinstance(content, list):
        for block in content:
            if not isinstance(block, dict) or block.get("type") not in {"thinking", "reasoning"}:
                continue
            text = block.get("thinking") or block.get("reasoning") or block.get("text") or ""
            if str(text).strip():
                parts.append(str(text).strip())
    return "\n".join(parts)


def to_record(message, notes: list[str]) -> dict | None:
    kind = TYPE_BY_CLASS.get(message.__class__.__name__)
    if kind is None:
        kind = getattr(message, "type", None)
    if kind not in {"human", "ai", "tool", "system"}:
        notes.append(f"unrecognized message {message.__class__.__name__}")
        return None
    record = {
        "type": kind,
        "content": content_text(getattr(message, "content", "")),
        "id": getattr(message, "id", None),
        "tool_calls": [_call_record(item) for item in (getattr(message, "tool_calls", None) or [])],
        "invalid_tool_calls": [
            _call_record(item) for item in (getattr(message, "invalid_tool_calls", None) or [])
        ],
        "tool_call_id": getattr(message, "tool_call_id", None),
        "name": getattr(message, "name", None),
        "output_tokens": _output_tokens(message) if kind == "ai" else None,
        "finish_reason": _finish_reason(message) if kind == "ai" else None,
        "thinking": _thinking_text(message) if kind == "ai" else None,
        "usage_metadata": _usage(message),
        "status": getattr(message, "status", None),
    }
    return record


def _note_once(notes: list[str], text: str) -> None:
    if text not in notes:
        notes.append(text)


def _unwrap_step(step, notes: list[str]):
    if isinstance(step, dict) and "messages" in step:
        _note_once(notes, "a step was a state dict; the messages field was used")
        return step["messages"]
    messages = getattr(step, "messages", None)
    if isinstance(messages, list) and not isinstance(step, (HumanMessage, AIMessage, AIMessageChunk, ToolMessage, SystemMessage)):
        _note_once(notes, "a step was a state object; the messages field was used")
        return messages
    return step


def _joke_message(step) -> dict | None:
    if not isinstance(step, dict) or "messages" in step:
        return None
    joke = step.get("best_selected_joke")
    if not isinstance(joke, str) or not joke.strip():
        return None
    return {
        "type": "ai",
        "content": joke,
        "tool_calls": [],
        "output_tokens": None,
        "finish_reason": "stop",
    }


def _as_message_list(step, notes: list[str]) -> list:
    joke = _joke_message(step)
    if joke is not None:
        _note_once(notes, "a step was a graph state; best_selected_joke was used")
        return [joke]
    step = _unwrap_step(step, notes)
    if isinstance(step, (HumanMessage, AIMessage, AIMessageChunk, ToolMessage, SystemMessage)):
        _note_once(notes, "a step was one message; it was wrapped as a one-message list")
        return [step]
    if isinstance(step, (list, tuple)):
        return list(step)
    _note_once(notes, f"a step of type {type(step).__name__} is not a message list")
    return []


def _stamp_completion_tokens(steps: list[list], tokens: int) -> None:
    for records in reversed(steps):
        for record in reversed(records):
            if isinstance(record, dict) and record.get("type") == "ai" and record.get("output_tokens") is None:
                record["output_tokens"] = tokens
                return


def coerce_steps(value, notes: list[str]) -> list[list]:
    tokens = None
    if isinstance(value, dict) and "steps" in value and "status" not in value:
        _note_once(notes, "the run was a dict; the steps field was used")
        raw_tokens = value.get("completion_tokens")
        if isinstance(raw_tokens, int):
            tokens = raw_tokens
        value = value["steps"]
    if not isinstance(value, (list, tuple)):
        _note_once(notes, f"the run type {type(value).__name__} is not a list of steps")
        return []
    steps = [_as_message_list(step, notes) for step in value]
    if tokens is not None:
        _stamp_completion_tokens(steps, tokens)
    return steps


# Load a saved repr of message steps. Only the message classes are in scope.
def load_saved(text: str) -> tuple[Observation, list[str]]:
    notes: list[str] = []
    try:
        value = eval(text, {"__builtins__": {}}, MESSAGE_NS)  
    except Exception as exc:
        notes.append(f"saved text did not load: {type(exc).__name__}: {exc}")
        logger.warning("saved text did not load: %s", notes[-1])
        return Observation(status="crashed", error=notes[-1], format_notes=notes), notes
    return observation_from(value, notes), notes


# A saved LangChain dump already has type and content. Token counts and the
# finish reason live under usage_metadata and response_metadata.
def _complete_saved(message: dict) -> dict:
    record = dict(message)
    if record.get("type") != "ai":
        return record
    if "output_tokens" not in record:
        usage = record.get("usage_metadata") or {}
        tokens = usage.get("output_tokens") if isinstance(usage, dict) else None
        if tokens is None:
            raw = record.get("response_metadata") or {}
            token_usage = raw.get("token_usage") if isinstance(raw, dict) else None
            if isinstance(token_usage, dict):
                tokens = token_usage.get("completion_tokens")
        record["output_tokens"] = int(tokens) if tokens is not None else None
    if "finish_reason" not in record:
        raw = record.get("response_metadata") or {}
        record["finish_reason"] = raw.get("finish_reason") if isinstance(raw, dict) else None
    record.setdefault("tool_calls", [])
    return record


# Turn one execution payload into message steps.
def observation_from(value, notes: list[str] | None = None) -> Observation:
    notes = notes if notes is not None else []
    if isinstance(value, dict) and value.get("status") in {"crashed", "timeout", "error"}:
        status = "timeout" if value.get("status") == "timeout" else "crashed"
        error = str(value.get("error") or status)
        return Observation(status=status, error=error, format_notes=notes)
    raw_steps = coerce_steps(value, notes)
    steps = []
    for raw in raw_steps:
        records = []
        for message in raw:
            if isinstance(message, dict) and "type" in message and "content" in message:
                records.append(_complete_saved(message))
                continue
            record = to_record(message, notes)
            if record is not None:
                records.append(record)
        steps.append(records)
    return Observation(status="ok", steps=steps, format_notes=list(notes))


# Identity of one message, used to see whether earlier history changed.
def fingerprint(record: dict) -> str:
    payload = {
        "type": record.get("type"),
        "content": record.get("content"),
        "id": record.get("id"),
        "tool_calls": record.get("tool_calls"),
        "invalid_tool_calls": record.get("invalid_tool_calls"),
        "tool_call_id": record.get("tool_call_id"),
        "name": record.get("name"),
        "usage_metadata": record.get("usage_metadata"),
        "finish_reason": record.get("finish_reason"),
    }
    return json.dumps(payload, sort_keys=True, default=str)


# Repr of the message steps, the form a saved run uses.
def dump_steps(steps) -> str:
    return repr(steps)
