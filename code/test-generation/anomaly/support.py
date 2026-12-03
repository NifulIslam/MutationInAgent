from __future__ import annotations

import json
import logging
import re
from collections import defaultdict
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

from anomaly.neutral import Observation

NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
WORD3_RE = re.compile(r"[a-z]{3,}")
WORD4_RE = re.compile(r"[a-z]{4,}")
# contains all the supporting functions used by the planning, tool, and memory tests

def add_metric(rows, checker, name, kind, value, null_reason=None):
    rows.append(
        {
            "checker": checker,
            "metric": name,
            "kind": kind,
            "value": value,
            "null_reason": null_reason,
        }
    )


def _canon(value):
    if isinstance(value, str):
        return value.strip().lower()
    if isinstance(value, dict):
        return {key: _canon(value[key]) for key in sorted(value)}
    if isinstance(value, list):
        return [_canon(item) for item in value]
    return value


def canon_args(args: dict) -> str:
    return json.dumps(_canon(args or {}), sort_keys=True, default=str)


def type_name(value) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "str"
    if isinstance(value, list):
        return "list"
    if isinstance(value, dict):
        return "dict"
    return type(value).__name__


def tokens_of(text: str, word_re) -> list[str]:
    lowered = text.lower()
    return NUMBER_RE.findall(lowered) + word_re.findall(lowered)


def word_number_set(text: str) -> set[str]:
    lowered = text.lower()
    return set(NUMBER_RE.findall(lowered)) | set(re.findall(r"[a-z]+", lowered))


def jaccard(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 1.0
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)

# return all the ai messages from the list of messages
def ai_messages(messages: list[dict]) -> list[dict]:
    return [message for message in messages if message["type"] == "ai"]

# return all the tool calls from the list of messages
def tool_calls(messages: list[dict]) -> list[dict]:
    found = []
    for message in messages:
        if message["type"] != "ai":
            continue
        found.extend(message["tool_calls"])
    return found


def human_text(messages: list[dict]) -> str:
    return "\n".join(message["content"] for message in messages if message["type"] == "human")


@dataclass
class Context:
    tool_set: set[str] = field(default_factory=set)
    max_position: int = 0
    arg_kind: dict = field(default_factory=dict)
    deterministic: set = field(default_factory=set)
    results_by_tool: dict = field(default_factory=dict)
    tool_message_tokens: list = field(default_factory=list)
    word_docs: dict = field(default_factory=dict)
    tool_message_count: int = 0


def arg_kind(values: list) -> str:
    present = [value for value in values if value is not None]
    if not present:
        return "C"
    if all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in present):
        return "N" if len(set(present)) > 5 else "C"
    if all(isinstance(value, str) for value in present):
        normalized = [value.strip().lower() for value in present]
        short = all(len(value.strip()) <= 30 for value in present)
        if short and len(set(normalized)) <= 5:
            return "short"
        return "free"
    return "C"


# Record the original runs' tools and results so later runs are compared with them.
def build_context(runs: list[tuple[object, Observation]]) -> Context:
    context = Context()
    arg_values = defaultdict(list)
    result_texts = defaultdict(list)
    for run_id, obs in runs:
        if obs.status != "ok":
            continue
        calls = tool_calls(obs.final)
        context.max_position = max(context.max_position, len(calls))
        for call in calls:
            if call.get("name"):
                context.tool_set.add(call["name"])
        for position, call in enumerate(calls, start=1):
            for name, value in sorted((call.get("args") or {}).items()):
                arg_values[(position, call.get("name"), name)].append(value)
        by_id = {call.get("id"): call for call in calls}
        for message in obs.final:
            if message["type"] != "tool":
                continue
            call = by_id.get(message.get("tool_call_id"))
            args = canon_args(call["args"]) if call else ""
            tool = message.get("name") or (call.get("name") if call else None)
            result_texts[(tool, args)].append((run_id, message["content"]))
            token_set = word_number_set(message["content"])
            context.results_by_tool.setdefault(tool, []).append((run_id, token_set, message["content"]))
            context.tool_message_tokens.append((run_id, tool, token_set))
            context.tool_message_count += 1
            for word in WORD4_RE.findall(message["content"].lower()):
                context.word_docs[word] = context.word_docs.get(word, 0) + 1
    for key, values in arg_values.items():
        context.arg_kind[key] = arg_kind(values)
    for key, texts in result_texts.items():
        distinct = {text for _, text in texts}
        if len(texts) >= 5 and len(distinct) <= 2:
            context.deterministic.add(key)
    logger.debug("context tools=%s max_position=%s", sorted(context.tool_set), context.max_position)
    return context


def preview_context(obs: Observation) -> Context:
    return build_context([("preview", obs)])


def position_limit(context: Context) -> int:
    return context.max_position + 2
