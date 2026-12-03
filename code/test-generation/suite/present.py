

from __future__ import annotations

import json


def _text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, default=str)
    except TypeError:
        return str(value)


def _message(kind: str, content, tool_calls=None, tool_call_id=None, name=None) -> dict:
    calls = tool_calls or []
    return {
        "type": kind,
        "content": _text(content),
        "id": None,
        "tool_calls": calls,
        "invalid_tool_calls": [],
        "tool_call_id": tool_call_id,
        "name": name,
        "output_tokens": None,
        "finish_reason": "tool_calls" if calls else ("stop" if kind == "ai" else None),
        "usage_metadata": None,
        "status": None,
    }


def _is_steps(value) -> bool:
    if not isinstance(value, list):
        return False
    if not value:
        return True
    first = value[0]
    if isinstance(first, list):
        return True
    if isinstance(first, dict) and ("messages" in first or ("type" in first and "content" in first)):
        return True
    return False


def _pair(item):
    if isinstance(item, str):
        return {"name": "tool", "tool_input": item, "log": ""}, item
    if isinstance(item, (list, tuple)) and len(item) == 2:
        return item[0], item[1]
    return item, None


def _call(action, observation, index: int) -> tuple[dict, dict]:
    name = getattr(action, "tool", None) or getattr(action, "name", None)
    tool_input = getattr(action, "tool_input", None)
    if isinstance(action, dict):
        name = name or action.get("tool") or action.get("name")
        tool_input = action.get("tool_input", tool_input)
        if observation is None:
            observation = action.get("observation")
    if name is None:
        name = "tool"
    if not isinstance(tool_input, dict):
        tool_input = {"input": tool_input}
    call_id = f"call_{index}"
    call = _message(
        "ai",
        getattr(action, "log", "") if not isinstance(action, dict) else action.get("log", ""),
        tool_calls=[{"name": name, "args": tool_input, "id": call_id}],
    )
    result = _message("tool", observation, tool_call_id=call_id, name=name)
    return call, result


def _unwrap(value):
    if isinstance(value, dict) and isinstance(value.get("result"), dict) and "output" not in value:
        inner = value["result"]
        if "output" in inner or "intermediate_steps" in inner:
            return inner
    return value


def present(text: str, value):
    pass
    if _is_steps(value):
        return value
    history = [_message("human", text)]
    steps = [list(history)]
    if isinstance(value, str):
        history.append(_message("ai", value))
        steps.append(list(history))
        return steps

    payload = _unwrap(value) if isinstance(value, dict) else None
    if payload is None:
        history.append(_message("ai", value))
        steps.append(list(history))
        return steps

    for index, item in enumerate(payload.get("intermediate_steps") or []):
        call, result = _call(*_pair(item), index)
        history.append(call)
        steps.append(list(history))
        history.append(result)
        steps.append(list(history))

    for index, item in enumerate(payload.get("tool_calls") or []):
        call, result = _call(*_pair(item), index)
        history.append(call)
        steps.append(list(history))
        history.append(result)
        steps.append(list(history))

    if payload.get("follow_up"):
        history.append(_message("ai", payload["follow_up"]))
        steps.append(list(history))

    if "output" in payload:
        answer = payload["output"]
    elif "answer" in payload:
        answer = payload["answer"]
    else:
        skipped = {"intermediate_steps", "tool_calls", "follow_up", "history", "input", "chat_history"}
        answer = {key: item for key, item in payload.items() if key not in skipped}
    history.append(_message("ai", answer))
    steps.append(list(history))
    return steps


def call(module, text: str):
    if hasattr(module, "run"):
        return present(text, module.run(text))
    if hasattr(module, "run_code"):
        return present(text, module.run_code(text))
    raise AttributeError("program has no run or run_code")
