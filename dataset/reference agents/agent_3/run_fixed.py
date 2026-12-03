import asyncio
from pathlib import Path

from dotenv import load_dotenv
from llama_index.core.agent.workflow import AgentWorkflow
from llama_index.llms.openai import OpenAI

load_dotenv( ".env")

def multiply(a: float, b: float) -> float:
    """Multiply two numbers and returns the product"""
    return a * b

def add(a: float, b: float) -> float:
    """Add two numbers and returns the sum"""
    return a + b

llm = OpenAI(model="gpt-4o-mini")

workflow = AgentWorkflow.from_tools_or_functions(
    [multiply, add],
    llm=llm,
    system_prompt="You are an agent that can perform basic mathematical operations using tools.",
)

def _raw_dict(raw):
    if isinstance(raw, dict):
        return raw
    if hasattr(raw, "model_dump"):
        try:
            return raw.model_dump()
        except Exception:
            return {}
    return {}


def _output_tokens(raw):
    usage = _raw_dict(raw).get("usage") or {}
    if hasattr(usage, "model_dump"):
        usage = usage.model_dump()
    if not isinstance(usage, dict):
        return None
    value = usage.get("completion_tokens")
    if value is None:
        value = usage.get("output_tokens")
    return None if value is None else int(value)


def _role(message):
    role = getattr(message, "role", "")
    role = getattr(role, "value", role)
    return str(role).lower()


def _blank(kind, content, **extra):
    record = {
        "type": kind,
        "content": content if isinstance(content, str) else str(content or ""),
        "id": None,
        "tool_calls": [],
        "invalid_tool_calls": [],
        "tool_call_id": None,
        "name": None,
        "output_tokens": None,
        "finish_reason": None,
        "usage_metadata": None,
        "status": None,
    }
    record.update(extra)
    return record


def _from_chat(message):
    kind = {"user": "human", "human": "human", "system": "system", "assistant": "ai", "tool": "tool"}.get(_role(message))
    if kind is None:
        return None
    return _blank(kind, getattr(message, "content", "") or "")


def _from_output(event):
    calls = []
    for selection in getattr(event, "tool_calls", None) or []:
        calls.append(
            {
                "name": selection.tool_name,
                "args": dict(selection.tool_kwargs or {}),
                "id": selection.tool_id,
            }
        )
    output_tokens = _output_tokens(getattr(event, "raw", None))
    content = getattr(getattr(event, "response", None), "content", "") or ""
    extra = {}
    if output_tokens is not None:
        extra["output_tokens"] = output_tokens
        extra["usage_metadata"] = {"output_tokens": output_tokens}
    return _blank(
        "ai",
        content,
        tool_calls=calls,
        finish_reason="tool_calls" if calls else "stop",
        **extra,
    )


def _from_tool_result(event):
    output = event.tool_output
    content = getattr(output, "content", None)
    if not content:
        content = getattr(output, "raw_output", "")
    return _blank(
        "tool",
        content,
        tool_call_id=event.tool_id,
        name=event.tool_name,
    )


def _extend(history, event):
    name = type(event).__name__
    if name == "AgentInput" and not history:
        converted = []
        for message in event.input:
            record = _from_chat(message)
            if record is not None:
                converted.append(record)
        return converted, bool(converted)
    if name == "AgentOutput":
        return history + [_from_output(event)], True
    if name == "ToolCallResult":
        return history + [_from_tool_result(event)], True
    return history, False


async def _run(user_msg):
    handler = workflow.run(user_msg=user_msg)
    steps = []
    history = []
    async for event in handler.stream_events():
        history, recorded = _extend(history, event)
        if recorded:
            steps.append(list(history))
    await handler
    return steps

def run(user_msg):
    return asyncio.run(_run(user_msg))

if __name__ == "__main__":
    print(run("What is 20+(2*4)?"))
