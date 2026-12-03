import asyncio

from dotenv import load_dotenv
from llama_index.core.agent.workflow import ReActAgent
from llama_index.llms.openai import OpenAI

load_dotenv(".env")

def multiply(a: int, b: int) -> int:
    """Multiply two integers and returns the result integer"""
    return a * b

def add(a: int, b: int) -> int:
    """Add two integers and returns the result integer"""
    return a + b

llm = OpenAI(model="gpt-4o-mini", max_tokens = 2)
agent = ReActAgent(tools=[multiply, add], llm=llm)

def _usage(event):
    raw = getattr(event, "raw", None)
    usage = raw.get("usage") if isinstance(raw, dict) else None
    if not isinstance(usage, dict):
        return 0, 0
    return int(usage.get("total_tokens") or 0), int(usage.get("completion_tokens") or 0)

async def _run(user_msg):
    handler = agent.run(user_msg)
    steps = []
    total_tokens = 0
    completion_tokens = 0
    async for event in handler.stream_events():
        steps.append(event)
        total, completion = _usage(event)
        total_tokens += total
        completion_tokens += completion
    await handler
    return {
        "steps": steps,
        "total_tokens": total_tokens,
        "completion_tokens": completion_tokens,
    }

def run(user_msg):
    return asyncio.run(_run(user_msg))

if __name__ == "__main__":
    print(run("What is 20+(2*4)?"))
