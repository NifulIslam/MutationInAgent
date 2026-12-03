import asyncio

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.llms.openai import OpenAI

load_dotenv(".env")

class MathResult(BaseModel):
    operation: str = Field(description="The operation that has been performed")
    result: int = Field(description="Result of the operation")

llm = OpenAI(model="gpt-4.1")

def add(x: int, y: int):
    """Add two numbers"""
    return x + y

def multiply(x: int, y: int):
    """Multiply two numbers"""
    return x * y

agent = FunctionAgent(
    llm=llm,
    output_cls=MathResult,
    tools=[add, multiply],
    system_prompt="You are a calculator agent that can add or multiply two numbers by calling tools",
    name="calculator",
)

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
    print(run("What is the result of 10 multiplied by 4?"))
