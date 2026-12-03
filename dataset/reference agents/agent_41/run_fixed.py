import asyncio

from dotenv import load_dotenv
from llama_index.core.agent.workflow import AgentWorkflow
from llama_index.llms.openai import OpenAI
from llama_index.tools.yahoo_finance import YahooFinanceToolSpec

load_dotenv(".env")

def multiply(a: float, b: float) -> float:
    """Multiply two numbers and returns the product"""
    return a * b

def add(a: float, b: float) -> float:
    """Add two numbers and returns the sum"""
    return a + b

llm = OpenAI(model="gpt-4o-mini")
finance_tools = YahooFinanceToolSpec().to_tool_list()
finance_tools.extend([multiply, add])
workflow = AgentWorkflow.from_tools_or_functions(
    finance_tools,
    llm=llm,
    system_prompt="You are an agent that can perform basic mathematical operations and look up stock prices using tools.",
)

def _usage(event):
    raw = getattr(event, "raw", None)
    usage = raw.get("usage") if isinstance(raw, dict) else None
    if not isinstance(usage, dict):
        return 0, 0
    return int(usage.get("total_tokens") or 0), int(usage.get("completion_tokens") or 0)

async def _run(user_msg):
    handler = workflow.run(user_msg=user_msg)
    steps = []
    total_tokens = 0
    completion_tokens = 0
    async for event in handler.stream_events():
        steps.append({"type": type(event).__name__, "event": str(event)})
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
    print(run("What is 12 multiplied by 4?"))
