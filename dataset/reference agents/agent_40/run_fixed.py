import asyncio
import os

from dotenv import load_dotenv
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.llms.openai import OpenAI
from tavily import AsyncTavilyClient

load_dotenv(".env")

llm = OpenAI(model="gpt-4o-mini")

async def search_web(query: str) -> str:
    """Useful for using the web to answer questions."""
    client = AsyncTavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
    return str(await client.search(query))

agent = FunctionAgent(
    tools=[search_web],
    llm=llm,
    system_prompt="You are a helpful assistant that can search the web for information.",
)

def _usage(event):
    raw = getattr(event, "raw", None)
    usage = raw.get("usage") if isinstance(raw, dict) else None
    if not isinstance(usage, dict):
        return 0, 0
    return int(usage.get("total_tokens") or 0), int(usage.get("completion_tokens") or 0)

async def _run(user_msg):
    handler = agent.run(user_msg=user_msg)
    steps = []
    total_tokens = 0
    completion_tokens = 0
    async for event in handler.stream_events():
        steps.append({"type": type(event).__name__, "event": str(event)})
        total, completion = _usage(event)
        total_tokens += total
        completion_tokens += completion
    result = await handler
    steps.append({"type": "result", "event": str(result)})
    return {
        "steps": steps,
        "total_tokens": total_tokens,
        "completion_tokens": completion_tokens,
    }

def run(user_msg):
    return asyncio.run(_run(user_msg))

if __name__ == "__main__":
    print(run("What is the weather in San Francisco?"))
