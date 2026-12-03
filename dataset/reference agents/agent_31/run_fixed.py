import asyncio

from dotenv import load_dotenv
from llama_index.core import Document, VectorStoreIndex
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.core.evaluation import RelevancyEvaluator
from llama_index.core.tools import ToolMetadata
from llama_index.core.tools.eval_query_engine import EvalQueryEngineTool
from llama_index.llms.openai import OpenAI

load_dotenv(".env")

llm = OpenAI(model="gpt-4.1")
lyft_docs = [
    Document(text="Lyft 2021 revenue was $3.2 billion. Revenue growth in 2021 was 36 percent versus 2020. Rides increased as travel recovered."),
]
uber_docs = [
    Document(text="Uber 2021 revenue was $17.5 billion. Mobility revenue recovered in 2021 and Delivery stayed a large share of bookings."),
]
lyft_engine = VectorStoreIndex.from_documents(lyft_docs).as_query_engine(similarity_top_k=2)
uber_engine = VectorStoreIndex.from_documents(uber_docs).as_query_engine(similarity_top_k=2)
evaluator = RelevancyEvaluator(llm=llm)
query_engine_tools = [
    EvalQueryEngineTool(
        evaluator=evaluator,
        query_engine=lyft_engine,
        metadata=ToolMetadata(
            name="lyft",
            description="Provides information about Lyft's financials for year 2021. Use a detailed plain text question as input to the tool.",
        ),
    ),
    EvalQueryEngineTool(
        evaluator=evaluator,
        query_engine=uber_engine,
        metadata=ToolMetadata(
            name="uber",
            description="Provides information about Uber's financials for year 2021. Use a detailed plain text question as input to the tool.",
        ),
    ),
]
agent = FunctionAgent(tools=query_engine_tools, llm=llm)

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
    print(run("What was Lyft's revenue growth in 2021?"))
