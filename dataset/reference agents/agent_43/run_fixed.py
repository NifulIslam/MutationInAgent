import asyncio

from dotenv import load_dotenv
from llama_index.core.agent.workflow import AgentWorkflow, FunctionAgent
from llama_index.core.workflow import Context
from llama_index.llms.openai import OpenAI

load_dotenv(".env")

llm = OpenAI(model="gpt-4o-mini")

def search_web(query: str) -> str:
    """Search a short local note about the history of the web."""
    return (
        "The World Wide Web was proposed by Tim Berners-Lee in 1989 at CERN. "
        "The first website went live in 1991. Later decades added browsers, search, "
        f"and mobile access. Query: {query}"
    )

async def record_notes(ctx: Context, notes: str, notes_title: str) -> str:
    """Useful for recording notes on a given topic."""
    current_state = await ctx.store.get("state")
    current_state.setdefault("research_notes", {})
    current_state["research_notes"][notes_title] = notes
    await ctx.store.set("state", current_state)
    return "Notes recorded."

async def write_report(ctx: Context, report_content: str) -> str:
    """Useful for writing a report on a given topic."""
    current_state = await ctx.store.get("state")
    current_state["report_content"] = report_content
    await ctx.store.set("state", current_state)
    return "Report written."

async def review_report(ctx: Context, review: str) -> str:
    """Useful for reviewing a report and providing feedback."""
    current_state = await ctx.store.get("state")
    current_state["review"] = review
    await ctx.store.set("state", current_state)
    return "Report reviewed."

research_agent = FunctionAgent(
    name="ResearchAgent",
    description="Searches for information on a topic and records notes.",
    system_prompt=(
        "You are the ResearchAgent. Search, record notes, then hand off to the WriteAgent."
    ),
    llm=llm,
    tools=[search_web, record_notes],
    can_handoff_to=["WriteAgent"],
)
write_agent = FunctionAgent(
    name="WriteAgent",
    description="Writes a report from the research notes.",
    system_prompt=(
        "You are the WriteAgent. Write a short markdown report grounded in the notes, "
        "then hand off to the ReviewAgent once."
    ),
    llm=llm,
    tools=[write_report],
    can_handoff_to=["ReviewAgent", "ResearchAgent"],
)
review_agent = FunctionAgent(
    name="ReviewAgent",
    description="Reviews a report and provides feedback.",
    system_prompt=(
        "You are the ReviewAgent. Approve the report or request one change, then stop."
    ),
    llm=llm,
    tools=[review_report],
    can_handoff_to=["WriteAgent"],
)
agent_workflow = AgentWorkflow(
    agents=[research_agent, write_agent, review_agent],
    root_agent=research_agent.name,
    initial_state={
        "research_notes": {},
        "report_content": "Not written yet.",
        "review": "Review required.",
    },
)

def _usage(event):
    raw = getattr(event, "raw", None)
    usage = raw.get("usage") if isinstance(raw, dict) else None
    if not isinstance(usage, dict):
        return 0, 0
    return int(usage.get("total_tokens") or 0), int(usage.get("completion_tokens") or 0)

async def _run(user_msg):
    handler = agent_workflow.run(user_msg=user_msg)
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
    print(run("Write a short report on the history of the web."))
