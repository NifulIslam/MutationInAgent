from typing import List, TypedDict

from dotenv import load_dotenv
from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

load_dotenv(".env")

class PlanExecuteState(TypedDict):
    task: str
    plan: List[str]
    step_index: int
    step_results: List[str]
    final_answer: str

FACTS_DB = {
    "population of france": 68_000_000,
    "population of germany": 84_000_000,
    "population of japan": 125_000_000,
    "gdp of france": 3_050_000_000_000,
    "gdp of germany": 4_460_000_000_000,
    "gdp of japan": 4_230_000_000_000,
    "area of france": 643_801,
    "area of germany": 357_114,
    "area of japan": 377_975,
}

@tool
def lookup_statistic(key: str) -> str:
    """Return a numeric statistic for a country.

    Supported keys (lowercase): 'population of <country>', 'gdp of <country>',
    'area of <country>'. Countries: france, germany, japan.
    """
    val = FACTS_DB.get(key.lower().strip())
    if val is None:
        available = ", ".join(FACTS_DB.keys())
        return f"Not found. Available keys: {available}"
    return f"{key} = {val:,}"

@tool
def calculate(expression: str) -> str:
    """Evaluate a Python arithmetic expression and return the result.

    Example: '84000000 - 68000000' or '4460/3050'.
    """
    safe_globals = {"__builtins__": {}, "round": round, "abs": abs}
    try:
        result = eval(expression, safe_globals)
        return str(result)
    except Exception as e:
        return f"Calculation error: {e}"

@tool
def compare(a: float, b: float, label_a: str, label_b: str) -> str:
    """Compare two numbers and return which is larger and by how much."""
    if a > b:
        diff = a - b
        pct = (diff / b) * 100
        return f"{label_a} ({a:,.0f}) is larger than {label_b} ({b:,.0f}) by {diff:,.0f} ({pct:.1f}%)."
    if b > a:
        diff = b - a
        pct = (diff / a) * 100
        return f"{label_b} ({b:,.0f}) is larger than {label_a} ({a:,.0f}) by {diff:,.0f} ({pct:.1f}%)."
    return f"{label_a} and {label_b} are equal ({a:,.0f})."

TOOLS_DESCRIPTIONS = """
Available tools:
- lookup_statistic(key: str) — get population / GDP / area for a country
  Keys: 'population of <country>', 'gdp of <country>', 'area of <country>'
  Countries: france, germany, japan
- calculate(expression: str) — evaluate arithmetic, e.g. '84000000 - 68000000'
- compare(a, b, label_a, label_b) — compare two numbers and report the difference
"""

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

PLANNER_PROMPT = """\
You are a careful planner. Break the following task into a numbered list of
concrete, self-contained steps.

{tools}

Rules:
- Each step should do ONE thing (one tool call or one reasoning operation).
- Be explicit: name the tool and the inputs you'll use.
- Do NOT perform any steps yourself — just write the plan.
- Return ONLY the numbered list, nothing else.

Task: {task}
"""

def planner_node(state: PlanExecuteState) -> dict:
    prompt = PLANNER_PROMPT.format(tools=TOOLS_DESCRIPTIONS, task=state["task"])
    response = llm.invoke([HumanMessage(content=prompt)])
    lines = [line.strip() for line in response.content.strip().splitlines() if line.strip()]
    steps = [line for line in lines if line and line[0].isdigit()]
    if not steps:
        steps = ["1. Answer the task from the available tools."]
    return {"plan": steps, "step_index": 0, "step_results": []}

EXECUTOR_PROMPT = """\
You are an executor. You must complete ONE step of a research plan.

{tools}

Context so far (previous step results):
{context}

Current step to execute: {current_step}

Call the appropriate tool for this step and return the raw result.
If no tool is needed, answer directly.
Return ONLY the result — no extra commentary."""

def executor_node(state: PlanExecuteState) -> dict:
    idx = state["step_index"]
    plan = state["plan"] or ["1. Answer the task."]
    if idx >= len(plan):
        return {"step_index": idx}
    step = plan[idx]
    context = "\n".join(
        f"Step {i + 1} result: {r}" for i, r in enumerate(state["step_results"])
    ) or "None yet."
    prompt = EXECUTOR_PROMPT.format(
        tools=TOOLS_DESCRIPTIONS,
        context=context,
        current_step=step,
    )
    tools_list = [lookup_statistic, calculate, compare]
    executor_llm = llm.bind_tools(tools_list)
    response = executor_llm.invoke([HumanMessage(content=prompt)])
    if getattr(response, "tool_calls", None):
        tool_map = {t.name: t for t in tools_list}
        results = []
        for tc in response.tool_calls:
            if tc["name"] in tool_map:
                results.append(str(tool_map[tc["name"]].invoke(tc["args"])))
        step_result = " | ".join(results)
    else:
        step_result = (response.content or "").strip()
    return {
        "step_results": state["step_results"] + [f"Step {idx + 1}: {step_result}"],
        "step_index": idx + 1,
    }

FINALIZER_PROMPT = """\
You are writing the final answer to a research task.

Task: {task}

Here are all the results gathered step by step:
{results}

Write a clear, concise answer in 2-4 sentences. Be specific with numbers."""

def finalizer_node(state: PlanExecuteState) -> dict:
    results_text = "\n".join(state["step_results"])
    prompt = FINALIZER_PROMPT.format(task=state["task"], results=results_text)
    response = llm.invoke([HumanMessage(content=prompt)])
    return {"final_answer": response.content.strip()}

def route_after_executor(state: PlanExecuteState) -> str:
    if state["step_index"] >= len(state["plan"]):
        return "finalizer"
    return "executor"

graph = StateGraph(PlanExecuteState)
graph.add_node("planner", planner_node)
graph.add_node("executor", executor_node)
graph.add_node("finalizer", finalizer_node)
graph.add_edge(START, "planner")
graph.add_edge("planner", "executor")
graph.add_conditional_edges(
    "executor",
    route_after_executor,
    {"executor": "executor", "finalizer": "finalizer"},
)
graph.add_edge("finalizer", END)
app = graph.compile()

def run(user_msg):
    steps = []
    initial_state = {
        "task": user_msg,
        "plan": [],
        "step_index": 0,
        "step_results": [],
        "final_answer": "",
    }
    with get_usage_metadata_callback() as callback:
        for state in app.stream(
            initial_state,
            stream_mode="values",
            config={"recursion_limit": 16},
        ):
            steps.append(state)
    total_tokens = 0
    completion_tokens = 0
    for usage in callback.usage_metadata.values():
        total_tokens += int(usage.get("total_tokens") or 0)
        completion_tokens += int(usage.get("output_tokens") or 0)
    return {
        "steps": steps,
        "total_tokens": total_tokens,
        "completion_tokens": completion_tokens,
    }

if __name__ == "__main__":
    print(run("What is the population of France and Germany, and which country is larger?"))
