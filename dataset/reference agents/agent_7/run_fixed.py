from typing import Annotated, Literal, TypedDict

from dotenv import load_dotenv
from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from pydantic import BaseModel

load_dotenv(".env")

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

@tool
def calculate(expression: str) -> str:
    """Evaluate a mathematical expression safely.

    Input should be a valid Python math expression as a string.
    Example: '2 ** 10', '(15 + 7) * 3', 'round(3.14159 * 5**2, 2)'
    """
    try:
        allowed_names = {
            "__builtins__": {},
            "round": round,
            "abs": abs,
            "max": max,
            "min": min,
            "sum": sum,
        }
        result = eval(expression, allowed_names)
        return str(result)
    except Exception as e:
        return f"Error evaluating expression: {e}"

@tool
def search_literature(query: str) -> str:
    """Search academic literature for a topic.

    Returns a summary of relevant findings.
    Use for finding papers, understanding a research landscape, or getting citations.
    """
    mock_results = {
        "transformer": "Transformers (Vaswani 2017) revolutionized NLP using self-attention. Follow-ups include BERT (Devlin 2018), GPT series (OpenAI), and T5 (Raffel 2020).",
        "reinforcement learning": "RL involves an agent learning by interacting with an environment. Key algorithms: Q-Learning, PPO (Schulman 2017), SAC (Haarnoja 2018). Recent: RLHF (Christiano 2017) for LLM alignment.",
        "graph neural network": "GNNs operate on graph-structured data. Key papers: GCN (Kipf 2017), GraphSAGE (Hamilton 2017), GAT (Velickovic 2018).",
    }
    for keyword, info in mock_results.items():
        if keyword in query.lower():
            return info
    return f"Limited results for '{query}'. Consider searching ArXiv directly."

@tool
def improve_writing(text: str, style: str = "academic") -> str:
    """Improve the quality of a text passage.

    Styles: 'academic', 'clear', or 'concise'.
    """
    return f"[Improved version in '{style}' style]: {text[:50]}... [The writing has been improved for clarity and flow.]"

def make_agent(agent_llm, tools_list, system_prompt):
    bound = agent_llm.bind_tools(tools_list)

    def agent_fn(state: MessagesState) -> dict:
        messages = [SystemMessage(content=system_prompt)] + state["messages"]
        response = bound.invoke(messages)
        return {"messages": [response]}

    return agent_fn

math_agent = make_agent(
    llm,
    [calculate],
    "You are a mathematics and statistics expert. "
    "Always use the calculate tool for numerical computations. Show your reasoning step by step.",
)
research_agent = make_agent(
    llm,
    [search_literature],
    "You are an academic research assistant. "
    "Always search the literature before answering research questions. Provide specific paper references when available.",
)
writing_agent = make_agent(
    llm,
    [improve_writing],
    "You are an academic writing expert. Use the improve_writing tool to enhance text passages.",
)

class SupervisorState(TypedDict):
    messages: Annotated[list, add_messages]
    next: str

class RoutingDecision(BaseModel):
    """The supervisor's decision about which agent to call next."""

    reasoning: str
    next: Literal["math_agent", "research_agent", "writing_agent", "FINISH"]

supervisor_llm = llm.with_structured_output(RoutingDecision)

def supervisor_node(state: SupervisorState) -> dict:
    system_prompt = """You are a research team supervisor coordinating specialized agents:

    - math_agent: For calculations, statistics, mathematical analysis
    - research_agent: For finding papers, understanding research landscape
    - writing_agent: For improving text quality, academic writing
    - FINISH: When the user's question has been fully answered

    Based on the conversation, decide who should act next.
    If the last agent has provided a complete answer, choose FINISH.
    """
    messages = [SystemMessage(content=system_prompt)] + state["messages"]
    decision = supervisor_llm.invoke(messages)
    return {"next": decision.next}

def route_from_supervisor(state: SupervisorState) -> str:
    return state["next"]

graph = StateGraph(SupervisorState)
graph.add_node("supervisor", supervisor_node)
graph.add_node("math_agent", math_agent)
graph.add_node("research_agent", research_agent)
graph.add_node("writing_agent", writing_agent)
graph.add_node("math_tools", ToolNode([calculate]))
graph.add_node("research_tools", ToolNode([search_literature]))
graph.add_node("writing_tools", ToolNode([improve_writing]))
graph.add_edge(START, "supervisor")
graph.add_conditional_edges(
    "supervisor",
    route_from_supervisor,
    {
        "math_agent": "math_agent",
        "research_agent": "research_agent",
        "writing_agent": "writing_agent",
        "FINISH": END,
    },
)
graph.add_conditional_edges(
    "math_agent", tools_condition, {"tools": "math_tools", "__end__": "supervisor"}
)
graph.add_conditional_edges(
    "research_agent",
    tools_condition,
    {"tools": "research_tools", "__end__": "supervisor"},
)
graph.add_conditional_edges(
    "writing_agent",
    tools_condition,
    {"tools": "writing_tools", "__end__": "supervisor"},
)
graph.add_edge("math_tools", "math_agent")
graph.add_edge("research_tools", "research_agent")
graph.add_edge("writing_tools", "writing_agent")
app = graph.compile()

def run(user_msg):
    steps = []
    with get_usage_metadata_callback() as callback:
        for state in app.stream(
            {"messages": [HumanMessage(content=user_msg)], "next": ""},
            stream_mode="values",
            config={"recursion_limit": 12},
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
    print(run("What is 2^10 and what are transformer neural networks?"))
