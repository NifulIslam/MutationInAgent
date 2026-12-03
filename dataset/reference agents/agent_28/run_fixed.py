from dotenv import load_dotenv
from langchain_community.tools import TavilySearchResults
from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import MessagesState, StateGraph, END, START
from langgraph.prebuilt import ToolNode, tools_condition

load_dotenv(".env")

llm = ChatOpenAI(model_name="gpt-4o")

def multiply(a: int, b: int) -> int:
    """
    Multiply a and b.
    Args:
        a: first int
        b: second int
    """
    return a * b

def add(a: int, b: int) -> int:
    """Adds a and b.

    Args:
        a: first int
        b: second int
    """
    return a + b

def divide(a: int, b: int) -> float:
    """Divide a and b.

    Args:
        a: first int
        b: second int
    """
    return a / b

tavily = TavilySearchResults()
tools = [multiply, add, divide, tavily]
tool_node = ToolNode(tools=tools)
llm_with_tools = llm.bind_tools(tools)
sys_msg = SystemMessage(content="You are my helpful assistant and your task is using search and performing arithmetic on a set of inputs.")

def reasoner(state: MessagesState):
    return {"messages": [llm_with_tools.invoke([sys_msg] + state["messages"])]}

builder = StateGraph(MessagesState)
builder.add_node("reasoner", reasoner)
builder.add_node("tools", tool_node)
builder.add_edge(START, "reasoner")
builder.add_conditional_edges(
    "reasoner",
    tools_condition,
)
builder.add_edge("tools", "reasoner")
react_graph = builder.compile()

def run(user_msg):
    steps = []
    with get_usage_metadata_callback() as callback:
        for state in react_graph.stream(
            {"messages": [HumanMessage(content=user_msg)]},
            stream_mode="values",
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
    print(run("What is 4 times 19?"))
