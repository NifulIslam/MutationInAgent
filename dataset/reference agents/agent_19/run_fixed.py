from dotenv import load_dotenv
from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import MessagesState, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

load_dotenv(".env")

@tool
def find_sum(x: int, y: int) -> int:
    """Add two numbers and return their sum. Use for any addition question."""
    return x + y

@tool
def find_product(x: int, y: int) -> int:
    """Multiply two numbers and return their product. Use for any multiplication question."""
    return x * y

tools = [find_sum, find_product]
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
llm_with_tools = llm.bind_tools(tools)
system_prompt = SystemMessage(content="""You are a Math genius who can solve math problems.
Solve the problems provided by the user by using ONLY the tools available.
Do NOT solve the problem yourself — always call the appropriate tool.""")

def agent_node(state: MessagesState) -> dict:
    messages = [system_prompt] + state["messages"]
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}

graph = StateGraph(MessagesState)
graph.add_node("agent", agent_node)
graph.add_node("tools", ToolNode(tools))
graph.add_edge(START, "agent")
graph.add_conditional_edges("agent", tools_condition)
graph.add_edge("tools", "agent")
app = graph.compile()

def run(user_msg):
    steps = []
    with get_usage_metadata_callback() as callback:
        for state in app.stream(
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
    print(run("what is the sum of 2 and 3?"))
