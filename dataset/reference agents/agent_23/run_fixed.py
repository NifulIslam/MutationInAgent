from dotenv import load_dotenv
from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field

load_dotenv(".env")

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

@tool
def get_city_details(prompt: str) -> str:
    """Look up state, capital, and country details for a city or country."""
    notes = {
        "paris": "Paris is the capital of France. It is in the Ile-de-France region. The country capital is Paris.",
        "france": "Paris is the capital of France. France is in Europe. The country capital is Paris.",
        "delhi": "Delhi is a union territory of India. New Delhi is the capital of Delhi and of India.",
        "india": "New Delhi is the capital of India. Delhi is the territory that contains New Delhi.",
        "tokyo": "Tokyo is the capital of Japan. Tokyo is both the prefecture and the country capital.",
        "japan": "Tokyo is the capital of Japan.",
    }
    text = prompt.lower()
    hits = [note for key, note in notes.items() if key in text]
    if hits:
        return " ".join(hits)
    return "No stored note for that place. Say which city or country you mean."

tools = [get_city_details]
model_with_tools = llm.bind_tools(tools)

class CityDetails(BaseModel):
    """Respond to the user with this."""

    state_name: str = Field(description="State name of the city")
    state_capital: str = Field(description="State capital of the city")
    country_name: str = Field(description="Country name of the city")
    country_capital: str = Field(description="Country capital of the city")

class AgentState(MessagesState):
    final_response: CityDetails

model_with_structured_output = llm.with_structured_output(CityDetails)

def call_model(state: AgentState):
    response = model_with_tools.invoke(state["messages"])
    return {"messages": [response]}

def should_continue(state: AgentState):
    last_message = state["messages"][-1]
    if not last_message.tool_calls:
        return "respond"
    return "continue"

def respond(state: AgentState):
    response = model_with_structured_output.invoke(
        [HumanMessage(content=state["messages"][-1].content)]
    )
    return {"final_response": response}

workflow = StateGraph(AgentState)
workflow.add_node("llm", call_model)
workflow.add_node("tools", ToolNode(tools))
workflow.add_node("respond", respond)
workflow.set_entry_point("llm")
workflow.add_conditional_edges(
    "llm",
    should_continue,
    {"continue": "tools", "respond": "respond"},
)
workflow.add_edge("tools", "llm")
workflow.add_edge("respond", END)
graph = workflow.compile()

def run(user_msg):
    steps = []
    with get_usage_metadata_callback() as callback:
        for state in graph.stream(
            {"messages": [HumanMessage(content=user_msg)]},
            stream_mode="values",
            config={"recursion_limit": 8},
        ):
            visible = dict(state)
            final = visible.get("final_response")
            if hasattr(final, "model_dump"):
                visible["final_response"] = final.model_dump()
            steps.append(visible)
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
    print(run("Tell me about the city details for Paris."))
