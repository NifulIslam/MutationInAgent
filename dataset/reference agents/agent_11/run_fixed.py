from dotenv import load_dotenv
from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, MessagesState, START, END

load_dotenv(".env")

llm = ChatOpenAI(model="gpt-4o-mini", temperature=1.0)

def chatbot_node(state: MessagesState) -> dict:
    system_msg = SystemMessage(content="""
    You are a helpful research assistant for a PhD student.
    Be concise, precise, and always cite when you're uncertain.
    """)
    all_messages = [system_msg] + state["messages"]
    response = llm.invoke(all_messages)
    return {"messages": [response]}

graph = StateGraph(MessagesState)
graph.add_node("chatbot", chatbot_node)
graph.add_edge(START, "chatbot")
graph.add_edge("chatbot", END)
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
    print(run("What is a transformer model?"))
