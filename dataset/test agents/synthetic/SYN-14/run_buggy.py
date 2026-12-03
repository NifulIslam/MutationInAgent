from langchain.agents import create_openai_functions_agent
from dotenv import load_dotenv
from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

load_dotenv(".env")

@tool
def find_sum(x: int, y: int) -> int:
    """Add two numbers. Use for any addition."""
    return x + y

@tool
def find_product(x: int, y: int) -> int:
    """Multiply two numbers. Use for any multiplication."""
    return x * y

tools = [find_sum, find_product]
model = ChatOpenAI(model="gpt-4o-mini", temperature=0)
system_prompt = SystemMessage(content="""You are a Math genius. Solve problems using
ONLY the tools available. Do NOT compute in your head — always call the tool.""")
agent = create_openai_functions_agent(model, tools=tools, prompt=system_prompt, debug=True)

def run(user_msg):
    steps = []
    with get_usage_metadata_callback() as callback:
        for state in agent.stream(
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
