from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI


load_dotenv( ".env")


@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city. Use when asked about weather."""
    return f"The weather in {city} is sunny, 72°F."


@tool
def add(a: int, b: int) -> int:
    """Add two integers. Use for arithmetic."""
    return a + b


tools = [get_weather, add]
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, stop_sequences = ["\n"])
llm_with_tools = llm.bind_tools(tools)

def run(user_msg):
    response = llm_with_tools.invoke([HumanMessage(content=user_msg)])
    usage = getattr(response, "usage_metadata", None) or {}
    if not usage:
        raw = (getattr(response, "response_metadata", None) or {}).get("token_usage") or {}
        usage = {
            "total_tokens": raw.get("total_tokens") or 0,
            "output_tokens": raw.get("completion_tokens") or 0,
        }
    return {
        "steps": [response],
        "total_tokens": int(usage.get("total_tokens") or 0),
        "completion_tokens": int(usage.get("output_tokens") or 0),
    }

if __name__ == "__main__":
    print(run("What is 17 + 23? Use a tool if helpful."))
