from dotenv import load_dotenv
from langchain.agents import AgentExecutor, Tool, create_self_ask_with_search_agent
from langchain.agents.self_ask_with_search.prompt import PROMPT
from langchain_core.callbacks import get_usage_metadata_callback
from langchain_openai import ChatOpenAI

load_dotenv(".env")

def intermediate_answer(question: str) -> str:
    """Answer one follow-up question from a small local note."""
    text = question.lower()
    notes = [
        ("mary ball", "The mother of George Washington was Mary Ball Washington."),
        ("joseph ball", "The father of Mary Ball Washington was Joseph Ball."),
        ("george washington", "The mother of George Washington was Mary Ball Washington."),
        ("craig newmark", "Craig Newmark was born on December 6, 1952."),
        ("craigslist", "Craigslist was founded by Craig Newmark."),
        ("muhammad ali", "Muhammad Ali was 74 years old when he died."),
        ("alan turing", "Alan Turing was 41 years old when he died."),
        ("spielberg", "Steven Spielberg is from the United States."),
        ("jaws", "The director of Jaws is Steven Spielberg."),
        ("casino royale", "The director of Casino Royale is Martin Campbell."),
        ("martin campbell", "Martin Campbell is from New Zealand."),
    ]
    for key, note in notes:
        if key in text:
            return note
    return f"No stored note answers this follow-up: {question}"

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
tools = [
    Tool(
        name="Intermediate Answer",
        func=intermediate_answer,
        description="useful when any follow-up question is asked",
    )
]
search_agent = create_self_ask_with_search_agent(llm, tools, PROMPT)
agent_executor = AgentExecutor(
    agent=search_agent,
    tools=tools,
    verbose=False,
    return_intermediate_steps=True,
    handle_parsing_errors=False,
    max_iterations=6,
)

def run(user_msg):
    with get_usage_metadata_callback() as callback:
        result = agent_executor.invoke({"input": user_msg})
    steps = []
    for action, observation in result.get("intermediate_steps", []):
        steps.append(
            {
                "tool": getattr(action, "tool", ""),
                "tool_input": getattr(action, "tool_input", ""),
                "observation": observation,
            }
        )
    steps.append({"output": result.get("output")})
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
    print(run("Who was the maternal grandfather of George Washington?"))
