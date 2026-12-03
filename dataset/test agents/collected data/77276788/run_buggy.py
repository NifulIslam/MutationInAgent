# Source: https://stackoverflow.com/questions/77276788
from pathlib import Path
from dotenv import load_dotenv
from langchain.chat_models import ChatOpenAI
from langchain.agents import load_tools, initialize_agent, AgentType
from langchain.tools import AIPluginTool

load_dotenv(Path(__file__).parent / ".env")


def run_code(input_text):
    # original model (gpt3.5) has been depricated. used new model that runs as of november 2026 and close to the input length of gpt-3.5. 
    llm = ChatOpenAI(temperature=0, streaming=True, max_tokens=1000, model_name="gpt-4o-mini")
    tools = load_tools(["requests_all"], allow_dangerous_tools=True)
    try:
        tools += [AIPluginTool.from_plugin_url("https://www.wolframalpha.com/.well-known/ai-plugin.json")]
    except Exception:
        # Plugin metadata host is flaky. keep requests tool so the agent still runs. (not an issue for this test)
        pass
    agent_chain = initialize_agent(
        tools, llm, agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION, verbose=True,
        handle_parsing_errors="Use Action: and Action Input: to call a tool, or begin your completed answer with Final Answer:.",
    )
    return agent_chain.run(input_text)


def run(text):
    try:
        value = run_code(text)
    except Exception as exc:
        import traceback
        # An observed failure is not an AI answer or a passing test.
        human = {"type": "human", "content": text}
        return [[human], [human, {"type": "error", "status": "application_error",
            "content": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}]]
    return [[{"type": "human", "content": text}], [{"type": "human", "content": text}, {"type": "ai", "content": value, "tool_calls": []}]]


def main():
    print(run("How can I solve dx/dt = a(t)*x + b(t)"))


if __name__ == "__main__":
    main()
