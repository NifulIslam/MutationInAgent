from pathlib import Path
from dotenv import load_dotenv
import os

load_dotenv(Path(__file__).parent / ".env")

from langchain.chat_models import ChatOpenAI
from langchain.agents import load_tools, initialize_agent, AgentType
from langchain.memory import ConversationBufferMemory

EXAMPLE_INPUT = 'What is the height of the empire state building?'

def run_code(input_text):
    llm = ChatOpenAI(model_name=os.getenv("OPENAI_MODEL", "gpt-4o"),
                     temperature=0)
    
    tool_names = ["llm-math", "wikipedia"]
    # if don't have wolfram alpha app id, don't add the tool to the list of tools to load.
    # the fault is not in the tools. so it is not an issue to skip one tool. applied the same for both buggy and fixed files
    if os.getenv("WOLFRAM_ALPHA_APPID"):
        tool_names.append("wolfram-alpha")
    tools = load_tools(tool_names, llm=llm)
    import wikipedia.wikipedia as wikipedia_backend
    # some wikipedia pages redirect to http, which is blocked by the agent's security policy.
    wikipedia_backend.API_URL = wikipedia_backend.API_URL.replace("http://", "https://")
    wikipedia_backend.USER_AGENT = "mutation-testing/1.0-dev" #needs a user. name anything
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True) # return message was missing in the original code snippet. but it is an additional argument without which the original fix won't work.
    
    agent_test = initialize_agent(
        tools=tools, 
        llm=llm, 
        agent=AgentType.CHAT_ZERO_SHOT_REACT_DESCRIPTION, 
        handle_parsing_errors=True,
        memory=memory, 
        verbose=True
    )
    
    first = agent_test.run(input_text)
    second = agent_test.run("What was the last question I asked?")
    return {"answer": first, "follow_up": second, "memory": memory.load_memory_variables({})}


def run(input_text):
    import json
    try:
        value = run_code(input_text)
    except Exception as exc:
        import traceback
        # An observed failure is not an AI answer or a passing test.
        human = {"type": "human", "content": input_text}
        return [[human], [human, {"type": "error", "status": "application_error",
            "content": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}]]
    answer = value.get("output", value) if isinstance(value, dict) else value
    content = answer if isinstance(answer, str) else json.dumps(answer, default=str, ensure_ascii=False)
    return [
        [{"type": "human", "content": input_text}],
        [{"type": "human", "content": input_text}, {"type": "ai", "content": content, "tool_calls": []}],
    ]


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("input_text", nargs="?", default=EXAMPLE_INPUT)
    args = parser.parse_args()
    if args.input_text is None:
        parser.error("supply the real task input; the question does not provide one")
    print(run(args.input_text))


if __name__ == "__main__":
    main()
