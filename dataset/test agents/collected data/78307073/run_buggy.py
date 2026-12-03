from pathlib import Path
from dotenv import load_dotenv
import os

load_dotenv(Path(__file__).parent / ".env")

import json
from langchain import hub
from langchain.agents import load_tools, create_structured_chat_agent, create_react_agent, AgentExecutor
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

def _movie_task(input_text):
    if isinstance(input_text, str):
        try:
            task = json.loads(input_text)
        except json.JSONDecodeError:
            return {}, input_text
    else:
        task = dict(input_text)
    year, name = task["year"], task["name"]
    question = f"How many movies did the director of the {year} movie {name} direct before they made {name}?"
    return {"year": year, "name": name}, question

EXAMPLE_INPUT = '{"year": "1991", "name": "thelma and louise"}'

def run_code(input_text):
    task, question = _movie_task(input_text)
    from langchain_openai import ChatOpenAI
    from langchain_core.prompts import ChatPromptTemplate
    from langchain.agents import (
      load_tools, create_structured_chat_agent, AgentExecutor
    )
    # used llm got depricated. chaged for both buggy and fixed code. issue not in the llm.
    model = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o"), temperature=0)
    tools = load_tools(["wikipedia"])
    import wikipedia.wikipedia as wikipedia_backend
    wikipedia_backend.API_URL = wikipedia_backend.API_URL.replace("http://", "https://")
    wikipedia_backend.USER_AGENT = "mutation-testing/1.0-dev" #needs a user. name anything
    prompt = ChatPromptTemplate.from_template(
      """
  You are a research assistant, and your job is to retrieve information about
  movies and movie directors.
  
  Use the following tool: {tools}
  
  Use the following format:

  Question: the input question you must answer
  Thought: you should always think about what to do
  Action: the action to take, should be one of [{tool_names}]
  Action Input: the input to the action
  Observation: the result of the action
  ... (this Thought/Action/Action Input/Observation can repeat N times)
  Thought: I now know the final answer
  Final Answer: the final answer to the original input question. You only
  need to give the number, no other information or explanation is necessary.

  Begin!

  Question: {input}
  Thought: {agent_scratchpad}
  """
    )
    agent = create_structured_chat_agent(model, tools, prompt)
    agent_executor = AgentExecutor(agent=agent, tools=tools)
    return agent_executor.invoke({"input": question})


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
