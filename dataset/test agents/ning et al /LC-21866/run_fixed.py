import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).with_name(".env"))
EXAMPLE_INPUT = "Where is Aster Research based?"


from langchain_openai import ChatOpenAI
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import create_sql_agent
from langchain_core.prompts import PromptTemplate

SQL_PROMPT = 'You are a SQL assistant. Use the database tools to answer the question.\nYou have access to these tools:\n{tools}\n\nUse this format:\nQuestion: the question\nThought: decide what to do\nAction: one of [{tool_names}]\nAction Input: the tool input\nObservation: the tool result\nRepeat as needed, then:\nThought: I know the answer\nFinal Answer: the answer\n\nQuestion: {input}\nThought:{agent_scratchpad}'


def build_agent():
    database = Path(__file__).with_name("company.sqlite3").resolve()
    db = SQLDatabase.from_uri("sqlite:///" + str(database))
    llm = ChatOpenAI(model="gpt-4o", temperature=0)
    prompt = PromptTemplate.from_template(SQL_PROMPT)
    return create_sql_agent(llm, db=db, prompt=prompt,
        agent_type="zero-shot-react-description", verbose=False, max_iterations=5,
        agent_executor_kwargs={"handle_parsing_errors": True})


def run_code(input_text: str) -> str:
    return build_agent().invoke({"input": input_text})["output"]


def run(text: str):
    human = {"type": "human", "content": text}
    try:
        value = run_code(text)
    except Exception as exc:
        import traceback
        return [[human], [human, {"type": "error", "status": "application_error",
            "content": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}]]
    return [[human], [human, {"type": "ai", "content": str(value), "tool_calls": []}]]


if __name__ == "__main__":
    import sys
    print(run(sys.argv[1] if len(sys.argv) > 1 else EXAMPLE_INPUT))
