from pathlib import Path
from dotenv import load_dotenv
import os

load_dotenv(Path(__file__).parent / ".env")

from langchain.chat_models import ChatOpenAI
from langchain import hub
from langchain.agents import create_structured_chat_agent, AgentExecutor
from langchain.tools.retriever import create_retriever_tool

import csv, html, re
from langchain.embeddings import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

def _build_context():
    source = Path(__file__).resolve().parents[3] / "qA.csv"
    with source.open(newline="", encoding="utf-8") as stream:
        texts = [r["QuestionId"] + " " + r["Title"] + "\n" + html.unescape(re.sub(r"<[^>]+>", "", r["QuestionBody"])) for r in csv.DictReader(stream)]
    store = FAISS.from_texts(texts, OpenAIEmbeddings())
    # The post omits its baseline tools. An empty baseline is an explicit controlled
    # reproduction assumption, not a claim about the missing original project.
    return {"vector_store": store, "k": len(texts), "tools": [], "chat_history": []}

EXAMPLE_INPUT = "Search the supplied documents: what exact local model path and temperature are reported in the Llama 2 with Langchain tools question?"

def run_code(input_text):
    context = _build_context()
    vector_store = context["vector_store"]
    k = context["k"]
    tools = list(context["tools"])
    chat_history = list(context["chat_history"])
    question = input_text
    llm = ChatOpenAI(temperature=0.1, model_name=os.getenv("OPENAI_MODEL", "gpt-4o"))
    retriever = vector_store.as_retriever(search_type='similarity', search_kwargs={'k': k})
    
    
    retriever_tool = create_retriever_tool(
        retriever,
        "retriever_name",
        "A detailed description of the retriever and when the agent should use it.",
    )
    
    tools = [retriever_tool]
    
    prompt = hub.pull("hwchase17/structured-chat-agent")
    agent = create_structured_chat_agent(llm, tools, prompt)
    agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True, handle_parsing_errors=True)
    result = agent_executor.invoke(
        {
            "input": question,
            "chat_history": chat_history
        }
    )
    
    return result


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
