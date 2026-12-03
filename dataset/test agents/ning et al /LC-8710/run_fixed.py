import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).with_name(".env"))
EXAMPLE_INPUT = "Where is Aster Research based?"


from langchain_openai import ChatOpenAI
from langchain.chains import LLMChain
from langchain.memory import ConversationKGMemory
from langchain_core.prompts import PromptTemplate


def build_chain():
    llm = ChatOpenAI(model="gpt-4o", temperature=0)
    memory = ConversationKGMemory(llm=llm, input_key="adjective")
    prompt = PromptTemplate(template="Tell me a {adjective} joke about {subject}.",
        input_variables=["adjective", "subject"])
    return LLMChain(prompt=prompt, llm=llm, memory=memory)


def run_code(input_text: str) -> str:
    chain = build_chain()
    return chain.predict(adjective="sad", subject=input_text)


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
