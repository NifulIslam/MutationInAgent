import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).with_name(".env"))
EXAMPLE_INPUT = "Where is Aster Research based?"


from langchain_openai import OpenAI, ChatOpenAI
from langchain.chains.question_answering import load_qa_chain
from langchain_core.documents import Document


def build_llm():
    return ChatOpenAI(model_name="gpt-4o", temperature=0, max_tokens=256)


def run_code(input_text: str) -> str:
    llm = build_llm()
    documents = [Document(page_content=Path(__file__).with_name("facts.txt").read_text())]
    chain = load_qa_chain(llm, chain_type="stuff")
    return chain.invoke({"input_documents": documents, "question": input_text})["output_text"]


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
