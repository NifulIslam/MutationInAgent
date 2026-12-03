import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).with_name(".env"))
EXAMPLE_INPUT = "Where is Aster Research based?"


from langchain_openai import ChatOpenAI
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain_core.prompts import PromptTemplate
from langchain_community.retrievers import TFIDFRetriever


def build_chain():
    memory = ConversationBufferMemory(memory_key="chat_history", input_key="question",
        output_key="answer", return_messages=True)
    template = """Answer from the context and conversation history.
Context: {context}
History: {chat_history}
Question: {question}
Answer:"""
    prompt = PromptTemplate(input_variables=["context", "question", "chat_history"], template=template)
    paragraphs = Path(__file__).with_name("facts.txt").read_text().split("\n\n")
    retriever = TFIDFRetriever.from_texts(paragraphs, k=2)
    return ConversationalRetrievalChain.from_llm(
        llm=ChatOpenAI(model="gpt-4o", temperature=0), chain_type="stuff", retriever=retriever,
        combine_docs_chain_kwargs={"prompt": prompt}, memory=memory, return_source_documents=True)


def run_code(input_text: str) -> str:
    chain = build_chain()
    return chain.invoke({"question": input_text})["answer"]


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
