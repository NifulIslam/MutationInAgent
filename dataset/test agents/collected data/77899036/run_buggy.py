from pathlib import Path
from dotenv import load_dotenv
import os

load_dotenv(Path(__file__).parent / ".env")

from langchain.agents import AgentType, Tool, initialize_agent
from langchain.memory import ConversationBufferMemory
from langchain.chat_models import ChatOpenAI
from langchain.chains import LLMMathChain
from langchain.utilities import GoogleSerperAPIWrapper

from openpyxl import load_workbook
from pypdf import PdfReader
try:
    from langchain_core.documents import Document
except ImportError:
    from langchain.schema import Document
from langchain.embeddings import OpenAIEmbeddings
try:
    from langchain_community.vectorstores import FAISS
except ImportError:
    from langchain.vectorstores import FAISS

def _build_context():
    root = Path(__file__).parent
    pages = [Document(page_content=page.extract_text(), metadata={"source": "company_policy.pdf", "page": i + 1}) for i, page in enumerate(PdfReader(root / "company_policy.pdf").pages)]
    workbook = load_workbook(root / "project_limits.xlsx", read_only=True, data_only=True)
    sheet = workbook["Project limits"]
    rows = list(sheet.values)
    headers = rows[0]
    records = [Document(page_content="; ".join(f"{k}: {v}" for k, v in zip(headers, row)), metadata={"source": "project_limits.xlsx"}) for row in rows[1:]]
    workbook.close()
    embedding = OpenAIEmbeddings()
    pdf_store = FAISS.from_documents(pages, embedding)
    excel_store = FAISS.from_documents(records, embedding)
    pdf_retriever = pdf_store.as_retriever(search_kwargs={"k": 1})
    excel_retriever = excel_store.as_retriever(search_kwargs={"k": 2})
    def _docs(retriever, query):
        if hasattr(retriever, "invoke"):
            return retriever.invoke(query)
        return retriever.get_relevant_documents(query)
    def search_pdf(query: str) -> str:
        return "\n\n".join(doc.page_content for doc in _docs(pdf_retriever, query))
    def search_excel(query: str) -> str:
        return "\n\n".join(doc.page_content for doc in _docs(excel_retriever, query))
    pdf_tool = Tool(name="pdf_tool_1", func=search_pdf, description="Search the employee policy PDF for leave, onboarding and policy year.")
    excel_tool = Tool(name="excel_tool", func=search_excel, description="Search the project-limits Excel workbook for experiment credits and owners.")
    return {"pdf_tool_1": pdf_tool, "excel_tool": excel_tool, "llm": ChatOpenAI(model_name=os.getenv("OPENAI_MODEL", "gpt-4o"), temperature=0), "system_message": "You answer questions about the supplied organization documents."}

EXAMPLE_INPUT = "According to the policy PDF, how many annual paid leave days do employees receive?"

def run_code(input_text):
    context = _build_context()
    pdf_tool_1 = context["pdf_tool_1"]
    excel_tool = context["excel_tool"]
    llm = context["llm"]
    system_message = context["system_message"]
    
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
    
    agent_chain = initialize_agent(
        [pdf_tool_1, pdf_tool_1, excel_tool],
        llm,
        agent=AgentType.CONVERSATIONAL_REACT_DESCRIPTION,
        verbose=True,
        memory=memory,
        handle_parsing_errors=True,
        return_intermediate_steps=False,
        max_iterations=5,
        agent_kwargs={
            "system_message": system_message
        }
    )
    
    
    payload = {"input": input_text}
    if hasattr(agent_chain, "invoke"):
        return agent_chain.invoke(payload)
    return agent_chain.run(input_text)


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
