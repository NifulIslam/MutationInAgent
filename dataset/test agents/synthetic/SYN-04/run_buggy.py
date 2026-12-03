from typing import List, TypedDict

from dotenv import load_dotenv
from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

load_dotenv(".env")

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
docs = [
    Document(page_content="Agent memory types include sensory memory, short-term conversation memory, and long-term memory."),
    Document(page_content="Prompt engineering covers zero-shot, few-shot, and chain-of-thought."),
]
retriever = InMemoryVectorStore.from_documents(docs, OpenAIEmbeddings(model = "text-embedding-3")).as_retriever()

class GradeDocuments(BaseModel):
    binary_score: str = Field(description="'yes' or 'no'")

retrieval_grader = (
    ChatPromptTemplate.from_template(
        "Is this document relevant to the question? Document: {document}\nQuestion: {question}"
    )
    | llm.with_structured_output(GradeDocuments)
)
rag_chain = ChatPromptTemplate.from_template(
    "Answer using the context in at most three sentences.\nQuestion: {question}\nContext: {context}\nAnswer:"
) | llm
question_rewriter = ChatPromptTemplate.from_template(
    "Rewrite this question as a better web-search query. Return only the query.\n{question}"
) | llm

class GraphState(TypedDict):
    question: str
    generation: str
    web_search: str
    documents: List

def _text(documents):
    return "\n\n".join(getattr(doc, "page_content", str(doc)) for doc in documents or [])

def retrieve(state):
    return {"documents": retriever.invoke(state["question"]), "question": state["question"]}

def generate(state):
    generation = rag_chain.invoke(
        {"context": _text(state["documents"]), "question": state["question"]}
    )
    return {
        "documents": state["documents"],
        "question": state["question"],
        "generation": generation.content,
    }

def grade_documents(state):
    filtered = []
    web_search = "No"
    for doc in state["documents"]:
        score = retrieval_grader.invoke(
            {"question": state["question"], "document": doc.page_content}
        )
        if score.binary_score == "yes":
            filtered.append(doc)
        else:
            web_search = "Yes"
    return {"documents": filtered, "question": state["question"], "web_search": web_search}

def transform_query(state):
    better = question_rewriter.invoke({"question": state["question"]})
    return {"documents": state["documents"], "question": better.content}

def web_search(state):
    """Local stand-in for the notebook's Tavily search node."""
    snippet = Document(
        page_content=(
            f"Web result for '{state['question']}': corrective RAG falls back to web search "
            "when retrieved documents are graded irrelevant."
        )
    )
    documents = list(state["documents"])
    documents.append(snippet)
    return {"documents": documents, "question": state["question"]}

def decide_to_generate(state):
    if state["web_search"] == "Yes":
        return "transform_query"
    return "generate"

workflow = StateGraph(GraphState)
workflow.add_node("retrieve", retrieve)
workflow.add_node("grade_documents", grade_documents)
workflow.add_node("generate", generate)
workflow.add_node("transform_query", transform_query)
workflow.add_node("web_search_node", web_search)
workflow.add_edge(START, "retrieve")
workflow.add_edge("retrieve", "grade_documents")
workflow.add_conditional_edges(
    "grade_documents",
    decide_to_generate,
    {"transform_query": "transform_query", "generate": "generate"},
)
workflow.add_edge("transform_query", "web_search_node")
workflow.add_edge("web_search_node", "generate")
workflow.add_edge("generate", END)
app = workflow.compile()

def run(user_msg):
    steps = []
    with get_usage_metadata_callback() as callback:
        for state in app.stream(
            {"question": user_msg, "generation": "", "web_search": "No", "documents": []},
            stream_mode="values",
            config={"recursion_limit": 8},
        ):
            steps.append(state)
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
    print(run("What kinds of memory do LLM agents use?"))
