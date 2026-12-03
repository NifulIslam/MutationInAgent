from typing import List, Literal, TypedDict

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
    Document(page_content="Agent memory types include sensory memory, short-term conversation memory, and long-term memory stored outside the context window."),
    Document(page_content="Prompt engineering covers zero-shot, few-shot, chain-of-thought, and self-consistency."),
]
retriever = InMemoryVectorStore.from_documents(docs, OpenAIEmbeddings()).as_retriever(search_type = "mmr")

class RouteQuery(BaseModel):
    datasource: Literal["vectorstore", "web_search"] = Field(
        description="vectorstore for questions about agents, prompts, or LLMs; web_search otherwise"
    )

class GradeDocuments(BaseModel):
    binary_score: str = Field(description="'yes' or 'no'")

class GradeHallucinations(BaseModel):
    binary_score: str = Field(description="'yes' if grounded, else 'no'")

class GradeAnswer(BaseModel):
    binary_score: str = Field(description="'yes' if the answer addresses the question")

question_router = (
    ChatPromptTemplate.from_template(
        "Route the question. Use vectorstore for agents, prompts, or LLMs. Use web_search otherwise.\nQuestion: {question}"
    )
    | llm.with_structured_output(RouteQuery)
)
retrieval_grader = (
    ChatPromptTemplate.from_template(
        "Is this document relevant to the question? Document: {document}\nQuestion: {question}"
    )
    | llm.with_structured_output(GradeDocuments)
)
hallucination_grader = (
    ChatPromptTemplate.from_template(
        "Is the answer grounded in the facts?\nFacts: {documents}\nAnswer: {generation}"
    )
    | llm.with_structured_output(GradeHallucinations)
)
answer_grader = (
    ChatPromptTemplate.from_template(
        "Does the answer address the question?\nQuestion: {question}\nAnswer: {generation}"
    )
    | llm.with_structured_output(GradeAnswer)
)
rag_chain = ChatPromptTemplate.from_template(
    "Answer using the context in at most three sentences.\nQuestion: {question}\nContext: {context}\nAnswer:"
) | llm
question_rewriter = ChatPromptTemplate.from_template(
    "Rewrite this question as a better search query. Return only the question.\n{question}"
) | llm

class GraphState(TypedDict):
    question: str
    generation: str
    documents: List

def _text(documents):
    if hasattr(documents, "page_content"):
        return documents.page_content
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
    for doc in state["documents"]:
        score = retrieval_grader.invoke(
            {"question": state["question"], "document": doc.page_content}
        )
        if score.binary_score == "yes":
            filtered.append(doc)
    return {"documents": filtered, "question": state["question"]}

def transform_query(state):
    better = question_rewriter.invoke({"question": state["question"]})
    return {"documents": state["documents"], "question": better.content}

def web_search(state):
    """Local stand-in for the notebook's Tavily web-search node."""
    snippet = (
        f"Web result for '{state['question']}': public pages describe the topic "
        "at a high level and point to primary sources."
    )
    return {"documents": Document(page_content=snippet), "question": state["question"]}

def route_question(state):
    source = question_router.invoke({"question": state["question"]})
    if source.datasource == "web_search":
        return "web_search"
    return "vectorstore"

def decide_to_generate(state):
    if not state["documents"]:
        return "transform_query"
    return "generate"

def grade_generation_v_documents_and_question(state):
    grounded = hallucination_grader.invoke(
        {"documents": _text(state["documents"]), "generation": state["generation"]}
    )
    if grounded.binary_score != "yes":
        return "not supported"
    answered = answer_grader.invoke(
        {"question": state["question"], "generation": state["generation"]}
    )
    if answered.binary_score == "yes":
        return "useful"
    return "not useful"

workflow = StateGraph(GraphState)
workflow.add_node("web_search", web_search)
workflow.add_node("retrieve", retrieve)
workflow.add_node("grade_documents", grade_documents)
workflow.add_node("generate", generate)
workflow.add_node("transform_query", transform_query)
workflow.add_conditional_edges(
    START,
    route_question,
    {"web_search": "web_search", "vectorstore": "retrieve"},
)
workflow.add_edge("web_search", "generate")
workflow.add_edge("retrieve", "grade_documents")
workflow.add_conditional_edges(
    "grade_documents",
    decide_to_generate,
    {"transform_query": "transform_query", "generate": "generate"},
)
workflow.add_edge("transform_query", "retrieve")
workflow.add_conditional_edges(
    "generate",
    grade_generation_v_documents_and_question,
    {"not supported": "generate", "useful": END, "not useful": "transform_query"},
)
app = workflow.compile()

def run(user_msg):
    steps = []
    with get_usage_metadata_callback() as callback:
        for state in app.stream(
            {"question": user_msg, "generation": "", "documents": []},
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
