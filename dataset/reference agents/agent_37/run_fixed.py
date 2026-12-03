import re
from typing import TypedDict

from dotenv import load_dotenv
from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph

load_dotenv(".env")

class State(TypedDict):
    essay: str
    relevance_score: float
    grammar_score: float
    structure_score: float
    depth_score: float
    final_score: float

llm = ChatOpenAI(model="gpt-4o-mini")

def extract_score(content: str) -> float:
    match = re.search(r"Score:\s*(\d+(\.\d+)?)", content)
    if match:
        return float(match.group(1))
    raise ValueError(f"Could not extract score from: {content}")

def _score(template: str, essay: str) -> float:
    result = llm.invoke(ChatPromptTemplate.from_template(template).format(essay=essay))
    try:
        return extract_score(result.content)
    except ValueError:
        return 0.0

def check_relevance(state: State) -> State:
    state["relevance_score"] = _score(
        "Analyze the relevance of the following essay to the given topic. "
        "Provide a relevance score between 0 and 1. "
        "Your response should start with 'Score: ' followed by the numeric score, "
        "then provide your explanation.\n\nEssay: {essay}",
        state["essay"],
    )
    return state

def check_grammar(state: State) -> State:
    state["grammar_score"] = _score(
        "Analyze the grammar and language usage in the following essay. "
        "Provide a grammar score between 0 and 1. "
        "Your response should start with 'Score: ' followed by the numeric score, "
        "then provide your explanation.\n\nEssay: {essay}",
        state["essay"],
    )
    return state

def analyze_structure(state: State) -> State:
    state["structure_score"] = _score(
        "Analyze the structure of the following essay. "
        "Provide a structure score between 0 and 1. "
        "Your response should start with 'Score: ' followed by the numeric score, "
        "then provide your explanation.\n\nEssay: {essay}",
        state["essay"],
    )
    return state

def evaluate_depth(state: State) -> State:
    state["depth_score"] = _score(
        "Evaluate the depth of analysis in the following essay. "
        "Provide a depth score between 0 and 1. "
        "Your response should start with 'Score: ' followed by the numeric score, "
        "then provide your explanation.\n\nEssay: {essay}",
        state["essay"],
    )
    return state

def calculate_final_score(state: State) -> State:
    state["final_score"] = (
        state["relevance_score"] * 0.3
        + state["grammar_score"] * 0.2
        + state["structure_score"] * 0.2
        + state["depth_score"] * 0.3
    )
    return state

workflow = StateGraph(State)
workflow.add_node("check_relevance", check_relevance)
workflow.add_node("check_grammar", check_grammar)
workflow.add_node("analyze_structure", analyze_structure)
workflow.add_node("evaluate_depth", evaluate_depth)
workflow.add_node("calculate_final_score", calculate_final_score)
workflow.add_conditional_edges(
    "check_relevance",
    lambda x: "check_grammar" if x["relevance_score"] > 0.5 else "calculate_final_score",
)
workflow.add_conditional_edges(
    "check_grammar",
    lambda x: "analyze_structure" if x["grammar_score"] > 0.6 else "calculate_final_score",
)
workflow.add_conditional_edges(
    "analyze_structure",
    lambda x: "evaluate_depth" if x["structure_score"] > 0.7 else "calculate_final_score",
)
workflow.add_conditional_edges("evaluate_depth", lambda x: "calculate_final_score")
workflow.set_entry_point("check_relevance")
workflow.add_edge("calculate_final_score", END)
app = workflow.compile()

def run(user_msg):
    steps = []
    initial = {
        "essay": user_msg,
        "relevance_score": 0.0,
        "grammar_score": 0.0,
        "structure_score": 0.0,
        "depth_score": 0.0,
        "final_score": 0.0,
    }
    with get_usage_metadata_callback() as callback:
        for state in app.stream(initial, stream_mode="values"):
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
    print(run("Artificial intelligence changes healthcare, finance, and transportation, and it also raises privacy questions."))
