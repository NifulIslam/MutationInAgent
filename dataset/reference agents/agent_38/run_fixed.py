from operator import add
from typing import Annotated, List, TypedDict

from dotenv import load_dotenv
from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

load_dotenv(".env")

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)

class ResearchState(TypedDict):
    research_question: str
    subtasks: Annotated[List[str], add]
    literature_findings: Annotated[List[str], add]
    analysis: str
    final_report: str
    current_step: str

@tool
def search_arxiv(query: str) -> str:
    """Search ArXiv for recent papers on a topic."""
    mock_responses = {
        "large language model": (
            "1. GPT-4 Technical Report (OpenAI, 2023). "
            "2. Llama 2 (Touvron et al., 2023). "
            "3. Mistral 7B (Jiang et al., 2023)."
        ),
        "hallucination": (
            "1. TruthfulQA (Lin et al., 2022). "
            "2. Self-RAG (Asai et al., 2023). "
            "3. Chain-of-Verification (Dhuliawala et al., 2023)."
        ),
    }
    for keyword, result in mock_responses.items():
        if keyword in query.lower():
            return result
    return f"Found limited results for '{query}'."

def planner_agent(state: ResearchState) -> dict:
    prompt = f"""You are a research planner. Break this research question into 3-4 specific subtasks:

    Research Question: {state['research_question']}

    Return ONLY a numbered list of subtasks. Each subtask should be a specific question to investigate.
    """
    response = llm.invoke([HumanMessage(content=prompt)])
    lines = response.content.strip().split("\n")
    subtasks = [line.strip() for line in lines if line.strip() and line.strip()[0].isdigit()]
    if not subtasks:
        subtasks = ["1. What are the current methods?", "2. What are the open challenges?"]
    return {"subtasks": subtasks, "current_step": "planning_complete"}

def search_agent(state: ResearchState) -> dict:
    all_findings = []
    search_llm = llm.bind_tools([search_arxiv])
    for subtask in state["subtasks"]:
        response = search_llm.invoke(
            [HumanMessage(content=f"Search for information about: {subtask}\nUse the search_arxiv tool.")]
        )
        if getattr(response, "tool_calls", None):
            search_result = search_arxiv.invoke(response.tool_calls[0]["args"])
            synthesis = llm.invoke(
                [HumanMessage(content=f"Subtask: {subtask}\nSearch results: {search_result}\nSummarize in 2-3 sentences.")]
            )
            finding = f"Subtask: {subtask}\nFindings: {synthesis.content}"
        else:
            finding = f"Subtask: {subtask}\nFindings: {response.content}"
        all_findings.append(finding)
    return {"literature_findings": all_findings, "current_step": "search_complete"}

def analysis_agent(state: ResearchState) -> dict:
    findings_text = "\n\n".join(state["literature_findings"])
    response = llm.invoke(
        [HumanMessage(content=(
            f"Synthesize these findings for: {state['research_question']}\n\n{findings_text}\n"
            "Provide a short synthesis and the research gaps."
        ))]
    )
    return {"analysis": response.content, "current_step": "analysis_complete"}

def writer_agent(state: ResearchState) -> dict:
    response = llm.invoke(
        [HumanMessage(content=(
            f"Write a short research summary for: {state['research_question']}\n\n"
            f"Analysis: {state['analysis']}\n"
            "Use sections Overview, Key Findings, Research Gaps, and Recommended Next Steps."
        ))]
    )
    return {"final_report": response.content, "current_step": "report_complete"}

graph = StateGraph(ResearchState)
graph.add_node("planner", planner_agent)
graph.add_node("searcher", search_agent)
graph.add_node("analyzer", analysis_agent)
graph.add_node("writer", writer_agent)
graph.add_edge(START, "planner")
graph.add_edge("planner", "searcher")
graph.add_edge("searcher", "analyzer")
graph.add_edge("analyzer", "writer")
graph.add_edge("writer", END)
app = graph.compile()

def run(user_msg):
    steps = []
    initial = {
        "research_question": user_msg,
        "subtasks": [],
        "literature_findings": [],
        "analysis": "",
        "final_report": "",
        "current_step": "starting",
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
    print(run("What are the current approaches to reducing hallucinations in large language models?"))
