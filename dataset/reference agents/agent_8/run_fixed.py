from typing import TypedDict

from dotenv import load_dotenv
from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph

load_dotenv(".env")

llm = ChatOpenAI(model="gpt-4o-mini")

WORK_HISTORY = (
    "Built a compact battery sensor and preferred short numbered plans. "
    "Chose energy-efficient parts and designs that can be installed in small spaces."
)

class ApproachState(TypedDict):
    plan: str
    style: str
    task: str
    details: str
    history: str

def approach_analysis(approach: ApproachState) -> ApproachState:
    """Summarize the work style shown by prior projects."""
    approach["history"] = WORK_HISTORY
    prompt = ChatPromptTemplate.from_template(
        "Analyze the work style the following summary of work history portrays. "
        "Provide a brief summary of the preference in work style."
        "\n\nWork History: {history}"
    )
    style = llm.invoke(prompt.format(history=approach["history"]))
    approach["style"] = style.content
    return approach

def task_manifest(approach: ApproachState) -> ApproachState:
    """Collect task background. The notebook searches the web; this uses a local note."""
    approach["details"] = (
        f"Background for '{approach['task']}': define the requirement, pick a small "
        "energy-efficient design, prototype the core function, test it, and write the install steps."
    )
    return approach

def result_approach(approach: ApproachState) -> ApproachState:
    prompt = ChatPromptTemplate.from_template(
        "Give me a plan of steps to carry out the following task with the custom work style specified. "
        "Pay extra attention to Work Style and adjust the plan accordingly.\n\n"
        "Task: {task}\n\nDetails: {details}\n\nWork Style: {style}\n\n"
        "The output must be a numbered list of steps with an explanation of why it is needed, "
        "what to do, and how it considers the Work Style."
    )
    suggestion = llm.invoke(
        prompt.format(
            task=approach["task"],
            details=approach["details"],
            style=approach["style"],
        )
    )
    approach["plan"] = suggestion.content
    return approach

workflow = StateGraph(ApproachState)
workflow.add_node("approach_analysis", approach_analysis)
workflow.add_node("task_knowledge_retrieval", task_manifest)
workflow.add_node("customized_approach_generation", result_approach)
workflow.add_edge("approach_analysis", "task_knowledge_retrieval")
workflow.add_edge("task_knowledge_retrieval", "customized_approach_generation")
workflow.set_entry_point("approach_analysis")
workflow.add_edge("customized_approach_generation", END)
app = workflow.compile()

def run(user_msg):
    steps = []
    initial = {
        "task": user_msg,
        "plan": "",
        "style": "",
        "history": "",
        "details": "",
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
    print(run("I want to build a small energy-efficient smoke detector that can be installed anywhere."))
