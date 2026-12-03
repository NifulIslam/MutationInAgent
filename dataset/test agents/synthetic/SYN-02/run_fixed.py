import io
from typing import TypedDict

from dotenv import load_dotenv
from langgraph.graph import END, StateGraph
from openai import OpenAI

load_dotenv(".env")

client = OpenAI()
_usage = {"total_tokens": 0, "completion_tokens": 0}

class AgentState(TypedDict):
    input_text: str
    processed_text: str
    audio_data: bytes
    audio_path: str
    content_type: str

def _chat(system: str, user: str) -> str:
    response = client.chat.completions.create( #changed
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    usage = response.usage
    if usage is not None:
        _usage["total_tokens"] += int(usage.total_tokens or 0)
        _usage["completion_tokens"] += int(usage.completion_tokens or 0)
    return (response.choices[0].message.content or "").strip()

def classify_content(state: AgentState) -> AgentState:
    """Classify the input text into one of four categories: general, poem, news, or joke."""
    label = _chat(
        "Classify the content as one of: 'general', 'poem', 'news', 'joke'. Reply with that single word.",
        state["input_text"],
    ).lower()
    for name in ("poem", "news", "joke", "general"):
        if name in label:
            state["content_type"] = name
            return state
    state["content_type"] = "general"
    return state

def process_general(state: AgentState) -> AgentState:
    state["processed_text"] = state["input_text"]
    return state

def process_poem(state: AgentState) -> AgentState:
    state["processed_text"] = _chat(
        "Rewrite the following text as a short, beautiful poem:",
        state["input_text"],
    )
    return state

def process_news(state: AgentState) -> AgentState:
    state["processed_text"] = _chat(
        "Rewrite the following text in a formal news anchor style:",
        state["input_text"],
    )
    return state

def process_joke(state: AgentState) -> AgentState:
    state["processed_text"] = _chat(
        "Turn the following text into a short, funny joke:",
        state["input_text"],
    )
    return state

def text_to_speech(state: AgentState) -> AgentState:
    voice_map = {
        "general": "alloy",
        "poem": "nova",
        "news": "onyx",
        "joke": "shimmer",
    }
    voice = voice_map.get(state["content_type"], "alloy")
    audio_data = io.BytesIO()
    with client.audio.speech.with_streaming_response.create(
        model="tts-1",
        voice=voice,
        input=state["processed_text"],
    ) as response:
        for chunk in response.iter_bytes():
            audio_data.write(chunk)
    state["audio_data"] = audio_data.getvalue()
    state["audio_path"] = ""
    return state

workflow = StateGraph(AgentState)
workflow.add_node("classify_content", classify_content)
workflow.add_node("process_general", process_general)
workflow.add_node("process_poem", process_poem)
workflow.add_node("process_news", process_news)
workflow.add_node("process_joke", process_joke)
workflow.add_node("text_to_speech", text_to_speech)
workflow.set_entry_point("classify_content")
workflow.add_conditional_edges(
    "classify_content",
    lambda x: x["content_type"],
    {
        "general": "process_general",
        "poem": "process_poem",
        "news": "process_news",
        "joke": "process_joke",
    },
)
workflow.add_edge("process_general", "text_to_speech")
workflow.add_edge("process_poem", "text_to_speech")
workflow.add_edge("process_news", "text_to_speech")
workflow.add_edge("process_joke", "text_to_speech")
workflow.add_edge("text_to_speech", END)
app = workflow.compile()

def run(user_msg):
    _usage["total_tokens"] = 0
    _usage["completion_tokens"] = 0
    steps = []
    initial = {
        "input_text": user_msg,
        "processed_text": "",
        "audio_data": b"",
        "audio_path": "",
        "content_type": "",
    }
    for state in app.stream(initial, stream_mode="values"):
        visible = dict(state)
        audio = visible.get("audio_data") or b""
        visible["audio_data"] = f"<{len(audio)} bytes>"
        steps.append(visible)
    return {
        "steps": steps,
        "total_tokens": _usage["total_tokens"],
        "completion_tokens": _usage["completion_tokens"],
    }

if __name__ == "__main__":
    print(run("Why don't scientists trust atoms? Because they make up everything!"))
