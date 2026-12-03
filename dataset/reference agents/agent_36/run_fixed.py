import random
import tempfile
from typing import Dict, TypedDict

import music21
from dotenv import load_dotenv
from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph

load_dotenv(".env")

class MusicState(TypedDict):
    musician_input: str
    melody: str
    harmony: str
    rhythm: str
    style: str
    composition: str
    midi_file: str

llm = ChatOpenAI(model="gpt-4o-mini")

def melody_generator(state: MusicState) -> Dict:
    prompt = ChatPromptTemplate.from_template(
        "Generate a melody based on this input: {input}. Represent it as a string of notes in music21 format."
    )
    melody = (prompt | llm).invoke({"input": state["musician_input"]})
    return {"melody": melody.content}

def harmony_creator(state: MusicState) -> Dict:
    prompt = ChatPromptTemplate.from_template(
        "Create harmony for this melody: {melody}. Represent it as a string of chords in music21 format."
    )
    harmony = (prompt | llm).invoke({"melody": state["melody"]})
    return {"harmony": harmony.content}

def rhythm_analyzer(state: MusicState) -> Dict:
    prompt = ChatPromptTemplate.from_template(
        "Analyze and suggest a rhythm for this melody and harmony: {melody}, {harmony}. Represent it as a string of durations in music21 format."
    )
    rhythm = (prompt | llm).invoke({"melody": state["melody"], "harmony": state["harmony"]})
    return {"rhythm": rhythm.content}

def style_adapter(state: MusicState) -> Dict:
    prompt = ChatPromptTemplate.from_template(
        "Adapt this composition to the {style} style: Melody: {melody}, Harmony: {harmony}, Rhythm: {rhythm}. Provide the result in music21 format."
    )
    adapted = (prompt | llm).invoke(
        {
            "style": state["style"],
            "melody": state["melody"],
            "harmony": state["harmony"],
            "rhythm": state["rhythm"],
        }
    )
    return {"composition": adapted.content}

def midi_converter(state: MusicState) -> Dict:
    piece = music21.stream.Score()
    piece.append(music21.expressions.TextExpression(state["composition"][:200]))
    scales = {
        "C major": ["C", "D", "E", "F", "G", "A", "B"],
        "C minor": ["C", "D", "Eb", "F", "G", "Ab", "Bb"],
    }
    chords = {
        "C major": ["C4", "E4", "G4"],
        "C minor": ["C4", "Eb4", "G4"],
    }
    user_input = state["musician_input"].lower()
    scale_name = "C minor" if "minor" in user_input else "C major"
    melody = music21.stream.Part()
    for _ in range(7):
        note = music21.note.Note(random.choice(scales[scale_name]) + "4")
        note.quarterLength = 1
        melody.append(note)
    harmony = music21.stream.Part()
    for _ in range(8):
        chord = music21.chord.Chord(chords[scale_name])
        chord.quarterLength = 1
        harmony.append(chord)
    piece.append(melody)
    piece.append(harmony)
    piece.insert(0, music21.tempo.MetronomeMark(number=60))
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mid") as temp_midi:
        piece.write("midi", temp_midi.name)
        return {"midi_file": temp_midi.name}

workflow = StateGraph(MusicState)
workflow.add_node("melody_generator", melody_generator)
workflow.add_node("harmony_creator", harmony_creator)
workflow.add_node("rhythm_analyzer", rhythm_analyzer)
workflow.add_node("style_adapter", style_adapter)
workflow.add_node("midi_converter", midi_converter)
workflow.set_entry_point("melody_generator")
workflow.add_edge("melody_generator", "harmony_creator")
workflow.add_edge("harmony_creator", "rhythm_analyzer")
workflow.add_edge("rhythm_analyzer", "style_adapter")
workflow.add_edge("style_adapter", "midi_converter")
workflow.add_edge("midi_converter", END)
app = workflow.compile()

def run(user_msg):
    steps = []
    inputs = {
        "musician_input": user_msg,
        "melody": "",
        "harmony": "",
        "rhythm": "",
        "style": "Romantic era",
        "composition": "",
        "midi_file": "",
    }
    with get_usage_metadata_callback() as callback:
        for state in app.stream(inputs, stream_mode="values"):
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
    print(run("Create a happy piano piece in C major"))
