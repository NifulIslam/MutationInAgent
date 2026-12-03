import asyncio
import uuid
from typing import List, Optional

from dotenv import load_dotenv
from llama_index.core.prompts import PromptTemplate
from llama_index.core.workflow import Context, Event, StartEvent, StopEvent, Workflow, step
from llama_index.llms.openai import OpenAI
from pydantic import BaseModel, Field

load_dotenv(".env")

class Segment(BaseModel):
    plot: str = Field(description="The plot of the adventure for the current segment. The plot should be no longer than 3 sentences.")
    actions: List[str] = Field(default=[], description="The list of actions the protaganist can take.")

SEGMENT_GENERATION_TEMPLATE = """
You are working with a human to create a story in the style of choose your own adventure.

The human is playing the role of the protaganist in the story which you are tasked to
help write. To create the story, we do it in steps, where each step produces a BLOCK.
Each BLOCK consists of a PLOT, a set of ACTIONS that the protaganist can take, and the
chosen ACTION.

Below we attach the history of the adventure so far.

PREVIOUS BLOCKS:
---
{running_story}

Continue the story by generating the next block's PLOT and set of ACTIONs. If there are
no previous BLOCKs, start an interesting brand new story. Give the protaganist a name and an
interesting challenge to solve.

Use the provided data model to structure your output.
"""

FINAL_SEGMENT_GENERATION_TEMPLATE = """
You are working with a human to create a story in the style of choose your own adventure.

The human is playing the role of the protaganist in the story which you are tasked to
help write.

PREVIOUS BLOCKS:
---
{running_story}

The story is now coming to an end. With the previous blocks, wrap up the story with a
closing PLOT. Since it is a closing plot, DO NOT GENERATE a new set of actions.

Use the provided data model to structure your output.
"""

BLOCK_TEMPLATE = """
BLOCK
===
PLOT: {plot}
ACTIONS: {actions}
CHOICE: {choice}
"""

class Block(BaseModel):
    id_: str = Field(default_factory=lambda: str(uuid.uuid4()))
    segment: Segment
    choice: Optional[str] = None

    def __str__(self):
        return BLOCK_TEMPLATE.format(
            plot=self.segment.plot,
            actions=", ".join(self.segment.actions),
            choice=self.choice or "",
        )

class NewBlockEvent(Event):
    block: Block

class HumanChoiceEvent(Event):
    block_id: str

class ChooseYourOwnAdventureWorkflow(Workflow):
    def __init__(self, max_steps: int = 3, **kwargs):
        super().__init__(**kwargs)
        self.llm = OpenAI(model="gpt-4o")
        self.max_steps = max_steps

    @step
    async def create_segment(self, ctx: Context, ev: StartEvent | HumanChoiceEvent) -> NewBlockEvent | StopEvent:
        blocks = await ctx.store.get("blocks", [])
        running_story = "\n".join(str(b) for b in blocks)
        if len(blocks) < self.max_steps:
            new_segment = self.llm.structured_predict(
                Segment,
                PromptTemplate(SEGMENT_GENERATION_TEMPLATE),
                running_story=running_story,
            )
            new_block = Block(segment=new_segment)
            blocks.append(new_block)
            await ctx.store.set("blocks", blocks)
            return NewBlockEvent(block=new_block)
        final_segment = self.llm.structured_predict(
            Segment,
            PromptTemplate(FINAL_SEGMENT_GENERATION_TEMPLATE),
            running_story=running_story,
        )
        final_block = Block(segment=final_segment)
        blocks.append(final_block)
        return StopEvent(result=blocks)

    @step
    async def prompt_human(self, ctx: Context, ev: NewBlockEvent) -> HumanChoiceEvent:
        block = ev.block
        human_input = block.segment.actions[0] if block.segment.actions else "continue"
        blocks = await ctx.store.get("blocks")
        block.choice = human_input
        blocks[-1] = block
        await ctx.store.set("blocks", blocks)
        return HumanChoiceEvent(block_id=block.id_)

workflow = ChooseYourOwnAdventureWorkflow(timeout=600)

def _usage(event):
    raw = getattr(event, "raw", None)
    usage = raw.get("usage") if isinstance(raw, dict) else None
    if not isinstance(usage, dict):
        return 0, 0
    return int(usage.get("total_tokens") or 0), int(usage.get("completion_tokens") or 0)

async def _run(user_msg):
    handler = workflow.run(topic=user_msg)
    steps = []
    total_tokens = 0
    completion_tokens = 0
    async for event in handler.stream_events():
        steps.append({"type": type(event).__name__})
        total, completion = _usage(event)
        total_tokens += total
        completion_tokens += completion
    result = await handler
    steps.append({"result": [str(block) for block in result]})
    return {
        "steps": steps,
        "total_tokens": total_tokens,
        "completion_tokens": completion_tokens,
    }

def run(user_msg):
    return asyncio.run(_run(user_msg))

if __name__ == "__main__":
    print(run("a short forest adventure"))
