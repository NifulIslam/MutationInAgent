import ast
import asyncio
import contextlib
import inspect
import io
import re
import traceback
from typing import Any, Callable, List

from dotenv import load_dotenv
from llama_index.core.llms import ChatMessage
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.workflow import Context, Event, StartEvent, StopEvent, Workflow, step
from llama_index.llms.openai import OpenAI

load_dotenv(".env")

def add(a: int, b: int) -> int:
    """Add two numbers together"""
    return a + b

def subtract(a: int, b: int) -> int:
    """Subtract two numbers"""
    return a - b

def multiply(a: int, b: int) -> int:
    """Multiply two numbers"""
    return a * b

def divide(a: int, b: int) -> float:
    """Divide two numbers"""
    return a / b

class SimpleCodeExecutor:
    def __init__(self, locals: dict, globals: dict):
        self.globals = globals
        self.locals = locals

    def execute(self, code: str) -> str:
        stdout = io.StringIO()
        stderr = io.StringIO()
        output = ""
        return_value = None
        try:
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                try:
                    tree = ast.parse(code)
                    last_node = tree.body[-1] if tree.body else None
                    if isinstance(last_node, ast.Expr):
                        last_line = code.rstrip().split("\n")[-1]
                        exec_code = code[: -len(last_line)] + "\n__result__ = " + last_line
                        exec(exec_code, self.globals, self.locals)
                        return_value = self.locals.get("__result__")
                    else:
                        exec(code, self.globals, self.locals)
                except Exception:
                    exec(code, self.globals, self.locals)
            output = stdout.getvalue()
            if stderr.getvalue():
                output += "\n" + stderr.getvalue()
        except Exception as e:
            output = f"Error: {type(e).__name__}: {e}\n{traceback.format_exc()}"
        if return_value is not None:
            output += "\n\n" + str(return_value)
        return output

code_executor = SimpleCodeExecutor(
    locals={"add": add, "subtract": subtract, "multiply": multiply, "divide": divide},
    globals={"__builtins__": __builtins__},
)

class InputEvent(Event):
    input: list[ChatMessage]

class StreamEvent(Event):
    delta: str

class CodeExecutionEvent(Event):
    code: str

CODEACT_SYSTEM_PROMPT = """
You are a helpful assistant that can execute code.

Given the chat history, you can write code within <execute>...</execute> tags to help the user with their question.

In your code, you can reference any previously used variables or functions.

The user has also provided you with some predefined functions:
{fn_str}

To execute code, write the code between <execute>...</execute> tags.
"""

class CodeActAgent(Workflow):
    def __init__(self, fns: List[Callable], code_execute_fn: Callable, llm=None, **workflow_kwargs):
        super().__init__(**workflow_kwargs)
        self.fns = fns or []
        self.code_execute_fn = code_execute_fn
        self.llm = llm or OpenAI(model="gpt-4o-mini")
        self.fn_str = "\n\n".join(
            f'def {fn.__name__}{inspect.signature(fn)}:\n    """ {fn.__doc__} """\n    ...'
            for fn in self.fns
        )
        self.system_message = ChatMessage(
            role="system",
            content=CODEACT_SYSTEM_PROMPT.format(fn_str=self.fn_str),
        )

    def _parse_code(self, response: str) -> str | None:
        matches = re.findall(r"<execute>(.*?)</execute>", response, re.DOTALL)
        if matches:
            return "\n\n".join(matches)
        return None

    @step
    async def prepare_chat_history(self, ctx: Context, ev: StartEvent) -> InputEvent:
        memory = await ctx.store.get("memory", default=None)
        if not memory:
            memory = ChatMemoryBuffer.from_defaults(llm=self.llm)
        user_input = ev.get("user_input")
        if user_input is None:
            raise ValueError("user_input kwarg is required")
        memory.put(ChatMessage(role="user", content=user_input))
        await ctx.store.set("memory", memory)
        return InputEvent(input=[self.system_message, *memory.get()])

    @step
    async def handle_llm_input(self, ctx: Context, ev: InputEvent) -> CodeExecutionEvent | StopEvent:
        response_stream = await self.llm.astream_chat(ev.input)
        async for response in response_stream:
            ctx.write_event_to_stream(StreamEvent(delta=response.delta or ""))
        memory = await ctx.store.get("memory")
        memory.put(response.message)
        await ctx.store.set("memory", memory)
        code = self._parse_code(response.message.content or "")
        if not code:
            return StopEvent(result=response)
        return CodeExecutionEvent(code=code)

    @step
    async def handle_code_execution(self, ctx: Context, ev: CodeExecutionEvent) -> InputEvent:
        ctx.write_event_to_stream(ev)
        output = self.code_execute_fn(ev.code)
        memory = await ctx.store.get("memory")
        memory.put(ChatMessage(role="assistant", content=output))
        await ctx.store.set("memory", memory)
        return InputEvent(input=[self.system_message, *memory.get()])

agent = CodeActAgent(
    fns=[add, subtract, multiply, divide],
    code_execute_fn=code_executor.execute,
    llm=OpenAI(model="gpt-4o-mini"),
    timeout=120,
)

def _usage(event):
    raw = getattr(event, "raw", None)
    usage = raw.get("usage") if isinstance(raw, dict) else None
    if not isinstance(usage, dict):
        return 0, 0
    return int(usage.get("total_tokens") or 0), int(usage.get("completion_tokens") or 0)

async def _run(user_msg):
    ctx = Context(agent)
    handler = agent.run(user_input=user_msg, ctx=ctx)
    steps = []
    total_tokens = 0
    completion_tokens = 0
    async for event in handler.stream_events():
        steps.append({"type": type(event).__name__, "event": str(event)})
        total, completion = _usage(event)
        total_tokens += total
        completion_tokens += completion
    await handler
    return {
        "steps": steps,
        "total_tokens": total_tokens,
        "completion_tokens": completion_tokens,
    }

def run(user_msg):
    return asyncio.run(_run(user_msg))

if __name__ == "__main__":
    print(run("Calculate the sum of all numbers from 1 to 10"))
