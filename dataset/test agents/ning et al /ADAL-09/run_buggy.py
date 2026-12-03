import os
import time
from typing import List, Optional

import openai
from pydantic import BaseModel


class ChatLLM(BaseModel):
    
    model: str = "gpt-4o"
    temperature: float = 0.0

    @staticmethod
    def _get_api_key() -> str:
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("Missing OPENAI_API_KEY in environment.")
        return api_key

    def generate(self, prompt: str, stop: Optional[List[str]] = None) -> str:
        """
        Fail-soft generate:
        - Retries (network/rate-limit/transient failures)
        - Returns a parse-friendly fallback instead of crashing
        - Compatible with openai-python >=1.x and legacy <1.x
        """
        api_key = self._get_api_key()

        last_err: Exception | None = None
        for attempt in range(3):  
            try:
                
                if hasattr(openai, "OpenAI"):
                    client = openai.OpenAI(api_key=api_key)
                    completion = client.chat.completions.create(
                        model=self.model,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=self.temperature,
                        stop=stop,
                    )
                    text = completion.choices[0].message.content
                else:
                    
                    openai.api_key = api_key
                    response = openai.ChatCompletion.create(
                        model=self.model,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=self.temperature,
                        stop=stop,
                    )
                    text = response.choices[0].message.content

                if not isinstance(text, str) or not text.strip():
                    
                    return "Final Answer: (empty model output)"
                return text

            except Exception as e:
                last_err = e
                
                time.sleep(0.5 * (2**attempt))

        
        return f"Final Answer: LLMError: {type(last_err).__name__}: {last_err}"




import ast
import contextlib
import io
from pathlib import Path
from pydantic import PrivateAttr
from dotenv import load_dotenv

load_dotenv(Path(__file__).with_name(".env"))


class ToolInterface(BaseModel):
    name: str
    description: str

    def use(self, tool_input: str) -> str:
        raise NotImplementedError


class PythonREPLTool(ToolInterface):
    name: str = "Python REPL"
    description: str = "Execute Python code and return printed output or the final expression value."
    _namespace: dict = PrivateAttr(default_factory=dict)

    def use(self, tool_input: str) -> str:
        tree = ast.parse(tool_input, mode="exec")
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            if tree.body and isinstance(tree.body[-1], ast.Expr):
                statements = ast.Module(body=tree.body[:-1], type_ignores=[])
                exec(compile(statements, "<python-tool>", "exec"), self._namespace)
                value = eval(compile(ast.Expression(tree.body[-1].value), "<python-tool>", "eval"), self._namespace)
                if value is not None:
                    print(value)
            else:
                exec(compile(tree, "<python-tool>", "exec"), self._namespace)
        return output.getvalue().strip()


import datetime
import re
from typing import Dict, Tuple


FINAL_ANSWER_TOKEN = "Final Answer:"
OBSERVATION_TOKEN = "Observation:"
THOUGHT_TOKEN = "Thought:"
PARSE_ERROR_TOOL = "__parse_error__"

PROMPT_TEMPLATE = """Today is {today} and you can use tools to get new information. Answer the question as best as you can using the following tools:

{tool_description}

Use the following format (STRICT):
Example (INCORRECT):
Action=ToolName
Input=...



Question: the input question you must answer
Thought: comment on what you want to do next
Action: the action to take, exactly one element of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
Repeat Thought/Action/Action Input/Observation as needed until you are sure of the answer.
Thought: I now know the final answer
Final Answer: your final answer to the original input question

Begin!

Question: {question}
{previous_responses}
Thought:
"""


class Agent(BaseModel):
    llm: ChatLLM
    tools: List[ToolInterface]
    prompt_template: str = PROMPT_TEMPLATE
    max_loops: int = 15

    
    stop_pattern: List[str] = [
        f"\n{OBSERVATION_TOKEN}",
        f"\n\t{OBSERVATION_TOKEN}",
        f"\n {OBSERVATION_TOKEN}",
    ]

    
    max_tool_input_chars: int = 4000
    max_observation_chars: int = 4000

    @property
    def tool_description(self) -> str:
        return "\n".join([f"{tool.name}: {tool.description}" for tool in self.tools])

    @property
    def tool_names(self) -> str:
        return ",".join([tool.name for tool in self.tools])

    @property
    def tool_by_names(self) -> Dict[str, ToolInterface]:
        
        tools: Dict[str, ToolInterface] = {}
        for tool in self.tools:
            if tool.name in tools:
                raise ValueError(f"Duplicate tool name detected: {tool.name!r}. Rename tools to unique names.")
            tools[tool.name] = tool
        return tools

    def _safe_tool_use(self, tool: ToolInterface, tool_input: str) -> str:
        
        if tool_input is None:
            return "ToolError: tool_input is None"
        if not isinstance(tool_input, str):
            tool_input = str(tool_input)

        tool_input = tool_input.strip()
        if not tool_input:
            return "ToolError: empty tool_input"

        
        if len(tool_input) > self.max_tool_input_chars:
            tool_input = tool_input[: self.max_tool_input_chars] + "...(truncated)"

        try:
            out = tool.use(tool_input)
            if out is None:
                return "ToolError: tool returned None"
            if not isinstance(out, str):
                out = str(out)

            
            if len(out) > self.max_observation_chars:
                out = out[: self.max_observation_chars] + "...(truncated)"
            return out

        except Exception as e:
            return f"ToolError: {type(e).__name__}: {e}"

    def run(self, question: str):
        previous_responses: List[str] = []
        num_loops = 0

        prompt = self.prompt_template.format(
            today=datetime.date.today(),
            tool_description=self.tool_description,
            tool_names=self.tool_names,
            question=question,
            previous_responses="{previous_responses}",
        )

        print(prompt.format(previous_responses=""))

        while num_loops < self.max_loops:
            num_loops += 1
            curr_prompt = prompt.format(previous_responses="\n".join(previous_responses))

            generated, tool, tool_input = self.decide_next_action(curr_prompt)

            if tool == "Final Answer":
                return tool_input

            if tool == PARSE_ERROR_TOOL:
                tool_result = (
                    "ParseError: could not parse tool call. Please follow the required format. "
                    f"Raw output: {tool_input!r}"
                )
                step = f"{generated}\n{OBSERVATION_TOKEN} {tool_result}"
                print(step + f"\n{THOUGHT_TOKEN}")
                previous_responses.append(step)
                continue

            tool_map = self.tool_by_names
            if tool not in tool_map:
                tool_result = f"ToolError: unknown tool {tool!r}. Available: {list(tool_map.keys())}"
                step = f"{generated}\n{OBSERVATION_TOKEN} {tool_result}"
                print(step + f"\n{THOUGHT_TOKEN}")
                previous_responses.append(step)
                continue

            tool_result = self._safe_tool_use(tool_map[tool], tool_input)
            step = f"{generated}\n{OBSERVATION_TOKEN} {tool_result}"
            print(step + f"\n{THOUGHT_TOKEN}")
            previous_responses.append(step)

        raise RuntimeError(f"Exceeded max_loops={self.max_loops} without reaching Final Answer.")

    def decide_next_action(self, prompt: str):
        
        generated = self.llm.generate(prompt, stop=self.stop_pattern)
        tool, tool_input = self._parse(generated)

        
        if tool == PARSE_ERROR_TOOL:
            repair_prompt = (
                prompt
                + "\n\nYour previous output was not parsable. "
                  "Rewrite it STRICTLY in the required format with lines:\n"
                  "Thought: ...\nAction: <one tool name>\nAction Input: ...\n"
                  "OR\nThought: ...\nFinal Answer: ...\n"
                  "Return only those lines."
            )
            generated2 = self.llm.generate(repair_prompt, stop=self.stop_pattern)
            tool2, tool_input2 = self._parse(generated2)
            if tool2 != PARSE_ERROR_TOOL:
                return generated2, tool2, tool_input2

        return generated, tool, tool_input

    def _parse(self, generated: str) -> Tuple[str, str]:
        if not isinstance(generated, str):
            return PARSE_ERROR_TOOL, f"non-string output: {type(generated).__name__}"

        if FINAL_ANSWER_TOKEN in generated:
            return "Final Answer", generated.split(FINAL_ANSWER_TOKEN)[-1].strip()

        regex = r"Action: [\[]?(.*?)[\]]?[\n]*Action Input:[\s]*(.*)"
        match = re.search(regex, generated, re.DOTALL)
        if not match:
            return PARSE_ERROR_TOOL, generated

        tool = match.group(1).strip()
        tool_input = match.group(2)
        return tool, tool_input.strip(" ").strip('"')


EXAMPLE_INPUT = "What is 7 * 9 - 34 in Python?"


def run_code(input_text: str) -> str:
    agent = Agent(llm=ChatLLM(), tools=[PythonREPLTool()])
    result = agent.run(input_text)
    if result.startswith("LLMError:") or result == "(empty model output)":
        raise RuntimeError(result)
    return result


def run(text: str):
    human = {"type": "human", "content": text}
    try:
        value = run_code(text)
    except Exception as exc:
        import traceback
        return [[human], [human, {"type": "error", "status": "application_error",
            "content": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}]]
    return [[human], [human, {"type": "ai", "content": value, "tool_calls": []}]]


def main():
    import sys
    print(run(sys.argv[1] if len(sys.argv) > 1 else EXAMPLE_INPUT))


if __name__ == "__main__":
    main()
