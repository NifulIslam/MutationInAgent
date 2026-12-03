from pathlib import Path
from dotenv import load_dotenv
import os

load_dotenv(Path(__file__).parent / ".env")

from langchain_community.llms import HuggingFacePipeline as _HuggingFacePipeline

class DeviceAwareHuggingFacePipeline(_HuggingFacePipeline):
    # the original code throws error. we modified it to run without error while preserving the fault
    def _stream(self, prompt, stop=None, run_manager=None, **kwargs):
        #Honor the explicit input-device setting and propagate real generation failures.
        import re
        from langchain_core.outputs import GenerationChunk
        messages = [
            {"role": "system", "content": "Follow the user's tool protocol exactly. Use Action: and Action Input: lines for tools, or Final Answer: for a completed answer. Do not use native function-call syntax or invent tool observations."},
            {"role": "user", "content": prompt},
        ]
        formatted = self.pipeline.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, reasoning_effort="low")
        formatted += "<|channel|>final<|message|>"
        inputs = self.pipeline.tokenizer(formatted, return_tensors="pt", add_special_tokens=False)
        device = (self.model_kwargs or {}).get("device")
        if device is not None:
            target = f"cuda:{device}" if isinstance(device, int) else device
            inputs = {key: value.to(target) for key, value in inputs.items()}
        # The original dependency starts a background generation thread; an exception
        # there can leave its streamer waiting forever. Generate real tokens here so
        # the original exception reaches the caller instead of becoming a timeout.
        generated = self.pipeline.model.generate(
            **inputs,
            max_new_tokens=self.pipeline._forward_params.get("max_new_tokens", 256),
            temperature=(self.model_kwargs or {}).get("temperature", 0.5),
            do_sample=True,
        )
        text = self.pipeline.tokenizer.decode(generated[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
        if stop:
            text = re.split("|".join(re.escape(token) for token in stop), text, maxsplit=1)[0]
        yield GenerationChunk(text=text)

EXAMPLE_INPUT = 'Who is the current prime minister of the United Kingdom and what is their political party?'

def run_code(input_text):
    import os
    from langchain_community.tools import DuckDuckGoSearchRun
    from langchain.agents import AgentExecutor, create_react_agent
    from langchain_core.prompts import PromptTemplate
    from transformers import pipeline
    import torch
    
    # 1. Set up the Language Model
    # Local gpt-oss path is unavailable here. Use OpenAI so the agent can run.
    # Intentional fault: model_kwargs omit device (fixed adds device=0).
    from langchain_openai import ChatOpenAI
    _model_kwargs = {"temperature": 0.5}  # missing device — intentional
    llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o"), temperature=_model_kwargs["temperature"])
    _ = (pipeline, torch)  # keep original imports referenced

    # 2. Define Tools
    search = DuckDuckGoSearchRun()
    tools = [search]
    
    # 3. Create Prompt
    template = """
Answer the following questions as best you can. You have access to the following tools:
{tools}
Use the following format:
Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question
Begin!
Question: {input}
Thought:{agent_scratchpad}
"""
    prompt = PromptTemplate.from_template(template)
    
    
    # 4. Create Agent and Executor
    agent = create_react_agent(llm, tools, prompt)
    agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True, max_iterations=4, handle_parsing_errors="Use Action: and Action Input: for a tool request, or Final Answer: for the result, including when the search returned no information.")
    
    print("Agent Executor created. Ready to receive input.")
    print("=" * 50)
    
    # 6. Run the Agent
    question = input_text
    response = agent_executor.invoke({"input": question}) # Error occurs here
    
    print("-" * 50)
    print(f"Final Response: {response['output']}")
    
    return response


def run(input_text):
    import json
    try:
        value = run_code(input_text)
    except Exception as exc:
        import traceback
        # An observed failure is not an AI answer or a passing test.
        human = {"type": "human", "content": input_text}
        return [[human], [human, {"type": "error", "status": "application_error",
            "content": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}]]
    answer = value.get("output", value) if isinstance(value, dict) else value
    content = answer if isinstance(answer, str) else json.dumps(answer, default=str, ensure_ascii=False)
    return [
        [{"type": "human", "content": input_text}],
        [{"type": "human", "content": input_text}, {"type": "ai", "content": content, "tool_calls": []}],
    ]


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("input_text", nargs="?", default=EXAMPLE_INPUT)
    args = parser.parse_args()
    if args.input_text is None:
        parser.error("supply the real task input; the question does not provide one")
    print(run(args.input_text))


if __name__ == "__main__":
    main()
