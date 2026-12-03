from pathlib import Path
from dotenv import load_dotenv
import os

load_dotenv(Path(__file__).parent / ".env")

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, pipeline, BitsAndBytesConfig
from langchain.llms import HuggingFacePipeline
from langchain.agents import load_tools
from langchain.agents import initialize_agent

MODEL_ID = "gl198976/mpt-7b-instruct"


def restore_mask_helpers():
    import transformers.models.bloom.modeling_bloom as bloom
    import transformers.models.opt.modeling_opt as opt

    def expand_mask_bloom(mask, tgt_length=None):
        batch_size, src_length = mask.shape
        tgt_length = tgt_length if tgt_length is not None else src_length
        expanded_mask = ~(mask[:, None, None, :].to(torch.bool))
        return expanded_mask.expand(batch_size, 1, tgt_length, src_length)

    def make_causal_mask_bloom(input_ids_shape, device, past_key_values_length):
        batch_size, target_length = input_ids_shape
        mask = torch.empty((target_length, target_length + past_key_values_length), dtype=torch.bool, device=device)
        seq_ids = torch.arange(target_length, device=device)
        mask[:, past_key_values_length:] = seq_ids[:, None] < seq_ids[None, :]
        if past_key_values_length > 0:
            mask[:, :past_key_values_length] = False
        return mask[None, None, :, :].expand(batch_size, 1, target_length, target_length + past_key_values_length)

    def expand_mask_opt(mask, dtype, tgt_len=None):
        batch_size, src_len = mask.size()
        tgt_len = tgt_len if tgt_len is not None else src_len
        expanded_mask = mask[:, None, None, :].expand(batch_size, 1, tgt_len, src_len).to(dtype)
        inverted_mask = 1.0 - expanded_mask
        return inverted_mask.masked_fill(inverted_mask.to(torch.bool), torch.finfo(dtype).min)

    def make_causal_mask_opt(input_ids_shape, dtype, past_key_values_length=0):
        batch_size, target_length = input_ids_shape
        mask = torch.full((target_length, target_length), torch.finfo(dtype).min)
        mask_cond = torch.arange(mask.size(-1))
        mask.masked_fill_(mask_cond < (mask_cond + 1).view(mask.size(-1), 1), 0)
        mask = mask.to(dtype)
        if past_key_values_length > 0:
            mask = torch.cat([torch.zeros(target_length, past_key_values_length, dtype=dtype), mask], dim=-1)
        return mask[None, None, :, :].expand(batch_size, 1, target_length, target_length + past_key_values_length)

    if not hasattr(bloom, "_expand_mask"):
        bloom._expand_mask = expand_mask_bloom
    if not hasattr(bloom, "_make_causal_mask"):
        bloom._make_causal_mask = make_causal_mask_bloom
    if not hasattr(opt, "_expand_mask"):
        opt._expand_mask = expand_mask_opt
    if not hasattr(opt, "_make_causal_mask"):
        opt._make_causal_mask = make_causal_mask_opt



class InstructionHuggingFacePipeline(HuggingFacePipeline):
    """Apply the instruction-model input format and honor the agent's real stop strings."""
    def _generate(self, prompts, stop=None, run_manager=None, **kwargs):
        from langchain_community.llms.utils import enforce_stop_tokens
        rules = "Follow the requested agent output format exactly; continue the last question, without creating new examples."
        if any("Are follow up questions needed here:" in prompt for prompt in prompts):
            rules += " For a current fact or source URL, write Yes. followed by Follow up: and a search question. After the supplied Intermediate answer, finish with So the final answer is: and your answer. Do not invent search observations."
        formatted = ["Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n### Instruction:\n" + rules + "\n\n" + prompt + "\n\n### Response:\n" for prompt in prompts]
        result = super()._generate(formatted, stop=stop, run_manager=run_manager, **kwargs)
        if stop:
            for group in result.generations:
                for generation in group:
                    generation.text = enforce_stop_tokens(generation.text, stop)
        return result

# the solution uses openai llm as the example. to make it consistent with the solution, used the same llm provider. 
# but the llm is not the fault here. Intentional fix remains agent type (SELF_ASK_WITH_SEARCH below).
def make_llm():
    from langchain.chat_models import ChatOpenAI
    return ChatOpenAI(model_name=os.getenv("OPENAI_MODEL", "gpt-4o"), temperature=0)

_shared_llm = None

def _get_llm():
    global _shared_llm
    if _shared_llm is None:
        _shared_llm = make_llm()
    return _shared_llm

EXAMPLE_INPUT = 'Get Microsoft share price from the www.bloomberg.com and include the url where you got this information.'

def run_code(input_text):
    from langchain import OpenAI, SerpAPIWrapper
    from langchain.agents import initialize_agent, Tool
    from langchain.agents import AgentType
    
    # you can define a different llm
    llm = _get_llm()
    search = SerpAPIWrapper()
    tools = [
        Tool(
            name="Intermediate Answer",
            func=search.run,
            description="useful for when you need to ask with search",
        )
    ]
    
    self_ask_with_search = initialize_agent(
        tools, llm, agent=AgentType.SELF_ASK_WITH_SEARCH, verbose=True, max_iterations=3,
        handle_parsing_errors=True,
    )
    return self_ask_with_search.run(input_text)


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
