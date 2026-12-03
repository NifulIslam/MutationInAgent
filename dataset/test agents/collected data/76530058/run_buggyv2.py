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


def make_llm():
    restore_mask_helpers()
    model_id = os.getenv("MPT_MODEL_ID", MODEL_ID)
    config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    if hasattr(config, "attn_config") and isinstance(config.attn_config, dict):
        config.attn_config["attn_impl"] = "torch"
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        config=config,
        trust_remote_code=True,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        device_map={"": 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
        ),
    )
    generate_text = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=512,
        return_full_text=False,
    )
    return InstructionHuggingFacePipeline(pipeline=generate_text)

_shared_llm = None

def _get_llm():
    global _shared_llm
    if _shared_llm is None:
        _shared_llm = make_llm()
    return _shared_llm

EXAMPLE_INPUT = 'Get Microsoft share price from the www.bloomberg.com and include the url where you got this information.'

def run_code(input_text):
    SERPAPI_API_KEY = os.environ["SERPAPI_API_KEY"]
    from langchain.agents import load_tools
    from langchain.agents import initialize_agent
    import json
    
    query=input_text
    
    llm = _get_llm()
    toolkit = load_tools(["serpapi"], llm=llm, serpapi_api_key=SERPAPI_API_KEY)
    agent = initialize_agent(toolkit, llm, agent="zero-shot-react-description", verbose=True, return_intermediate_steps=True, max_iterations=3, handle_parsing_errors=True)
    response = agent({"input":query})
    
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
