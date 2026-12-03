import os

import tldextract
import whois
import whoisit
from ddgs import DDGS
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")


@tool
def get_registrar(domain: str) -> str:
    """Find the registrar of a domain name using a WHOIS lookup."""
    return whois.whois(domain).registrar


@tool
def rdap_lookup(domain: str) -> str:
    """Find the registrar of a domain name using an RDAP lookup."""
    whoisit.bootstrap()
    return str(whoisit.domain(domain))


@tool
def web_search(query: str) -> str:
    """Search the web for information. Ask targeted questions; useful for finding a
    domain registrar's abuse or takedown-request contact email address."""
    results = DDGS().text(query, max_results=5)
    if not results:
        return "No results found."
    return "\n\n".join(
        f"{r.get('title', '')}\n{r.get('href', '')}\n{r.get('body', '')}"
        for r in results
    )


def is_valid_domain(domain):
    extracted = tldextract.extract(domain)
    if extracted.domain and extracted.suffix:
        return True
    return False

model_options = [
    "gpt-5.6-terra",
    "gpt-5.6-sol"
]
selected_model = model_options[0]

def _record(message):
    if isinstance(message, str):
        return {
            "type": "ai",
            "content": message,
            "id": None,
            "tool_calls": [],
            "invalid_tool_calls": [],
            "tool_call_id": None,
            "name": None,
            "output_tokens": None,
            "finish_reason": "stop",
            "usage_metadata": None,
            "status": None,
        }
    if isinstance(message, dict):
        kind = message.get("type") or message.get("role") or "ai"
        if kind in ("user", "human"):
            kind = "human"
        elif kind in ("assistant", "ai"):
            kind = "ai"
        content = message.get("content", "")
        calls = []
        for call in message.get("tool_calls") or []:
            if isinstance(call, dict):
                calls.append({
                    "name": call.get("name") or "tool",
                    "args": call.get("args") or {},
                    "id": call.get("id"),
                })
        return {
            "type": kind,
            "content": content if isinstance(content, str) else str(content),
            "id": message.get("id"),
            "tool_calls": calls,
            "invalid_tool_calls": [],
            "tool_call_id": message.get("tool_call_id"),
            "name": message.get("name"),
            "output_tokens": None,
            "finish_reason": "tool_calls" if calls else ("stop" if kind == "ai" else None),
            "usage_metadata": None,
            "status": None,
        }
    kind = getattr(message, "type", None) or "ai"
    content = getattr(message, "content", "")
    calls = []
    for call in getattr(message, "tool_calls", None) or []:
        if isinstance(call, dict):
            calls.append({
                "name": call.get("name") or "tool",
                "args": call.get("args") or {},
                "id": call.get("id"),
            })
        else:
            calls.append({
                "name": getattr(call, "name", None) or "tool",
                "args": getattr(call, "args", None) or {},
                "id": getattr(call, "id", None),
            })
    return {
        "type": kind,
        "content": content if isinstance(content, str) else str(content),
        "id": getattr(message, "id", None),
        "tool_calls": calls,
        "invalid_tool_calls": [],
        "tool_call_id": getattr(message, "tool_call_id", None),
        "name": getattr(message, "name", None),
        "output_tokens": None,
        "finish_reason": "tool_calls" if calls else ("stop" if kind == "ai" else None),
        "usage_metadata": None,
        "status": None,
    }


def _steps(messages):
    history = []
    steps = []
    for message in messages:
        history.append(_record(message))
        steps.append(list(history))
    return steps

def _run_agent(text):
    domain = text
    reason = "Copyright infringement"
    custom_reason = None
    additional_info = ""
    selected_lookup = "WHOIS"
    if selected_lookup == "RDAP":
        tool_name = "rdap_lookup"
    else:
        tool_name = "get_registrar"
    if not domain or not is_valid_domain(domain):
        return _steps([
            {"role": "user", "content": text},
            {"role": "assistant", "content": "Please provide a valid domain name."},
        ])

    # GPT-5 reasoning models only support the default temperature.
    llm_kwargs = {"model": selected_model, "api_key": api_key}
    if not selected_model.startswith("gpt-5"):
        llm_kwargs["temperature"] = 0.7
    llm = ChatOpenAI(**llm_kwargs)

    lookup_tool = rdap_lookup if selected_lookup == "RDAP" else get_registrar
    tools = [lookup_tool, web_search]
    system_prompt = (
        "You are an assistant that helps draft domain takedown requests. "
        "Use the available tools to look up the domain's registrar and to find "
        "the correct abuse/takedown contact email address before drafting."
    )
    open_ai_agent = create_agent(llm, tools=tools, system_prompt=system_prompt)
    prompt = """
    Task:

    1. Use the {tool_name} tool to find the domain registrar for {domain}.
    2. Use the web_search tool to find the email address for takedown requests for that domain registrar.
    3. Prepare a draft email takedown request to the hosting provider citing the following reason: {reason}. Include the additional information provided: {additional_info}

    Your response must be in the following format and should not include any other information:

      - Registrar name: [registrar]
      - Email address for takedown requests: [registrar_email]
      - Email subject: [subject]
      - Email body: [body]

    Your response:
    """
    if custom_reason:
        prompt_filled = prompt.format(tool_name=tool_name, domain=domain, reason=custom_reason, additional_info=additional_info)
    else:
        prompt_filled = prompt.format(tool_name=tool_name, domain=domain, reason=reason, additional_info=additional_info)

    snapshots = []
    result = None
    for state in open_ai_agent.stream(
        {"messages": [{"role": "user", "content": prompt_filled}]},
        stream_mode="values",
    ):
        result = state
        snapshots.append([_record(message) for message in state["messages"]])
    final_message = result["messages"][-1].content
    response = (
        final_message
        if isinstance(final_message, str)
        else str(final_message)
    )
    if snapshots:
        snapshots[-1][-1]["content"] = response if isinstance(response, str) else str(response)
    return snapshots


def main():
    print(run("example.com"))


def run(text):
    try:
        return _run_agent(text)
    except Exception as exc:
        import traceback
        human = {"type": "human", "content": text}
        return [[human], [human, {"type": "error", "status": "application_error",
            "content": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}]]


if __name__ == "__main__":
    main()
