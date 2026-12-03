from pathlib import Path
from dotenv import load_dotenv
import os

load_dotenv(Path(__file__).parent / ".env")

from langchain.agents import AgentExecutor, OpenAIFunctionsAgent
from langchain.memory import VectorStoreRetrieverMemory
from langchain.tools.retriever import create_retriever_tool
from langchain_core.messages import SystemMessage
from langchain_core.prompts import MessagesPlaceholder

from langchain.chat_models import ChatOpenAI
from langchain.embeddings import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

def _build_context():
    history = "input: Hello i'm Abel Mendonça?\noutput: Hello Abel Mendonça! How can I assist you today?"
    store = FAISS.from_texts([history], OpenAIEmbeddings())
    return {"retriever": store.as_retriever(search_kwargs={"k": 1}), "__llm": ChatOpenAI(model_name=os.getenv("OPENAI_MODEL", "gpt-4o"), temperature=0)}

EXAMPLE_INPUT = 'my question'


class VectorStoreMessageMemory(VectorStoreRetrieverMemory):
    def load_memory_variables(self, inputs):
        from langchain_core.messages import HumanMessage, AIMessage
        loaded = super().load_memory_variables(inputs)
        messages = []
        for document in loaded[self.memory_key]:
            text = document.page_content
            question, marker, answer = text.partition("\noutput:")
            if marker:
                messages.append(HumanMessage(content=question.removeprefix("input:").strip()))
                messages.append(AIMessage(content=answer.strip()))
            else:
                messages.append(HumanMessage(content=text))
        return {self.memory_key: messages}

def run_code(input_text):
    context = _build_context()
    retriever = context["retriever"]
    __llm = context["__llm"]
    
    memory = VectorStoreMessageMemory(
     retriever=retriever,
     return_messages=True,
     return_docs=True,
    )
    
    tool = create_retriever_tool(
        retriever,
        "search_egypt_mythology",
        "Searches and returns documents about egypt mythology",
    )
    tools = [tool]
    
    system_message = SystemMessage(
        content=(
            "Do your best to answer the questions. "
            "Feel free to use any tools available to look up "
            "relevant information, only if necessary"
        )
    )
    
    prompt = OpenAIFunctionsAgent.create_prompt(
        system_message=system_message,
        extra_prompt_messages=[
            MessagesPlaceholder(variable_name="history")
        ],
    )
    
    agent = OpenAIFunctionsAgent(llm=__llm, tools=tools, prompt=prompt)
    
    chat = AgentExecutor(
        agent=agent,
        tools=tools,
        memory=memory,
        verbose=True,
        return_intermediate_steps=True,
    )
    
    result = chat({"input": input_text})
    answer = result['output']
    
    return result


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
