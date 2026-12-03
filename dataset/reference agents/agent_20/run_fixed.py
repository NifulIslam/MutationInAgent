from dotenv import load_dotenv
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import StructuredTool
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

load_dotenv(".env")

llm = ChatOpenAI(model="gpt-4o-mini", max_tokens=1000, temperature=0)

class TextInput(BaseModel):
    text: str = Field(description="The text to summarize or translate")

def summarize(text: str) -> str:
    prompt = PromptTemplate(
        input_variables=["text"],
        template="Summarize the following text:\n\n{text}\n\nSummary:",
    )
    chain = prompt | llm
    return chain.invoke({"text": text}).content

def translate(text: str) -> str:
    prompt = PromptTemplate(
        input_variables=["text"],
        template="Translate the following text to Spanish:\n\n{text}\n\nTranslation:",
    )
    chain = prompt | llm
    return chain.invoke({"text": text}).content

tools = [
    StructuredTool.from_function(func=summarize, name="Summarize", description="Summarize text", args_schema=TextInput),
    StructuredTool.from_function(func=translate, name="Translate", description="Translate text to Spanish", args_schema=TextInput),
]
prompt = PromptTemplate(
    input_variables=["input", "agent_scratchpad"],
    template="""Summarize the following text and then translate the summary to Spanish:

Text: {input}

Use the following steps:
1. Use the Summarize tool to summarize the text. Pass the entire text as the 'text' argument.
2. Use the Translate tool to translate the summary to Spanish. Pass the summary as the 'text' argument.
3. Immediately after using both tools, respond with the final result in the following format:
   Summary (English): [English summary]
   Translation (Spanish): [Spanish translation]

Do not use any tools after providing the formatted output.

{agent_scratchpad}""",
)
agent = create_tool_calling_agent(llm, tools, prompt)
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    max_iterations=3,
    early_stopping_method="force",
)

def run(user_msg):
    steps = []
    with get_usage_metadata_callback() as callback:
        result = agent_executor.invoke({"input": user_msg})
        steps.append(result)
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
    print(run("OpenAI announced GPT-4, a large multimodal model built to improve AI alignment and safety."))
