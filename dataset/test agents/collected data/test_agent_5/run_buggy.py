from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from uuid import uuid4
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
try:
    from langchain.tools.retriever import create_retriever_tool
except ImportError:
    from langchain_core.tools import create_retriever_tool

from typing import Annotated, Literal, Sequence
from typing_extensions import TypedDict
from functools import partial

try:
    from langchain import hub
except ImportError:  # system-site-packages langchain has no hub submodule
    from langchainhub import Client as _HubClient

    class hub:  # noqa: N801 — match langchain.hub API used below
        @staticmethod
        def pull(name):
            return _HubClient().pull(name)

from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph.message import add_messages
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI as _ChatOpenAI

from pydantic import BaseModel, Field

from langgraph.graph import END, StateGraph, START
from langgraph.prebuilt import ToolNode, tools_condition

import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))
gemini_api_key = os.getenv("OPENAI_API_KEY", "") or os.getenv("GEMINI_API_KEY", "")
qdrant_host = os.getenv("QDRANT_HOST", "local")
qdrant_api_key = os.getenv("QDRANT_API_KEY", "local")


class ChatGoogleGenerativeAI(_ChatOpenAI):
    """Map Gemini constructor args onto ChatOpenAI so the agent can run without Gemini."""

    def __init__(self, *args, **kwargs):
        kwargs.pop("streaming", None)
        model = kwargs.pop("model", None) or kwargs.pop("model_name", "gpt-4o")
        if str(model).startswith("gemini") or str(model).startswith("models/"):
            model = os.getenv("OPENAI_MODEL", "gpt-4o")
        kwargs["model"] = model
        kwargs.setdefault("api_key", gemini_api_key or None)
        super().__init__(*args, **kwargs)


class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]

# Edges
## Check Relevance
def grade_documents(state) -> Literal["generate", "rewrite"]:
    """
    Determines whether the retrieved documents are relevant to the question.

    Args:
        state (messages): The current state

    Returns:
        str: A decision for whether the documents are relevant or not
    """

    print("---CHECK RELEVANCE---")

    # Data model
    class grade(BaseModel):
        """Binary score for relevance check."""

        binary_score: str = Field(description="Relevance score 'yes' or 'no'")

    # LLM
    model = ChatGoogleGenerativeAI(api_key=gemini_api_key, temperature=0, model="gemini-2.0-flash", streaming=True)

    # LLM with tool and validation
    llm_with_tool = model.with_structured_output(grade)

    # Prompt
    prompt = PromptTemplate(
        template="""You are a grader assessing relevance of a retrieved document to a user question. \n 
        Here is the retrieved document: \n\n {context} \n\n
        Here is the user question: {question} \n
        If the document contains keyword(s) or semantic meaning related to the user question, grade it as relevant. \n
        Give a binary score 'yes' or 'no' score to indicate whether the document is relevant to the question.""",
        input_variables=["context", "question"],
    )

    # Chain
    chain = prompt | llm_with_tool

    messages = state.get("messages", [])
    if not messages:
        print("---DECISION: NO MESSAGES---")
        return "rewrite"
        
    last_message = messages[-1]

    question = messages[0].content if messages else ""
    docs = last_message.content if hasattr(last_message, 'content') else ""

    if not docs:
        print("---DECISION: NO DOCS---")
        return "rewrite"

    scored_result = chain.invoke({"question": question, "context": docs})

    score = scored_result.binary_score

    if score == "yes":
        print("---DECISION: DOCS RELEVANT---")
        return "generate"

    else:
        print("---DECISION: DOCS NOT RELEVANT---")
        print(score)
        return "rewrite"
    
# Nodes
## agent node
def agent(state, tools):
    """
    Invokes the agent model to generate a response based on the current state. Given
    the question, it will decide to retrieve using the retriever tool, or simply end.

    Args:
        state (messages): The current state

    Returns:
        dict: The updated state with the agent response appended to messages
    """
    print("---CALL AGENT---")
    messages = state["messages"]
    model = ChatGoogleGenerativeAI(api_key=gemini_api_key, temperature=0, streaming=True, model="gemini-2.0-flash")
    model = model.bind_tools(tools)
    response = model.invoke(messages)
    
    # We return a list, because this will get added to the existing list
    return {"messages": [response]}

## rewrite node
def rewrite(state):
    """
    Transform the query to produce a better question.

    Args:
        state (messages): The current state

    Returns:
        dict: The updated state with re-phrased question
    """

    print("---TRANSFORM QUERY---")
    messages = state["messages"]
    question = messages[0].content

    msg = [
        HumanMessage(
            content=f""" \n 
                    Look at the input and try to reason about the underlying semantic intent / meaning. \n 
                    Here is the initial question:
                    \n ------- \n
                    {question} 
                    \n ------- \n
                    Formulate an improved question: """,
        )
    ]

    # Grader
    model = ChatGoogleGenerativeAI(api_key=gemini_api_key, temperature=0, model="gemini-2.0-flash", streaming=True)
    response = model.invoke(msg)
    return {"messages": [response]}

## generate node
def generate(state):
    """
    Generate answer

    Args:
        state (messages): The current state

    Returns:
         dict: The updated state with re-phrased question
    """
    print("---GENERATE---")
    messages = state["messages"]
    question = messages[0].content
    last_message = messages[-1]

    docs = last_message.content

    # Initialize a Chat Prompt Template
    prompt_template = hub.pull("rlm/rag-prompt")

    # Initialize a Generator (i.e. Chat Model)
    chat_model = ChatGoogleGenerativeAI(api_key=gemini_api_key, model="gemini-2.0-flash", temperature=0, streaming=True)

    # Initialize a Output Parser
    output_parser = StrOutputParser()
    
    # RAG Chain
    rag_chain = prompt_template | chat_model | output_parser

    response = rag_chain.invoke({"context": docs, "question": question})
    
    return {"messages": [response]}

# graph function
def get_graph(retriever_tool):
    tools = [retriever_tool]  # Create tools list here
    
    # Define a new graph
    workflow = StateGraph(AgentState)

    # Use partial to pass tools to the agent function
    workflow.add_node("agent", partial(agent, tools=tools))
    
    # Rest of the graph setup remains the same
    retrieve = ToolNode(tools)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("rewrite", rewrite)  # Re-writing the question
    workflow.add_node(
        "generate", generate
    )  # Generating a response after we know the documents are relevant
    # Call agent node to decide to retrieve or not
    workflow.add_edge(START, "agent")

    # Decide whether to retrieve
    workflow.add_conditional_edges(
        "agent",
        # Assess agent decision
        tools_condition,
        {
            # Translate the condition outputs to nodes in our graph
            "tools": "retrieve",
            END: END,
        },
    )

    # Edges taken after the `action` node is called.
    workflow.add_conditional_edges(
        "retrieve",
        # Assess agent decision
        grade_documents,
    )
    workflow.add_edge("generate", END)
    workflow.add_edge("rewrite", "agent")

    # Compile
    graph = workflow.compile()

    return graph

def generate_message(graph, inputs):
    generated_message = ""

    for output in graph.stream(inputs):
        for key, value in output.items():
            if key == "generate" and isinstance(value, dict):
                generated_message = value.get("messages", [""])[0]
            elif key == "agent" and isinstance(value, dict):
                # If the agent responds directly without using tools
                response = value.get("messages", [None])[0]
                if response and not response.tool_calls:
                    generated_message = response.content
    
    return generated_message

def add_documents_to_qdrant(url, db):
    try:
        docs = WebBaseLoader(url).load()
        text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            chunk_size=100, chunk_overlap=50
        )
        doc_chunks = text_splitter.split_documents(docs)
        uuids = [str(uuid4()) for _ in range(len(doc_chunks))]
        db.add_documents(documents=doc_chunks, ids=uuids)
        return True
    except Exception as e:
        print(f"Error adding documents: {e}")
        return False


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
    kind = getattr(message, "type", None) or "ai"
    content = getattr(message, "content", "")
    if not isinstance(content, str):
        content = str(content)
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
        "content": content,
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


def run(text):
    # Qdrant/Gemini are unavailable in this environment; use local FAISS + OpenAI.
    # Intentional fault remains hub.pull("rlm/rag-prompt") in the generate node.
    from langchain_openai import OpenAIEmbeddings
    from langchain_community.vectorstores import FAISS
    if not gemini_api_key:
        raise RuntimeError("Set OPENAI_API_KEY in .env")
    embedding_model = OpenAIEmbeddings()
    db = FAISS.from_texts(
        [
            "Lilian Weng describes agent memory types: sensory memory, short-term memory, and long-term memory.",
            "LLM agents use tools, planning, and memory. Prompt engineering and adversarial attacks are common topics.",
        ],
        embedding_model,
    )
    retriever = db.as_retriever(search_type="similarity", search_kwargs={"k": 2})
    retriever_tool = create_retriever_tool(
        retriever,
        "retrieve_blog_posts",
        "Search and return information about blog posts on LLMs, LLM agents, prompt engineering, and adversarial attacks on LLMs.",
    )
    graph = get_graph(retriever_tool)
    steps = []
    for state in graph.stream(
        {"messages": [HumanMessage(content=text)]},
        stream_mode="values",
    ):
        steps.append([_record(message) for message in state["messages"]])
    return steps


def main():
    print(run("What does Lilian Weng say about the types of agent memory?"))


if __name__ == "__main__":
    main()
