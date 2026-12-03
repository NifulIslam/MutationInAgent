import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).with_name(".env"))
EXAMPLE_INPUT = "Where is Aster Research based?"


import tempfile
from llama_index import Document, ServiceContext, StorageContext, VectorStoreIndex, load_index_from_storage
from llama_index.embeddings import LangchainEmbedding
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.chat_models import ChatOpenAI
from llama_index.llms import openai_utils
import re

openai_utils.OPENAI_API_KEY_FORMAT = re.compile(r"^sk-[A-Za-z0-9_-]{20,}$")


def create_service_context():
    model_path = os.getenv("EMBEDDING_MODEL_PATH", "sentence-transformers/all-MiniLM-L6-v2")
    embed_model = LangchainEmbedding(HuggingFaceEmbeddings(model_name=model_path, model_kwargs={"device": "cpu"}))
    llm = ChatOpenAI(model_name="gpt-4", temperature=0)
    return ServiceContext.from_defaults(llm=llm, embed_model=embed_model)


def reload_index(storage_context, service_context):
    return load_index_from_storage(storage_context=storage_context, index_id="local-facts", service_context=service_context)


def run_code(input_text: str) -> str:
    context = create_service_context()
    paragraphs = Path(__file__).with_name("facts.txt").read_text().split("\n\n")
    documents = [Document(text=text) for text in paragraphs if text.strip()]
    with tempfile.TemporaryDirectory(prefix="li-7221-") as directory:
        storage = StorageContext.from_defaults()
        index = VectorStoreIndex.from_documents(documents, service_context=context, storage_context=storage)
        index.set_index_id("local-facts")
        index.storage_context.persist(persist_dir=directory)
        stored = StorageContext.from_defaults(persist_dir=directory)
        loaded = reload_index(stored, context)
        nodes = loaded.as_retriever(similarity_top_k=2).retrieve(input_text)
        return "\n".join(node.node.get_content() for node in nodes)


def run(text: str):
    human = {"type": "human", "content": text}
    try:
        value = run_code(text)
    except Exception as exc:
        import traceback
        return [[human], [human, {"type": "error", "status": "application_error",
            "content": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}]]
    return [[human], [human, {"type": "ai", "content": str(value), "tool_calls": []}]]


if __name__ == "__main__":
    import sys
    print(run(sys.argv[1] if len(sys.argv) > 1 else EXAMPLE_INPUT))
