from __future__ import annotations

from dataclasses import dataclass

# each operator (with numaric limits) has a bounds that specifies the range of values it can take. It is used inside OperatorSpec
@dataclass(frozen=True)
class Bounds:
    kind: str
    low: float | None = None
    high: float | None = None
    low_exclusive: bool = False
    high_exclusive: bool = False
    allow_none: bool = False


# each operator has a OperatorSpec that specifies the it's options

@dataclass(frozen=True)
class OperatorSpec:
    name: str
    kind: str
    range_text: str
    arg_names: tuple[str, ...] = ()
    callees: tuple[str, ...] = ()
    callee_filter: tuple[str, ...] = ()
    dict_keys: tuple[str, ...] = ()
    domain: tuple[str, ...] = ()
    bounds: Bounds | None = None
    open_ended: bool = False
    role: str = "value"
    import_modules: tuple[tuple[str, str], ...] = ()

#constructor
def _enum(name: str, range_text: str, domain: tuple[str, ...], **kwargs) -> OperatorSpec:
    return OperatorSpec(name=name, kind="enum", range_text=range_text, domain=domain, **kwargs)

#constructor
def _number(name: str, range_text: str, bounds: Bounds, **kwargs) -> OperatorSpec:
    return OperatorSpec(name=name, kind="number", range_text=range_text, bounds=bounds, **kwargs)


OPERATORS: tuple[OperatorSpec, ...] = (
    _enum(
        "agent type",
        "zero-shot-react-description | react-docstore | self-ask-with-search | "
        "conversational-react-description | chat-zero-shot-react-description | "
        "chat-conversational-react-description | structured-chat-zero-shot-react-description | "
        "openai-functions | openai-multi-functions",
        (
            "zero-shot-react-description",
            "react-docstore",
            "self-ask-with-search",
            "conversational-react-description",
            "chat-zero-shot-react-description",
            "chat-conversational-react-description",
            "structured-chat-zero-shot-react-description",
            "openai-functions",
            "openai-multi-functions",
        ),
        arg_names=("agent", "agent_type"),
        callee_filter=(
            "initialize_agent",
            "create_react_agent",
            "create_openai_functions_agent",
            "create_openai_tools_agent",
            "create_structured_chat_agent",
            "create_self_ask_with_search_agent",
            "create_conversational_retrieval_agent",
        ),
    ),
    _enum(
        "chain type",
        "LLMChain | ConversationChain | SequentialChain | RetrievalQA | "
        "ConversationalRetrievalChain | ConstitutionalChain | APIChain | LLMMathChain",
        (
            "LLMChain",
            "ConversationChain",
            "SequentialChain",
            "RetrievalQA",
            "ConversationalRetrievalChain",
            "ConstitutionalChain",
            "APIChain",
            "LLMMathChain",
        ),
        role="callee",
    ),
    _number(
        "chunk overlap",
        "int >= 0 (default 200)",
        Bounds("int", low=0),
        arg_names=("chunk_overlap", "max_chunk_overlap"),
    ),
    _number(
        "chunk size",
        "int >= 1 (default 4000)",
        Bounds("int", low=1),
        arg_names=("chunk_size", "chunk_size_limit"),
    ),
    _enum(
        "completions endpoint",
        "/v1/completion, /v1/chat/completions",
        ("/v1/completions", "/v1/chat/completions"),
        arg_names=(),
        role="substring",
    ),
    _number(
        "context window",
        "int >= 1",
        Bounds("int", low=1),
        arg_names=("context_window", "num_ctx", "n_ctx", "max_input_size"),
    ),
    OperatorSpec(
        name="embedding argument",
        kind="structural",
        range_text="Chroma(embedding_function) | add_texts",
        domain=("embedding_function",),
        arg_names=("embedding_function", "embedding"),
        callees=("Chroma", "add_texts"),
        role="callee",
        open_ended=True,
    ),
    _enum(
        "embedding dimension",
        "1536 (ada-002, 3-small) | 3072 (3-large)",
        ("1536", "3072"),
        arg_names=("size", "dimension", "embedding_dimension"),
        callee_filter=(
            "FakeEmbeddings",
            "OpenAIEmbeddings",
            "HuggingFaceEmbeddings",
            "SentenceTransformerEmbeddings",
            "VectorParams",
            "Embeddings",
        ),
    ),
    _enum(
        "embedding model",
        "default (OpenAI) | HuggingFace BAAI/bge-small-en-v1.5",
        ("default", "local", "BAAI/bge-small-en-v1.5"),
        arg_names=("embed_model", "embedding_model", "model_name"),
        callee_filter=(
            "HuggingFaceEmbeddings",
            "SentenceTransformerEmbeddings",
            "OpenAIEmbeddings",
            "SentenceTransformer",
            "FakeEmbeddings",
        ),
        role="value",
    ),
    _enum(
        "endpoint",
        "https://example.openai.azure.com/ | https://contoso.openai.azure.com/ | "
        "https://my-resource.openai.azure.com/",
        (
            "https://example.openai.azure.com/",
            "https://contoso.openai.azure.com/",
            "https://my-resource.openai.azure.com/",
        ),
        arg_names=("azure_endpoint", "openai_api_base", "base_url", "endpoint"),
    ),
    _enum(
        "input key",
        "placeholders | context | question",
        ("context", "question", "human_input"),
        arg_names=("input_key",),
    ),
    _number(
        "max length",
        "max length < max_position_embeddings",
        Bounds("int", low=1),
        arg_names=("max_length",),
        open_ended=True,
    ),
    _number(
        "max tokens",
        "max_tokens <= 4097",
        Bounds("int", low=1, high=4097),
        arg_names=("max_tokens", "num_output", "num_outputs"),
    ),
    _enum(
        "memory module",
        "ChatMessageHistory | ConversationBufferMemory | ConversationBufferWindowMemory | "
        "ConversationTokenBufferMemory | ConversationSummaryMemory | "
        "ConversationSummaryBufferMemory | ConversationKGMemory | VectorStoreRetrieverMemory",
        (
            "ChatMessageHistory",
            "ConversationBufferMemory",
            "ConversationBufferWindowMemory",
            "ConversationTokenBufferMemory",
            "ConversationSummaryMemory",
            "ConversationSummaryBufferMemory",
            "ConversationKGMemory",
            "VectorStoreRetrieverMemory",
        ),
        role="callee",
    ),
    _enum(
        "model class",
        "AzureOpenAI | ChatOpenAI",
        ("AzureOpenAI", "ChatOpenAI"),
        role="callee",
        import_modules=(
            ("AzureOpenAI", "langchain.llms"),
            ("ChatOpenAI", "langchain.chat_models"),
        ),
    ),
    _enum(
        "model name",
        "gpt-5.2-2025-12-11 | gpt-5.4-mini-2026-03-17 | gpt-5.4-2026-03-05 | gpt-5.5-2026-04-23",
        (
            "gpt-5.2-2025-12-11",
            "gpt-5.4-mini-2026-03-17",
            "gpt-5.4-2026-03-05",
            "gpt-5.5-2026-04-23",
        ),
        arg_names=("model", "model_name"),
    ),
    _enum(
        "model parameter",
        "model | engine",
        ("model", "engine"),
        arg_names=("model", "engine"),
        role="keyword",
    ),
    OperatorSpec(
        name="prompt template",
        kind="structural",
        range_text="",
        arg_names=("template", "prompt", "system_prompt"),
        callees=("PromptTemplate", "ChatPromptTemplate", "from_template"),
        role="value",
        open_ended=True,
    ),
    OperatorSpec(
        name="prompt variable",
        kind="structural",
        range_text="placeholders | context | question",
        domain=("context", "question"),
        arg_names=("template",),
        role="placeholder",
        open_ended=True,
    ),
    _enum(
        "quantization",
        "load_in_8bit | load_in_4bit",
        ("load_in_8bit", "load_in_4bit"),
        arg_names=("load_in_8bit", "load_in_4bit"),
        role="keyword",
    ),
    _enum(
        "retriever tool",
        "create_retriever_tool | aformat_document | format_document",
        ("create_retriever_tool", "aformat_document", "format_document"),
        role="callee",
    ),
    _enum(
        "search type",
        "similarity | mmr | similarity_score_threshold",
        ("similarity", "mmr", "similarity_score_threshold"),
        arg_names=("search_type",),
    ),
    _enum(
        "separator",
        '["\\n\\n", "\\n", " ", ""]',
        ('["\\n\\n", "\\n", " ", ""]', '["\\n"]', '[""]', '"\\n\\n"'),
        arg_names=("separator", "separators"),
    ),
    OperatorSpec(
        name="service context",
        kind="structural",
        range_text="llm_predictor, prompt_helper, embed_model, chunk_size, context_window, num_output",
        callees=("ServiceContext", "from_defaults"),
        arg_names=("service_context",),
        role="value",
        open_ended=True,
    ),
    OperatorSpec(
        name="stop sequence",
        kind="string",
        range_text='["\\n"] | ["Observation:"] | ["\\nObservation:", "\\nFinal Answer:"]',
        arg_names=("stop", "stop_sequences"),
        open_ended=True,
    ),
    _number(
        "temperature",
        "0 to 2",
        Bounds("float", low=0, high=2),
        arg_names=("temperature",),
    ),
    _enum(
        "text splitter",
        "CharacterTextSplitter | RecursiveCharacterTextSplitter | TokenTextSplitter | "
        "SentenceTransformersTokenTextSplitter | HTMLHeaderTextSplitter | "
        "MarkdownHeaderTextSplitter | NLTKTextSplitter | SpacyTextSplitter | RecursiveJsonSplitter",
        (
            "CharacterTextSplitter",
            "RecursiveCharacterTextSplitter",
            "TokenTextSplitter",
            "SentenceTransformersTokenTextSplitter",
            "HTMLHeaderTextSplitter",
            "MarkdownHeaderTextSplitter",
            "NLTKTextSplitter",
            "SpacyTextSplitter",
            "RecursiveJsonSplitter",
        ),
        role="callee",
    ),
    _enum(
        "tokenizer",
        "bert-base-uncased | bert-base-cased | roberta-base | distilbert-base-uncased | cl100k_base",
        (
            "bert-base-uncased",
            "bert-base-cased",
            "roberta-base",
            "distilbert-base-uncased",
            "cl100k_base",
        ),
        arg_names=("tokenizer", "encoding_name"),
        callee_filter=(
            "AutoTokenizer",
            "XLMRobertaTokenizerFast",
            "from_pretrained",
            "Tokenizer",
            "tiktoken",
        ),
    ),
    _number(
        "top_k",
        "k is an int >= 1. default is 4",
        Bounds("int", low=1),
        arg_names=("k", "top_k", "top_k_results", "similarity_top_k"),
        dict_keys=("k", "similarity_top_k"),
    ),
    _enum(
        "vector store",
        "Pinecone.from_texts | Pinecone.from_existing_index",
        ("from_texts", "from_existing_index"),
        role="callee",
        callee_filter=("Pinecone",),
    ),
    OperatorSpec(
        name="handle_parsing_errors",
        kind="bool",
        range_text="True | False",
        domain=("True", "False"),
        arg_names=("handle_parsing_errors",),
    ),
    _number(
        "max_iterations",
        "None | max_iterations > 1",
        Bounds("int", low=1, low_exclusive=True, allow_none=True),
        arg_names=("max_iterations",),
    ),
    _number(
        "max_retries",
        "max_retries > 1",
        Bounds("int", low=1, low_exclusive=True),
        arg_names=("max_retries",),
    ),
)


BY_NAME = {spec.name: spec for spec in OPERATORS}

# parsers used in case user wants to specify a list of operators
def parse_operator_list(names: list[str] | None) -> list[OperatorSpec]:
    if not names:
        return list(OPERATORS)
    chosen = []
    for name in names:
        key = name.strip().lower()
        match = next((spec for spec in OPERATORS if spec.name.lower() == key), None)
        if match is None:
            known = ", ".join(spec.name for spec in OPERATORS)
            raise SystemExit(f"unknown operator {name!r}. Known operators: {known}")
        chosen.append(match)
    return chosen


def parse_ranges(items: list[str] | None) -> dict[str, str]:
    
    ranges: dict[str, str] = {}
    for item in items or []:
        if "=" not in item:
            raise SystemExit(
                f"--range {item!r} must be operator=value, for example temperature=1.5"
            )
        name, value = item.split("=", 1)
        key = name.strip().lower()
        match = next((spec.name for spec in OPERATORS if spec.name.lower() == key), None)
        if match is None:
            known = ", ".join(spec.name for spec in OPERATORS)
            raise SystemExit(f"unknown operator in --range {name!r}. Known operators: {known}")
        if not value.strip():
            raise SystemExit(f"--range for {match} is empty")
        ranges[match] = value.strip()
    return ranges
