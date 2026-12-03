from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from pathlib import Path


# Hidden defaults for constructors this dataset actually calls.
@dataclass(frozen=True)
class DefaultParam:
    module: str
    callable: str
    parameter: str
    operator: str
    default: str
    aliases: tuple[str, ...]
    applies: bool
    source: str


_DEFAULT_CSV = 'module,callable,parameter,operator,default,aliases,applies,source\nlangchain.chat_models,ChatOpenAI,model_name,model name,"""gpt-3.5-turbo""",model|model_name,yes,Legacy ChatOpenAI default model\nlangchain.chat_models.openai,ChatOpenAI,model_name,model name,"""gpt-3.5-turbo""",model|model_name,yes,Legacy ChatOpenAI default model\nlangchain_community.chat_models,ChatOpenAI,model_name,model name,"""gpt-3.5-turbo""",model|model_name,yes,Community ChatOpenAI default model\nlangchain_community.chat_models.openai,ChatOpenAI,model_name,model name,"""gpt-3.5-turbo""",model|model_name,yes,Community ChatOpenAI default model\nlangchain_openai,ChatOpenAI,model,model name,"""gpt-3.5-turbo""",model|model_name,yes,"langchain-openai 1.7.2 and 0.3.35: model field default"\nlangchain_openai,ChatOpenAI,temperature,temperature,None,temperature,yes,"langchain-openai 1.7.2 and 0.3.35: temperature field default None"\nlangchain_openai,ChatOpenAI,max_retries,max_retries,None,max_retries,yes,"langchain-openai 1.7.2 and 0.3.35: max_retries field default None"\nlangchain_openai,ChatOpenAI,stop_sequences,stop sequence,None,stop|stop_sequences,yes,"langchain-openai 1.7.2 and 0.3.35: stop_sequences field default None"\nlangchain_openai,ChatOpenAI,base_url,endpoint,None,azure_endpoint|openai_api_base|base_url|endpoint,no,"langchain-openai 1.7.2 and 0.3.35: base_url field default None. Insert only when base_url is already written in the call."\nlangchain_openai,ChatOpenAI,max_completion_tokens,max tokens,None,max_tokens|max_completion_tokens,no,"ChatOpenAI has max_completion_tokens, not max_tokens. The operator name is not this parameter, so it is not inserted."\nlangchain_openai,OpenAIEmbeddings,model,embedding model,"""text-embedding-ada-002""",embed_model|embedding_model|model_name|model,yes,"langchain-openai 1.7.2: OpenAIEmbeddings.model default"\nlangchain_openai,OpenAIEmbeddings,dimensions,embedding dimension,None,size|dimension|embedding_dimension|dimensions,yes,"langchain-openai 1.7.2: dimensions field default None"\nlangchain_openai,OpenAIEmbeddings,chunk_size,chunk size,1000,chunk_size|chunk_size_limit,yes,"langchain-openai 1.7.2: embeddings request batch size, not a text-splitter chunk"\nlangchain_openai,OpenAIEmbeddings,max_retries,max_retries,2,max_retries,yes,"langchain-openai 1.7.2: OpenAIEmbeddings.max_retries default 2"\nllama_index.llms.openai,OpenAI,model,model name,"""gpt-3.5-turbo""",model|model_name,yes,"llama-index-llms-openai 0.8.3: DEFAULT_OPENAI_MODEL"\nllama_index.llms.openai,OpenAI,temperature,temperature,0.1,temperature,yes,"llama-index-core 0.14.25: DEFAULT_TEMPERATURE is 0.1"\nllama_index.llms.openai,OpenAI,max_tokens,max tokens,None,max_tokens|num_output|num_outputs,yes,"llama-index-llms-openai 0.8.3: max_tokens field default None"\nllama_index.llms.openai,OpenAI,max_retries,max_retries,3,max_retries,yes,"llama-index-llms-openai 0.8.3: max_retries field default 3"\nllama_index.llms.openai,OpenAI,system_prompt,prompt template,None,template|prompt|system_prompt,yes,"llama-index-llms-openai 0.8.3: system_prompt field default None"\nllama_index.llms.openai,OpenAI,api_base,endpoint,None,azure_endpoint|openai_api_base|base_url|endpoint|api_base,no,"llama-index-llms-openai 0.8.3: api_base field default None. Insert only when the endpoint keyword is already written in the call."\nllama_index.llms.openai,OpenAI,context_window,context window,derived,context_window|num_ctx|n_ctx|max_input_size,no,"Not a constructor argument. LlamaIndex sets context_window from the model name."\nllama_index.core.agent.workflow,FunctionAgent,system_prompt,prompt template,None,template|prompt|system_prompt,yes,"llama-index-core 0.14.25: FunctionAgent.system_prompt default None"\nllama_index.core.agent.workflow,ReActAgent,system_prompt,prompt template,None,template|prompt|system_prompt,yes,"llama-index-core 0.14.25: ReActAgent.system_prompt default None"\nllama_index.core.agent.workflow,AgentWorkflow.from_tools_or_functions,system_prompt,prompt template,None,template|prompt|system_prompt,yes,"llama-index-core 0.14.25: from_tools_or_functions system_prompt default None"\nlangchain.agents,AgentExecutor,max_iterations,max_iterations,15,max_iterations,yes,"langchain 0.3.30: AgentExecutor.max_iterations default 15"\nlangchain.agents,AgentExecutor,handle_parsing_errors,handle_parsing_errors,False,handle_parsing_errors,yes,"langchain 0.3.30: AgentExecutor.handle_parsing_errors default False"\nlanggraph.prebuilt,create_react_agent,prompt,prompt template,None,template|prompt|system_prompt,yes,"langgraph 0.6.11: create_react_agent prompt default None"\nlangchain_core.vectorstores,as_retriever,search_type,search type,"""similarity""",search_type,yes,"langchain-core 1.6.10: VectorStoreRetriever.search_type default similarity"\nlangchain_core.vectorstores,similarity_search,k,top_k,4,k|top_k|top_k_results,no,"k=4 is the default of similarity_search. as_retriever does not accept a bare k argument."\nllama_index.core,as_retriever,similarity_top_k,top_k,2,k|top_k|top_k_results|similarity_top_k,yes,"llama-index-core 0.14.25: VectorIndexRetriever DEFAULT_SIMILARITY_TOP_K is 2"\nllama_index.core,as_query_engine,similarity_top_k,top_k,2,k|top_k|top_k_results|similarity_top_k,yes,"as_query_engine forwards kwargs to as_retriever, whose default similarity_top_k is 2"\n'


def load_defaults(path: Path | None = None) -> list[DefaultParam]:
    rows = []
    with (
        path.open(newline="") if path is not None else io.StringIO(_DEFAULT_CSV)
    ) as handle:
        for record in csv.DictReader(handle):
            aliases = tuple(part for part in record["aliases"].split("|") if part)
            rows.append(
                DefaultParam(
                    module=record["module"],
                    callable=record["callable"],
                    parameter=record["parameter"],
                    operator=record["operator"],
                    default=record["default"],
                    aliases=aliases,
                    applies=record["applies"].strip().lower() == "yes",
                    source=record["source"],
                )
            )
    return rows


DEFAULTS = tuple(row for row in load_defaults() if row.applies)
