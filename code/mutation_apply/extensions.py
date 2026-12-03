
from pathlib import Path
import libcst as cst
from libcst.metadata import MetadataWrapper,PositionProvider,ScopeProvider

class ExtensionFinder(cst.CSTVisitor):
    METADATA_DEPENDENCIES=(PositionProvider,ScopeProvider)
    def __init__(self,module,path,root,names):
        self.module=module;self.path=path;self.root=root;self.names=names;self.sites=[]
    def code(self,node):return self.module.code_for_node(node)
    def imported(self,name,node):
        scope=self.get_metadata(ScopeProvider,node,None)
        if scope is None:return None
        bindings=list(scope[name])
        # Avoid shadowed/reassigned imported names.
        if len(bindings)!=1:return None
        binding=getattr(bindings[0],"node",None)
        if isinstance(binding,cst.ImportFrom) and binding.module:
            for alias in binding.names if not isinstance(binding.names,cst.ImportStar) else []:
                local=alias.asname.name.value if alias.asname else self.code(alias.name)
                if local==name:return self.code(binding.module),self.code(alias.name)
        if isinstance(binding,cst.Import):
            for alias in binding.names:
                local=alias.asname.name.value if alias.asname else self.code(alias.name).split('.')[0]
                if local==name:return self.code(alias.name),''
        return None
    def constructor(self,func,node):
        if isinstance(func,cst.Name):return self.imported(func.value,node)
        if isinstance(func,cst.Attribute) and isinstance(func.value,cst.Name):
            imported=self.imported(func.value.value,node)
            if imported and imported[1]=='':return imported[0],func.attr.value
        return None
    def add(self,op,node,replacements,kind):
        if op not in self.names or not replacements:return
        position=self.get_metadata(PositionProvider,node)
        self.sites.append({'operator':op,'path':str(self.path),'relative':str(self.path.relative_to(self.root)),
            'line':position.start.line,'column':position.start.column,'role':'call','callee':self.code(node.func),
            'keyword':None,'current':self.code(node),'context':self.code(node)[:400],'simple':False,
            'extension_kind':kind,'extension_replacements':replacements})
    def import_for(self,name,module,node):
        imported=self.imported(name,node)
        if imported==(module,name):return None
        scope=self.get_metadata(ScopeProvider,node,None)
        if scope is not None and list(scope[name]):return False
        return {'module':module,'add':name,'remove':None}
    def bound_value(self,name,node):
        scope=self.get_metadata(ScopeProvider,node,None)
        bindings=list(scope[name]) if scope is not None else []
        if len(bindings)!=1:return None
        return self.bound_values.get((id(bindings[0].scope),name))
    def backend_expr(self,expr,node,prefix,seen=None):
        # Resolve actual imports/bindings, not variable-name guesses.
        seen=set() if seen is None else seen
        if id(expr) in seen:return False
        seen.add(id(expr))
        if isinstance(expr,cst.Name):
            imported=self.imported(expr.value,node)
            if imported:return imported[0].startswith(prefix)
            bound=self.bound_value(expr.value,node)
            return bound is not None and self.backend_expr(bound,bound,prefix,seen)
        if isinstance(expr,cst.BinaryOperation) and isinstance(expr.operator,cst.BitOr):
            return self.backend_expr(expr.left,node,prefix,seen) or self.backend_expr(expr.right,node,prefix,seen)
        if isinstance(expr,cst.Call):
            owner=self.constructor(expr.func,expr)
            if owner and owner[0].startswith(prefix):return True
            return isinstance(expr.func,cst.Attribute) and self.backend_expr(expr.func.value,expr,prefix,seen)
        if isinstance(expr,cst.Attribute):return self.backend_expr(expr.value,node,prefix,seen)
        return False
    def omitted_endpoint(self,node):
        if 'endpoint' not in self.names or any(a.star for a in node.args):return
        owner=self.constructor(node.func,node)
        if owner is None:return
        module,name=owner
        keyword=None
        if module=='openai' and name in {'OpenAI','AsyncOpenAI'}:keyword='base_url'
        elif module.startswith(('langchain_openai','langchain.chat_models','langchain.llms','langchain_community.chat_models','langchain_community.llms')) and name in {'ChatOpenAI','OpenAI'}:keyword='base_url'
        elif module.startswith('llama_index.llms.openai') and name=='OpenAI':keyword='api_base'
        if keyword is None:return
        present={a.keyword.value for a in node.args if a.keyword}
        if present & {'base_url','openai_api_base','api_base','azure_endpoint','endpoint'}:return
        # Loopback deliberately avoids sending credentials to a different provider.
        arg=cst.Arg(keyword=cst.Name(keyword),value=cst.SimpleString(repr('http://127.0.0.1:1/v1')))
        replacement=node.with_changes(args=[*node.args,arg])
        self.add('endpoint',node,[{'new_code':self.code(replacement),'import_edit':None}],'omitted-provider-base-url')
        if self.sites and self.sites[-1]['operator']=='endpoint':
            self.sites[-1].update(endpoint_keyword=keyword,endpoint_baseline='Provider/environment-resolved default; not queried',endpoint_mutation='Unreachable loopback endpoint')
    def input_dictionary(self,node):
        if 'input key' not in self.names or not isinstance(node.func,cst.Attribute) or node.func.attr.value not in {'invoke','ainvoke'}:return
        if not self.backend_expr(node.func.value,node,'langchain'):return
        # Only the runnable input dictionary, never config, tool output or prompts.
        target=next((a for a in node.args if not a.star and (a.keyword is None or a.keyword.value=='input')),None)
        if target is None or not isinstance(target.value,cst.Dict):return
        keys=[]
        for element in target.value.elements:
            if not isinstance(element,cst.DictElement) or not isinstance(element.key,cst.SimpleString):return
            try:value=element.key.evaluated_value
            except ValueError:return
            if not isinstance(value,str):return
            keys.append(value)
        replacements=[];edits=[]
        for index,old in enumerate(keys):
            new=next((v for v in ['context','question','human_input'] if v!=old and v not in keys),None)
            if new is None:continue
            elements=list(target.value.elements)
            elements[index]=elements[index].with_changes(key=cst.SimpleString(repr(new)))
            new_arg=target.with_changes(value=target.value.with_changes(elements=elements))
            args=[new_arg if a is target else a for a in node.args]
            replacements.append({'new_code':self.code(node.with_changes(args=args)),'import_edit':None})
            edits.append({'old_key':old,'new_key':new})
        self.add('input key',node,replacements,'langchain-runnable-input-key')
        if replacements:self.sites[-1]['input_key_edits']=edits
    def retrieval_wiring(self,node):
        if 'retriever tool' not in self.names:return
        owner=self.constructor(node.func,node)
        if owner and owner[0].startswith('llama_index') and owner[1] in {'FunctionAgent','ReActAgent','AgentWorkflow'}:
            target=next((a for a in node.args if a.keyword and a.keyword.value=='tool_retriever'),None)
            if target is not None and not (isinstance(target.value,cst.Name) and target.value.value=='None'):
                replacement=node.with_changes(args=[a.with_changes(value=cst.Name('None')) if a is target else a for a in node.args])
                self.add('retriever tool',node,[{'new_code':self.code(replacement),'import_edit':None}],'llamaindex-disable-tool-retriever')
        if not owner or not owner[0].startswith('llama_index') or owner[1] not in {'QueryEngineTool','EvalQueryEngineTool'}:return
        target=next((a for a in node.args if a.keyword and a.keyword.value=='query_engine'),None)
        if target is None:return
        scope=self.get_metadata(ScopeProvider,node,None);choices=[]
        # Only other real LlamaIndex query-engine bindings in this scope chain.
        for (scope_id,name),value in self.bound_values.items():
            if not isinstance(value,cst.Call) or not isinstance(value.func,cst.Attribute) or value.func.attr.value!='as_query_engine':continue
            bindings=list(scope[name]) if scope is not None else []
            if len(bindings)!=1 or id(bindings[0].scope)!=scope_id:continue
            if self.code(target.value)==name or not self.backend_expr(value,value,'llama_index'):continue
            replacement=node.with_changes(args=[a.with_changes(value=cst.Name(name)) if a is target else a for a in node.args])
            choices.append({'new_code':self.code(replacement),'import_edit':None})
        self.add('retriever tool',node,choices,'llamaindex-query-engine-tool-misrouting')
    def visit_Call(self,node):
        self.omitted_endpoint(node)
        self.input_dictionary(node)
        self.retrieval_wiring(node)
        # LlamaIndex memory factories share BaseMemory, but accept different kwargs.
        if isinstance(node.func,cst.Attribute) and node.func.attr.value=='from_defaults':
            owner=self.constructor(node.func.value,node)
            if owner and owner[0].startswith('llama_index.core.memory'):
                module,name=owner
                if name in {'ChatMemoryBuffer','VectorMemory'}:
                    alternate='VectorMemory' if name=='ChatMemoryBuffer' else 'ChatMemoryBuffer'
                    edit=self.import_for(alternate,'llama_index.core.memory',node)
                    if edit is not False:
                        self.add('memory module',node,[{'new_code':alternate+'.from_defaults()','import_edit':edit}], 'llamaindex-memory-swap')
                elif name=='SimpleComposableMemory':
                    primary=next((a.value for a in node.args if a.keyword and a.keyword.value=='primary_memory'),None)
                    if primary is not None:
                        self.add('memory module',node,[{'new_code':self.code(primary),'import_edit':None}], 'llamaindex-remove-secondary-memory')
        owner=self.constructor(node.func,node)
        if owner and owner[0].startswith('langgraph.checkpoint.memory') and owner[1] in {'MemorySaver','InMemorySaver'}:
            self.add('memory module',node,[{'new_code':'None','import_edit':None}],'langgraph-disable-checkpoint-memory')
        # Empty initialization retains the real vector-store implementation and
        # embedding object. It omits loading the original documents.
        if isinstance(node.func,cst.Attribute) and node.func.attr.value in {'from_documents','from_texts'}:
            owner=self.constructor(node.func.value,node)
            if owner and owner[1]=='InMemoryVectorStore' and owner[0].startswith('langchain'):
                positional=[a for a in node.args if a.keyword is None and not a.star]
                embedding=next((a.value for a in node.args if a.keyword and a.keyword.value=='embedding'),None)
                if embedding is None and len(positional)>=2:embedding=positional[1].value
                if embedding is not None and not any(a.star for a in node.args):
                    replacement=self.code(node.func.value)+'(embedding='+self.code(embedding)+')'
                    self.add('vector store',node,[{'new_code':replacement,'import_edit':None}],'inmemory-vectorstore-empty-initialization')
        # Modern OpenAI SDK: client.chat.completions.create <-> client.completions.create.
        if not isinstance(node.func,cst.Attribute) or node.func.attr.value!='create':return
        resource=node.func.value
        if not isinstance(resource,cst.Attribute) or resource.attr.value!='completions':return
        base=resource.value;chat=isinstance(base,cst.Attribute) and base.attr.value=='chat'
        client=base.value if chat else base
        if not isinstance(client,cst.Name):return
        scope=self.get_metadata(ScopeProvider,client,None)
        bindings=list(scope[client.value]) if scope is not None else []
        if len(bindings)!=1:return
        call=self.client_initializers.get((id(bindings[0].scope),client.value))
        if call is None:return
        owner=self.constructor(call.func,call)
        if not owner or owner[0]!='openai' or owner[1] not in {'OpenAI','AsyncOpenAI','AzureOpenAI','AsyncAzureOpenAI'}:return
        target=cst.Attribute(value=client,attr=cst.Name('completions')) if chat else cst.Attribute(value=cst.Attribute(value=client,attr=cst.Name('chat')),attr=cst.Name('completions'))
        replacement=node.with_changes(func=node.func.with_changes(value=target))
        self.add('completions endpoint',node,[{'new_code':self.code(replacement),'import_edit':None}],'openai-sdk-resource-endpoint')
    def visit_Assign(self,node):
        if len(node.targets)!=1 or not isinstance(node.targets[0].target,cst.Name) or not isinstance(node.value,cst.Call):return
        name=node.targets[0].target.value;scope=self.get_metadata(ScopeProvider,node.targets[0].target,None)
        self.client_initializers[(id(scope),name)]=node.value
    def visit_AnnAssign(self,node):
        if isinstance(node.target,cst.Name) and isinstance(node.value,cst.Call):
            scope=self.get_metadata(ScopeProvider,node.target,None);self.client_initializers[(id(scope),node.target.value)]=node.value

class _BindingValues(cst.CSTVisitor):
    METADATA_DEPENDENCIES=(ScopeProvider,)
    def __init__(self):self.values={}
    def visit_Assign(self,node):
        if len(node.targets)==1 and isinstance(node.targets[0].target,cst.Name):
            name=node.targets[0].target
            scope=self.get_metadata(ScopeProvider,name,None)
            self.values[(id(scope),name.value)]=node.value
    def visit_AnnAssign(self,node):
        if isinstance(node.target,cst.Name) and node.value is not None:
            scope=self.get_metadata(ScopeProvider,node.target,None)
            self.values[(id(scope),node.target.value)]=node.value

def extension_sites(module,path:Path,root:Path,specs):
    wrapper=MetadataWrapper(module)
    bindings=_BindingValues()
    wrapper.visit(bindings)
    finder=ExtensionFinder(module,path,root,{s.name for s in specs})
    finder.bound_values=bindings.values
    finder.client_initializers={key:value for key,value in bindings.values.items() if isinstance(value,cst.Call)}
    wrapper.visit(finder)
    return finder.sites
