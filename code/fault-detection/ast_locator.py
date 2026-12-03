
from __future__ import annotations
import argparse,ast,json,re
from pathlib import Path

def normalize(operator):
    name=re.sub(r'[ _]+','-',operator.strip().lower())
    return {'agent-tools':'retriever-tool','tools':'retriever-tool','prompttemplate':'prompt-template','model-parameters':'model-parameter'}.get(name,name)

def dotted(node):
    if isinstance(node,ast.Name):return node.id
    if isinstance(node,ast.Attribute):return dotted(node.value)+'.'+node.attr
    return ''

def locate_source(source,operator,filename='<source>'):
    tree=ast.parse(source,filename=filename);op=normalize(operator);parents={c:n for n in ast.walk(tree) for c in ast.iter_child_nodes(n)}
    aliases={};bindings={};candidates={}
    for n in ast.walk(tree):
        if isinstance(n,(ast.Import,ast.ImportFrom)):
            for a in n.names:aliases[a.asname or a.name.split('.')[-1]]=(n.module+'.' if isinstance(n,ast.ImportFrom) and n.module else '')+a.name
        if isinstance(n,(ast.Assign,ast.AnnAssign)):
            for target in n.targets if isinstance(n,ast.Assign) else [n.target]:
                if isinstance(target,ast.Name):bindings.setdefault(target.id,[]).append((n,n.value))
    def scope(n):
        while n in parents:
            n=parents[n]
            if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):return n
        return tree
    def resolve(name,at):
        values=bindings.get(name,[]);local=[v for v in values if scope(v[0]) is scope(at) and v[0].lineno<=at.lineno]
        if local:return [max(local,key=lambda v:v[0].lineno)]
        return [v for v in values if scope(v[0]) is tree]
    def add(node,score,kind,reason):
        if node is None or not hasattr(node,'lineno'):return
        key=(node.lineno,node.col_offset,node.end_lineno,node.end_col_offset)
        row={'line':node.lineno,'end_line':node.end_lineno,'column':node.col_offset,'end_column':node.end_col_offset,'node_type':type(node).__name__,'kind':kind,'relevance':score,'reasons':[reason],'source':ast.get_source_segment(source,node)}
        if key in candidates:
            old=candidates[key];old['relevance']=max(old['relevance'],score)
            if reason not in old['reasons']:old['reasons'].append(reason)
        else:candidates[key]=row
    def trace(expr,at,score,seen=None):
        seen=set() if seen is None else seen
        for node in ast.walk(expr):
            if isinstance(node,ast.Name) and node.id not in seen:
                seen.add(node.id)
                for assignment,value in resolve(node.id,at):
                    if value is not None:
                        add(value,score+2 if isinstance(value,(ast.Constant,ast.List,ast.Tuple,ast.Dict)) else score,'definition','Definition feeding the operator: '+node.id)
                        trace(value,assignment,score-1,seen)
    model_calls={'ChatOpenAI','OpenAI','ChatGoogleGenerativeAI','HuggingFacePipeline','from_pretrained','pipeline','AutoModelForCausalLM','AutoTokenizer'}
    for n in ast.walk(tree):
        if isinstance(n,ast.Call):
            name=dotted(n.func);parts=name.split('.');full=aliases.get(parts[0],parts[0])+('.'+'.'.join(parts[1:]) if len(parts)>1 else '');last=full.split('.')[-1]
            is_model=last in model_calls or any(v in full for v in ['ChatOpenAI','HuggingFace','AutoModel','AutoTokenizer'])
            is_agent=last=='initialize_agent' or (last.startswith('create_') and last.endswith('_agent')) or last in ['OpenAIFunctionsAgent','ZeroShotAgent','ConversationalChatAgent']
            for kw in n.keywords:
                key=kw.arg
                matched=False;score=110
                if op=='agent-type' and key=='agent' and last=='initialize_agent':matched=True;score=130
                elif op=='model-name' and key in ['model','model_name','model_id','repo_id'] and is_model:matched=True;trace(kw.value,n,125)
                elif op=='memory-module' and key=='memory':matched=True;trace(kw.value,n,120)
                elif op=='retriever-tool' and key=='tools' and (is_agent or last=='AgentExecutor'):matched=True;trace(kw.value,n,125)
                elif op=='model-parameter' and key in ['model_kwargs','pipeline_kwargs','device','device_map','temperature','max_new_tokens','reasoning_effort'] and is_model:matched=True;trace(kw.value,n,120)
                elif op in ['temperature','top-p','top-k','max-tokens','max-iterations','max-retries','stop-sequence'] and key in {'temperature':['temperature'],'top-p':['top_p'],'top-k':['top_k','k'],'max-tokens':['max_tokens','max_new_tokens'],'max-iterations':['max_iterations'],'max-retries':['max_retries'],'stop-sequence':['stop','stop_sequences']}[op]:matched=True
                elif op=='endpoint' and key in ['use_responses_api','base_url','api_base','openai_api_base','endpoint']:matched=True;score=130
                if matched:add(kw.value,score,'argument',f'{key} argument to {name}')
            if op=='agent-type' and is_agent:add(n.func,120,'factory','Agent construction selects the agent implementation')
            if op=='memory-module' and last.endswith('Memory'):add(n.func,130,'constructor','Memory implementation')
            if op=='retriever-tool' and last in ['create_retriever_tool','Tool','StructuredTool']:add(n.func,110,'factory','Tool construction')
            if op=='prompt-variable' and last=='MessagesPlaceholder':
                critical=any(isinstance(v,ast.Constant) and v.value=='agent_scratchpad' for v in list(n.args)+[k.value for k in n.keywords])
                add(n,140 if critical else 125,'placeholder','Prompt message placeholder; verify expected value type')
            if op=='prompt-template' and (last in ['from_template','from_messages','PromptTemplate','ChatPromptTemplate'] or last=='pull' and ('hub' in full.lower())):
                add(n,125,'template-construction','Prompt construction or repository prompt lookup')
            if op=='endpoint':
                if 'completions.create' in full or 'responses.create' in full:add(n.func,135,'endpoint-call','Explicit endpoint invocation')
                if last in ['ChatOpenAI','OpenAI']:add(n,90,'insertion-anchor','Client construction; endpoint setting may be absent')
                for kw in n.keywords:
                    if kw.arg is None and last in ['ChatOpenAI','OpenAI']:trace(kw.value,n,105)
        if isinstance(n,(ast.Assign,ast.AnnAssign)):
            targets=n.targets if isinstance(n,ast.Assign) else [n.target];names=[dotted(t) for t in targets];value=n.value
            for name in names:
                low=name.lower()
                if op=='model-name' and low in ['model_name','model_id','model_options','model_names','model_list','selected_model']:
                    add(value,120,'definition','Model selection definition: '+name)
                if op=='retriever-tool' and low in ['tools','toolkit','retriever_tool']:
                    add(value,135 if isinstance(value,(ast.List,ast.Tuple)) and not value.elts else 115,'definition','Agent tool configuration: '+name)
                if op=='model-parameter' and low.endswith('model_kwargs'):add(value,135,'parameter-container','Model parameters; absent keys can be added here')
                if op=='endpoint' and low.endswith('llm_kwargs'):add(value,110,'insertion-anchor','Client keyword dictionary; endpoint option may be absent')
                if op=='prompt-template' and (low in ['prompt','template','system_prompt','prompt_template','human_msg'] or low.endswith('_template')):
                    if isinstance(value,(ast.Constant,ast.JoinedStr,ast.Call)):add(value,130 if isinstance(value,(ast.Constant,ast.JoinedStr)) else 120,'template-definition','Prompt definition: '+name)
        if op=='prompt-variable' and isinstance(n,ast.Constant) and isinstance(n.value,str) and re.search(r'\{[a-zA-Z_]\w*\}',n.value):add(n,70,'template-variables','Template containing substitution variables')
    rows=sorted(candidates.values(),key=lambda r:(-r['relevance'],r['line'],r['column']))
    for rank,row in enumerate(rows,1):row['rank']=rank
    return {'file':filename,'operator':op,'status':'located' if rows else 'not_found','candidate_count':len(rows),'candidates':rows,'note':'Static operator locations, not proof of fault. Definitions may be multiple; missing settings yield insertion anchors. No source imports, execution, fixed code or comments are used.'}

def locate_file(path,operator):
    path=Path(path).resolve();return locate_source(path.read_text(),operator,str(path))

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('--operator',required=True);p.add_argument('--out',type=Path);args=p.parse_args(argv)
    path=args.source/'run_buggy.py' if args.source.is_dir() else args.source
    result=locate_file(path,args.operator);text=json.dumps(result,indent=2)
    if args.out:args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_text(text+'\n')
    print(text)
if __name__=='__main__':main()
