
import argparse,ast,csv,difflib,json,statistics,time
from pathlib import Path
from ast_locator import locate_file

def executable_lines(source):
    tree=ast.parse(source);ignored=set()
    for node in ast.walk(tree):
        if isinstance(node,ast.Expr) and isinstance(node.value,ast.Constant) and isinstance(node.value.value,str):ignored.update(range(node.lineno,node.end_lineno+1))
    return {n.lineno for n in ast.walk(tree) if hasattr(n,'lineno') and n.lineno not in ignored} | {line for n in ast.walk(tree) if isinstance(n,(ast.Constant,ast.JoinedStr)) and hasattr(n,'lineno') and n.lineno not in ignored for line in range(n.lineno,n.end_lineno+1)}

def evaluate(dataset,out):
    out.mkdir(parents=True,exist_ok=True);rows=[]
    for path in sorted(dataset.glob('*/run_buggy.py')):
        issue=path.parent/'issues.txt';fixed=path.with_name('run_fixed.py')
        if not issue.exists():continue
        operator=issue.read_text().splitlines()[0].strip();began=time.perf_counter()
        try:r=locate_file(path,operator)
        except SyntaxError as exc:
            rows.append({'instance':path.parent.name,'status':'syntax_error','error':str(exc)});continue
        r['seconds']=time.perf_counter()-began
        (out/(path.parent.name+'.json')).write_text(json.dumps(r,indent=2)+'\n')
        old=path.read_text();new=fixed.read_text();executable=executable_lines(old);changed=set();insertion=set()
        for tag,a,b,c,d in difflib.SequenceMatcher(a=old.splitlines(),b=new.splitlines(),autojunk=False).get_opcodes():
            if tag in ['replace','delete']:changed.update(set(range(a+1,b+1)) & executable)
            if tag=='insert':
                insertion.update({max(1,a),min(len(old.splitlines()),a+1)} & executable)
        # Whole-file AST equality excludes files changed only in formatting/comments.
        # Per-line diff overlap remains a proxy when other semantic edits also exist.
        semantic_change=ast.dump(ast.parse(old),include_attributes=False)!=ast.dump(ast.parse(new),include_attributes=False)
        if not semantic_change:changed=set();insertion=set()
        cand=r['candidates'];hit=lambda x:any(x['line']<=line<=x['end_line'] for line in changed)
        anchors=lambda x:any(x['line']<=line<=x['end_line'] for line in insertion)
        row={'instance':path.parent.name,'operator':r['operator'],'status':r['status'],'candidate_count':len(cand),'top_line':cand[0]['line'] if cand else None,'top_end_line':cand[0]['end_line'] if cand else None,'top_source':cand[0]['source'] if cand else None,'executable_diff_lines':sorted(changed),'insertion_anchor_lines':sorted(insertion),'top1_start_on_diff':bool(cand and cand[0]['line'] in changed),'any_candidate_span_on_diff':any(hit(x) for x in cand),'seconds':r['seconds']}
        for k in [1,2,3]:row[f'top{k}_span_on_diff']=any(hit(x) for x in cand[:k]);row[f'top{k}_span_or_insertion_anchor']=any(hit(x) or anchors(x) for x in cand[:k])
        rows.append(row)
    valid=[r for r in rows if r['status']!='syntax_error'];n=len(valid)
    summary={'instances':len(rows),'parsed':n,'located':sum(r['status']=='located' for r in valid),'not_found':sum(r['status']=='not_found' for r in valid),'syntax_errors':len(rows)-n,'top1_start_on_executable_diff':sum(r['top1_start_on_diff'] for r in valid),'any_candidate_span_on_executable_diff':sum(r['any_candidate_span_on_diff'] for r in valid),'average_locator_seconds':statistics.mean(r['seconds'] for r in valid),'notes':['Given operator from current issues.txt; no operator prediction is evaluated.','Buggy source only is passed to locator. Fixed files are used only for this diff-overlap audit.','Diff overlap is a proxy: edits include unrelated changes. Multi-line AST span hits do not prove exact internal fault-line identification.','Missing keys/operators yield insertion anchors; no claim that a missing token exists.','No agent execution, model/API calls, or mutation_apply changes.']}
    for k in [1,2,3]:summary[f'top{k}_span_on_executable_diff']=sum(r[f'top{k}_span_on_diff'] for r in valid);summary[f'top{k}_span_or_insertion_anchor']=sum(r[f'top{k}_span_or_insertion_anchor'] for r in valid)
    (out/'SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n')
    with (out/'locations.csv').open('w',newline='') as f:
        fields=list(dict.fromkeys(k for r in rows for k in r));w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows)
    text='# AST operator-location audit\n\n'+'\n\n'.join(summary['notes'])+'\n\n'+json.dumps(summary,indent=2)+'\n\n|Instance|Given operator|Top AST span|Diff overlap, Top-1/2/3|\n|---|---|---|---|\n'
    for r in valid:text+=f"|{r['instance']}|{r['operator']}|{r['top_line']}–{r['top_end_line']}|{r['top1_span_on_diff']}/{r['top2_span_on_diff']}/{r['top3_span_on_diff']}|\n"
    (out/'REPORT.md').write_text(text);print(json.dumps(summary,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,default=Path(__file__).resolve().parents[1]/'new-dataset/test');p.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'ast_results');a=p.parse_args();evaluate(a.dataset,a.out)
