
import argparse,ast,hashlib,json,os,shutil,tempfile
from collections import Counter
from pathlib import Path
from mutation_apply.apply import apply_decision,snapshot
from mutation_apply.decide import decide
from mutation_apply.locate import locate
from mutation_apply.schema import BY_NAME
OPERATORS=('memory module','top_k','vector store','completions endpoint','endpoint','input key','retriever tool')

def dump(path,value):
    with tempfile.NamedTemporaryFile('w',dir=path.parent,prefix='.'+path.name,delete=False) as f:
        json.dump(value,f,indent=2);f.write('\n');name=f.name
    os.replace(name,path)

def run(root:Path):
    root=root.resolve();added=[];reused=[];failures=[]
    folders=sorted((p for p in root.glob('agent_*') if p.is_dir() and p.name[6:].isdigit()),key=lambda p:int(p.name[6:]))
    previous={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for folder in folders for p in [folder/'run_fixed.py',*folder.glob('mutants/*/*/*')] if p.is_file()}
    for folder in folders:
        source=folder/'run_fixed.py'
        if not source.exists():continue
        specs=[BY_NAME[op] for op in OPERATORS]
        sites,errors=locate([source],folder,specs,set())
        if errors:raise RuntimeError(errors)
        existing={hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.glob('mutants/*/*/run_fixed.py')}
        report_path=folder/'mutation_report.json';report=json.loads(report_path.read_text()) if report_path.exists() else {'mutants':[],'skipped':[],'parse_errors':[]}
        known={r['mutant'] for r in report['mutants']};changed=False
        for site in sites:
            # These categories previously had zero mutants. Preserve all legacy
            # sites and use only newly supported factory/argument patterns.
            if not site.get('extension_kind') and not (site['operator']=='top_k' and 'similarity_top_k' in str(site.get('keyword'))):continue
            spec=BY_NAME[site['operator']]
            decisions=decide(spec,[site],None,model='unused-offline-rules',explicit=False,files=[source],root=folder)
            for decision in decisions:
                if decision['status']!='ready':failures.append({'agent':folder.name,'decision':decision});continue
                identifier=hashlib.sha256(json.dumps({'operator':spec.name,'line':site['line'],'column':site['column'],'current':site['current'],'replacement':decision['new_code']},sort_keys=True).encode()).hexdigest()[:12]
                relative=spec.name.replace(' ','-')+'/inclusive-'+identifier
                destination=folder/'mutants'/relative
                if destination.exists():
                    saved=json.loads((destination/'meta.json').read_text())
                    if saved['site']['current']!=site['current'] or saved['replacement']!=decision['new_code']:raise RuntimeError('Conflicting deterministic mutant ID '+str(destination))
                    reused.append({'agent':folder.name,'mutant':relative});continue
                # Prepare everything separately; move only a complete valid mutant.
                with tempfile.TemporaryDirectory(prefix='mutation-append-') as temporary:
                    temporary=Path(temporary);snapshot(source,[source],temporary)
                    application=apply_decision(spec,decision,source,temporary)
                    if application['status']!='written':failures.append({'agent':folder.name,'operator':spec.name,'site':site,'application':application});continue
                    code=(temporary/'run_fixed.py').read_text();ast.parse(code);compile(code,str(destination/'run_fixed.py'),'exec')
                    digest=hashlib.sha256(code.encode()).hexdigest()
                    if digest in existing:continue
                    application['file']=str(destination/'run_fixed.py')
                    record={'mutant':relative,'operator':spec.name,'original_value':site['current'],'replacement':decision['new_code'],'site':site,'application':application,'syntax_valid':True,'runtime_validated':False,'execution_status':'not_run','generation':'mutation_apply additive backend-aware rules; no LLM or agent executions','source_sha256':hashlib.sha256(source.read_bytes()).hexdigest()}
                    (temporary/'meta.json').write_text(json.dumps(record,indent=2)+'\n')
                    if (folder/'.env').exists():
                        shutil.copy2(folder/'.env',temporary/'.env');(temporary/'.env').chmod(0o600)
                    destination.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copytree(temporary,destination)
                    existing.add(digest)
                if relative not in known:report['mutants'].append(record);known.add(relative);changed=True
                added.append({'agent':folder.name,'operator':spec.name,'mutant':relative,'syntax_valid':True,'runtime_validated':False})
        if changed:
            report['additive_extension']={'new_mutants_unevaluated':sum('/inclusive-' in r['mutant'] for r in report['mutants']),'new_agent_executions':0,'old_execution_results_preserved':True}
            dump(report_path,report)
    mismatches=[p for p,digest in previous.items() if not Path(p).is_file() or hashlib.sha256(Path(p).read_bytes()).hexdigest()!=digest]
    if mismatches:raise RuntimeError('Existing source/mutant modified: '+str(mismatches))
    counts=Counter();agents_by_op={op:set() for op in BY_NAME}
    for folder in folders:
        for meta in folder.glob('mutants/*/*/meta.json'):
            if not (meta.parent/'run_fixed.py').exists():raise RuntimeError('Missing source: '+str(meta))
            record=json.loads(meta.read_text());counts[record['operator']]+=1;agents_by_op[record['operator']].add(folder.name)
    inventory={'agents':len(folders),'total_mutants':sum(counts.values()),'represented_operators':sum(v>0 for v in counts.values()),'operator_list_size':len(BY_NAME),'operator_counts':dict(sorted(counts.items())),'agents_per_operator':{k:len(v) for k,v in agents_by_op.items()},'missing_operators':[op for op in BY_NAME if not counts[op]],'new_mutants_this_invocation':len(added),'reused_extension_mutants':len(reused),'added':added,'failures':failures,'preserved_existing_files':len(previous),'existing_files_unchanged':True,'new_agent_executions':0,'new_mutants_have_no_killability_result':True,'previous_summary_note':'SUMMARY.json and existing tests/killability.json remain unchanged and cover only the earlier run, not these additional mutants.'}
    dump(root/'MUTANT_INVENTORY.json',inventory)
    print(json.dumps({k:v for k,v in inventory.items() if k not in {'added','failures','agents_per_operator'}},indent=2))
    if failures:raise RuntimeError(f'{len(failures)} mutation applications failed; see MUTANT_INVENTORY.json')
    return inventory
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path,nargs='?',default=Path(__file__).resolve().parents[1]/'new-dataset-v2');args=parser.parse_args();run(args.root)
