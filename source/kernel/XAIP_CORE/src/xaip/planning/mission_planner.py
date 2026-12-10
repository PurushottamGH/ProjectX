"""Bounded dependency missions over verified facades, with durable inquiry pauses.

The workspace owner is exclusive. Exception rollback is atomic across memory and
files; authenticated checkpoints are the durable boundary, not a crash journal.
Source documents remain claims and finite execution receipts retain their scope.
"""
from __future__ import annotations
import copy
import hashlib
import hmac
import json
import csv
import io
from pathlib import Path, PureWindowsPath
import re

from xaip.instructions import capture_agent, restore_agent, normalize_conversational_clause
from xaip.kernel.kernel import canon, _check_json, normalize_auth_key
from xaip.python_tools import atomic_bytes, proposal_containment_zone

TYPES = ('ingest_docs','analyze_tables','invent_tools','repair_code','compose_dossier','workspace_task')
_COMMON = {'id','type','depends_on'}
_FIELDS = {
    'ingest_docs': {'sources','source_scope'},
    'analyze_tables': {'sources','query','question'},
    'invent_tools': {'tool_name','examples','param_names','candidates','input_domain'},
    'repair_code': {'directory','goals','helper','request'},
    'compose_dossier': {'output'},
    'workspace_task': {'request','constraints'},
}
_INVENTORY = [('semantic',p) for p in ('FACT|','RELATION|','CONCEPT|','SCHEMA|','PHRASE|')] + [('procedural','TOOL|')]


def relative_path(root, value, *, exists=False, directory=False):
    """Reject lexical traversal, Windows aliases and symlinks before resolution."""
    from xaip.cli import _checked_path
    if (not isinstance(value,str) or not value or len(value)>1024 or '\\' in value
            or PureWindowsPath(value).is_absolute() or PureWindowsPath(value).drive
            or value.startswith('/') or any(part in ('','.','..') for part in value.split('/'))):
        raise ValueError('mission path must be a contained relative path')
    try: target=_checked_path(root/value,writing=True,directory=directory,must_exist=exists)
    except PermissionError as exc: raise ValueError('unsafe mission path') from exc
    if not target.is_relative_to(root): raise ValueError('mission path escapes root')
    return target


def is_mission_text(text):
    if not isinstance(text,str): return False
    text=normalize_conversational_clause(text)
    return bool(re.match(r'^(?:mission\b|pursue\s+mission\b)',text,re.I) or
                re.search(r'\b(?:then|and)\b',text,re.I) and
                re.match(r'^(?:ingest\s+(?:docs|documents|policies)|analyze\s+tables|repair\s+(?:code|project)|compose\s+(?:report|dossier)|audit\b)',text,re.I))


def natural_spec(text, root):
    """Closed, discoverable mission grammar; missing invention contracts abstain."""
    if not isinstance(text,str) or not text.strip() or len(text)>4096:
        raise ValueError('mission text must contain 1..4096 characters')
    text=normalize_conversational_clause(text)
    text=re.sub(r'^(?:pursue\s+)?mission\s+','',text,flags=re.I)
    from xaip.instructions import split_clauses,_outside_quotes
    for match in reversed(list(re.finditer(r'\s+and\s+',text,re.I))):
        if _outside_quotes(text,match.start()): text=text[:match.start()]+' then '+text[match.end():]
    clauses=split_clauses(text)
    patterns=[r'ingest\s+(?:policy\s+)?(?:docs|documents|policies)',r'analyze\s+tables(?:\s+count\s+rows)?',
              r'repair\s+(?:(?:code|project)\s+in\s+)?(?:["\'][^"\']+["\']|[^\s,]+)',
              r'invent\s+tool\s+\w+\s*\([^()]*\)\s+from\s+\[.*\]',
              r'compose\s+(?:report|dossier)(?:\s+with\s+citations)?',r'audit\s+(?:docs|documents)']
    if any(not any(re.fullmatch(pattern,clause,re.I|re.S) for pattern in patterns) for clause in clauses):
        raise ValueError('unsupported mission clause or analytical intent; supply an explicit structured query or mission')
    if len(clauses)>1:
        return {'name':text,'stages':[stage for clause in clauses for stage in natural_spec(clause,root)['stages']]}
    stages=[]
    docs=root/'inbox/docs' if (root/'inbox/docs').is_dir() else root/'docs'
    tables=root/'inbox/tables' if (root/'inbox/tables').is_dir() else root/'tables'
    if re.match(r'^(?:ingest|audit)\b',text,re.I):
        sources=[p.relative_to(root).as_posix() for p in sorted(docs.rglob('*')) if p.is_file() and p.suffix.lower() in {'.md','.txt'}] if docs.exists() else []
        if not sources: raise ValueError('ingestion requires documents in docs or inbox/docs')
        stages.append({'type':'ingest_docs','sources':sources})
    if re.match(r'^analyze\b',text,re.I):
        analysis=re.search(r'\banalyze\s+tables([^\n]*?)(?=\s+then\s+|$)',text,re.I)
        if analysis is None or analysis[1].strip().casefold() not in ('','count rows'):
            raise ValueError('analytical intent requires an explicit structured query; plain analyze tables counts rows')
        sources={p.stem:p.relative_to(root).as_posix() for p in sorted(tables.iterdir()) if p.is_file() and p.suffix.lower() in {'.csv','.json'}} if tables.exists() else {}
        if not sources: raise ValueError('table analysis requires discovered tables or a structured mission')
        if len(sources)!=1: raise ValueError('multiple tables require an explicit joined query in a structured mission')
        stages.append({'type':'analyze_tables','sources':sources,'query':{'aggregates':{'count':{'op':'count','column':'*'}}}})
    if re.match(r'^invent\b',text,re.I):
        match=re.search(r'invent\s+tool\s+(\w+)\s*\(([^()]*)\)\s+from\s+(\[.*\])',text,re.I)
        if not match: raise ValueError('tool invention requires a name, parameters and finite JSON examples')
        stages.append({'type':'invent_tools','tool_name':match[1],'param_names':[p.strip() for p in match[2].split(',')], 'examples':json.loads(match[3])})
    if re.match(r'^repair\b',text,re.I):
        explicit=re.search(r'repair\s+(?:(?:code|project)\s+in\s+)?(?:["\']([^"\']+)["\']|([^\s,]+))',text,re.I)
        directory=(explicit[1] or explicit[2]) if explicit else None
        if directory and directory.casefold() in ('code','project'): directory=None
        if directory: directory=directory.rstrip('/')
        directories=[directory] if directory else ([p.relative_to(root).as_posix() for p in sorted((root/'inbox/projects').iterdir()) if p.is_dir()] if (root/'inbox/projects').is_dir() else ['app'])
        if not directories: raise ValueError('repair requires a project directory')
        stages.extend({'type':'repair_code','directory':p} for p in directories)
    if re.match(r'^(?:compose|audit)\b',text,re.I): stages.append({'type':'compose_dossier'})
    if not stages: raise ValueError('mission has no executable stages; use a structured specification')
    return {'name':text,'stages':stages}


def _normalize(mission,root):
    if isinstance(mission,str): mission=natural_spec(mission,root)
    _check_json(mission)
    if not isinstance(mission,dict) or set(mission)-{'name','stages'} or len(canon(mission))>800000:
        raise ValueError('invalid bounded mission specification')
    stages=copy.deepcopy(mission.get('stages'));name=mission.get('name','Local mission')
    if not isinstance(name,str) or not name.strip() or len(name)>4096 or not isinstance(stages,list) or not 1<=len(stages)<=32:
        raise ValueError('mission requires 1..32 typed stages')
    for i,stage in enumerate(stages):
        if not isinstance(stage,dict) or stage.get('type') not in TYPES: raise ValueError('unknown mission stage type')
        kind=stage['type']
        if set(stage)-_COMMON-_FIELDS[kind]: raise ValueError('unknown mission stage field')
        stage.setdefault('id','stage_'+str(i+1))
        if not isinstance(stage['id'],str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]{0,63}',stage['id']): raise ValueError('invalid stage id')
        stage.setdefault('depends_on',[] if i==0 else [stages[i-1]['id']])
        deps=stage['depends_on']
        if not isinstance(deps,list) or len(deps)>32 or any(not isinstance(d,str) for d in deps) or len(deps)!=len(set(deps)): raise ValueError('invalid dependencies')
        if kind=='ingest_docs':
            sources=stage.get('sources')
            if not isinstance(sources,list) or not 1<=len(sources)<=64: raise ValueError('ingestion needs 1..64 sources')
            for value in sources: relative_path(root,value,exists=True)
        elif kind=='analyze_tables':
            sources=stage.get('sources')
            if not isinstance(sources,dict) or not 1<=len(sources)<=8 or 'query' not in stage: raise ValueError('analysis needs sources and a query')
            for value in sources.values(): relative_path(root,value,exists=True)
        elif kind=='invent_tools':
            from xaip.python_tools import validate_tool_examples
            if not isinstance(stage.get('tool_name'),str) or not re.fullmatch(r'[a-z][a-z0-9_]{0,63}',stage['tool_name']): raise ValueError('invalid tool name')
            params=stage.setdefault('param_names',['x']);validate_tool_examples(stage.get('examples'),params)
            if 'candidates' in stage and (not isinstance(stage['candidates'],list) or not 1<=len(stage['candidates'])<=24): raise ValueError('candidate budget exceeded')
        elif kind=='repair_code':
            from xaip.directory_perception import infer_python_tests
            directory=relative_path(root,stage.get('directory'),exists=True,directory=True)
            from xaip import computer_tools as COMPUTER
            observed=COMPUTER.scan_directory(directory,limits={'max_bytes':16*1024*1024,'max_files':256})
            goals=stage.get('goals') or {}
            if not isinstance(goals,dict): raise ValueError('repair goals must be a dictionary')
            tests=goals.setdefault('py_tests',{})
            if not isinstance(tests,dict): raise ValueError('repair tests must be a dictionary')
            for relative in sorted(path for path in observed['files'] if path.casefold().endswith('.py')):
                source=COMPUTER.read_file(directory,relative,max_bytes=16*1024*1024).decode('utf-8')
                for function,cases in infer_python_tests(source).items():
                    saved=tests.setdefault(relative,{}).setdefault(function,[])
                    for case in cases:
                        if case not in saved: saved.append(case)
            stage['goals']=goals
            if 'helper' in stage:
                helper=_helper_stage(stage['helper'])
                request=stage.get('request','')
                match=re.fullmatch(r'repair\s+([a-z][a-z0-9_]*)\s+in\s+(?:"([^"\n]+)"|\x27([^\x27\n]+)\x27|([^\s]+))',request,re.I)
                if match is None or match[1]!=helper['tool_name']: raise ValueError('helper repair requires the exact helper symbol and existing source path')
                path=relative_path(root,match[2] or match[3] or match[4],exists=True)
                if not path.is_relative_to(directory): raise ValueError('helper repair source must belong to selected project')
                import ast
                source=COMPUTER.read_file(root,path.relative_to(root).as_posix(),max_bytes=16*1024*1024).decode('utf-8')
                functions=[node for node in ast.parse(source).body if isinstance(node,ast.FunctionDef) and node.name==helper['tool_name']]
                if len(functions)!=1 or [a.arg for a in functions[0].args.args]!=helper['param_names']:
                    raise ValueError('helper contract parameters must match the exact observed repair symbol')
            elif 'request' in stage:
                raise ValueError('explicit repair request requires a complete finite helper contract')
        elif kind=='workspace_task':
            if not isinstance(stage.get('request'),str) or not stage['request'].strip() or len(stage['request'])>4096:
                raise ValueError('workspace stage requires bounded request text')
            if not isinstance(stage.get('constraints',{}),dict): raise ValueError('workspace constraints must be a dictionary')
        else:
            stage.setdefault('output','MISSION_REPORT.md');relative_path(root,stage['output'])
            if i!=len(stages)-1: raise ValueError('dossier must be the final stage')
    ids=[s['id'] for s in stages]
    if len(set(ids))!=len(ids) or any(d not in ids or d==s['id'] for s in stages for d in s['depends_on']): raise ValueError('invalid mission DAG references')
    ordered=[];remaining=list(stages)
    while remaining:
        ready=[s for s in remaining if set(s['depends_on'])<={x['id'] for x in ordered}]
        if not ready: raise ValueError('mission dependency cycle')
        for stage in ready: ordered.append(stage);remaining.remove(stage)
    return {'name':name,'stages':ordered}


def _zone(root):
    return proposal_containment_zone(root,{'predicates':{'snapshot':{'check':'file_exists','path':'MISSION_REPORT.md'}},'actions':{'snapshot':[{'op':'raise'}]}})


def _fingerprint(root,spec):
    paths=set()
    for stage in spec['stages']:
        values=stage.get('sources',[])
        for value in values.values() if isinstance(values,dict) else values:
            paths.add(relative_path(root,value,exists=True))
        if stage['type']=='repair_code':
            directory=relative_path(root,stage['directory'],exists=True,directory=True)
            for path in directory.rglob('*'):
                if path.is_file(): paths.add(relative_path(root,path.relative_to(root).as_posix(),exists=True))
    return {p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def simulate_mission(agent, mission, *, root_dir=None, auth_key=None):
    """Perform a read-only counterfactual preflight for a complete mission DAG.

    The returned receipt is deliberately independent of the agent store and no
    stage executor is called.  Any blocking risk makes ``safe_to_execute``
    false; callers can therefore refuse before taking a workspace snapshot or
    writing a checkpoint.
    """
    from xaip.cli import _checked_path
    normalize_auth_key(auth_key)
    root = _checked_path(root_dir or Path.cwd(), directory=True, must_exist=True)
    context=getattr(agent,'_projectx_context',None) if agent is not None else None
    if (agent is not None and (not context or root!=Path(context['brain_root']))
            and (isinstance(mission,str) and is_outcome_request(mission)
                 or isinstance(mission,dict) and any(isinstance(s,dict) and s.get('type')=='workspace_task' for s in mission.get('stages',[]) if isinstance(mission.get('stages'),list)))):
        return derive_mission(agent,mission,root)['simulation']
    try:
        spec = _normalize(mission, root)
    except (ValueError, TypeError, KeyError, FileNotFoundError, PermissionError, OSError, UnicodeError) as exc:
        return {'schema': 'xaip-mission-simulation-v1', 'mission': mission.get('name', 'Local mission')
                if isinstance(mission, dict) and isinstance(mission.get('name', 'Local mission'), str) else 'Local mission',
                'predicted_stages': [], 'estimated_mutations': 0,
                'blocking_risks': [{'kind': 'mission_validation', 'reason': str(exc)}],
                'safe_to_execute': False, 'root': str(root)}
    risks = []
    predicted = []
    mutations = 0
    for stage in spec['stages']:
        kind = stage['type']
        estimate = {'id': stage['id'], 'type': kind, 'depends_on': list(stage['depends_on']),
                    'predicted_mutations': 0, 'risks': []}
        if kind == 'ingest_docs':
            estimate['predicted_mutations'] = len(stage['sources'])
        elif kind == 'analyze_tables':
            # Use the execution facade's bounded, memory-only SQL engine so
            # aliases, joins and every structured column slot share its rules.
            from xaip.python_tools import RelationalSandbox
            try:
                with RelationalSandbox(stage['sources'], root=root) as engine:
                    query = stage['query']
                    if isinstance(query, str):
                        engine.execute(query)
                    elif isinstance(query, dict) and 'candidates' in query:
                        candidates = query['candidates']
                        if not isinstance(candidates, list) or not 1 <= len(candidates) <= 24:
                            raise ValueError('candidate budget exceeded')
                        for candidate in candidates:
                            engine.execute(candidate)
                    else:
                        sql, params = engine.compile(query)
                        engine.execute(sql, params)
            except (OSError, UnicodeError, ValueError, TypeError, KeyError) as exc:
                reason = str(exc)
                risk_kind = 'missing_columns' if 'column' in reason.casefold() else 'table_preflight_failed'
                estimate['risks'].append({'kind': risk_kind, 'reason': reason})
            estimate['predicted_mutations'] = 1
        elif kind == 'invent_tools':
            estimate['predicted_mutations'] = 1
        elif kind == 'repair_code':
            directory = relative_path(root, stage['directory'], exists=True, directory=True)
            if not directory.is_relative_to(root):
                estimate['risks'].append({'kind': 'repair_directory_escape'})
            from xaip import computer_tools as COMPUTER
            observed = COMPUTER.scan_directory(directory, limits={'max_bytes': 16 * 1024 * 1024,
                                                                   'max_files': 256})
            estimate['predicted_mutations'] = sum(
                1 for path in observed['files']
                if path.casefold().endswith('.py') and path.rsplit('/', 1)[-1].casefold() != 'conftest.py')
        elif kind == 'compose_dossier':
            output = relative_path(root, stage.get('output', 'MISSION_REPORT.md'))
            output_relative = output.relative_to(root).as_posix()
            try:
                from xaip import computer_tools as COMPUTER
                data = COMPUTER.read_file(root, output_relative, max_bytes=1_000_000)
            except FileNotFoundError:
                pass
            except (OSError, ValueError):
                estimate['risks'].append({'kind': 'output_collision', 'path': output_relative})
            else:
                receipt = agent.k.store.get('working', 'MISSION_REPORT|' + str(output)) if agent is not None else None
                if receipt is None or receipt.get('sha256') != hashlib.sha256(data).hexdigest():
                    estimate['risks'].append({'kind': 'output_collision', 'path': output_relative})
            estimate['predicted_mutations'] = 1
        mutations += estimate['predicted_mutations']
        risks.extend(estimate['risks'])
        predicted.append(estimate)
    return {'schema': 'xaip-mission-simulation-v1', 'mission': spec['name'],
            'predicted_stages': predicted, 'estimated_mutations': mutations,
            'blocking_risks': risks, 'safe_to_execute': not risks,
            'root': str(root)}


def _persist(agent,pending):
    agent.k.store.write('WORKSPACE','working','PENDING_MISSION',pending,'mission_checkpoint',['mission:'+pending['mission_id']])


def _result(agent,pending,**extra):
    return copy.deepcopy(dict(schema='xaip-mission-v1',status=pending['status'],success=pending['status']=='completed',
        mission_id=pending['mission_id'],name=pending['spec']['name'],plan=pending['stages'],
        pending_inquiry=agent.k.store.get('working','PENDING_INQUIRY') or {},state_hash=agent.k.state_hash(),**extra))


def _citations(agent):
    agent.k.store.verify_integrity()
    return [{'namespace':ns,'id':key,'sha256':hashlib.sha256(canon(agent.k.store.get(ns,key)).encode()).hexdigest()}
            for ns,prefix in _INVENTORY for key in agent.k.store.keys(ns,prefix)
            if not isinstance(agent.k.store.get(ns,key),dict) or not isinstance(agent.k.store.get(ns,key).get('relations'),dict)
            or agent.mem.valid(agent.k.store.get(ns,key))]


def _report_body(agent,citations,name):
    lines=['# XAIP verified mission report','','Mission request (unverified user input):','',
           '```json',json.dumps(name,ensure_ascii=True),'```','',
           'Scope: documents are source claims; code and SQL receipts are finite execution observations.','',
           'Every record below is bound to its canonical SHA-256 memory hash.','']
    for item in citations:
        record=agent.k.store.get(item['namespace'],item['id'])
        if record is None or hashlib.sha256(canon(record).encode()).hexdigest()!=item['sha256']: raise ValueError('forged mission citation')
        lines.extend(['## '+item['id'],'','sha256: '+item['sha256'],'','```json',json.dumps(record.get('content',record),sort_keys=True,indent=2,ensure_ascii=True),'```',''])
    evidence=agent.workflow_evidence()
    lines.extend(['## Contested contradictions, preconditions and output contracts','','```json',
                  json.dumps({key:evidence.get(key,[]) for key in ('contested','preconditions','postconditions')},sort_keys=True,indent=2),'```',''])
    return ('\n'.join(lines)+'\n').encode('utf-8')


def _compose(agent,root,pending,stage,auth_key):
    citations=_citations(agent)
    body=_report_body(agent,citations,pending['spec']['name'])
    key=normalize_auth_key(auth_key)
    digest=hmac.new(key,body,hashlib.sha256).hexdigest() if key else hashlib.sha256(body).hexdigest()
    algorithm='HMAC-SHA256' if key else 'SHA256-memory-bound'
    data=body+('\n<!-- '+algorithm+': '+digest+' -->\n').encode()
    if len(data)>1000000: raise ValueError('mission report exceeds byte bound')
    target=relative_path(root,stage['output'])
    if target.exists():
        previous=agent.k.store.get('working','MISSION_REPORT|'+str(target))
        if previous is None or previous.get('sha256')!=hashlib.sha256(target.read_bytes()).hexdigest(): raise ValueError('report output already contains unowned data')
    target.parent.mkdir(parents=True,exist_ok=True);atomic_bytes(target,data)
    receipt={'path':str(target),'name':pending['spec']['name'],'citations':citations,'sha256':hashlib.sha256(data).hexdigest(),'authentication':algorithm,
             'files':_fingerprint(root,pending['spec']),'root':str(root),'spec':pending['spec']}
    agent.k.store.write('WORKSPACE','working','MISSION_REPORT|'+str(target),receipt,'mission_dossier_verified',[item['namespace']+'/'+item['id'] for item in citations] or ['mission:empty-inventory'])
    return {'status':'verified','path':str(target),'sha256':receipt['sha256'],'authentication':algorithm,'citations':len(citations)}


def verify_mission_report(agent,path,*,auth_key=None):
    """Reproduce every byte from current cited records; reject tampering or staleness."""
    try:
        from xaip.cli import _checked_path
        target=_checked_path(path,must_exist=True)
        receipt=agent.k.store.get('working','MISSION_REPORT|'+str(target))
        if not receipt: return _verify_adaptive_report(agent,target,auth_key)
        if receipt['path']!=str(target): return False
        if _fingerprint(Path(receipt['root']),receipt['spec'])!=receipt['files']: return False
        data=target.read_bytes()
        if hashlib.sha256(data).hexdigest()!=receipt['sha256']: return False
        body=_report_body(agent,receipt['citations'],receipt['name'])
        key=normalize_auth_key(auth_key)
        if receipt['authentication']=='HMAC-SHA256' and key is None: return False
        digest=hmac.new(key,body,hashlib.sha256).hexdigest() if receipt['authentication']=='HMAC-SHA256' else hashlib.sha256(body).hexdigest()
        return hmac.compare_digest(data,body+('\n<!-- '+receipt['authentication']+': '+digest+' -->\n').encode())
    except (ValueError,OSError,TypeError,KeyError,UnicodeError,RuntimeError): return False


def _journaled_report(agent,pending,stage,progress,state=None):
    """Read an exact generated report binding from two authenticated journals."""
    from xaip import computer_tools as COMPUTER
    context=_mission_context(agent)
    if (not context or stage['type']!='compose_dossier' or progress['status']!='completed'
            or progress.get('undo',{}).get('status')=='undone' or progress.get('partial_undo')
            or progress.get('replaced_by')): raise ValueError('report effect is not active')
    result=progress['result'];tx_id=result['tx_id'];plan=result['plan'];output=stage['output']
    events=[agent.k.store.get('working',item['key']) for item in pending['events']]
    digest=hashlib.sha256(canon(result).encode()).hexdigest()
    if not any(event['kind']=='stage_verified' and event['detail'].get('stage_id')==stage['id']
               and event['detail'].get('tx_id')==tx_id and event['detail'].get('result_sha256')==digest
               for event in events): raise ValueError('report verification event changed')
    if plan['plan_hash']!=hashlib.sha256(canon({k:v for k,v in plan.items() if k!='plan_hash'}).encode()).hexdigest():
        raise ValueError('report plan hash changed')
    transaction=COMPUTER.read_transaction(tx_id,journal_root=context['journal_root'],auth_key=context['_auth_key'])
    root=Path(pending['root'])
    if (transaction['status'] not in ('files_committed','brain_reconciled','finalized')
            or transaction['completed']!=len(transaction['actions']) or transaction.get('active') is not None
            or transaction['plan_hash']!=plan['plan_hash'] or transaction['root']!=str(root)
            or plan['root']!=str(root) or transaction['root_identity']!=pending['root_identity']
            or plan['root_identity']!=pending['root_identity'] or transaction['before']!=plan['before']):
        raise ValueError('report transaction is not an intact committed generation')
    text=plan['outputs'][output]
    if not isinstance(text,str): raise ValueError('report bytes are missing')
    data=text.encode('utf-8')
    if len(data)>1_000_000: raise ValueError('report exceeds verification byte bound')
    expected=hashlib.sha256(data).hexdigest()
    for actions in (plan['actions'],transaction['actions']):
        generated=[a for a in actions if a['kind']=='generate' and a['destination']==output]
        if (len(generated)!=1 or generated[0]['after_sha256']!=expected
                or generated[0]['after_size']!=len(data)): raise ValueError('report generation action changed')
    metadata=transaction['expected_files'][output]
    if metadata['sha256']!=expected or metadata['size']!=len(data): raise ValueError('report journal bytes changed')
    state=state or _observe_workspace(agent,root)
    if state['root_identity']!=pending['root_identity']: raise ValueError('report root identity changed')
    observed=_stage_observation(stage,state)['targets'][output]
    if observed!=progress['verified_observation']['targets'][output]: raise ValueError('report ownership changed')
    current=COMPUTER.read_file(root,output,max_bytes=1_000_000)
    if not hmac.compare_digest(current,data): raise ValueError('report bytes changed')
    return {'data':data,'plan':plan,'transaction':transaction,'state':state,'output':output}


def _verify_adaptive_report(agent,target,auth_key):
    """Bounded read-only compatibility for existing journaled ProjectX reports."""
    context=_mission_context(agent)
    if not context: return False
    if auth_key is not None and normalize_auth_key(auth_key)!=context['_auth_key']: return False
    keys=agent.k.store.keys('working','MISSION|')
    if len(keys)>256: return False
    for key in keys:
        saved=agent.k.store.get('working',key)
        if not saved or saved.get('schema')!='projectx-adaptive-mission-v1': continue
        root=Path(saved['root'])
        if not target.is_relative_to(root): continue
        output=target.relative_to(root).as_posix()
        matches=[(stage,progress) for stage,progress in zip(saved['spec']['stages'],saved['stages'])
                 if stage['type']=='compose_dossier' and stage['output']==output and progress['status']=='completed'
                 and not progress.get('replaced_by') and not progress.get('partial_undo')
                 and progress.get('undo',{}).get('status')!='undone']
        if not matches: continue
        pending=_load_mission(agent,key.removeprefix('MISSION|'),writable=False)
        for stage,progress in matches:
            try:
                bound=_journaled_report(agent,pending,stage,progress)
                data=bound['data'];state=bound['state'];before=bound['plan']['before']
                # The final report plan observes the current workspace after all
                # adaptations. Historical claim hashes remain disclosed history.
                for path,meta in before['files'].items():
                    current=state['files'].get(path)
                    if current is None or any(current.get(k)!=meta.get(k) for k in ('sha256','size','identity')):
                        raise ValueError('report workspace evidence is stale')
                for definition in pending['spec']['stages']:
                    if definition['type']=='ingest_docs' and definition.get('source_scope'):
                        if _documents(before,definition['source_scope'])!=_documents(state,definition['source_scope']):
                            raise ValueError('report document membership changed')
                text=data.decode('utf-8')
                request=re.match(r'# XAIP verified mission report\n\nMission request \(unverified user input\):\n\n```json\n([^\n]+)\n```\n',text)
                if not request: raise ValueError('report request structure changed')
                name=json.loads(request[1])
                citations=[]
                for match in re.finditer(r'^## ([^\n]+)\n\nsha256: ([a-f0-9]{64})\n\n```json\n',text,re.M):
                    namespaces=[ns for ns,prefix in _INVENTORY if match[1].startswith(prefix)]
                    if len(namespaces)!=1: raise ValueError('report citation namespace is unknown')
                    citations.append({'namespace':namespaces[0],'id':match[1],'sha256':match[2]})
                appendix='\n## Workspace changes verified by this transaction\n\n```json\n'
                if text.count(appendix)!=1: raise ValueError('report appendix structure changed')
                suffix=text.split(appendix,1)[1]
                if not suffix.endswith('\n```\n'): raise ValueError('report appendix is incomplete')
                effects=json.loads(suffix[:-5])
                body=_report_body(agent,citations,name)
                selection_header='\n## Selected workspace files\n\n'
                if selection_header in text:
                    if text.count(selection_header)!=1:
                        raise ValueError('report selection structure changed')
                    report_actions=[action for action in progress['result']['intent']['actions']
                        if action.get('enabled') is True and action.get('kind')=='report'
                        and action.get('output')==output]
                    if len(report_actions)!=1:
                        raise ValueError('report selection action is ambiguous')
                    selected_paths=report_actions[0].get('source_paths')
                    report_files={path:meta for path,meta in before['files'].items()
                        if not selected_paths or path in selected_paths}
                    body+=(selection_header+'\n'.join('- '+path+' (SHA-256 '+str(meta.get('sha256','unavailable'))+')'
                        for path,meta in sorted(report_files.items()))+'\n').encode('utf-8')
                reproduced=body+(appendix+json.dumps(effects,sort_keys=True,indent=2)+'\n```\n').encode('utf-8')
                if hmac.compare_digest(data,reproduced): return True
            except (ValueError,OSError,TypeError,KeyError,UnicodeError): continue
    return False


def _run(agent,root,pending,local_proposer,auth_key,progress_callback=None):
    for index,stage in enumerate(pending['spec']['stages']):
        progress=pending['stages'][index]
        if progress['status']=='completed': continue
        if any(s['status']!='completed' for s in pending['stages'] if s['id'] in stage['depends_on']): raise RuntimeError('mission dependency not verified')
        domain='mission_'+stage['type'];estimate=agent.sm.predict_success({},domain)
        utility=estimate['p']-(1-estimate['p'])*agent.k.config['c_fail']
        if utility<0:
            pending['status']='abstained';return _result(agent,pending,expected_utility=utility)
        progress.update(status='running',expected_utility=utility,confidence=estimate['p'])
        if progress_callback is not None: progress_callback(copy.deepcopy(pending))
        kind=stage['type']
        if kind=='ingest_docs':
            result=agent.ingest_knowledge([relative_path(root,p,exists=True) for p in stage['sources']])
        elif kind=='analyze_tables':
            sources={name:relative_path(root,p,exists=True) for name,p in stage['sources'].items()}
            result=agent.analyze_tables(sources,stage['query'],root=root,question=stage.get('question'))
        elif kind=='invent_tools':
            result=agent.invent_tool(stage['tool_name'],stage['examples'],stage['param_names'],max_candidates=24,
                candidate_proposals=stage.get('candidates'),input_domain=stage.get('input_domain'),active_inquiry=True,use_local_proposer=local_proposer)
        elif kind=='repair_code':
            directory=relative_path(root,stage['directory'],exists=True,directory=True)
            result=agent.auto_repair_directory(directory,'mission_repair',goals=stage.get('goals'),max_candidates=128,use_local_proposer=local_proposer,active_inquiry=True)
            if result.get('success'):
                patches={p.name:p.read_text(encoding='utf-8') for p in sorted(directory.glob('*.py')) if not p.name.startswith('test_') and p.name!='conftest.py'}
                checked=agent.verify_proposal({'kind':'multifile_patch','root_dir':str(directory),'patches':patches},goals=stage.get('goals'),commit=False)
                if checked.get('status')!='verified': raise RuntimeError('repaired code failed the proposal airlock')
                result['airlock']=checked
                content={'directory':stage['directory'],'files':{p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(directory.rglob('*.py'))},'verification_scope':'finite_project_contracts','repair':result}
                receipt_id='FACT|mission_repair_'+hashlib.sha256(canon(content).encode()).hexdigest()[:16]
                if agent.k.store.get('semantic',receipt_id) is None:
                    agent.mem.store('LEARNING','semantic','mission_repair',content,source='verified_mission_repair',provenance=['mission:'+pending['mission_id']],reason='mission_repair_verified',key=receipt_id)
        else: result=_compose(agent,root,pending,stage,auth_key)
        progress['result']=copy.deepcopy(result)
        if result.get('status')=='ambiguous':
            progress['status']='pending_inquiry';pending['status']='pending_inquiry';pending['files']=_fingerprint(root,pending['spec']);_persist(agent,pending)
            if progress_callback is not None: progress_callback(copy.deepcopy(pending))
            return _result(agent,pending)
        if result.get('success') is False or result.get('status') in ('rejected','budget_exhausted','failed'): raise RuntimeError('mission stage failed verification')
        progress['status']='completed'
        if progress_callback is not None: progress_callback(copy.deepcopy(pending))
        agent.sm.record_outcome({},estimate['p'],estimate['p'],True,True,['mission:'+pending['mission_id']+':'+stage['id']],domain=domain,source='verified_mission_stage')
    pending['status']='completed';pending['files']=_fingerprint(root,pending['spec']);_persist(agent,pending)
    if progress_callback is not None: progress_callback(copy.deepcopy(pending))
    return _result(agent,pending)


def _legacy_pursue_mission(agent,mission,*,root_dir=None,local_proposer=True,auth_key=None,progress_callback=None):
    from xaip.cli import _checked_path
    if agent._ep is not None or agent._state in ('stepped','acted'): raise RuntimeError('mission cannot take over an episode')
    if type(local_proposer) is not bool: raise ValueError('local_proposer must be Boolean')
    if progress_callback is not None and not callable(progress_callback): raise ValueError('progress_callback must be callable')
    agent.k.store.verify_integrity();normalize_auth_key(auth_key)
    prior=agent.k.store.get('working','PENDING_MISSION')
    if prior and prior.get('status')=='pending_inquiry': raise ValueError('resume the pending mission before starting another')
    inquiry=agent.k.store.get('working','PENDING_INQUIRY')
    if inquiry and inquiry.get('status')=='pending': raise ValueError('resolve the existing inquiry before starting a mission')
    root=_checked_path(root_dir or Path.cwd(),writing=True,directory=True,must_exist=True)
    spec = _normalize(mission, root)
    simulation = simulate_mission(agent, spec, root_dir=root, auth_key=auth_key)
    if not simulation['safe_to_execute']:
        if getattr(agent, '_projectx_context', None) is None:
            raise ValueError(simulation['blocking_risks'][0]['reason'])
        return {'status':'blocked','success':False,'simulation':simulation,
                'predicted_stages':simulation['predicted_stages'],
                'blocking_risks':simulation['blocking_risks'],
                'estimated_mutations':simulation['estimated_mutations'],
                'safe_to_execute':False,'state_hash':agent.k.state_hash()}
    first=agent.sm.predict_success({},'mission_'+spec['stages'][0]['type'])
    utility=first['p']-(1-first['p'])*agent.k.config['c_fail']
    if utility<0: return {'status':'abstained','expected_utility':utility,'state_hash':agent.k.state_hash()}
    pending={'schema':'xaip-pending-mission-v1','mission_id':hashlib.sha256(canon({'spec':spec,'root':str(root)}).encode()).hexdigest(),
             'root':str(root),'spec':spec,'status':'running','local_proposer':local_proposer,
             'simulation':simulation,
             'stages':[{'id':s['id'],'type':s['type'],'depends_on':s['depends_on'],'status':'waiting'} for s in spec['stages']]}
    snapshot=capture_agent(agent);zone=_zone(root);saved=zone.snapshot_zone()
    try: return _run(agent,root,pending,local_proposer,auth_key,progress_callback)
    except BaseException:
        try: zone.restore_zone(saved)
        finally: restore_agent(agent,snapshot)
        raise


def _legacy_resume_mission(agent,answer=None,*,root_dir=None,auth_key=None,progress_callback=None):
    from xaip.cli import _checked_path
    if agent._ep is not None or agent._state in ('stepped','acted'): raise RuntimeError('mission cannot take over an episode')
    agent.k.store.verify_integrity();normalize_auth_key(auth_key)
    pending=agent.k.store.get('working','PENDING_MISSION')
    if not pending or pending.get('status')!='pending_inquiry': return {'status':'no_pending_mission','state_hash':agent.k.state_hash()}
    pending=copy.deepcopy(pending);root=_checked_path(pending['root'],writing=True,directory=True,must_exist=True)
    if root_dir is not None and _checked_path(root_dir,directory=True,must_exist=True)!=root: raise ValueError('mission belongs to another root')
    spec=_normalize(pending['spec'],root)
    if pending['mission_id']!=hashlib.sha256(canon({'spec':spec,'root':str(root)}).encode()).hexdigest(): raise ValueError('invalid mission identity')
    actual=_fingerprint(root,spec)
    if pending.get('files')!=actual:
        from xaip.cognition.pending_inquiry import context_hash,_valid_pending
        from xaip.directory_perception import containment_from_directory
        resolved=agent.k.store.get('working','PENDING_INQUIRY') or {}
        progress=next((s for s in pending['stages'] if s['status']=='pending_inquiry'),{})
        stage=next((s for s in spec['stages'] if s['id']==progress.get('id')), {})
        project=relative_path(root,stage['directory'],exists=True,directory=True) if stage.get('type')=='repair_code' else None
        workspace=resolved.get('workspace') or {}
        if (project is None or resolved.get('status')!='resolved' or not _valid_pending(resolved)
                or _checked_path(workspace.get('root'),directory=True,must_exist=True)!=project
                or resolved.get('resolved_workspace_sha256')!=context_hash(containment_from_directory(project))):
            raise ValueError('stale mission workspace')
        prefix=project.relative_to(root).as_posix()+'/'
        if {p:v for p,v in pending['files'].items() if not p.startswith(prefix)}!={p:v for p,v in actual.items() if not p.startswith(prefix)}:
            raise ValueError('stale mission workspace')
    snapshot=capture_agent(agent);zone=_zone(root);saved=zone.snapshot_zone()
    try:
        inquiry=agent.k.store.get('working','PENDING_INQUIRY') or {}
        if answer is not None: result=agent.resolve_inquiry(answer)
        elif inquiry.get('status')=='resolved': result=dict(inquiry['result'],status='resolved')
        else: return _result(agent,pending)
        if result.get('status') not in ('resolved','accepted','ok','invented'):
            return _result(agent,pending,answer_status=result.get('status'))
        progress=next(s for s in pending['stages'] if s['status']=='pending_inquiry')
        if progress['type']=='repair_code': progress.update(status='waiting',inquiry_resolution=result)
        else: progress.update(status='completed',result=result)
        pending['status']='running'
        return _run(agent,root,pending,pending['local_proposer'],auth_key,progress_callback)
    except BaseException:
        try: zone.restore_zone(saved)
        finally: restore_agent(agent,snapshot)
        raise


def is_outcome_request(text):
    """Recognize outcome envelopes while leaving ordinary single tasks alone."""
    if not isinstance(text,str): return False
    text=normalize_conversational_clause(text)
    return bool(is_mission_text(text) or re.match(r'^(?:outcome|goal|achieve|ensure|make sure)\b',text,re.I)
                or re.search(r'\bthen\b',text,re.I) and re.match(
                    r'^(?:audit|ingest|organize|move|repair|reconcile|invent|compose|write)\b',text,re.I))


def _workspace(agent,request,root,mode,conversation_id=None,constraints=None,observation=None):
    from xaip.cognition.projectx_runtime import projectx
    if observation is not None:
        if mode!='plan': raise ValueError('virtual mission observations are preflight only')
        from xaip.cognition.projectx_runtime import _projectx_once
        from xaip.language.phrases import compose_meanings
        meanings=compose_meanings(agent,request)
        if meanings.get('clarification'): return {'status':'clarification_required','success':False,'clarification':meanings['clarification']}
        constraints=dict(constraints or {},**meanings.get('constraints',{}))
        return _projectx_once(agent,meanings['canonical'],root_dir=root,mode='plan',_observation=observation,constraints=constraints)
    return projectx(agent,request,root_dir=root,mode=mode,conversation_id=conversation_id,
                    constraints=constraints or {},_mission_stage=True)


def _observe_workspace(agent,root,*,cached=False):
    from xaip.cognition.projectx_runtime import _scan,_protected
    return _scan(agent,root,use_cache=cached,limits={'max_files':256,'max_bytes':16*1024*1024},
                 protected_roots=_protected(agent,root))


def _documents(state,scope):
    prefix=scope.rstrip('/')+'/'
    paths=[p for p,meta in sorted(state['files'].items()) if p.startswith(prefix)
           and p.lower().endswith(('.md','.txt')) and meta.get('sha256') is not None]
    if not 1<=len(paths)<=64: raise ValueError('document selection requires 1..64 bounded permitted sources')
    return paths


def _stage_observation(stage,state,preview=None):
    """Retain hashes and identities only; file bytes stay in existing journals."""
    sources=set();targets=set();kind=stage['type']
    if kind in ('ingest_docs','analyze_tables'):
        values=stage['sources'];sources.update(values.values() if isinstance(values,dict) else values)
        if kind=='ingest_docs' and stage.get('source_scope'): sources=set(_documents(state,stage['source_scope']))
    elif kind=='repair_code':
        prefix=stage['directory'].rstrip('/')+'/'
        sources.update(p for p in state['files'] if p.startswith(prefix));targets.update(sources)
    elif kind=='compose_dossier': targets.add(stage['output'])
    else:
        for action in (preview or {}).get('intent',{}).get('actions',[]):
            sources.update(action.get('paths',[]));sources.update(action.get('sources',{}).values())
            targets.update(action.get('moves',{}));targets.update(action.get('moves',{}).values())
            if action.get('output'): targets.add(action['output'])
        # A general organize plan supplies exact grounded mutation slots.
        for action in (preview or {}).get('plan',{}).get('actions',[]) if isinstance((preview or {}).get('plan'),dict) else []:
            if action.get('source'): sources.add(action['source']);targets.add(action['source'])
            if action.get('destination'): targets.add(action['destination'])
    def meta(path):
        value=state['files'].get(path)
        return {k:copy.deepcopy(value.get(k)) for k in ('sha256','size','identity')} if value is not None else None
    return {'root_identity':copy.deepcopy(state['root_identity']),
            'sources':{p:meta(p) for p in sorted(sources)},'targets':{p:meta(p) for p in sorted(targets)}}


def _outcome_spec(agent,text,root,conversation_id,observation=None):
    if not isinstance(text,str) or not text.strip() or len(text)>4096: raise ValueError('outcome must contain 1..4096 characters')
    original=text;text=normalize_conversational_clause(text)
    text=re.sub(r'^(?:(?:pursue\s+)?mission|outcome|goal|achieve|ensure|make sure)\s*:?[ ]*','',text,flags=re.I)
    from xaip.instructions import split_clauses,_outside_quotes
    # Audit qualifiers form one material clause, rather than an unsupported tail.
    text=re.sub(r'\baudit\s+(docs|documents)\s+for\s+(?:staleness\s+and\s+contradictions|contradictions\s+and\s+staleness)\b',r'audit \1',text,flags=re.I)
    for match in reversed(list(re.finditer(r'\s+and\s+(?=(?:ingest|audit|analyze|invent|repair|compose|write|move|organize|email|publish|upload|delete)\b)',text,re.I))):
        if _outside_quotes(text,match.start()): text=text[:match.start()]+' then '+text[match.end():]
    clauses=split_clauses(text);stages=[]
    if not clauses: raise ValueError('outcome has no supported material clauses')
    state=observation
    for clause in clauses:
        if re.fullmatch(r'(?:ingest\s+(?:policy\s+)?(?:docs|documents|policies)|audit\s+(?:docs|documents))',clause,re.I):
            if state is None: state=_observe_workspace(agent,root)
            scope='inbox/docs' if any(p.startswith('inbox/docs/') for p in state['files']) else 'docs'
            stages.append({'type':'ingest_docs','sources':_documents(state,scope),'source_scope':scope})
        elif re.fullmatch(r'compose\s+(?:report|dossier)(?:\s+with\s+citations)?',clause,re.I):
            stages.append({'type':'compose_dossier','output':'MISSION_REPORT.md'})
        elif re.fullmatch(r'invent\s+tool\s+\w+\s*\([^()]*\)\s+from\s+\[.*\]',clause,re.I|re.S):
            stages.extend(natural_spec(clause,root)['stages'])
        elif re.fullmatch(r'analyze\s+tables(?:\s+count\s+rows)?',clause,re.I):
            stages.extend(natural_spec(clause,root)['stages'])
        elif re.match(r'^reconcile\s+tables\s+from\s+',clause,re.I):
            reconcile=re.fullmatch(r'reconcile\s+tables\s+from\s+(\{.*\})\s+using\s+(.+)',clause,re.I|re.S)
            if not reconcile: raise ValueError('table reconciliation requires finite JSON source aliases and an explicit SQL or structured query')
            sources=json.loads(reconcile[1]);query=json.loads(reconcile[2])
            if not isinstance(sources,dict) or not isinstance(query,(str,dict)): raise ValueError('invalid reconciliation source/query contract')
            stages.append({'type':'analyze_tables','sources':sources,'query':query,'question':'owner-selected table reconciliation'})
        elif re.fullmatch(r'repair\s+(?:code|project)\s+in\s+(?:"[^"\n]+"|\x27[^\x27\n]+\x27|[^\s]+)',clause,re.I):
            stages.extend(natural_spec(clause,root)['stages'])
        else:
            # The complete native compiler closes every clause; no best-effort tail
            # omission or mutation is allowed during this entire derivation pass.
            preview=_workspace(agent,clause,root,'plan',conversation_id,observation=observation)
            if preview.get('status')!='planned' or preview.get('success') is not True:
                raise ValueError(preview.get('clarification') or 'unsupported or unsafe outcome clause: '+clause)
            actions=preview.get('intent',{}).get('actions',[])
            if not actions or any(a.get('kind')=='undo' for a in actions): raise ValueError('mission clauses require complete forward task contracts')
            stages.append({'type':'workspace_task','request':clause,
                           'constraints':{k:copy.deepcopy(v) for k,v in preview.get('intent',{}).get('constraints',{}).items()
                                          if k not in ('moves','patches','text_replacements')}})
    return _normalize({'name':original,'stages':stages},root)


def _derive_mission(agent,outcome_request,root_dir=None,conversation_id=None,observation=None):
    """Compile an entire bounded outcome without memory, disk, or learning effects."""
    from xaip.cli import _checked_path
    agent.k.store.verify_integrity();snapshot=capture_agent(agent)
    try:
        root=_checked_path(root_dir or Path.cwd(),directory=True,must_exist=True)
        context=getattr(agent,'_projectx_context',None)
        if context and root==Path(context['brain_root']):
            # Historical inbox missions have separately contained source/output
            # checks. A plan does not become an ordinary writable brain task.
            request=re.sub(r'^(?:outcome|goal)\s*:?[ ]*','',outcome_request,flags=re.I) if isinstance(outcome_request,str) else outcome_request
            spec=_normalize(request,root)
            if any(s['type']=='workspace_task' for s in spec['stages']): raise ValueError('Select an owner workspace outside the brain for workspace task missions')
            simulation=simulate_mission(agent,spec,root_dir=root)
            contracts=[{'id':s['id'],'type':s['type'],'sources':_fingerprint(root,{'stages':[s]}),
                        'verification':'contained inbox paths and finite facade receipts'} for s in spec['stages']]
            risks=simulation['blocking_risks']
            return {'status':'blocked' if risks else 'planned','success':not risks,'spec':spec,'plan':copy.deepcopy(spec['stages']),
                    'contracts':contracts,'clarification':risks[0].get('reason',risks[0]['kind']) if risks else None,
                    'simulation':simulation,'conversation_id':conversation_id,'persistent':False}
        spec=_outcome_spec(agent,outcome_request,root,conversation_id,observation) if isinstance(outcome_request,str) else _normalize(outcome_request,root)
        state=observation or _observe_workspace(agent,root);contracts=[];risks=[];predicted=[]
        for stage in spec['stages']:
            preview=None
            if stage['type']=='workspace_task':
                preview=_workspace(agent,stage['request'],root,'plan',conversation_id,stage.get('constraints'),observation)
                if preview.get('status')!='planned' or preview.get('success') is not True:
                    risks.append({'kind':'workspace_preflight','stage_id':stage['id'],'reason':preview.get('clarification') or 'unsupported workspace task'})
            elif stage['type']=='compose_dossier':
                preview=_workspace(agent,'write report to '+json.dumps(stage['output']),root,'plan',conversation_id,observation=observation)
                if preview.get('status')!='planned' or preview.get('success') is not True:
                    risks.append({'kind':'output_collision','stage_id':stage['id'],'reason':preview.get('clarification') or 'report target is occupied'})
            else:
                simulation=simulate_mission(agent,{'stages':[dict(stage,depends_on=[])]},root_dir=root)
                risks.extend(dict(risk,stage_id=stage['id']) for risk in simulation['blocking_risks'])
                if stage['type']=='repair_code' and stage.get('helper') and _helper_matches(agent,stage['helper']) is False:
                    risks.append({'kind':'helper_contract','stage_id':stage['id'],'reason':'The existing helper does not satisfy the declared parameters, finite examples or domain.'})
            stage_observation=_stage_observation(stage,state,preview)
            contracts.append({'id':stage['id'],'type':stage['type'],'observation':stage_observation,
                              'meaning_rules':copy.deepcopy((preview or {}).get('remembered_rules',[])),
                              'request':(preview or {}).get('request_text',stage.get('request')),
                              'verification':'fresh source identity, typed facade verification and journaled exact bytes'})
            predicted.append({'id':stage['id'],'type':stage['type'],'depends_on':stage['depends_on'],
                              'predicted_mutations':int(stage['type'] not in ('analyze_tables',))})
        simulation={'schema':'xaip-mission-simulation-v1','root':str(root),'mission':spec['name'],
                    'predicted_stages':predicted,'blocking_risks':risks,'safe_to_execute':not risks,
                    'estimated_mutations':sum(p['predicted_mutations'] for p in predicted)}
        return {'status':'blocked' if risks else 'planned','success':not risks,'spec':spec,'plan':copy.deepcopy(spec['stages']),
                'contracts':contracts,'clarification':risks[0]['reason'] if risks else None,'simulation':simulation,
                'conversation_id':conversation_id,'persistent':False}
    except (ValueError,TypeError,KeyError,OSError,UnicodeError) as exc:
        return {'status':'clarification_required','success':False,'spec':None,'plan':[], 'contracts':[],
                'clarification':str(exc),'simulation':{'safe_to_execute':False,'blocking_risks':[{'kind':'outcome_validation','reason':str(exc)}]},
                'conversation_id':conversation_id,'persistent':False}
    finally: restore_agent(agent,snapshot)


def derive_mission(agent,outcome_request,root_dir=None,conversation_id=None):
    return _derive_mission(agent,outcome_request,root_dir,conversation_id)


def _mission_context(agent,writable=False):
    from xaip.cognition.projectx_runtime import _context
    if writable and (agent._ep is not None or agent._state in ('stepped','acted')): raise RuntimeError('mission cannot take over an episode')
    return _context(agent,writable=writable)


def _helper_stage(contract):
    if not isinstance(contract,dict) or set(contract)-{'tool_name','examples','param_names','candidates','input_domain'}:
        raise ValueError('helper contract needs a name, parameters and finite examples')
    stage=dict(copy.deepcopy(contract),type='invent_tools')
    from xaip.python_tools import validate_tool_examples
    if not isinstance(stage.get('tool_name'),str) or not re.fullmatch(r'[a-z][a-z0-9_]{0,63}',stage['tool_name']): raise ValueError('invalid helper tool name')
    stage.setdefault('param_names',['x']);validate_tool_examples(stage.get('examples'),stage['param_names'])
    _check_json(stage)
    return stage


def _helper_matches(agent,contract,record=None):
    """Check a current helper against the owner's finite contract, without credit."""
    from xaip.python_tools import resolve_tool,execute_stored_tool
    helper=_helper_stage(contract);record=record or resolve_tool(agent,helper['tool_name'])
    if record is None: return None
    if record['content']['params']!=helper['param_names']: return False
    domain=helper.get('input_domain',[])
    if (not isinstance(domain,list) or len(domain)>64 or any(not isinstance(args,list)
            or len(args)!=len(helper['param_names']) for args in domain)): raise ValueError('helper domain requires at most 64 finite argument lists')
    try:
        for case in helper['examples']:
            actual=execute_stored_tool(agent,helper['tool_name'],case.get('args',[]),case.get('kwargs',{}))
            if canon(actual)!=canon(case['expected']): return False
        for args in domain: execute_stored_tool(agent,helper['tool_name'],args)
    except (ValueError,RuntimeError,TypeError,KeyError): return False
    return True


def _memory_observation(agent):
    records={}
    for namespace in ('semantic','procedural'):
        for key in agent.k.store.keys(namespace):
            record=agent.k.store.get(namespace,key)
            if isinstance(record,dict) and record.get('id')==key and isinstance(record.get('content'),dict) and isinstance(record.get('relations'),dict):
                records[namespace+'/'+key]=copy.deepcopy(record)
    if len(records)>4096 or len(canon(records))>16*1024*1024: raise ValueError('mission memory observation exceeds bounded budget')
    return records


def _memory_delta(before,after):
    delta=[]
    for identity in sorted(set(before)|set(after)):
        old,new=before.get(identity),after.get(identity)
        if old==new: continue
        namespace,key=identity.split('/',1)
        delta.append({'namespace':namespace,'key':key,'before':old,'after':new,
                      'after_sha256':hashlib.sha256(canon(new).encode()).hexdigest()})
    if len(delta)>512 or len(canon(delta))>4*1024*1024: raise ValueError('mission active memory delta exceeds bounded budget')
    return delta


def _memory_binding_key(namespace,key):
    return 'MISSION_MEMORY_BINDING|'+hashlib.sha256((namespace+'/'+key).encode()).hexdigest()


def _undo_stage_memory(agent,pending,progress):
    if progress.get('memory_undo',{}).get('status')=='undone': return progress['memory_undo']
    delta=progress.get('memory_delta')
    if delta is None:
        if progress['type'] in ('ingest_docs','invent_tools'):
            return {'status':'conflict','conflicts':['missing_active_memory_ownership']}
        delta=[]
    conflicts=[]
    for entry in delta:
        current=agent.k.store.get(entry['namespace'],entry['key'])
        digest=hashlib.sha256(canon(current).encode()).hexdigest()
        restoration=agent.k.store.get('working','MISSION_MEMORY_RESTORE|'+hashlib.sha256((entry['namespace']+'/'+entry['key']).encode()).hexdigest())
        logical=False
        if restoration:
            body={k:v for k,v in restoration.items() if k!='hmac_sha256'}
            logical=(hmac.compare_digest(restoration.get('hmac_sha256',''),_mission_signature(agent,body))
                     and restoration.get('current_sha256')==digest and restoration.get('restored_sha256')==entry['after_sha256'])
        if digest!=entry['after_sha256'] and not logical:
            conflicts.append(entry['namespace']+'/'+entry['key'])
    if conflicts: return {'status':'conflict','conflicts':conflicts,'owner_memory_edits_preserved':True}
    proof=['mission:'+pending['mission_id']+':'+progress['id']];effects=[]
    for entry in reversed(delta):
        namespace,key=entry['namespace'],entry['key'];old=entry['before'];active=entry['after']
        if old is None:
            agent.mem.invalidate('LEARNING',namespace,key,reason='mission_undo:'+pending['mission_id']+':'+progress['id'],evidence=proof)
        else:
            agent.mem.update('LEARNING',namespace,key,copy.deepcopy(old['content']),reason='mission_previous_binding_restored',evidence=proof,
                             confidence=old['confidence'],reliability=old['reliability'],relations=copy.deepcopy(old['relations']))
        restored=agent.k.store.get(namespace,key);digest=hashlib.sha256(canon(restored).encode()).hexdigest()
        restoration={'mission_id':pending['mission_id'],'stage_id':progress['id'],'namespace':namespace,'key':key,
                     'current_sha256':digest,'restored_sha256':hashlib.sha256(canon(old).encode()).hexdigest()}
        restoration['hmac_sha256']=_mission_signature(agent,restoration)
        agent.k.store.write('WORKSPACE','working','MISSION_MEMORY_RESTORE|'+hashlib.sha256((namespace+'/'+key).encode()).hexdigest(),
                            restoration,'authenticated_prior_memory_binding_restored',proof)
        effects.append({'namespace':namespace,'key':key,'status':'invalidated' if old is None else 'restored',
                        'after_sha256':digest,'active_content_sha256':hashlib.sha256(canon(old['content'] if old else None).encode()).hexdigest()})
        if old is None or 'invalidated' in old.get('relations',{}):
            binding={'mission_id':pending['mission_id'],'stage_id':progress['id'],'namespace':namespace,'key':key,
                     'invalidated_sha256':digest,'active_record':copy.deepcopy(active)}
            binding['hmac_sha256']=_mission_signature(agent,binding)
            agent.k.store.write('WORKSPACE','working',_memory_binding_key(namespace,key),binding,'mission_active_memory_deactivated',proof)
    return {'status':'undone','effects':effects}


def _reactivate_selected_memory(agent,stage,root,preview=None):
    """A new authorization can reactivate only an unchanged mission tombstone."""
    if stage['type'] not in ('ingest_docs','invent_tools','workspace_task'): return
    from xaip import computer_tools as COMPUTER
    sources=list(stage.get('sources',[]))
    if stage['type']=='workspace_task':
        sources.extend(path for action in (preview or {}).get('intent',{}).get('actions',[]) if action.get('kind')=='ingest' for path in action.get('paths',[]))
    selected={str(relative_path(root,p,exists=True)) for p in sources}
    for namespace in ('semantic','procedural'):
        for key in agent.k.store.keys(namespace):
            current=agent.k.store.get(namespace,key)
            if not isinstance(current,dict) or 'invalidated' not in current.get('relations',{}): continue
            binding=agent.k.store.get('working',_memory_binding_key(namespace,key))
            if not binding: continue
            body={k:v for k,v in binding.items() if k!='hmac_sha256'}
            if (not hmac.compare_digest(binding.get('hmac_sha256',''),_mission_signature(agent,body))
                    or hashlib.sha256(canon(current).encode()).hexdigest()!=binding['invalidated_sha256']): continue
            active=binding['active_record'];content=active['content'];permitted=False
            if stage['type'] in ('ingest_docs','workspace_task') and namespace=='semantic':
                if content.get('file') in selected:
                    path=Path(content['file']);data=COMPUTER.read_file(root,path.relative_to(root).as_posix())
                    permitted=hashlib.sha256(data).hexdigest()==content.get('source_sha256')
                elif content.get('knowledge_provenance'):
                    permitted=all(p.get('file') in selected and p.get('source_sha256')==hashlib.sha256(
                        COMPUTER.read_file(root,Path(p['file']).relative_to(root).as_posix())).hexdigest()
                        for p in content['knowledge_provenance'])
            elif stage['type']=='invent_tools' and namespace=='procedural' and content.get('name')==stage['tool_name']:
                from xaip.python_tools import verify_python_tool
                permitted=content.get('params')==stage['param_names'] and bool(verify_python_tool(stage['tool_name'],content['source'],stage['examples'],stage['param_names']))
            if permitted:
                agent.mem.update('LEARNING',namespace,key,copy.deepcopy(content),reason='owner_selected_mission_memory_reactivated',
                    evidence=['owner:selected-source','mission:'+binding['mission_id']],confidence=active['confidence'],reliability=active['reliability'],relations=copy.deepcopy(active['relations']))


def _unreplaced_undo(pending):
    completed={p['id'] for p in pending['stages'] if p['status']=='completed'
               and p.get('undo',{}).get('status')!='undone' and p.get('memory_undo',{}).get('status')!='undone'}
    return next((p for p in pending['stages'] if (p.get('undo',{}).get('status')=='undone'
                 or p.get('memory_undo',{}).get('status')=='undone') and p.get('replaced_by') not in completed),None)


def _insert_helper(agent,pending,stage,index,contract):
    helper=_helper_stage(contract)
    if len(pending['stages'])>=32 or len(pending.get('replans',[]))>=8: raise ValueError('bounded helper replan budget exhausted')
    helper.update(id='helper_'+str(len(pending.get('replans',[]))+1),depends_on=list(stage['depends_on']))
    stage['depends_on']=list(dict.fromkeys(stage['depends_on']+[helper['id']]))
    pending['spec']['stages'].insert(index,helper)
    pending['stages'].insert(index,{'id':helper['id'],'type':'invent_tools','depends_on':helper['depends_on'],'status':'waiting'})
    observation=_stage_observation(helper,_observe_workspace(agent,Path(pending['root'])))
    pending['contracts'].insert(index,{'id':helper['id'],'type':'invent_tools','observation':observation,
                                     'meaning_rules':[],'verification':'finite native helper synthesis through proposal verification'})
    _mission_event(agent,pending,'replan',{'stage_id':stage['id'],'added_helper':helper['id'],
                   'contract':copy.deepcopy(contract),'preserved_completed':[p['id'] for p in pending['stages'] if p['status']=='completed']})
    _save_mission(agent,pending)


def _mission_signature(agent,payload):
    context=_mission_context(agent)
    return hmac.new(context['_auth_key'],canon(payload).encode(),hashlib.sha256).hexdigest()


def _mission_event(agent,pending,kind,detail):
    index=len(pending.setdefault('events',[]))
    if index>=256: raise ValueError('bounded mission provenance budget exceeded')
    event={'schema':'projectx-mission-event-v1','mission_id':pending['mission_id'],'sequence':index,
           'brain_id':pending['brain_id'],'kind':kind,'detail':copy.deepcopy(detail),
           'previous':pending['events'][-1]['sha256'] if index else pending['mission_id']}
    digest=hashlib.sha256(canon(event).encode()).hexdigest();event['hmac_sha256']=_mission_signature(agent,event)
    key='MISSION_EVENT|'+pending['mission_id']+'|'+str(index)
    if agent.k.store.get('working',key) is not None: raise ValueError('mission provenance cannot be overwritten')
    agent.k.store.write('WORKSPACE','working',key,event,'authenticated_mission_provenance',['mission:'+pending['mission_id']])
    pending['events'].append({'key':key,'sha256':digest})
    if kind=='replan': pending.setdefault('replans',[]).append(copy.deepcopy(detail))


def _save_mission(agent,pending):
    from xaip.cognition.brain_workspace import persist_projectx
    pending['replan_provenance']=copy.deepcopy(pending.get('events',[]))
    unsigned={k:v for k,v in pending.items() if k!='hmac_sha256'}
    pending['hmac_sha256']=_mission_signature(agent,unsigned)
    evidence=['mission:'+pending['mission_id']]
    for key in ('PENDING_MISSION','PENDING_MISSION_CHECKPOINT','MISSION|'+pending['mission_id']):
        agent.k.store.write('WORKSPACE','working',key,pending,'authenticated_mission_checkpoint',evidence)
    persist_projectx(agent)


def _load_mission(agent,mission_id=None,*,writable=True):
    agent.k.store.verify_integrity();context=_mission_context(agent,writable=writable)
    pending=agent.k.store.get('working','MISSION|'+mission_id) if mission_id else agent.k.store.get('working','PENDING_MISSION_CHECKPOINT')
    if not pending: return None
    unsigned={k:v for k,v in pending.items() if k!='hmac_sha256'}
    if (pending.get('brain_id')!=context['brain_id'] or not hmac.compare_digest(str(pending.get('hmac_sha256','')),_mission_signature(agent,unsigned))):
        raise ValueError('mission checkpoint authentication or brain identity changed')
    previous=pending['mission_id']
    for index,item in enumerate(pending.get('events',[])):
        event=agent.k.store.get('working',item['key'])
        if not event: raise ValueError('mission provenance is missing')
        body={k:v for k,v in event.items() if k!='hmac_sha256'}
        if (body.get('previous')!=previous or body.get('sequence')!=index
                or hashlib.sha256(canon(body).encode()).hexdigest()!=item['sha256']
                or not hmac.compare_digest(event.get('hmac_sha256',''),_mission_signature(agent,body))):
            raise ValueError('mission provenance authentication changed')
        previous=item['sha256']
    return copy.deepcopy(pending)


def _adaptive_result(agent,pending,**extra):
    completed=pending['status']=='completed'
    signed_replans=[agent.k.store.get('working',item['key']) for item in pending.get('events',[])]
    signed_replans=[event for event in signed_replans if event and event.get('kind')=='replan']
    result=_result(agent,pending,spec=pending['spec'],contracts=pending['contracts'],
                   simulation=pending['simulation'],clarification=pending.get('clarification'),
                   replans=pending.get('replans',[]),provenance=pending.get('events',[]),
                   replan_provenance=signed_replans,
                   verified_success=completed,conversation_id=pending.get('conversation_id'),**extra)
    if pending['status']=='undone': result.update(success=True,verified_success=True)
    return result


def _checkpoint_mission(agent,pending,stage,reason,simulation=None):
    pending.update(status='pending_checkpoint',clarification=reason,blocked_stage=stage['id'])
    if simulation: pending['stage_simulation']=simulation
    _mission_event(agent,pending,'checkpoint',{'stage_id':stage['id'],'reason':reason,'simulation':simulation})
    _save_mission(agent,pending)
    return _adaptive_result(agent,pending,owner_edits_preserved=True)


def _fresh_document_stage(agent,pending,root,state,index):
    from xaip.world_model.model import simulate_mission_stage
    # Only read-only evidence stages can be refreshed automatically. Earlier
    # verified receipts remain immutable; the new ingestion is a new DAG node.
    completed=[(s,p) for s,p in zip(pending['spec']['stages'],pending['stages'])
               if s['type']=='ingest_docs' and p['status']=='completed'
               and p.get('memory_undo',{}).get('status')!='undone' and not p.get('replaced_by')]
    latest={}
    for stage,progress in completed: latest[stage.get('source_scope') or tuple(stage['sources'])]=(stage,progress)
    for stage,progress in latest.values():
        old=progress['verified_observation'];new=_stage_observation(stage,state)
        prediction=simulate_mission_stage(old,new,refreshable=bool(pending['adaptive']))
        if prediction['status']=='safe': continue
        current=pending['spec']['stages'][index]
        if prediction['status']=='checkpoint':
            return _checkpoint_mission(agent,pending,current,'Document evidence changed; static execution cannot refresh it.',prediction)
        if len(pending.get('replans',[]))>=8 or len(pending['stages'])>=32:
            return _checkpoint_mission(agent,pending,current,'Bounded mission replan budget exhausted.',prediction)
        refreshed=dict(stage,id='refresh_'+str(len(pending.get('replans',[]))+1),
                       sources=list(new['sources']),depends_on=[stage['id']])
        current['depends_on']=list(dict.fromkeys(current['depends_on']+[refreshed['id']]))
        pending['spec']['stages'].insert(index,refreshed)
        pending['stages'].insert(index,{'id':refreshed['id'],'type':refreshed['type'],
                                     'depends_on':refreshed['depends_on'],'status':'waiting'})
        pending['contracts'].insert(index,{'id':refreshed['id'],'type':'ingest_docs','observation':new,
                                         'meaning_rules':[],'verification':'fresh current document bytes'})
        _mission_event(agent,pending,'replan',{'stage_id':current['id'],'added_stage':refreshed['id'],
                       'changed_sources':prediction['changed_sources'],'prediction_hash':prediction['prediction_hash'],
                       'preserved_completed':[p['id'] for p in pending['stages'] if p['status']=='completed']})
        _save_mission(agent,pending);return 'refresh'
    return None


def _report_dependency_paths(pending,stage,state):
    """Keep a dependency-scoped report from claiming unrelated branch files."""
    definitions={item['id']:item for item in pending['spec']['stages']}
    progress={item['id']:item for item in pending['stages']}
    selected=set()
    for dependency in stage['depends_on']:
        definition=definitions[dependency];completed=progress[dependency]
        if completed['status']!='completed': continue
        if definition['type']=='ingest_docs':
            selected.update(_documents(state,definition['source_scope']) if definition.get('source_scope')
                            else definition['sources'])
        elif definition['type']=='analyze_tables':
            selected.update(definition['sources'].values())
        elif definition['type']=='workspace_task':
            result=completed.get('result') or {}
            for action in (result.get('plan') or {}).get('actions',[]):
                if action['kind'] in ('move','copy','generate') and action.get('destination'):
                    selected.add(action['destination'])
                if action['kind']=='copy': selected.add(action['source'])
                if action['kind']=='replace': selected.add(action['source'])
        elif definition['type']=='compose_dossier':
            selected.add(definition['output'])
    return sorted(path for path in selected if path in state['files'])


def _run_adaptive(agent,root,pending,auth_key=None,progress_callback=None):
    from xaip.world_model.model import simulate_mission_stage
    index=0
    while index<len(pending['spec']['stages']):
        stage=pending['spec']['stages'][index];progress=pending['stages'][index]
        if progress['status'] in ('completed','skipped'): index+=1;continue
        if any(p['status'] not in ('completed','skipped') for p in pending['stages'] if p['id'] in stage['depends_on']):
            raise ValueError('mission dependency has not been verified')
        state=_observe_workspace(agent,root,cached=True)
        if stage['type']=='repair_code' and stage.get('helper'):
            from xaip.python_tools import resolve_tool
            helper_match=_helper_matches(agent,stage['helper'])
            if helper_match is False:
                return _checkpoint_mission(agent,pending,stage,'The existing helper differs from the declared finite repair contract. Select a new verified helper binding.')
            if helper_match is None:
                _insert_helper(agent,pending,stage,index,stage['helper']);continue
        if stage['type']!='ingest_docs':
            refreshed=_fresh_document_stage(agent,pending,root,state,index)
            if isinstance(refreshed,dict): return refreshed
            if refreshed=='refresh': continue
        contract=pending['contracts'][index];preview=None
        if stage['type']=='workspace_task':
            preview=_workspace(agent,stage['request'],root,'plan',pending.get('conversation_id'),stage.get('constraints'))
        observed=_stage_observation(stage,state,preview)
        prediction=simulate_mission_stage(contract['observation'],observed,
                                         refreshable=stage['type'] in ('ingest_docs','analyze_tables') and pending['adaptive'],
                                         allow_new_selection=stage['type']=='workspace_task' and pending['adaptive'])
        if prediction['status']=='checkpoint':
            return _checkpoint_mission(agent,pending,stage,'Selected source, workspace or mutation target changed; owner bytes were preserved.',prediction)
        if preview and (preview.get('status')!='planned' or preview.get('success') is not True):
            return _checkpoint_mission(agent,pending,stage,preview.get('clarification') or 'The remaining workspace plan requires clarification.')
        if stage['type']=='compose_dossier' and observed['targets'].get(stage['output']) is not None:
            return _checkpoint_mission(agent,pending,stage,'The report destination contains owner data. Select another output or skip this stage.')
        if stage['type']=='analyze_tables':
            analytical=simulate_mission(agent,{'stages':[dict(stage,depends_on=[])]},root_dir=root)
            if not analytical['safe_to_execute']:
                return _checkpoint_mission(agent,pending,stage,analytical['blocking_risks'][0].get('reason','Table reconciliation failed current SQLite preflight.'),analytical)
        if prediction['status']=='replan':
            _mission_event(agent,pending,'replan',{'stage_id':stage['id'],'changed_sources':prediction['changed_sources'],
                           'prediction_hash':prediction['prediction_hash'],'preserved_completed':[p['id'] for p in pending['stages'] if p['status']=='completed']})
            contract['observation']=observed
            if stage['type']=='ingest_docs': stage['sources']=list(observed['sources'])
        estimate=agent.sm.predict_success({'source_freshness':'stale' if prediction['status']=='replan' else 'fresh'},'mission_'+stage['type'])
        utility=estimate['p']-(1-estimate['p'])*agent.k.config['c_fail']
        if utility<0: return _checkpoint_mission(agent,pending,stage,'The remaining stage has negative expected utility.')
        progress.update(status='running',confidence=estimate['p'],expected_utility=utility,simulation=prediction)
        pending.update(status='running',clarification=None)
        _mission_event(agent,pending,'stage_preflight',{'stage_id':stage['id'],'observation':observed,'simulation':prediction})
        _save_mission(agent,pending)
        if progress_callback: progress_callback(copy.deepcopy(pending))
        # Recheck after callbacks and durable publication. A plan cannot acquire
        # permission to mutate newly edited owner bytes during that boundary.
        forced=_stage_observation(stage,_observe_workspace(agent,root),preview)
        immediate=simulate_mission_stage(observed,forced,refreshable=False)
        if immediate['status']!='safe':
            return _checkpoint_mission(agent,pending,stage,'Selected bytes changed after preflight; execution was stopped.',immediate)
        memory_before=_memory_observation(agent)
        _reactivate_selected_memory(agent,stage,root,preview)
        if stage['type']=='ingest_docs':
            from xaip.cognition.knowledge import ingest_knowledge
            result=ingest_knowledge(agent,[relative_path(root,p,exists=True) for p in stage['sources']],
                                    _task_facts=not agent.k.config['learning_enabled'])
        elif stage['type']=='analyze_tables':
            result=agent.analyze_tables({name:relative_path(root,p,exists=True) for name,p in stage['sources'].items()},stage['query'],root=root,question=stage.get('question'))
        elif stage['type']=='invent_tools':
            result=agent.invent_tool(stage['tool_name'],stage['examples'],stage['param_names'],max_candidates=24,
                candidate_proposals=stage.get('candidates'),input_domain=stage.get('input_domain'),active_inquiry=True,use_local_proposer=pending['local_proposer'])
        elif stage['type']=='compose_dossier':
            sources=_report_dependency_paths(pending,stage,state)
            request=('write report from '+json.dumps(sources[0],ensure_ascii=False)+' to '+json.dumps(stage['output'])
                     if len(sources)==1 else 'write report to '+json.dumps(stage['output']))
            result=_workspace(agent,request,root,'execute',pending.get('conversation_id'))
        elif stage['type']=='repair_code':
            if stage.get('request'):
                result=_workspace(agent,stage['request'],root,'execute',pending.get('conversation_id'))
            else:
                from xaip import computer_tools as COMPUTER
                from xaip.cognition.projectx_runtime import _protected
                context=_mission_context(agent,writable=True)
                repaired=COMPUTER.verified_repair(agent,root,stage['directory'],Path(context['journal_root'])/'mission-repair',goals=stage.get('goals'),max_candidates=64)
                if repaired.get('success'):
                    repair_fresh=_stage_observation(stage,_observe_workspace(agent,root))
                    if simulate_mission_stage(observed,repair_fresh)['status']!='safe':
                        return _checkpoint_mission(agent,pending,stage,'Repair sources changed during synthesis; owner bytes were preserved.')
                    # The pre-synthesis state remains the single immutable patch
                    # baseline. Later bytes can only invalidate it.
                    plan=COMPUTER.plan_restructure(copy.deepcopy(state),repair_python=True,
                                                  constraints={'moves':{},'preserve_backups':True},patches=repaired['patches'])
                    from xaip.cognition.projectx_runtime import _counterfactual,_intent_record,_commit_receipt
                    try: predicted=_counterfactual(copy.deepcopy(state),plan)
                    except (ValueError,OSError,UnicodeError):
                        return _checkpoint_mission(agent,pending,stage,'The pinned repair source changed before counterfactual verification; owner bytes were preserved.')
                    if not predicted['safe']:
                        return _checkpoint_mission(agent,pending,stage,'Verified repair failed workspace counterfactual.',predicted)
                    import uuid
                    from xaip.planning.task_types import TaskIntent
                    task_id=uuid.uuid4().hex
                    intent=TaskIntent('Verified mission repair: '+stage['directory'],actions=[{
                        'id':'repair_1','kind':'repair','enabled':True,'paths':sorted(repaired['patches'])}],constraints=plan['constraints']).to_dict()
                    _intent_record(agent,task_id,intent,plan,input_fingerprint=hashlib.sha256(canon(observed).encode()).hexdigest(),counterfactual=predicted)
                    progress['prepared_task_id']=task_id;_save_mission(agent,pending)
                    try: receipt=COMPUTER.execute_plan(plan,journal_root=context['journal_root'],auth_key=context['_auth_key'],protected_roots=_protected(agent,root))
                    except (ValueError,OSError):
                        return _checkpoint_mission(agent,pending,stage,'The pinned repair workspace changed before journal execution; recovery remains retained.')
                    if receipt.get('tx_id'):
                        committed=_commit_receipt(agent,receipt,agent.k.store.get('working','TASK_INTENT|'+task_id))
                        if committed.get('status')!='brain_reconciled':
                            return _checkpoint_mission(agent,pending,stage,'The repair journal needs recovery verification.',committed)
                    result=dict(repaired,status='verified',task_id=task_id,tx_id=receipt.get('tx_id'),journal_verification=receipt.get('verification'))
                else: result=repaired
        else: result=_workspace(agent,stage['request'],root,'execute',pending.get('conversation_id'),stage.get('constraints'))
        progress['result']=copy.deepcopy(result)
        progress['memory_delta']=_memory_delta(memory_before,_memory_observation(agent))
        _mission_event(agent,pending,'active_memory_delta',{'stage_id':stage['id'],'delta':progress['memory_delta']})
        if stage['type']=='repair_code' and stage.get('helper') and result.get('success') is not False:
            from xaip.python_tools import verify_python_tool
            from xaip import computer_tools as COMPUTER
            match=re.fullmatch(r'repair\s+[a-z][a-z0-9_]*\s+in\s+(?:"([^"\n]+)"|\x27([^\x27\n]+)\x27|([^\s]+))',stage['request'],re.I)
            path=next(value for value in match.groups() if value is not None)
            data=COMPUTER.read_file(root,path,max_bytes=16*1024*1024)
            helper=stage['helper']
            if not verify_python_tool(helper['tool_name'],data.decode('utf-8'),helper['examples'],helper['param_names']):
                tx_id=result.get('tx_id')
                if tx_id:
                    from xaip.cognition.projectx_runtime import undo_computer_action
                    progress['undo']=undo_computer_action(agent,tx_id,correction=True,reason='repair violated declared helper examples')
                return _checkpoint_mission(agent,pending,stage,'The repaired source failed the independent declared finite helper examples.')
        if result.get('status')=='ambiguous':
            progress['status']='pending_inquiry';pending['status']='pending_inquiry'
            _mission_event(agent,pending,'inquiry',{'stage_id':stage['id']});_save_mission(agent,pending)
            return _adaptive_result(agent,pending)
        if result.get('success') is False or result.get('status') in ('failed','rejected','budget_exhausted','clarification_required','blocked'):
            return _checkpoint_mission(agent,pending,stage,result.get('clarification') or 'Stage verification did not succeed.')
        after=_observe_workspace(agent,root)
        if stage['type'] in ('ingest_docs','analyze_tables') and _stage_observation(stage,after)!=observed:
            return _checkpoint_mission(agent,pending,stage,'Document or table source changed during execution; verification is stale.')
        progress.update(status='completed',verified_observation=_stage_observation(stage,after,preview))
        _mission_event(agent,pending,'stage_verified',{'stage_id':stage['id'],'status':result.get('status'),
                       'tx_id':result.get('tx_id'),'result_sha256':hashlib.sha256(canon(result).encode()).hexdigest()})
        if agent.k.config['learning_enabled']:
            agent.sm.record_outcome({},estimate['p'],estimate['p'],True,True,
                ['mission:'+pending['mission_id']+':'+stage['id']],domain='mission_'+stage['type'],source='verified_mission_stage')
        _save_mission(agent,pending)
        if progress_callback: progress_callback(copy.deepcopy(pending))
        index+=1
    missing=_unreplaced_undo(pending)
    if missing:
        definition=next(s for s in pending['spec']['stages'] if s['id']==missing['id'])
        return _checkpoint_mission(agent,pending,definition,'An original verified effect was undone and has no verified replacement. Complete or revise the correction first.')
    pending.pop('pending_correction',None)
    pending.update(status='completed',clarification=None)
    _mission_event(agent,pending,'completed',{'verified_stages':[p['id'] for p in pending['stages'] if p['status']=='completed']})
    _save_mission(agent,pending)
    if progress_callback: progress_callback(copy.deepcopy(pending))
    return _adaptive_result(agent,pending)


def pursue_mission(agent,mission,*,root_dir=None,local_proposer=True,auth_key=None,progress_callback=None,
                   mode='execute',conversation_id=None,adaptive=True):
    if mode not in ('execute','plan','simulate'): raise ValueError('mission mode must be execute, plan or simulate')
    if type(adaptive) is not bool or type(local_proposer) is not bool: raise ValueError('mission controls must be Boolean')
    if progress_callback is not None and not callable(progress_callback): raise ValueError('progress_callback must be callable')
    context=getattr(agent,'_projectx_context',None)
    if mode!='execute': return derive_mission(agent,mission,root_dir,conversation_id)
    if context:
        _mission_context(agent,writable=True)
        if auth_key is not None and normalize_auth_key(auth_key)!=context['_auth_key']: raise PermissionError('mission authentication does not match bound brain')
    # Historical inbox/unbound callers retain their original atomic contract.
    if context is None or (root_dir is not None and Path(root_dir).resolve()==Path(context['brain_root'])):
        return _legacy_pursue_mission(agent,mission,root_dir=root_dir,local_proposer=local_proposer,auth_key=auth_key,progress_callback=progress_callback)
    _mission_context(agent,writable=True)
    if auth_key is not None and normalize_auth_key(auth_key)!=context['_auth_key']: raise PermissionError('mission authentication does not match bound brain')
    if agent._ep is not None or agent._state in ('stepped','acted'): raise RuntimeError('mission cannot take over an episode')
    prior=agent.k.store.get('working','PENDING_MISSION_CHECKPOINT')
    if prior and prior.get('status') in ('running','pending_inquiry','pending_checkpoint'):
        return {'status':'pending_checkpoint','success':False,'mission_id':prior['mission_id'],'clarification':'Resume or undo the retained mission before starting another.'}
    derived=derive_mission(agent,mission,root_dir,conversation_id)
    if not derived['success']: return derived
    import uuid
    root=Path(derived['simulation']['root']);spec=derived['spec']
    pending={'schema':'projectx-adaptive-mission-v1','mission_id':uuid.uuid4().hex,'brain_id':context['brain_id'],
             'root':str(root),'root_identity':derived['contracts'][0]['observation']['root_identity'],
             'spec':spec,'original_spec':copy.deepcopy(spec),'status':'running','adaptive':adaptive,
             'local_proposer':local_proposer,'contracts':derived['contracts'],'simulation':derived['simulation'],
             'conversation_id':conversation_id,'events':[],'replans':[],
             'stages':[{'id':s['id'],'type':s['type'],'depends_on':s['depends_on'],'status':'waiting'} for s in spec['stages']]}
    _mission_event(agent,pending,'derived',{'spec':copy.deepcopy(spec),'contracts':copy.deepcopy(derived['contracts'])})
    _save_mission(agent,pending)
    return _run_adaptive(agent,root,pending,auth_key,progress_callback)


def resume_mission(agent,answer=None,*,mission_id=None,root_dir=None,auth_key=None,progress_callback=None):
    if mission_id is None and isinstance(answer,str) and agent.k.store.get('working','MISSION|'+answer) is not None:
        mission_id,answer=answer,None
    context=getattr(agent,'_projectx_context',None)
    if not context or not agent.k.store.get('working','PENDING_MISSION_CHECKPOINT') and mission_id is None:
        return _legacy_resume_mission(agent,answer,root_dir=root_dir,auth_key=auth_key,progress_callback=progress_callback)
    pending=_load_mission(agent,mission_id)
    if pending is None: return {'status':'no_pending_mission','success':False,'state_hash':agent.k.state_hash()}
    if auth_key is not None and normalize_auth_key(auth_key)!=context['_auth_key']: raise PermissionError('mission authentication does not match bound brain')
    from xaip.cli import _checked_path
    root=_checked_path(pending['root'],writing=True,directory=True,must_exist=True)
    if root_dir is not None and _checked_path(root_dir,directory=True,must_exist=True)!=root: raise ValueError('mission belongs to another root')
    if pending['status']=='completed' and _unreplaced_undo(pending):
        pending['status']='pending_checkpoint';pending['clarification']='An undone effect has no verified replacement.';_save_mission(agent,pending)
    if pending['status'] in ('completed','undone'): return _adaptive_result(agent,pending,replayed=True)
    if pending.get('undo_requested'):
        return _adaptive_result(agent,pending,explanation='Undo is unfinished. Retry undo after resolving the retained conflict; original mission completion is not credited.')
    if pending.get('pending_correction'):
        return _adaptive_result(agent,pending,explanation='The retained correction has unfinished effects. Retry the correction or undo this mission.')
    if _observe_workspace(agent,root)['root_identity']!=pending['root_identity']:
        return _adaptive_result(agent,pending,owner_edits_preserved=True,explanation='Selected workspace identity changed; retained stages were preserved.')
    if pending['status']=='pending_inquiry':
        inquiry=agent.k.store.get('working','PENDING_INQUIRY') or {}
        result=agent.resolve_inquiry(answer) if answer is not None else dict(inquiry.get('result') or {},status=inquiry.get('status'))
        if result.get('status') not in ('resolved','accepted','ok','invented'): return _adaptive_result(agent,pending,answer_status=result.get('status'))
        progress=next(p for p in pending['stages'] if p['status']=='pending_inquiry')
        progress.update(status='completed',result=result)
        _mission_event(agent,pending,'inquiry_resolved',{'stage_id':progress['id'],'result':result})
    elif answer is not None:
        blocked=pending.get('blocked_stage');stage=next((s for s in pending['spec']['stages'] if s['id']==blocked),None)
        output=answer.get('output') if isinstance(answer,dict) and set(answer)=={'output'} else None
        match=re.fullmatch(r'(?:report|write report|compose report)\s+(?:to|as)\s+(.+)',answer,re.I) if isinstance(answer,str) else None
        if match: output=match[1].strip('"\x27')
        if isinstance(answer,dict) and set(answer)=={'helper'} and stage and stage['type']=='repair_code':
            helper=_helper_stage(answer['helper']);index=pending['spec']['stages'].index(stage)
            _insert_helper(agent,pending,stage,index,answer['helper'])
        elif output and stage and stage['type']=='compose_dossier':
            relative_path(root,output);preview=_workspace(agent,'write report to '+json.dumps(output),root,'plan',pending.get('conversation_id'))
            if preview.get('status')!='planned' or preview.get('success') is not True: return _adaptive_result(agent,pending,answer_status='answer_rejected')
            stage['output']=output;index=pending['spec']['stages'].index(stage)
            pending['contracts'][index]['observation']=_stage_observation(stage,_observe_workspace(agent,root))
            _mission_event(agent,pending,'replan',{'stage_id':stage['id'],'owner_selected_output':output,'preserved_completed':[p['id'] for p in pending['stages'] if p['status']=='completed']})
        elif isinstance(answer,str) and re.fullmatch(r'skip(?:\s+(?:the\s+)?(?:conflicted|blocked))?(?:\s+stage)?',answer,re.I) and stage:
            next(p for p in pending['stages'] if p['id']==blocked)['status']='skipped'
            _mission_event(agent,pending,'owner_skip',{'stage_id':blocked,'reason':answer})
        else: return _adaptive_result(agent,pending,answer_status='answer_rejected')
    pending['status']='running';_save_mission(agent,pending)
    return _run_adaptive(agent,root,pending,auth_key,progress_callback)


def _require_owned_report_undo(agent,pending,progress):
    """Do not let full Undo bypass generated-report ownership protection."""
    from xaip import computer_tools as COMPUTER
    context=_mission_context(agent,writable=True)
    transaction=COMPUTER.read_transaction(progress['result']['tx_id'],journal_root=context['journal_root'],auth_key=context['_auth_key'])
    if transaction['status']=='undone': return
    stage=next(item for item in pending['spec']['stages'] if item['id']==progress['id'])
    output=stage['output'];partial=progress.get('partial_undo')
    if partial:
        retained=COMPUTER.read_transaction(partial['tx_id'],journal_root=context['journal_root'],auth_key=context['_auth_key'])
        actions=[action for action in retained['actions'] if action['kind']=='quarantine' and action['source']==output]
        if (partial.get('status')!='report_quarantined' or partial.get('original_tx_id')!=progress['result']['tx_id']
                or retained.get('status') not in ('brain_reconciled','finalized')
                or retained.get('root')!=pending['root'] or retained.get('root_identity')!=pending['root_identity']
                or len(actions)!=1 or actions[0]['sha256']!=partial.get('sha256')):
            raise ValueError('partial report recovery is not an active authenticated generation')
        try: COMPUTER.read_file(Path(pending['root']),output,max_bytes=1_000_000)
        except FileNotFoundError: return
        raise ValueError('report output is present without proven original ownership')
    bound=_journaled_report(agent,pending,stage,progress);state=bound['state']
    proof={'tx_id':progress['result']['tx_id'],'output':output,'generation_plan':bound['plan'],
           'identity':state['files'][output]['identity'],'journal_root':context['journal_root'],'auth_key':context['_auth_key']}
    COMPUTER.plan_restructure(copy.deepcopy(state),constraints={'quarantine_paths':[output],'selected_paths':[output],'preserve_backups':True},
                             authenticated_report_quarantine=proof)


def _quarantine_owned_report(agent,pending,progress):
    """Journal a partial reversal of an unchanged report, preserving owner edits."""
    from xaip import computer_tools as COMPUTER
    from xaip.cognition.projectx_runtime import _protected,_counterfactual,_intent_record,_commit_receipt
    from xaip.planning.task_types import TaskIntent
    import uuid
    existing=progress.get('partial_undo')
    if existing: return existing
    stage=next((s for s in pending['spec']['stages'] if s['id']==progress['id']),None)
    if not stage or stage['type']!='compose_dossier': return None
    try:
        bound=_journaled_report(agent,pending,stage,progress)
        root=Path(pending['root']);context=_mission_context(agent,writable=True)
        state=bound['state'];output=bound['output']
        constraints={'quarantine_paths':[output],'selected_paths':[output],'preserve_backups':True}
        proof={'tx_id':progress['result']['tx_id'],'output':output,
               'generation_plan':bound['plan'],'identity':state['files'][output]['identity'],
               'journal_root':context['journal_root'],'auth_key':context['_auth_key']}
        plan=COMPUTER.plan_restructure(copy.deepcopy(state),constraints=constraints,
                                      authenticated_report_quarantine=proof)
        actions=plan['actions']
        if len(actions)!=1 or actions[0]['kind']!='quarantine' or actions[0]['source']!=output:
            raise ValueError('partial report undo exceeded its exact output scope')
        from xaip.world_model.model import simulate_workspace_plan
        prediction=simulate_workspace_plan(copy.deepcopy(state),plan,COMPUTER.workspace_source_texts(state),
                                           permitted_generated_quarantines=(output,))
        if not prediction['safe']: return None
        task_id=uuid.uuid4().hex
        intent=TaskIntent('Owner mission undo: preserve a nonconflicting report in recovery',
            actions=[{'id':'quarantine_report','kind':'organize','enabled':True,'paths':[output]}],constraints=constraints).to_dict()
        _intent_record(agent,task_id,intent,plan,input_fingerprint=hashlib.sha256(bound['data']).hexdigest(),counterfactual=prediction)
        _save_mission(agent,pending)
        receipt=COMPUTER.execute_plan(plan,journal_root=context['journal_root'],auth_key=context['_auth_key'],protected_roots=_protected(agent,root))
        committed=_commit_receipt(agent,receipt,agent.k.store.get('working','TASK_INTENT|'+task_id))
        partial={'status':'report_quarantined' if committed['status']=='brain_reconciled' else 'conflict',
                 'success':False,'partial':True,'task_id':task_id,'tx_id':receipt['tx_id'],
                 'original_tx_id':progress['result']['tx_id'],'output':output,
                 'sha256':hashlib.sha256(bound['data']).hexdigest(),'verification':receipt.get('verification')}
        progress['partial_undo']=copy.deepcopy(partial)
        _mission_event(agent,pending,'partial_report_undo',{'stage_id':progress['id'],'result':partial})
        _save_mission(agent,pending)
        return partial
    except (ValueError,PermissionError,OSError,KeyError,TypeError): return None


def undo_mission(agent,mission_id):
    """Undo journaled stage effects in reverse dependency order, retaining conflicts."""
    pending=_load_mission(agent,mission_id)
    if pending is None: return {'status':'no_pending_mission','success':False,'mission_id':mission_id}
    if pending['status']=='undone': return dict(_adaptive_result(agent,pending),success=True,verified_success=True,replayed=True)
    from xaip.cognition.projectx_runtime import undo_computer_action
    if not pending.get('undo_requested'):
        pending.update(undo_requested=True,status='pending_checkpoint')
        _mission_event(agent,pending,'undo_requested',{'stage_ids':[p['id'] for p in pending['stages']]});_save_mission(agent,pending)
    results=[];partial_conflicts=[p['id'] for p in pending['stages']
                                 if p.get('partial_undo',{}).get('status')=='report_quarantined']
    for progress in reversed(pending['stages']):
        tx_id=progress.get('result',{}).get('tx_id')
        if tx_id and progress.get('undo',{}).get('status')!='undone':
            try:
                if progress['type']=='compose_dossier': _require_owned_report_undo(agent,pending,progress)
            except (ValueError,PermissionError,OSError,KeyError,TypeError):
                result={'status':'conflict','success':False,'tx_id':tx_id,'owner_edits_preserved':True,
                        'conflicts':['report_ownership_or_owner_reference']}
            else:
                result=undo_computer_action(agent,tx_id,correction=True,reason='owner mission undo')
            progress['undo']=copy.deepcopy(result);results.append(result)
            _mission_event(agent,pending,'undo_stage',{'stage_id':progress['id'],'tx_id':tx_id,'result':result})
            pending['status']='pending_checkpoint'
            if result.get('status')!='undone':
                pending['clarification']='Undo found intervening owner edits; those exact bytes were preserved.'
            _save_mission(agent,pending)
            if result.get('status')!='undone':
                partial=_quarantine_owned_report(agent,pending,progress) if result.get('status')=='conflict' else None
                if partial and partial.get('status')=='report_quarantined':
                    # The original transaction's audit effects remain unresolved.
                    # Continue to the actual owner conflict without crediting a
                    # complete reversal or changing unrelated files/memory.
                    results.append(copy.deepcopy(partial))
                    if progress['id'] not in partial_conflicts: partial_conflicts.append(progress['id'])
                    continue
                return {'status':'conflict','success':False,'verified_success':True,'owner_edits_preserved':True,
                        'mission_id':mission_id,'undo':results,'clarification':pending['clarification']}
        if progress.get('memory_undo',{}).get('status')=='undone': continue
        memory=_undo_stage_memory(agent,pending,progress)
        progress['memory_undo']=copy.deepcopy(memory)
        _mission_event(agent,pending,'undo_active_memory',{'stage_id':progress['id'],'result':memory})
        pending['status']='pending_checkpoint';_save_mission(agent,pending)
        if memory['status']!='undone':
            pending['clarification']='Undo cannot reverse an active memory effect without changing owner memory. The current binding was preserved.';_save_mission(agent,pending)
            return {'status':'conflict','success':False,'verified_success':True,'owner_memory_edits_preserved':True,
                    'mission_id':mission_id,'undo':results,'memory_undo':memory,'clarification':pending['clarification']}
    if partial_conflicts:
        pending['clarification']='Unchanged mission reports were preserved in recovery. Their original transactions still have unresolved audit or workspace effects.'
        _save_mission(agent,pending)
        return {'status':'conflict','success':False,'verified_success':True,'owner_edits_preserved':True,
                'mission_id':mission_id,'undo':results,'partial_stages':partial_conflicts,'clarification':pending['clarification']}
    pending.pop('pending_correction',None)
    pending.pop('undo_requested',None)
    pending.update(status='undone',clarification=None)
    _mission_event(agent,pending,'undone',{'transactions':[r.get('tx_id') for r in results],
                   'retained_learning':'authenticated historical source and stage receipts remain as provenance'})
    _save_mission(agent,pending)
    return {'status':'undone','success':True,'verified_success':True,'mission_id':mission_id,'undo':results,'owner_edits_preserved':True}


def _dependent_closure(pending,stage_id):
    selected={stage_id}
    while True:
        following=selected|{s['id'] for s in pending['spec']['stages'] if selected.intersection(s['depends_on'])}
        if following==selected: return selected
        selected=following


def _copy_originals_correction(agent,pending,progress):
    """Compensate a verified move using binary copies, preserving other branches."""
    from xaip import computer_tools as COMPUTER
    from xaip.cognition.projectx_runtime import _protected,_counterfactual,_intent_record,_commit_receipt
    from xaip.planning.task_types import TaskIntent
    import uuid
    context=_mission_context(agent,writable=True);root=Path(pending['root'])
    transaction=COMPUTER.read_transaction(progress['result']['tx_id'],journal_root=context['journal_root'],auth_key=context['_auth_key'])
    state=_observe_workspace(agent,root);copies={};hashes={}
    for action in transaction['actions']:
        if action['kind']!='move': continue
        source,destination=action['source'],action['destination']
        meta=state['files'].get(destination)
        if (source in state['files'] or source in state['directories'] or meta is None
                or meta.get('sha256')!=action['after_sha256']):
            return {'status':'conflict','success':False,'conflicts':[source,destination],'owner_edits_preserved':True}
        copies[destination]=source;hashes[source]=action['after_sha256']
    if not copies: return {'status':'unsupported_correction','success':False,'clarification':'This stage has no verified move originals to restore.'}
    constraints={'moves':copies,'keep_originals':True,'preserve_backups':True,'selected_paths':list(copies)}
    try:
        plan=COMPUTER.plan_restructure(copy.deepcopy(state),constraints=constraints)
        prediction=_counterfactual(copy.deepcopy(state),plan)
        if not prediction['safe']: return {'status':'conflict','success':False,'simulation':prediction}
        task_id=uuid.uuid4().hex
        intent=TaskIntent('Owner correction: keep originals',actions=[{'id':'copy_originals','kind':'organize','enabled':True,'paths':list(copies),'moves':copies}],constraints=constraints).to_dict()
        _intent_record(agent,task_id,intent,plan,input_fingerprint=hashlib.sha256(canon(hashes).encode()).hexdigest(),counterfactual=prediction)
        _save_mission(agent,pending)
        receipt=COMPUTER.execute_plan(plan,journal_root=context['journal_root'],auth_key=context['_auth_key'],protected_roots=_protected(agent,root))
        committed=_commit_receipt(agent,receipt,agent.k.store.get('working','TASK_INTENT|'+task_id))
        return {'status':'verified' if committed['status']=='brain_reconciled' else 'conflict','success':committed['status']=='brain_reconciled',
                'task_id':task_id,'tx_id':receipt.get('tx_id'),'original_sha256':hashes,'verification':receipt.get('verification')}
    except (ValueError,PermissionError,OSError) as error:
        return {'status':'conflict','success':False,'clarification':str(error),'owner_edits_preserved':True}


def correct_mission(agent,mission_id,correction_text,scope=None):
    if not isinstance(correction_text,str) or not correction_text.strip() or len(correction_text)>4096: raise ValueError('correction must contain 1..4096 characters')
    pending=_load_mission(agent,mission_id)
    if pending is None: return {'status':'no_pending_mission','success':False,'mission_id':mission_id}
    if re.fullmatch(r'undo(?:\s+(?:(?:this|that|the)\s+)?mission)?',correction_text.strip(),re.I): return undo_mission(agent,mission_id)
    if is_outcome_request(correction_text):
        # Compile all material clauses before any corrective undo. The sole
        # temporary collision exemption is a byte-verified report generated by
        # this exact mission and about to be undone through its journal.
        root=Path(pending['root']);validation_request=correction_text
        from xaip import computer_tools as COMPUTER
        context=_mission_context(agent,writable=True);moved={};original_observation=None
        for progress in pending['stages']:
            tx_id=progress.get('result',{}).get('tx_id')
            if not tx_id or progress.get('undo',{}).get('status')=='undone': continue
            transaction=COMPUTER.read_transaction(tx_id,journal_root=context['journal_root'],auth_key=context['_auth_key'])
            if original_observation is None: original_observation=transaction['before']
            for action in transaction.get('actions',[]):
                if action.get('kind')=='move': moved[action['source']]=action['destination']
        # Resolve exact quoted original paths through authenticated stage moves
        # for preflight only. The original owner request is recompiled after undo.
        replacement=_derive_mission(agent,validation_request,root,pending.get('conversation_id'),original_observation)
        if not replacement.get('spec'): return dict(replacement,mission_id=mission_id)
        risks=replacement['simulation'].get('blocking_risks',[])
        if risks:
            from xaip import computer_tools as COMPUTER
            context=_mission_context(agent,writable=True)
            for risk in risks:
                definition=next((s for s in replacement['spec']['stages'] if s['id']==risk.get('stage_id')),None)
                if risk.get('kind')!='output_collision' or not definition or definition['type']!='compose_dossier': return dict(replacement,mission_id=mission_id)
                output=definition['output'];owned=False
                for progress in pending['stages']:
                    tx_id=progress.get('result',{}).get('tx_id')
                    if not tx_id: continue
                    transaction=COMPUTER.read_transaction(tx_id,journal_root=context['journal_root'],auth_key=context['_auth_key'])
                    for action in transaction.get('actions',[]):
                        if action.get('kind')=='generate' and action.get('destination')==output:
                            data=COMPUTER.read_file(root,output,max_bytes=1_000_000)
                            owned=owned or hashlib.sha256(data).hexdigest()==action.get('after_sha256')
                if not owned: return dict(replacement,mission_id=mission_id)
        undone=undo_mission(agent,mission_id)
        if undone.get('status')!='undone': return undone
        pending=_load_mission(agent,mission_id)
        replacement=derive_mission(agent,correction_text,root,pending.get('conversation_id'))
        if not replacement['success']:
            pending.update(status='pending_checkpoint',clarification=replacement['clarification'])
            _mission_event(agent,pending,'replacement_checkpoint',{'request':correction_text,'derivation':replacement})
            _save_mission(agent,pending);return dict(replacement,mission_id=mission_id,undo=undone)
        if len(pending['stages'])+len(replacement['spec']['stages'])>32:
            return _checkpoint_mission(agent,pending,pending['spec']['stages'][-1],'Replacement mission exceeds retained stage budget.')
        prefix='correction_'+str(len(pending.get('replans',[]))+1)+'_'
        mapping={s['id']:prefix+s['id'] for s in replacement['spec']['stages']}
        prior_id=pending['stages'][-1]['id']
        for index,definition in enumerate(replacement['spec']['stages']):
            definition=copy.deepcopy(definition);old_id=definition['id'];definition['id']=mapping[old_id]
            definition['depends_on']=[mapping[d] for d in definition['depends_on']] or [prior_id]
            pending['spec']['stages'].append(definition)
            pending['stages'].append({'id':definition['id'],'type':definition['type'],'depends_on':definition['depends_on'],'status':'waiting'})
            contract=copy.deepcopy(replacement['contracts'][index]);contract['id']=definition['id'];pending['contracts'].append(contract)
        replacement_final=pending['stages'][-1]['id']
        for progress in pending['stages']:
            if progress['id'] not in mapping.values() and (progress.get('undo',{}).get('status')=='undone' or progress.get('memory_undo',{}).get('status')=='undone'):
                progress['replaced_by']=replacement_final
        pending['status']='running'
        _mission_event(agent,pending,'replan',{'replacement_outcome':correction_text,'added_stages':list(mapping.values()),
                       'preserved_completed':[p['id'] for p in pending['stages'] if p['status']=='completed'],'undo':undone})
        _save_mission(agent,pending);result=_run_adaptive(agent,root,pending)
        return dict(result,status='corrected' if result.get('success') else result['status'],correction=correction_text)
    # Narrow workspace constraints use the existing validated correction facade.
    from xaip.cognition.projectx_runtime import correct_task,_preference_support
    candidates=[p for p in pending['stages'] if p.get('result',{}).get('task_id') and p['type']=='workspace_task']
    selected=next((p for p in pending['stages'] if p['id']==scope),None) if isinstance(scope,str) else None
    correction_scope='task' if selected is not None else scope
    if selected is not None: candidates=[selected] if selected in candidates else []
    if len(candidates)!=1:
        return {'status':'clarification_required','success':False,'mission_id':mission_id,
                'clarification':'Select a complete replacement outcome, or undo this mission. A constraint correction requires one workspace mutation stage.'}
    stage=candidates[0];task_id=stage['result']['task_id']
    rule=correction_text.strip().rstrip('.!')
    supported,unsupported=_preference_support(rule)
    keep=bool(re.fullmatch(r'(?:keep|retain|preserve)\s+(?:the\s+)?originals',rule,re.I))
    if (not keep and (not supported or unsupported)) or keep and correction_scope not in (None,'task'):
        return {'status':'unsupported_correction','success':False,'mission_id':mission_id,
                'clarification':'Select a supported task constraint or undo this mission before replacing its outcome.'}
    closure=_dependent_closure(pending,stage['id'])
    dependents=[p for p in pending['stages'] if p['id'] in closure and p is not stage]
    if len(pending['stages'])+len(closure)>32:
        return {'status':'clarification_required','success':False,'mission_id':mission_id,'clarification':'The correction exceeds the retained DAG stage budget.'}
    pending.update(status='pending_checkpoint',pending_correction={'stage_id':stage['id'],'text':correction_text,'scope':scope,'dependents':[p['id'] for p in dependents]})
    _mission_event(agent,pending,'correction_started',copy.deepcopy(pending['pending_correction']));_save_mission(agent,pending)
    # Every successful undo is durable before moving to another exact DAG node.
    for progress in reversed(dependents):
        tx_id=progress.get('result',{}).get('tx_id')
        if tx_id and progress.get('undo',{}).get('status')!='undone':
            from xaip.cognition.projectx_runtime import undo_computer_action
            result=undo_computer_action(agent,tx_id,correction=True,reason=correction_text)
            progress['undo']=copy.deepcopy(result)
            _mission_event(agent,pending,'corrective_undo',{'stage_id':progress['id'],'result':result});_save_mission(agent,pending)
            if result.get('status')!='undone':
                pending['clarification']='A dependent undo conflicted with owner edits.';_save_mission(agent,pending)
                return dict(result,success=False,mission_id=mission_id,owner_edits_preserved=True,verified_success=True)
        if progress.get('memory_delta') or progress['type'] in ('ingest_docs','invent_tools'):
            result=_undo_stage_memory(agent,pending,progress);progress['memory_undo']=copy.deepcopy(result)
            _mission_event(agent,pending,'corrective_memory_undo',{'stage_id':progress['id'],'result':result});_save_mission(agent,pending)
            if result['status']!='undone':
                pending['clarification']='A dependent active memory binding changed.';_save_mission(agent,pending)
                return dict(result,success=False,mission_id=mission_id,owner_memory_edits_preserved=True,verified_success=True)
    correction_memory_before=_memory_observation(agent)
    corrected=_copy_originals_correction(agent,pending,stage) if keep else correct_task(agent,task_id,correction_text,correction_scope)
    correction_memory_delta=_memory_delta(correction_memory_before,_memory_observation(agent))
    if corrected.get('undo'):
        stage['undo']=copy.deepcopy(corrected['undo']);_save_mission(agent,pending)
    _mission_event(agent,pending,'owner_correction',{'stage_id':stage['id'],'correction':correction_text,'scope':scope,'result':corrected})
    if corrected.get('success'):
        import uuid
        prefix='correction_'+uuid.uuid4().hex[:12]+'_'
        mapping={p['id']:prefix+p['id'][:32] for p in [stage]+dependents}
        original_definitions={s['id']:copy.deepcopy(s) for s in pending['spec']['stages']}
        original_contracts={c['id']:copy.deepcopy(c) for c in pending['contracts']}
        corrected_result=copy.deepcopy(corrected.get('task_result') or corrected)
        for original in [stage]+dependents:
            definition=original_definitions[original['id']];definition['id']=mapping[original['id']]
            definition['depends_on']=[mapping.get(d,d) for d in definition['depends_on']]
            if original is stage: definition['depends_on']=list(dict.fromkeys(definition['depends_on']+[stage['id']]))
            definition['constraints']=dict(definition.get('constraints',{}),keep_originals=True) if original is stage and keep else definition.get('constraints',{})
            if definition['type']!='workspace_task': definition.pop('constraints',None)
            pending['spec']['stages'].append(definition)
            new_progress={'id':definition['id'],'type':definition['type'],'depends_on':definition['depends_on'],'status':'completed' if original is stage else 'waiting','corrects':original['id']}
            if original is stage:
                new_progress.update(result=corrected_result,memory_delta=correction_memory_delta,verified_observation=_stage_observation(definition,_observe_workspace(agent,Path(pending['root']))))
                _mission_event(agent,pending,'active_memory_delta',{'stage_id':definition['id'],'delta':correction_memory_delta})
                original.setdefault('corrected_by',[]).append(definition['id'])
            if original.get('undo',{}).get('status')=='undone' or original.get('memory_undo',{}).get('status')=='undone': original['replaced_by']=definition['id']
            pending['stages'].append(new_progress)
            contract=original_contracts[original['id']];contract['id']=definition['id']
            contract['observation']=_stage_observation(definition,_observe_workspace(agent,Path(pending['root'])))
            pending['contracts'].append(contract)
        pending.pop('pending_correction',None)
        pending['status']='running'
        _mission_event(agent,pending,'replan',{'corrected_stage':stage['id'],'added_stages':list(mapping.values()),'dependent_closure':sorted(closure),'preserved_completed':[p['id'] for p in pending['stages'] if p['id'] not in mapping.values() and p['status']=='completed']})
        _save_mission(agent,pending)
        result=_run_adaptive(agent,Path(pending['root']),pending)
        return dict(result,status='corrected' if result.get('success') else result['status'],correction=corrected)
    pending['status']='pending_checkpoint';pending['clarification']=corrected.get('clarification') or 'The correction has unfinished effects; owner data was preserved.'
    _save_mission(agent,pending)
    return dict(corrected,mission_id=mission_id,verified_success=bool(corrected.get('owner_edits_preserved')))
