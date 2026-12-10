"""Offline proposer normalization, atomic promotion and permanent distillation."""
import ast
import copy
import hashlib
from pathlib import Path
import re

from xaip.instructions import capture_agent, restore_agent
from xaip.python_tools import HardBudget, verify_system1_proposal as verify


def read_proposals(path):
    import json
    from xaip.cli import _checked_path
    path = _checked_path(path, must_exist=True)
    if path.stat().st_size > 1000000: raise ValueError('proposal inbox exceeds byte limit')
    proposals=[]
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip(): continue
        if len(proposals)>=24: raise ValueError('proposal inbox exceeds 24 candidates')
        proposals.append(json.loads(line))
    return proposals


def collect(proposer=None, candidate_proposals=None, *, request=None,
            use_local_proposer=False, local_limit=24):
    if type(use_local_proposer) is not bool:
        raise ValueError('use_local_proposer must be Boolean')
    if proposer is not None and not callable(proposer):
        raise ValueError('proposer must be a local callable')
    if candidate_proposals is None: candidates=[]
    elif isinstance(candidate_proposals,(str,Path)): candidates=read_proposals(candidate_proposals)
    elif isinstance(candidate_proposals,list): candidates=copy.deepcopy(candidate_proposals)
    else: raise ValueError('candidate_proposals must be a list or local JSONL file')
    if proposer is None and use_local_proposer and len(candidates) < min(24, local_limit):
        from xaip.cognition.local_proposer import LocalSystem1Proposer
        proposer=LocalSystem1Proposer(max_proposals=min(24-len(candidates),local_limit-len(candidates)))
    if proposer is not None:
        # This adapter is caller-owned host code. Returned candidates are never
        # host-executed; callers must themselves trust the callable's provenance.
        produced=proposer(copy.deepcopy(request or {}))
        if not isinstance(produced,list): raise ValueError('local proposer must return a bounded list')
        candidates.extend(produced)
    if len(candidates)>24: raise ValueError('System-1 batch exceeds 24 proposals')
    return candidates


def distill(agent, source, examples=None, name=None, params=None):
    previous=agent.enable_workflow_learning()
    try:
        lesson=agent.observe_code(source,label='system1_verified')
        from xaip.learning.search_prior import record_success
        if examples and params:
            record_success(agent,source,examples,params,'system1 verified algorithm',[])
        agent.k.store.write('WORKSPACE','working','SYSTEM1|distilled',True,'system1_distilled',['system1:verified'])
        return lesson
    finally: agent.restore_workflow_learning(previous)


def promote(agent, checked, budget):
    kind=checked['kind']
    if kind=='code':
        name,params,source,examples=(checked[k] for k in ('name','params','source','examples'))
        from xaip.python_tools import infer_tool_type_sig, tool_postconditions
        from xaip.cognition.keywords import keyword_tokens
        lesson=distill(agent,source,examples,name,params)
        content={'name':name,'params':params,'source':source,'examples':copy.deepcopy(examples[:16]),
            'examples_verified':len(examples),'succ':1,'n':1,'type_sig':infer_tool_type_sig(examples[:16],params),
            'keywords':keyword_tokens(name),'epistemic_status':'verified_execution','verification_scope':'finite_examples',
            'preconditions':checked['preconditions'],'postconditions':tool_postconditions(source,name)}
        key='TOOL|'+name
        if agent.k.config['learning_enabled']:
            existing=agent.k.store.get('procedural',key)
            if existing is None:
                agent.mem.store('LEARNING','procedural','python_tool',content,source='system1_airlock',
                    provenance=lesson['concepts_learned'] or ['system1:verified'],reason='system1_verified',key=key,reliability=2/3)
            else:
                agent.mem.update('LEARNING','procedural',key,content,reason='system1_verified',
                    evidence=lesson['concepts_learned'] or ['system1:verified'],reliability=2/3,confidence=1.0,relations={})
            record=dict(agent.k.store.get('procedural',key),kind='python_tool')
            agent.k.store.write('LEARNING','procedural',key,record,'system1_kind_bound',['system1:verified'])
            from xaip.python_tools import induce_schemas
            previous=agent.enable_workflow_learning()
            try: induce_schemas(agent,[key]+lesson['concepts_learned'])
            finally: agent.restore_workflow_learning(previous)
        return dict(checked,status='accepted',tool_id=key,concept_ids=lesson['concepts_learned'],
            schema_ids=[r['id'] for r in agent.learned_schemas()],candidates_tried=budget.candidate_evaluations)
    if kind=='phrase':
        result=agent.teach_phrase(checked['utterance'],checked['canonical_command'])
        return dict(checked,status='accepted',result=result)
    if kind=='relational_sql':
        from xaip.cognition.relational_analysis import analyze_tables
        result=analyze_tables(agent,checked['sources'],checked['sql'],max_steps=max(1,budget.max_steps-budget.steps),**checked['options'])
        budget.charge(steps=max(1,result['execution']['vm_steps_upper_sample']))
        return {'kind':kind,'status':'accepted','result':result,'heldout_verified':checked['heldout_verified']}
    from xaip.directory_perception import containment_from_directory
    zone=containment_from_directory(checked['root_dir'])
    files,_=zone._scan()
    if {n:hashlib.sha256(v).hexdigest() for n,v in files.items()}!=checked['before_sha256']:
        raise RuntimeError('patch verification context changed before commit')
    saved=zone.snapshot_zone()
    snapshot=capture_agent(agent)
    try:
        for name,source in sorted(checked['patches'].items()): zone._write(name,source.encode('utf-8'))
        from xaip.cognition.workflow_learning import observe_workspace
        previous=agent.enable_workflow_learning()
        try:
            observe_workspace(agent,zone,label='system1_patch')
            distill_patch(agent,zone,checked['changed_files'])
            agent.k.store.write('WORKSPACE','working','SYSTEM1|distilled',True,'system1_distilled',['system1:patch'])
        finally: agent.restore_workflow_learning(previous)
        return dict(checked,status='accepted',concept_ids=agent.k.store.keys('semantic','CONCEPT|'))
    except BaseException:
        try: zone.restore_zone(saved)
        finally: restore_agent(agent,snapshot)
        raise


def distill_patch(agent,zone,changed):
    """Flatten checked sibling bindings with collision-free lexical names.

    Hierarchical observation performs the existing bounded helper inlining.
    The resulting structures are hypotheses for later checked synthesis.
    """
    from xaip.python_tools import safe_python_ast, extract_ast_concepts
    resolver=zone.module_resolver()
    learned=[]
    for path in changed:
        tree=safe_python_ast(resolver[Path(path).stem],module_resolver=resolver)
        graph={name:item['tree'] for name,item in tree._xaip_modules.items()}
        main=Path(path).stem
        graph[main]=tree
        names={module:{n.name:'module'+str(i)+'_'+n.name for n in body.body if isinstance(n,ast.FunctionDef)}
               for i,(module,body) in enumerate(sorted(graph.items()))}
        flattened=[]
        for module,body in sorted(graph.items()):
            bindings=dict(names[module])
            for owner,original,alias in body._xaip_imports:
                if original in names.get(owner,{}): bindings[alias]=names[owner][original]
            for fn in body.body:
                if not isinstance(fn,ast.FunctionDef): continue
                local={a.arg for a in fn.args.posonlyargs+fn.args.args}
                local.update(n.id for n in ast.walk(fn) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Store))
                class Rename(ast.NodeTransformer):
                    def visit_Name(self,node):
                        if node.id in bindings and node.id not in local:
                            return ast.copy_location(ast.Name(id=bindings[node.id],ctx=node.ctx),node)
                        return node
                copied=Rename().visit(copy.deepcopy(fn))
                copied.name=names[module][fn.name]
                flattened.append(copied)
        source=ast.unparse(ast.fix_missing_locations(ast.Module(body=flattened,type_ignores=[])))+'\n'
        try:
            extract_ast_concepts(source,hierarchical=True)
        except ValueError:
            continue  # Existing standalone observation still retains pure loops.
        lesson=agent.observe_code(source,label='system1_patch_graph')
        learned.extend(lesson['concepts_learned'])
    return learned


def verify_proposal(agent,proposal, *, commit=True, **context):
    if type(commit) is not bool: raise ValueError('commit must be Boolean')
    limit=context.get('max_candidates',24)
    if type(limit) is not int or not 1<=limit<=256: raise ValueError('invalid shared candidate limit')
    budget=HardBudget(context.get('max_steps',100000),evaluation_limit=context.get('max_candidates',24))
    checked=verify(agent,proposal,budget=budget,**context)
    if checked['status']!='verified' or not commit: return checked
    snapshot=capture_agent(agent)
    try: return promote(agent,checked,budget)
    except BaseException:
        restore_agent(agent,snapshot)
        raise


def propose_batch(agent, proposals, *, commit=True, **context):
    if type(commit) is not bool: raise ValueError('commit must be Boolean')
    proposals=collect(candidate_proposals=proposals)
    max_candidates=context.get('max_candidates',24)
    if type(max_candidates) is not int or not 1<=max_candidates<=256: raise ValueError('invalid shared candidate limit')
    budget=HardBudget(context.get('max_steps',100000),evaluation_limit=max_candidates)
    snapshot=capture_agent(agent)
    results=[]
    disks=[]
    try:
        # Delay code promotions until every candidate has been heard. A first
        # example fit must not hide a valid disagreeing later hypothesis.
        checked=[verify(agent,p,budget=budget,**context) for p in proposals]
        codes=[c for c in checked if c['status']=='verified' and c['kind']=='code']
        groups={}
        for c in codes: groups.setdefault(c['name'],[]).append(c)
        for group in groups.values():
            if len(group)<2: continue
            arity=len(group[0]['params'])
            if any(len(c['params'])!=arity for c in group):
                raise ValueError('same tool proposals have incompatible arities')
            occupied={n.id for c in group for n in ast.walk(ast.parse(c['source'])) if isinstance(n,ast.Name)}
            common=[]
            for i in range(arity):
                param='proposal_arg'+str(i)
                while param in occupied: param+='value'
                common.append(param);occupied.add(param)
            for c in group:
                mapping=dict(zip(c['params'],common))
                tree=ast.parse(c['source'])
                fn=tree.body[0]
                doc=ast.get_docstring(fn,clean=False)
                if doc is not None:
                    lines=[]
                    for line in doc.splitlines():
                        match=re.fullmatch(r'\s*postcondition\s*:\s*(.*)',line,re.I)
                        if match:
                            class ContractRename(ast.NodeTransformer):
                                def visit_Name(self,node):
                                    return ast.copy_location(ast.Name(id=mapping.get(node.id,node.id),ctx=node.ctx),node)
                            predicate=ast.unparse(ContractRename().visit(ast.parse(match.group(1),mode='eval').body))
                            line='Postcondition: '+predicate
                        lines.append(line)
                    fn.body[0].value=ast.Constant(value='\n'.join(lines))
                class Rename(ast.NodeTransformer):
                    def visit_Name(self,node):
                        return ast.copy_location(ast.Name(id=mapping.get(node.id,node.id),ctx=node.ctx),node)
                    def visit_arg(self,node):
                        node.arg=mapping.get(node.arg,node.arg)
                        return node
                c['source']=ast.unparse(ast.fix_missing_locations(Rename().visit(tree)))+'\n'
                c['params']=list(common)
                for case in c['examples']:
                    if 'kwargs' in case: case['kwargs']={mapping.get(k,k):v for k,v in case['kwargs'].items()}
                budget.charge(steps=sum(1 for _ in ast.walk(tree)))
            from xaip.python_tools import _observation_key, _example_arguments
            common_examples=[];observed={}
            for c in group:
                for case in c['examples']:
                    key=_observation_key(_example_arguments(case,common))
                    expected=_observation_key(case['expected'])
                    if key in observed and observed[key]!=expected:
                        for item in group: item.update(status='rejected',reason='conflicting example contracts for the same tool input')
                        return {'status':'rejected','accepted':0,'rejected':sum(item['status']=='rejected' for item in checked),
                            'results':checked,'candidates_tried':budget.candidate_evaluations,'ast_steps':budget.steps,
                            'remaining_candidates':max(0,max_candidates-budget.candidate_evaluations)}
                    if key not in observed:
                        observed[key]=expected;common_examples.append(copy.deepcopy(case))
            from xaip.python_tools import verify_proposal_cases as _cases
            survivors=[]
            for c in group:
                try: _cases(c['source'],c['name'],common_examples,budget)
                except ValueError as error:
                    c.update(status='rejected',reason=str(error));continue
                c['examples']=copy.deepcopy(common_examples);survivors.append(c)
            group[:]=survivors
            if len(group)<2: continue
            from xaip.python_tools import inquire_programs, derive_input_domain
            first=group[0]
            domain=context.get('input_domain') or derive_input_domain(first['examples'],len(first['params']),first['params'])
            inquiry=inquire_programs([c['source'] for c in group],first['name'],first['examples'],domain,
                oracle=context.get('oracle'),budget=budget,already_verified=True,params=first['params'])
            if inquiry.get('inquiry'):
                pending={'schema':'xaip-pending-inquiry-v1','status':'pending','tool_name':first['name'],
                    'params':first['params'],'examples':first['examples'],'candidates':[{'source':s} for s in inquiry['survivors']],
                    'inquiry':inquiry['inquiry'],'result':{'origin':'system1_airlock'}}
                if commit and agent.k.config['learning_enabled']:
                    agent.k.store.write('WORKSPACE','working','PENDING_INQUIRY',pending,'system1_disagreement',['system1:checked'])
                return {'status':'ambiguous','accepted':0,'rejected':sum(c['status']=='rejected' for c in checked),
                    'results':checked,'inquiry':inquiry['inquiry'],'pending_inquiry':bool(commit),
                    'candidates_tried':budget.candidate_evaluations,'tool_id':None}
            if inquiry.get('budget_exhausted'):
                return {'status':'budget_exhausted','accepted':0,'rejected':sum(c['status']=='rejected' for c in checked),'results':checked,'candidates_tried':budget.candidate_evaluations}
            keep=set(inquiry['survivors'])
            for c in group:
                if c['source'] not in keep: c.update(status='rejected',reason='oracle disagreement')
                else: c['examples']=inquiry['examples']
        for c in checked:
            if c['status']=='verified' and commit:
                if c['kind']=='multifile_patch':
                    from xaip.directory_perception import containment_from_directory
                    zone=containment_from_directory(c['root_dir'])
                    disks.append((zone,zone.snapshot_zone()))
                results.append(promote(agent,c,budget))
            else: results.append(c)
        accepted=sum(c['status']=='accepted' for c in results)
        rejected=sum(c['status']=='rejected' for c in results)
        if commit:
            old=agent.k.store.get('working','SYSTEM1|statistics') or {'accepted':0,'rejected':0,'batches':0}
            statistics={'accepted':old['accepted']+accepted,'rejected':old['rejected']+rejected,'batches':old['batches']+1}
            agent.k.store.write('WORKSPACE','working','SYSTEM1|statistics',statistics,'system1_batch_completed',['system1:batch'])
        return {'status':'completed','accepted':accepted,'rejected':rejected,'results':results,
            'candidates_tried':budget.candidate_evaluations,'ast_steps':budget.steps,'remaining_candidates':max(0,max_candidates-budget.candidate_evaluations)}
    except BaseException:
        try:
            for zone,saved in reversed(disks): zone.restore_zone(saved)
        finally: restore_agent(agent,snapshot)
        raise


def invent(agent,name,examples,params,max_candidates,proposer,candidate_proposals,
           use_local_proposer=False,**context):
    proposals=collect(proposer,candidate_proposals,request={'kind':'code','tool_name':name,'examples':examples,'param_names':params},
                      use_local_proposer=use_local_proposer,local_limit=min(24,max_candidates))
    batch=propose_batch(agent,proposals,tool_name=name,examples=examples,param_names=params,max_candidates=max_candidates,allowed_kind='code',**context)
    if batch['status'] in ('ambiguous','budget_exhausted'): return batch
    winners=[r for r in batch['results'] if r['status']=='accepted' and r['kind']=='code']
    if winners: return dict(winners[0],system1_batch=batch,candidates_tried=batch['candidates_tried'])
    remaining=batch['remaining_candidates']
    if remaining<1:
        from xaip.python_tools import SynthesisError
        raise SynthesisError('System-1 exhausted the shared candidate budget',[])
    previous=agent.enable_workflow_learning()
    try:
        return agent.invent_tool(name,examples,params,max_candidates=remaining,max_steps=max(1,context.get('max_steps',100000)-batch['ast_steps']),
            intent_hint=context.get('intent_hint'),input_domain=context.get('input_domain'),oracle=context.get('oracle'),active_inquiry=context.get('active_inquiry'))
    finally: agent.restore_workflow_learning(previous)


def repair(agent,root,task,goals,proposer,candidates,use_local_proposer=False,**options):
    from xaip.directory_perception import containment_from_directory
    zone=containment_from_directory(root,goals=goals)
    saved=zone.snapshot_zone()
    snapshot=capture_agent(agent)
    try:
        proposals=collect(proposer,candidates,request={'kind':'multifile_patch','root_dir':str(zone.root),'goals':goals},
                          use_local_proposer=use_local_proposer,local_limit=min(24,options.get('max_candidates',24)))
        batch=propose_batch(agent,proposals,root_dir=zone.root,goals=goals,max_candidates=options.pop('max_candidates',24),allowed_kind='multifile_patch')
        if batch['status'] in ('ambiguous','budget_exhausted'): return dict(batch,success=False)
        remaining=batch['remaining_candidates']
        if not remaining and not zone.reset().done: raise RuntimeError('System-1 used every repair candidate')
        result=agent.auto_repair_directory(root,task,goals=goals,max_candidates=max(1,remaining),**options)
        if not result.get('success'): raise RuntimeError('System-1 repair did not satisfy every workspace contract')
        return dict(result,system1_batch=batch)
    except BaseException:
        try: zone.restore_zone(saved)
        finally: restore_agent(agent,snapshot)
        raise


def campaign(agent,operation,roots,name,proposer,candidates,use_local_proposer=False,**options):
    from xaip.directory_perception import containment_from_directory
    roots=[roots] if isinstance(roots,(str,Path)) else list(roots)
    if not 1<=len(roots)<=8: raise ValueError('proposal campaign needs 1..8 workspaces')
    zones=[containment_from_directory(r,goals=options.get('goals') if operation=='autopilot' else None) for r in roots]
    saved=[(z,z.snapshot_zone()) for z in zones]
    snapshot=capture_agent(agent)
    try:
        batches=[]
        proposals=collect(proposer,candidates,request={'kind':'multifile_patch','roots':[str(z.root) for z in zones],
                          'goals':options.get('goals')},use_local_proposer=use_local_proposer,
                          local_limit=min(24,options.get('max_candidates') or 24))
        for z in zones:
            selected=[p for p in proposals if not isinstance(p,dict) or p.get('root_dir') is None or Path(p['root_dir']).absolute()==z.root]
            batches.append(propose_batch(agent,selected,root_dir=z.root,goals=options.get('goals'),max_candidates=options.get('max_candidates') or 24,allowed_kind='multifile_patch'))
        remaining=min(b['remaining_candidates'] for b in batches)
        options['max_candidates']=max(1,remaining)
        if operation=='autopilot': result=agent.autopilot(roots[0],name,**options)
        else: result=agent.doctor(roots,name,**options)
        if not result.get('success'): raise RuntimeError('proposal campaign failed verification')
        return dict(result,system1_batches=batches)
    except BaseException:
        try:
            for z,s in reversed(saved): z.restore_zone(s)
        finally: restore_agent(agent,snapshot)
        raise
