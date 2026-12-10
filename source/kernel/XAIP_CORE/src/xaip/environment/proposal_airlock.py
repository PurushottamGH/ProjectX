"""Local untrusted hypotheses cross the same checked execution boundaries.

Verification is finite, never a claim that proposer-supplied examples are truth.
Only caller-owned context controls budgets, workspace scope and publication.
"""
import ast
import copy
import hashlib
from pathlib import Path

from xaip.environment import python_sandbox as ps
from xaip.environment.learning_synthesis import HardBudget, _evaluate, _singleton_input_lookup
from xaip.instructions import capture_agent, restore_agent

KINDS = {'code', 'multifile_patch', 'relational_sql', 'phrase'}
MAX_PROPOSAL_BYTES = 100000


def reject_lookups(tree, examples, params, budget, normalize=True):
    if normalize:
        for fn in tree.body:
            if not isinstance(fn,ast.FunctionDef): continue
            body=[n for n in fn.body if not (isinstance(n,ast.Expr) and isinstance(n.value,ast.Constant) and isinstance(n.value.value,str))]
            if not body or not isinstance(body[-1],ast.Return): continue
            if any(not isinstance(n,ast.Assign) or len(n.targets)!=1 or not isinstance(n.targets[0],ast.Name) for n in body[:-1]): continue
            bindings={p:ast.Name(id=p,ctx=ast.Load()) for p in params}
            try:
                for assignment in body[:-1]:
                    bindings[assignment.targets[0].id]=ps._normalize_expression(assignment.value,bindings)
                expression=ps._normalize_expression(body[-1].value,bindings)
            except ValueError:
                continue
            copied=copy.deepcopy(fn);copied.body=[ast.Return(value=expression)]
            reject_lookups(ast.fix_missing_locations(ast.Module(body=[copied],type_ignores=[])),examples,params,budget,False)
    if _singleton_input_lookup(tree, examples, params, budget):
        raise ValueError('exact-input lookup cheat')
    missing=object()
    def literal(node,depth=0):
        budget.charge(steps=1)
        if depth>16: return missing
        try: return ast.literal_eval(node)
        except (ValueError,TypeError): pass
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id in ('dict','list','tuple','zip') and not node.keywords:
            args=[literal(n,depth+1) for n in node.args]
            if any(v is missing for v in args) or any(hasattr(v,'__len__') and len(v)>256 for v in args): return missing
            try:
                if node.func.id=='zip' and all(isinstance(v,(list,tuple)) for v in args): return list(zip(*args))
                if len(args)==1:
                    if node.func.id=='dict': return dict(args[0])
                    if node.func.id=='list': return list(args[0])
                    if node.func.id=='tuple': return tuple(args[0])
            except (ValueError,TypeError): pass
        return missing
    # Container equality and constant table indexing are not scalar branch
    # schemas. Reject precomputed output tables without running guest code.
    assignments = {n.targets[0].id: n.value for n in ast.walk(tree)
                   if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)}
    for node in ast.walk(tree):
        budget.charge(steps=1)
        if isinstance(node, ast.Compare) and any(isinstance(v, (ast.List, ast.Dict, ast.Tuple, ast.Set)) for v in [node.left] + node.comparators):
            if any(isinstance(op, (ast.Eq, ast.NotEq,ast.In,ast.NotIn)) for op in node.ops):
                raise ValueError('container identity lookup cheat')
        if isinstance(node,ast.IfExp) and len(examples)<=4 and literal(node.body) is not missing and literal(node.orelse) is not missing:
            raise ValueError('small-example literal output branch')
        if isinstance(node, ast.Subscript):
            table = assignments.get(node.value.id) if isinstance(node.value, ast.Name) else node.value
            if table is not None:
                value=literal(table)
                if value is not missing and isinstance(value,(dict,list,tuple)) and value and not isinstance(node.slice,ast.Constant):
                    raise ValueError('literal output lookup table')
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=='get':
            owner=node.func.value
            table=assignments.get(owner.id) if isinstance(owner,ast.Name) else owner
            if table is not None:
                value=literal(table)
                if value is not missing and isinstance(value,dict) and value and node.args and not isinstance(node.args[0],ast.Constant):
                    raise ValueError('literal output lookup table')


def _cases(source, name, cases, budget, resolver=None):
    """Use one instrumented interpreter budget across caller/callee cases."""
    ps.validate_function_tests(cases)
    tree = ps.safe_python_ast(source, module_resolver=resolver)
    budget.charge(steps=sum(1 for _ in ast.walk(tree)), units=len(source))
    runtime = ps._Budget(budget)
    runtime.verify_output_contracts = True
    namespace = ps._execution_namespace(tree, runtime)
    from xaip.environment.preconditions import declared_postconditions, check_postconditions
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    params = [a.arg for a in function.args.posonlyargs + function.args.args]
    contracts = declared_postconditions(ast.get_docstring(function), params)
    for case in cases:
        actual = ps.call_python_case(namespace, runtime, name, case)
        if not ps.values_equal(actual, case['expected']):
            raise ValueError('candidate does not satisfy examples or held-out cases')
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        params = [a.arg for a in function.args.posonlyargs + function.args.args]
        values = list(case.get('args', [])) + [case.get('kwargs', {})[p] for p in params[len(case.get('args', [])):]]
        if check_postconditions(contracts, dict(zip(('p'+str(i) for i in range(len(params))), values)), actual)['status'] != 'ok':
            raise ValueError('output postcondition violation')


def _code(proposal, context, budget):
    from xaip.python_tools import extract_ast_concepts, concept_preconditions, check_preconditions
    source = proposal.get('source')
    if not isinstance(source, str) or len(source) > MAX_PROPOSAL_BYTES:
        raise ValueError('code source must be bounded text')
    name = context.get('tool_name', proposal.get('tool_name'))
    params = context.get('param_names', proposal.get('param_names'))
    if name is None:
        parsed = ps._parse_ast(source)
        name = parsed.body[0].name if len(parsed.body) == 1 and isinstance(parsed.body[0], ast.FunctionDef) else None
    from xaip.python_tools import normalize_tool_name
    canonical_name=normalize_tool_name(name)
    if canonical_name!=name:
        parsed=ps._parse_ast(source)
        if len(parsed.body)!=1 or not isinstance(parsed.body[0],ast.FunctionDef) or parsed.body[0].name!=name:
            raise ValueError('tool source name differs from requested name')
        parsed.body[0].name=canonical_name
        source=ast.unparse(parsed)+'\n'
        name=canonical_name
    tree, signature = ps.python_tool_definition(source, name, params)
    examples = context.get('examples', proposal.get('examples'))
    params = ps._tool_examples(examples, signature)
    reject_lookups(tree, examples, params, budget)
    patterns = extract_ast_concepts(source)  # ownership/purity: no borrowed input mutation
    if not patterns:
        raise ValueError('candidate has no pure learnable structure')
    preconditions = concept_preconditions(patterns[0]) if len(patterns) == 1 else []
    domain = context.get('input_domain', proposal.get('input_domain'))
    from xaip.environment.learning_synthesis import validate_domain
    domain = validate_domain(domain, len(params))
    for args in domain:
        if check_preconditions(preconditions, dict(zip(('p'+str(i) for i in range(len(params))), args)))['status'] != 'in_domain':
            return {'status': 'rejected', 'kind': 'code', 'reason': 'candidate excludes a required discovery input', 'preconditions': preconditions}
    # The airlock already reserved this candidate. Forward that reservation
    # through _evaluate while keeping its local evaluation counter unchanged.
    budget.candidate_evaluations -= 1
    observations, failures = _evaluate(source, name, examples, budget, candidate_reserved=True)
    if failures:
        raise ValueError('candidate examples failed: ' + str(observations))
    _cases(source, name, examples, budget)
    heldout = context.get('heldout_examples', [])
    if heldout:
        _cases(source, name, heldout, budget)
    for args in domain:
        _cases(source, name, [{'args': args, 'expected': _call(source, name, args, budget)}], budget)
    return {'status': 'verified', 'kind': 'code', 'source': source, 'name': name, 'params': params,
            'examples': copy.deepcopy(examples + heldout), 'preconditions': preconditions,
            'heldout_verified': len(heldout), 'epistemic_status': 'verified_execution', 'verification_scope': 'finite_examples'}


def _call(source, name, args, budget):
    tree = ps.safe_python_ast(source)
    runtime = ps._Budget(budget)
    runtime.verify_output_contracts = True
    return ps.call_python_case(ps._execution_namespace(tree, runtime), runtime, name, {'args': args})


def _patch(proposal, context, budget):
    from xaip.directory_perception import containment_from_directory, infer_python_tests
    root = context.get('root_dir', proposal.get('root_dir'))
    if root is None:
        raise ValueError('patch verification requires a caller-owned root_dir')
    zone = containment_from_directory(root, goals=context.get('goals'))
    files, directories = zone._scan()
    patches = proposal.get('patches')
    if not isinstance(patches, dict) or not 1 <= len(patches) <= 8:
        raise ValueError('patch bundle requires 1 to 8 full Python file replacements')
    changed = {}
    for path, source in patches.items():
        zone._path(path)
        if path not in files or '/' in path or Path(path).suffix != '.py' or Path(path).name.startswith('test_') or Path(path).name=='conftest.py' or not isinstance(source, str) or len(source) > MAX_PROPOSAL_BYTES:
            raise ValueError('patch must replace an existing direct Python module')
        changed[path] = source.encode('utf-8')
    overlay = dict(files, **changed)
    resolver = {Path(n).stem: v.decode('utf-8-sig') for n,v in overlay.items() if '/' not in n and n.endswith('.py')}
    tests = copy.deepcopy((context.get('goals') or {}).get('py_tests', {}))
    for check in zone._spec['predicates'].values():
        if check['check']=='py_function_tests':
            tests.setdefault(check['path'],{}).setdefault(check['function'],[]).extend(copy.deepcopy(check['tests']))
    heldout = context.get('heldout_tests') or {}
    for path, data in files.items():
        if not path.endswith('.py'):
            continue
        original = data.decode('utf-8-sig')
        proposed = overlay[path].decode('utf-8-sig')
        before, after = ps.safe_python_ast(original, module_resolver=zone.module_resolver()), ps.safe_python_ast(proposed, module_resolver=resolver)
        functions = {n.name: n for n in after.body if isinstance(n, ast.FunctionDef)}
        # Retain every declared sibling/target contract even if a bundle deletes
        # its docstring. A repair changes behavior, never the verification oracle.
        from xaip.environment.preconditions import declared_postconditions
        def contracts(fn):
            return declared_postconditions(ast.get_docstring(fn), [a.arg for a in fn.args.posonlyargs + fn.args.args])
        for fn in before.body:
            if isinstance(fn, ast.FunctionDef):
                if fn.name not in functions:
                    raise ValueError('patch deletes an existing function contract')
                if contracts(fn) != contracts(functions[fn.name]):
                    raise ValueError('patch changes a declared output contract')
        documented = infer_python_tests(original)
        merged = {name: list(cases) for name,cases in documented.items()}
        for grouping in (tests.get(path, {}), heldout.get(path, {})):
            for name, cases in grouping.items():
                merged.setdefault(name, []).extend(cases)
        for name, cases in merged.items():
            local = ast.Module(body=[copy.deepcopy(functions[name])], type_ignores=[])
            params = [a.arg for a in functions[name].args.posonlyargs + functions[name].args.args]
            reject_lookups(local, cases, params, budget)
            _cases(proposed, name, cases, budget, resolver)
        if path in changed and not merged:
            raise ValueError('changed module has no caller-supplied or documented verification cases')
    # Non-Python sibling contracts are evaluated on unchanged files.
    if any(not zone._predicate(check) for check in zone._spec['predicates'].values() if not check['check'].startswith('py_')):
        raise ValueError('unsatisfied sibling file contract')
    return {'status':'verified','kind':'multifile_patch','changed_files':sorted(changed),
        'patches':{n:v.decode('utf-8') for n,v in changed.items()}, 'root_dir':str(zone.root),
        'before_sha256':{n:hashlib.sha256(v).hexdigest() for n,v in files.items()},
        'heldout_verified':sum(len(c) for fs in heldout.values() for c in fs.values()),
        'epistemic_status':'verified_execution','verification_scope':'finite_workspace_contracts'}


def _sql(agent, proposal, context, budget):
    from xaip.environment.relational_sandbox import RelationalSandbox
    from xaip.cognition.relational_analysis import analyze_tables, _expected_rows
    sql = proposal.get('sql')
    sources = context.get('sources', proposal.get('sources'))
    expected = context.get('expected_rows', proposal.get('expected_rows'))
    expected = _expected_rows(expected, context.get('max_rows', 1000))
    options = {k:context[k] for k in ('root','max_rows','max_input_rows','max_join_rows','max_bytes') if k in context}
    def verify(tables, rows):
        remaining = budget.max_steps - budget.steps
        if remaining < 1: raise RuntimeError('SQL shared execution budget exhausted')
        with RelationalSandbox(tables, max_steps=remaining, **options) as engine:
            try:
                actual = engine.execute(sql)
            finally:
                consumed=engine.last_execution_steps
                budget.charge(steps=consumed)
                if consumed>=remaining: budget.exhausted=True
        if not ps.values_equal(actual['rows'], rows):
            raise ValueError('SQL aggregates differ from expected rows')
    verify(sources, expected)
    heldout = context.get('heldout_tables', [])
    if not isinstance(heldout,list) or len(heldout)>8: raise ValueError('heldout table limit exceeded')
    for item in heldout:
        verify(item['sources'], _expected_rows(item['expected'], context.get('max_rows',1000)))
    return {'status':'verified','kind':'relational_sql','sql':sql,'sources':sources,'options':options,
            'heldout_verified':len(heldout),'remaining_steps':budget.max_steps-budget.steps}


def verify(agent, proposal, *, budget=None, **context):
    """Validate without publishing. Expected rejections preserve all memory."""
    budget = budget or HardBudget(context.get('max_steps',100000), evaluation_limit=context.get('max_candidates',24))
    snapshot = capture_agent(agent)
    try:
        if agent._ep is not None or agent._state in ('stepped','acted'):
            raise RuntimeError('proposal verification cannot take over a pending action')
        agent.k.store.verify_integrity()
        if budget.candidate_evaluations >= budget.evaluation_limit or budget.exhausted:
            return {'status':'rejected','reason':'shared proposal budget exhausted','kind':proposal.get('kind') if isinstance(proposal,dict) else None}
        ps.reserve_candidate()
        budget.candidate_evaluations += 1
        budget.charge(steps=1)
        if type(proposal) is not dict or proposal.get('kind') not in KINDS:
            raise ValueError('unknown proposal kind')
        from xaip.kernel.kernel import canon, _check_json
        _check_json(proposal)
        if len(canon(proposal)) > 1000000:
            raise ValueError('proposal envelope exceeds bounds')
        kind = proposal['kind']
        if context.get('allowed_kind') is not None and kind!=context['allowed_kind']:
            raise ValueError('proposal kind is outside this operation authority')
        if kind=='code': return _code(proposal,context,budget)
        if kind=='multifile_patch': return _patch(proposal,context,budget)
        if kind=='relational_sql': return _sql(agent,proposal,context,budget)
        from xaip.language.phrases import _normalize, _compile, _template
        utterance = _normalize(proposal.get('utterance'))
        canonical = _normalize(proposal.get('canonical_command'))
        ep, cp, slots = _template(utterance, canonical, _compile(canonical))
        if not slots:
            raise ValueError('phrase proposal does not bind matching canonical slots')
        return {'status':'verified','kind':'phrase','utterance':utterance,'canonical_command':canonical}
    except (ValueError, TypeError, KeyError, SyntaxError, PermissionError, RuntimeError, RecursionError, OverflowError) as error:
        return {'status':'rejected','kind':proposal.get('kind') if isinstance(proposal,dict) else None,
                'reason':str(error),'exception_type':type(error).__name__}
    finally:
        restore_agent(agent,snapshot)
