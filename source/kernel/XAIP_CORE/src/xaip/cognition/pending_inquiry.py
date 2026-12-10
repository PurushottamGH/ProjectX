"""Durable, bounded disagreement resolution for tools and workspace repairs."""
from __future__ import annotations

import copy
import hashlib
import re

from xaip.instructions import capture_agent, restore_agent


def context_hash(zone):
    """Bind a question to every checked file and directory in its workspace."""
    from xaip.kernel.kernel import canon
    files, directories = zone._scan()
    value = {'files': {name: hashlib.sha256(data).hexdigest() for name, data in sorted(files.items())},
             'directories': sorted(directories)}
    return hashlib.sha256(canon(value).encode()).hexdigest()


def resolve(agent, expected_value):
    """Resolve or refine a question within one complete memory transaction."""
    agent.k.store.verify_integrity()
    snapshot = capture_agent(agent)
    try:
        return _resolve(agent, expected_value)
    except BaseException:
        restore_agent(agent, snapshot)
        raise


def _valid_pending(pending):
    from xaip.kernel.kernel import _check_json, canon
    from xaip.python_tools import python_tool_definition, py_function_tests, bounded_python_value, validate_tool_examples
    try:
        _check_json(pending)
        if pending.get('schema') != 'xaip-pending-inquiry-v1' or len(canon(pending)) > 4000000:
            return False
        name, params = pending.get('tool_name'), pending.get('params')
        identifier = lambda value: isinstance(value, str) and len(value) <= 128 and re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', value)
        if (not identifier(name) or not isinstance(params, list) or not 1 <= len(params) <= 64
                or not all(identifier(item) for item in params) or len(set(params)) != len(params)):
            return False
        candidates, examples, inquiry = pending.get('candidates'), pending.get('examples'), pending.get('inquiry')
        if (not isinstance(candidates, list) or not 1 <= len(candidates) <= 24
                or not isinstance(examples, list) or not 1 <= len(examples) <= 256
                or not isinstance(inquiry, dict) or not isinstance(inquiry.get('args'), list)
                or len(inquiry['args']) != len(params)):
            return False
        validate_tool_examples(examples, params)
        for case in examples:
            bounded_python_value(case.get('args', []))
            bounded_python_value(case.get('kwargs', {}))
            bounded_python_value(case['expected'])
        bounded_python_value(inquiry['args'])
        for candidate in candidates:
            if (not isinstance(candidate, dict) or not isinstance(candidate.get('source'), str)
                    or len(candidate['source']) > 100000):
                return False
            python_tool_definition(candidate['source'], name, params)
            if not py_function_tests(candidate['source'].encode(), name, examples):
                return False
        workspace = pending.get('workspace')
        if workspace is not None:
            required = {'root', 'path', 'source_sha256', 'task_name'}
            if not isinstance(workspace, dict) or not required <= workspace.keys():
                return False
            if not all(isinstance(workspace[key], str) and 0 < len(workspace[key]) <= 4096
                       for key in required):
                return False
            if not re.fullmatch(r'[0-9a-f]{64}', workspace['source_sha256']):
                return False
            if 'context_sha256' in workspace and not re.fullmatch(r'[0-9a-f]{64}', workspace['context_sha256']):
                return False
            if workspace.get('goals') is not None and not isinstance(workspace['goals'], dict):
                return False
            if workspace.get('max_candidates') is not None and (type(workspace['max_candidates']) is not int
                    or not 1 <= workspace['max_candidates'] <= 512):
                return False
            if type(workspace.get('step_limit', 20)) is not int or not 1 <= workspace.get('step_limit', 20) <= 100:
                return False
        return True
    except (ValueError, TypeError, KeyError, RecursionError, OverflowError):
        return False


def _resolve(agent, expected_value):
    from xaip.kernel.kernel import _check_json
    from xaip.python_tools import py_call_function, bounded_python_value, python_tool_definition
    from xaip.python_tools import _observation_key, derive_input_domain, inquire_programs, HardBudget
    pending = agent.k.store.get('working', 'PENDING_INQUIRY')
    if not isinstance(pending, dict) or pending.get('status') != 'pending':
        return {'status': 'no_pending_inquiry', 'state_hash': agent.k.state_hash()}
    if not _valid_pending(pending):
        return {'status': 'invalid_pending_inquiry', 'state_hash': agent.k.state_hash()}
    _check_json(expected_value)
    bounded_python_value(expected_value)
    name, params = pending.get('tool_name'), pending.get('params')
    candidates, examples = pending.get('candidates'), pending.get('examples')
    inquiry = pending.get('inquiry', {})
    args = inquiry.get('args')
    if (not isinstance(candidates, list) or not 1 <= len(candidates) <= 24
            or not isinstance(params, list) or not isinstance(args, list) or len(args) != len(params)
            or not isinstance(examples, list) or not 1 <= len(examples) <= 256):
        return {'status': 'invalid_pending_inquiry', 'state_hash': agent.k.state_hash()}
    workspace = pending.get('workspace')
    zone = None
    if workspace is not None:
        from xaip.directory_perception import containment_from_directory
        zone = containment_from_directory(workspace['root'], goals=workspace.get('goals'), agent=agent)
        path = zone._path(workspace['path'])
        if (not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != workspace['source_sha256']):
            return {'status': 'stale_inquiry', 'state_hash': agent.k.state_hash()}
        if workspace.get('context_sha256') is not None and context_hash(zone) != workspace['context_sha256']:
            return {'status': 'stale_inquiry', 'state_hash': agent.k.state_hash()}
    matching = []
    try:
        for candidate in candidates:
            source = candidate['source']
            if not isinstance(source, str) or len(source) > 100000:
                raise ValueError('candidate source exceeds pending bounds')
            python_tool_definition(source, name, params)
            value = py_call_function(source.encode(), name, args)
            if _observation_key(value) == _observation_key(expected_value):
                matching.append(candidate)
    except (ValueError, TypeError, KeyError):
        return {'status': 'invalid_pending_inquiry', 'state_hash': agent.k.state_hash()}
    if not matching:
        return {'status': 'answer_rejected', 'inquiry': inquiry, 'state_hash': agent.k.state_hash()}
    extended = copy.deepcopy(examples) + [{'args': copy.deepcopy(args), 'expected': copy.deepcopy(expected_value)}]
    equivalent = False
    if len(matching) > 1:
        domain = derive_input_domain(extended, len(params), params)
        observed = inquire_programs([item['source'] for item in matching], name, extended, domain,
                                    budget=HardBudget(evaluation_limit=512), params=params)
        if observed.get('inquiry'):
            updated = copy.deepcopy(pending)
            updated.update(candidates=matching, examples=extended, inquiry=observed['inquiry'])
            agent.k.store.write('WORKSPACE', 'working', 'PENDING_INQUIRY', updated,
                                'inquiry_refined', ['working/PENDING_INQUIRY'])
            return {'status': 'ambiguous', 'inquiry': updated['inquiry'], 'survivors': len(matching),
                    'state_hash': agent.k.state_hash()}
        if observed.get('budget_exhausted') or not observed.get('domain_search_complete'):
            return {'status': 'ambiguous', 'inquiry': inquiry, 'survivors': len(matching),
                    'state_hash': agent.k.state_hash()}
        # Finite-domain agreement permits one deterministic representative.
        # Its scope is recorded explicitly; this is not a universal equivalence claim.
        equivalent = True
    selected = min(matching, key=lambda item: (len(item['source']), item['source']))
    snapshot = capture_agent(agent)
    initial = zone.snapshot_zone() if zone is not None else None
    previous = agent.enable_workflow_learning(True if workspace is not None else None)
    try:
        promotion_source = selected['source']
        if workspace is not None and name != name.lower():
            import ast
            tree = ast.parse(promotion_source)
            tree.body[0].name = name.lower()
            promotion_source = ast.unparse(tree) + '\n'
        result = agent.invent_tool(name.lower(), extended, params, max_candidates=1,
                                   candidate_source=promotion_source, active_inquiry=False)
        if pending.get('result',{}).get('origin')=='system1_airlock':
            from xaip.cognition.system1_bridge import distill
            distill(agent,promotion_source,extended,name.lower(),params)
        repair = None
        if zone is not None:
            from xaip.python_tools import py_replace_function
            changed = py_replace_function(path.read_bytes(), name, selected['source'],
                                          module_resolver=zone.module_resolver())
            zone._write(workspace['path'], changed)
            goals = copy.deepcopy(workspace.get('goals') or {})
            goals.setdefault('py_tests', {}).setdefault(workspace['path'], {})[name] = extended
            repair = agent.auto_repair_directory(zone.root, workspace['task_name'], goals=goals,
                max_candidates=workspace.get('max_candidates'), step_limit=workspace.get('step_limit', 20))
            if repair.get('status') == 'ambiguous':
                return dict(result, status='ambiguous', resolved_tool=name, repair=repair,
                            pending_inquiry=repair['pending_inquiry'],
                            inquiry=repair['pending_inquiry']['inquiry'], state_hash=agent.k.state_hash())
            if not repair['success']:
                raise RuntimeError('answered workspace repair did not satisfy every contract')
        updated = copy.deepcopy(pending)
        updated.update(status='resolved', expected=copy.deepcopy(expected_value),
                       selected_source=selected['source'], result=result,
                       verification_scope='finite_domain_inputs' if equivalent else 'finite_examples')
        if zone is not None:
            updated['resolved_workspace_sha256']=context_hash(zone)
            updated['repair_receipt']=copy.deepcopy(repair)
        agent.k.store.write('WORKSPACE', 'working', 'PENDING_INQUIRY', updated,
                            'inquiry_resolved', ['working/PENDING_INQUIRY'])
        return dict(result, status='resolved', inquiry=inquiry, repair=repair,
                    equivalent_survivors=len(matching), verification_scope=updated['verification_scope'],
                    state_hash=agent.k.state_hash())
    except BaseException:
        try:
            if zone is not None:
                zone.restore_zone(initial)
        finally:
            restore_agent(agent, snapshot)
        raise
    finally:
        agent.restore_workflow_learning(previous)
