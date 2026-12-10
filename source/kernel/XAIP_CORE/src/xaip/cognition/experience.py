"""Audited reuse and distillation of physically verified workspace repairs."""
from __future__ import annotations

import ast
import copy
import hashlib
import re

from xaip.directory_perception import (containment_from_directory,
    checked_python_source as safe_python_ast, checked_python_function_tests as py_function_tests,
    checked_python_function_fingerprint, checked_python_method_pattern)
from xaip.python_tools import extract_ast_concepts
from xaip.kernel.kernel import canon, sha, normalize_auth_key
from xaip.python_tools import valid_concept_record, infer_concept_type_sig, resolve_tool


def credit_repair_concepts(agent, zone, offset, success):
    """Credit committed selections once; calibration and failed tasks earn none."""
    if offset is None:
        return []
    executions = zone.repair_execution_log(offset)
    if not success or not agent.k.config['learning_enabled']:
        return executions
    files, _ = zone._scan()
    resolver = zone.module_resolver()
    for execution in executions:
        ids = sorted(set(execution.get('concept_ids', [])))
        if not ids:
            continue
        execution['credited_concept_ids'] = []
        data = files.get(execution['path'])
        if not execution.get('success') or data is None:
            continue
        final_sha256 = hashlib.sha256(data).hexdigest()
        try:
            if (final_sha256 != execution.get('source_sha256')
                    and (execution.get('function_sha256') is None or checked_python_function_fingerprint(
                         data, execution['function'], module_resolver=resolver) != execution['function_sha256'])):
                continue
            if execution.get('tests') and not py_function_tests(data, execution['function'], execution['tests'],
                                                                module_resolver=resolver):
                continue
        except (ValueError, UnicodeError, RecursionError):
            continue
        for key in ids:
            record = agent.k.store.get('semantic', key)
            if not valid_concept_record(record):
                raise ValueError('invalid committed concept selection')
            if max(record['content']['uses'], record['content'].get('times_used', 0)) >= 2**63 - 1:
                raise ValueError('concept usage counter exhausted')
        evidence = ['source_sha256:' + execution['source_sha256'], 'final_source_sha256:' + final_sha256]
        eid = agent.mem.store('LEARNING', 'episodic', 'workspace_concept_use',
            {'path': execution['path'], 'function': execution['function'], 'concept_ids': ids,
             'source_sha256': execution['source_sha256'], 'final_source_sha256': final_sha256,
             'function_sha256': execution.get('function_sha256'), 'candidates_tried': execution.get('candidates_tried')},
            source='workspace_repair', provenance=evidence + ids, reason='workspace_concept_selected')
        for key in ids:
            record = agent.k.store.get('semantic', key)
            content = dict(record['content'], uses=record['content']['uses'] + 1,
                           times_used=record['content'].get('times_used', record['content']['uses']) + 1)
            agent.mem.update('LEARNING', 'semantic', key, content,
                             reason='workspace_concept_used', evidence=[eid])
        execution['credited_concept_ids'] = ids
    return executions


def _standalone_function(tree, function):
    """Inline only already-proven single-return helpers into an inert AST copy."""
    helpers = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    helpers.update(getattr(tree, '_xaip_imported_helpers', {}))

    class Inline(ast.NodeTransformer):
        def __init__(self):
            self.active = {function.name}

        def visit_Call(self, node):
            node = self.generic_visit(node)
            if not isinstance(node.func, ast.Name) or node.func.id not in helpers:
                return node
            name = node.func.id
            helper = helpers[name]
            body = list(helper.body)
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
                body = body[1:]
            params = helper.args.posonlyargs + helper.args.args
            if (name in self.active or len(body) != 1 or not isinstance(body[0], ast.Return)
                    or body[0].value is None or helper.args.defaults or helper.args.kwonlyargs
                    or helper.args.vararg or helper.args.kwarg or node.keywords
                    or len(node.args) != len(params)):
                return node
            # Substitution is restricted to expressions without lexical binders.
            # More elaborate helpers remain dependency-bearing and are skipped.
            if any(isinstance(child, (ast.comprehension, ast.Lambda, ast.NamedExpr)) for child in ast.walk(body[0].value)):
                return node
            bindings = {param.arg: argument for param, argument in zip(params, node.args)}

            class Substitute(ast.NodeTransformer):
                def visit_Name(self, child):
                    return copy.deepcopy(bindings[child.id]) if isinstance(child.ctx, ast.Load) and child.id in bindings else child

            self.active.add(name)
            try:
                value = Substitute().visit(copy.deepcopy(body[0].value))
                return ast.copy_location(self.visit(value), node)
            finally:
                self.active.remove(name)

    candidate = Inline().visit(copy.deepcopy(function))
    return ast.unparse(ast.fix_missing_locations(candidate)) + '\n'


def _workspace_functions(tree):
    functions = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            functions[node.name] = node
        elif isinstance(node, ast.ClassDef):
            for method in node.body:
                if isinstance(method, ast.FunctionDef) and not method.name.startswith('_'):
                    functions[node.name + '.' + method.name] = method
    return functions


def distill_verified_workspace(agent, zone, task_name, result, before):
    """Retain patterns only for changed functions with live successful contracts."""
    if not result['success'] or not agent.k.config['learning_enabled']:
        return None
    files, _ = zone._scan()
    resolver = zone.module_resolver()
    changed = sorted(set(result['diff']['added'] + result['diff']['modified']))
    proofs, prepared = [], {}
    for path in changed:
        if not path.lower().endswith('.py') or path.rsplit('/', 1)[-1].lower().startswith('test_'):
            continue
        data = files.get(path)
        if data is None:
            continue
        tree = safe_python_ast(data.decode('utf-8-sig'), module_resolver=resolver)
        old = {}
        try:
            old_tree = ast.parse(before['files'].get(path, b'').decode('utf-8-sig'))
            old = {name: ast.dump(node, include_attributes=False) for name, node in _workspace_functions(old_tree).items()}
        except (SyntaxError, ValueError, UnicodeError):
            pass
        for name, function in _workspace_functions(tree).items():
            if old.get(name) == ast.dump(function, include_attributes=False):
                continue
            checks = [check for check in zone._spec['predicates'].values() if check['check'] == 'py_function_tests'
                      and check['path'] == path and check['function'] == name]
            if not checks or not all(py_function_tests(data, name, check['tests'], module_resolver=resolver) for check in checks):
                continue
            tests = [case for check in checks for case in check['tests']]
            try:
                if '.' in name:
                    pattern = checked_python_method_pattern(data.decode('utf-8-sig'), name, tests,
                                                            module_resolver=resolver)
                    source, standalone_name, standalone_tests = pattern['source'], pattern['function'], pattern['tests']
                else:
                    source, standalone_name, standalone_tests = _standalone_function(tree, function), name, tests
                concepts = extract_ast_concepts(source)
            except ValueError:
                continue
            if not concepts:
                continue
            # Verify inlining against the same examples before granting a template.
            if not py_function_tests(source.encode('utf-8'), standalone_name, standalone_tests):
                continue
            keys = []
            for concept in concepts:
                key = 'CONCEPT|' + sha(canon(concept))[:16]
                previous = agent.k.store.get('semantic', key)
                if previous is not None and not valid_concept_record(previous):
                    raise ValueError('invalid prior distilled concept')
                prepared.setdefault(key, (concept, source))
                keys.append(key)
            proofs.append({'path': path, 'function': name, 'tests': copy.deepcopy(tests),
                           'source_sha256': hashlib.sha256(data).hexdigest(), 'concept_ids': sorted(keys)})
    if not proofs:
        return None
    evidence = ['working/TASK|' + task_name.lower(), 'zone_snapshot:' + result['after_sha256']]
    ids_used = sorted({key for execution in result.get('repair_executions', []) if execution.get('success')
                       for key in execution.get('credited_concept_ids', [])})
    tool_ids = []
    for execution in zone.tool_execution_log():
        record = resolve_tool(agent, execution['name'])
        if (execution.get('success') and record is not None
                and hashlib.sha256(record['content']['source'].encode()).hexdigest() == execution['source_sha256']):
            tool_ids.append(record['id'])
    tool_ids = sorted(set(tool_ids))
    eid = agent.mem.store('LEARNING', 'episodic', 'workspace_distillation',
        {'task': task_name.lower(), 'functions': copy.deepcopy(proofs), 'concept_ids_used': ids_used,
         'tool_ids_used': tool_ids}, source='workspace_distill', provenance=evidence + ids_used + tool_ids,
        reason='workspace_patterns_verified')
    for key, (concept, source) in sorted(prepared.items()):
        previous = agent.k.store.get('semantic', key)
        if previous is None:
            content = dict(concept, origin='workspace_distill', source_sha256=sha(source),
                           uses=1, times_used=1, type_sig=infer_concept_type_sig(concept))
            agent.mem.store('LEARNING', 'semantic', 'code_concept', content, source='workspace_distill',
                            provenance=[eid], reason='workspace_concept_distilled', key=key)
            record = dict(agent.k.store.get('semantic', key), kind='code_concept')
            agent.k.store.write('LEARNING', 'semantic', key, record, 'workspace_concept_kind_bound', [eid])
        elif key not in ids_used:
            content = previous['content']
            if max(content['uses'], content.get('times_used', 0)) >= 2**63 - 1:
                raise ValueError('concept usage counter exhausted')
            agent.mem.update('LEARNING', 'semantic', key,
                dict(content, uses=content['uses'] + 1, times_used=content.get('times_used', content['uses']) + 1),
                reason='workspace_pattern_verified_again', evidence=[eid])
    receipt = {'schema': 'xaip-workspace-distillation-v1', 'task': task_name.lower(), 'root': str(zone.root),
               'concept_ids': sorted(prepared), 'concept_ids_used': ids_used, 'tool_ids_used': tool_ids,
               'functions': proofs, 'evidence': sorted(set(evidence + [eid] + ids_used + tool_ids))}
    agent.k.store.write('WORKSPACE', 'working', 'DISTILLATION|' + task_name.lower(), receipt,
                        'workspace_experience_distilled', receipt['evidence'])
    return copy.deepcopy(receipt)


def distill_experience(agent, root_dir, task_name='default', auth_key=None):
    """Revalidate a completed task's stored distillation without duplicate credit."""
    if agent._ep is not None or agent._state in ('stepped', 'acted'):
        raise RuntimeError('distillation cannot take over an episode or pending action')
    normalize_auth_key(auth_key)
    if not isinstance(task_name, str) or re.fullmatch(r'[a-zA-Z0-9_-]+', task_name) is None:
        raise ValueError('task_name must be a public task identifier')
    agent.k.store.verify_integrity()
    zone = containment_from_directory(root_dir, auth_key=auth_key, agent=agent)
    agent._enforce_zone_epoch(zone, auth_key)
    task = agent.k.store.get('working', 'TASK|' + task_name.lower())
    receipt = agent.k.store.get('working', 'DISTILLATION|' + task_name.lower())
    if (not isinstance(task, dict) or not task.get('success') or not isinstance(receipt, dict)
            or receipt.get('root') != str(zone.root)):
        raise ValueError('distillation requires a verified recorded workspace repair')
    files, _ = zone._scan()
    resolver = zone.module_resolver()
    for proof in receipt['functions']:
        data = files.get(proof['path'])
        if (data is None or hashlib.sha256(data).hexdigest() != proof['source_sha256']
                or not py_function_tests(data, proof['function'], proof['tests'], module_resolver=resolver)):
            raise ValueError('recorded workspace repair has changed')
    if any(not valid_concept_record(agent.k.store.get('semantic', key)) for key in receipt['concept_ids']):
        raise ValueError('distilled concept evidence is invalid')
    return copy.deepcopy(dict(receipt, state_hash=agent.k.state_hash()))


def consolidate_experience(agent):
    """Index recorded empirical patterns into an idempotent cross-project playbook."""
    if not agent.k.config['learning_enabled']:
        return
    from xaip.cognition.memory_search import _distillation
    from xaip.cognition.compaction import compaction_valid_concept, compaction_valid_tool
    receipts = []
    for key in agent.k.store.keys('working', 'DISTILLATION|'):
        receipt = agent.k.store.get('working', key)
        try:
            if _distillation(agent, receipt, key.removeprefix('DISTILLATION|')):
                receipts.append(receipt)
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError):
            continue
    if not receipts:
        return
    concepts = sorted({key for receipt in receipts for key in receipt['concept_ids']
                       if compaction_valid_concept(key, agent.k.store.get('semantic', key))})
    tools = sorted({key for receipt in receipts for key in receipt['tool_ids_used']
                    if compaction_valid_tool(key, agent.k.store.get('procedural', key))
                    and agent.k.store.get('procedural', key)['reliability'] >= 0.5})
    if not concepts and not tools:
        return
    playbook = {'domain': 'pure_python_workspace_repair', 'tasks': sorted({receipt['task'] for receipt in receipts}),
                'concept_ids': concepts, 'tool_ids': tools,
                'evidence': sorted('working/DISTILLATION|' + receipt['task'] for receipt in receipts)}
    if agent.k.store.get('working', 'PLAYBOOK|workspace_repair') != playbook:
        agent.k.store.write('WORKSPACE', 'working', 'PLAYBOOK|workspace_repair', playbook,
                            'workspace_experience_consolidated', playbook['evidence'])
    key = 'PLAYBOOK|workspace_repair'
    previous = agent.k.store.get('procedural', key)
    if previous is None:
        agent.mem.store('LEARNING', 'procedural', 'playbook', playbook,
                        source='workspace_distill', provenance=playbook['evidence'],
                        reason='workspace_experience_consolidated', key=key)
    elif (not isinstance(previous, dict) or previous.get('content') != playbook
          or not isinstance(previous.get('relations'), dict) or not agent.mem.valid(previous)):
        from xaip.language.interface import _valid_envelope
        probe = dict(previous, relations={}) if isinstance(previous, dict) else None
        if _valid_envelope(probe, 'playbook'):
            agent.mem.update('LEARNING', 'procedural', key, playbook,
                             reason='workspace_experience_consolidated', evidence=playbook['evidence'],
                             confidence=1.0, relations={})
