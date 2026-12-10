"""Measured, bounded counterfactual explanations for checked workspaces.

Diagnosis evaluates an in-memory candidate only. Its sole persistent effect is
one audited WORKSPACE receipt; no workspace operation is executed.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import io
import json
import math
import re
from pathlib import PurePosixPath

from xaip.directory_perception import (containment_from_directory,
    checked_python_source as safe_python_ast, checked_python_function_tests as py_function_tests,
    counterfactual_python_repair as py_auto_repair, observe_python_function_failures as _failing_cases)
from xaip.python_tools import values_equal, validate_function_tests
from xaip.kernel.kernel import canon, normalize_auth_key, _check_json, IntegrityError


def _function_nodes(tree):
    """Qualified checked functions, excluding nested definitions and class hooks."""
    functions = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            functions[node.name] = node
        elif isinstance(node, ast.ClassDef):
            for method in node.body:
                if isinstance(method, ast.FunctionDef):
                    functions[node.name + '.' + method.name] = method
    return functions


def _target_name(name):
    return (isinstance(name, str) and 1 <= len(name.split('.')) <= 2
            and all(part.isidentifier() and not part.startswith('_') for part in name.split('.')))


def _expression_diffs(before, after, path):
    """Find the smallest changed expression, retaining its original source line."""
    left, right = ast.parse(before.lstrip('\ufeff')), ast.parse(after.lstrip('\ufeff'))
    old_functions, new_functions = _function_nodes(left), _function_nodes(right)
    diffs = []

    def changed(old, new, function):
        if ast.dump(old, include_attributes=False) == ast.dump(new, include_attributes=False):
            return []
        nested, complete = [], True
        if type(old) is type(new):
            for field in old._fields:
                a, b = getattr(old, field), getattr(new, field)
                if isinstance(a, ast.AST) and isinstance(b, ast.AST):
                    differences = changed(a, b, function)
                    nested.extend(differences)
                    if not differences and ast.dump(a) != ast.dump(b):
                        complete = False
                elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
                    for child_a, child_b in zip(a, b):
                        if isinstance(child_a, ast.AST) and isinstance(child_b, ast.AST):
                            differences = changed(child_a, child_b, function)
                            nested.extend(differences)
                            if not differences and ast.dump(child_a) != ast.dump(child_b):
                                complete = False
                        elif child_a != child_b:
                            complete = False
                elif a != b:
                    complete = False
        else:
            complete = False
        if nested and complete:
            return nested
        if isinstance(old, ast.expr) and isinstance(new, ast.expr):
            return [{'path': path, 'function': function, 'line': old.lineno,
                     'column': old.col_offset, 'node_type': type(old).__name__,
                     'faulty_expr': ast.unparse(old), 'repaired_expr': ast.unparse(new)}]
        return []

    for name in sorted(old_functions.keys() | new_functions.keys()):
        old, new = old_functions.get(name), new_functions.get(name)
        if old is not None and new is not None:
            found = changed(old, new, name)
            if not found and ast.dump(old, include_attributes=False) != ast.dump(new, include_attributes=False):
                old_body = [node for node in old.body if not (isinstance(node, ast.Expr)
                            and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str))]
                new_body = [node for node in new.body if not (isinstance(node, ast.Expr)
                            and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str))]
                found = [{'path': path, 'function': name, 'line': old_body[0].lineno if old_body else old.lineno,
                          'column': old_body[0].col_offset if old_body else old.col_offset,
                          'node_type': 'FunctionBody', 'faulty_expr': '\n'.join(ast.unparse(node) for node in old_body),
                          'repaired_expr': '\n'.join(ast.unparse(node) for node in new_body)}]
            diffs.extend(found)
        elif new is not None:
            diffs.append({'path': path, 'function': name, 'line': new.lineno, 'column': 0,
                          'node_type': 'FunctionDef', 'faulty_expr': '<missing>', 'repaired_expr': ast.unparse(new)})
    return diffs


def _counterfactual(data, check, resolver):
    diagnostics = {}
    try:
        repaired = py_auto_repair(data, check['function'], check['tests'],
                                  diagnostics=diagnostics, module_resolver=resolver)
        updates = diagnostics.get('module_updates', {})
        repaired_resolver = dict(resolver)
        repaired_resolver.update({key: value.decode('utf-8-sig') if isinstance(value, bytes) else value
                                 for key, value in updates.items()})
        if repaired == data and not updates:
            return None
        if not py_function_tests(repaired, check['function'], check['tests'], module_resolver=repaired_resolver):
            return None
        diffs = _expression_diffs(data.decode('utf-8-sig'), repaired.decode('utf-8-sig'), check['path'])
        for module, source in sorted(updates.items()):
            if module in resolver:
                source = source.decode('utf-8-sig') if isinstance(source, bytes) else source
                diffs.extend(_expression_diffs(resolver[module], source, module + '.py'))
        original_imports = {ast.unparse(node) for node in ast.parse(data.decode('utf-8-sig')).body
                            if isinstance(node, (ast.Import, ast.ImportFrom))}
        new_imports = sorted({ast.unparse(node) for node in ast.parse(repaired.decode('utf-8-sig')).body
                              if isinstance(node, (ast.Import, ast.ImportFrom))} - original_imports)
        return {'ast_diffs': diffs, 'tests_verified': len(check['tests']),
                'source_sha256': hashlib.sha256(repaired).hexdigest(),
                'module_source': repaired.decode('utf-8'), 'new_imports': new_imports,
                'module_updates': {key: value.decode('utf-8') if isinstance(value, bytes) else value
                                   for key, value in sorted(updates.items())},
                'candidates_tried': diagnostics.get('candidates_tried'),
                'kind': 'ast_mutation' if diffs and all(item['node_type'] not in ('FunctionDef', 'FunctionBody') for item in diffs)
                        else 'synthesized_body',
                **({'dataflow': copy.deepcopy(diagnostics['dataflow'])} if diagnostics.get('dataflow') else {})}
    except (ValueError, TypeError, RuntimeError, RecursionError, UnicodeError):
        return None


def explain_failure(agent, root_dir, auth_key=None):
    """Record measured failed predicates and passing counterfactuals, without writes to disk."""
    if agent._ep is not None or agent._state in ('stepped', 'acted'):
        raise RuntimeError('diagnosis cannot take over an episode or pending action')
    normalize_auth_key(auth_key)
    agent.k.store.verify_integrity()
    zone = containment_from_directory(root_dir, auth_key=auth_key, agent=agent)
    agent._enforce_zone_epoch(zone, auth_key)
    snapshot = zone.snapshot_zone(auth_key=auth_key)
    resolver = zone.module_resolver()
    unsatisfied, predicate_failures, faults, plan = [], [], [], []
    for predicate, check in sorted(zone._spec['predicates'].items()):
        if zone._predicate(check):
            continue
        unsatisfied.append(predicate)
        predicate_failures.append(dict(copy.deepcopy(check), predicate=predicate))
        if check['check'] == 'py_function_tests':
            data = snapshot['files'].get(check['path'], b'')
            counterfactual = _counterfactual(data, check, resolver)
            faults.append({'predicate': predicate, 'path': check['path'], 'function': check['function'],
                           'observed_source_hex': data.hex(), 'module_resolver': copy.deepcopy(resolver),
                           'failing_cases': _failing_cases(data, check['function'], check['tests'], resolver),
                           'counterfactual': counterfactual})
            if counterfactual is not None:
                plan.append({'predicate': predicate, 'path': check['path'], 'op': 'py_auto_repair',
                             'function': check['function'], 'verified': True,
                             'ast_diffs': copy.deepcopy(counterfactual['ast_diffs']),
                             'module_source': counterfactual['module_source'],
                             'module_updates': copy.deepcopy(counterfactual['module_updates']),
                             'new_imports': list(counterfactual['new_imports']),
                             'source_sha256': counterfactual['source_sha256']})
        else:
            # Non-Python operations describe available declarative repairs, not a
            # speculative assertion that a CSV can acquire missing source rows.
            candidates = [name for name, operations in sorted(zone._spec['actions'].items())
                          if any(operation.get('path', operation.get('json_path', operation.get('output_path')))
                                 == check['path'] for operation in operations)]
            if candidates:
                plan.append({'predicate': predicate, 'path': check['path'],
                             'actions': candidates, 'verified': False})
    after = zone.snapshot_zone(auth_key=auth_key)
    if snapshot['zone_sha256'] != after['zone_sha256']:
        raise RuntimeError('workspace changed during diagnosis')
    receipt = {'schema': 'xaip-workspace-diagnosis-v1', 'root': str(zone.root),
               'workspace_sha256': snapshot['zone_sha256'], 'unsatisfied_predicates': unsatisfied,
               'predicate_failures': predicate_failures, 'python_faults': faults,
               'minimal_repair_plan': plan, 'evidence': ['zone_snapshot:' + snapshot['zone_sha256']]}
    receipt['diagnosis_sha256'] = hashlib.sha256(canon(receipt).encode('utf-8')).hexdigest()
    from xaip.instructions import capture_agent, restore_agent
    prior = capture_agent(agent)
    try:
        agent.k.store.write('WORKSPACE', 'working', 'DIAGNOSIS|latest', receipt,
                            'workspace_failure_diagnosed', receipt['evidence'])
        return copy.deepcopy(dict(receipt, state_hash=agent.k.state_hash()))
    except Exception:
        restore_agent(agent, prior)
        raise


def _diagnosis_path(value):
    return (isinstance(value, str) and bool(value) and "\\" not in value
            and ":" not in value and not PurePosixPath(value).is_absolute()
            and all(part not in ("", ".", "..") for part in value.split("/")))


def _diagnosis_diffs(diffs):
    fields = {'path', 'function', 'line', 'column', 'node_type', 'faulty_expr', 'repaired_expr'}
    if not isinstance(diffs, list) or not diffs:
        return False
    for diff in diffs:
        if (not isinstance(diff, dict) or set(diff) != fields or not _diagnosis_path(diff['path'])
                or not _target_name(diff['function'])
                or type(diff['line']) is not int or diff['line'] < 1
                or type(diff['column']) is not int or diff['column'] < 0
                or diff['node_type'] not in ('FunctionBody', 'FunctionDef')
                   and not isinstance(getattr(ast, diff['node_type'], None), type)
                or any(not isinstance(diff[field], str) or not diff[field]
                       for field in ('faulty_expr', 'repaired_expr'))
                or diff['faulty_expr'] == diff['repaired_expr']):
            return False
    return True


def valid_diagnosis_receipt(receipt):
    """Validate measured nested evidence and its complete counterfactual plan."""
    fields = {'schema', 'root', 'workspace_sha256', 'unsatisfied_predicates', 'predicate_failures',
              'python_faults', 'minimal_repair_plan', 'evidence', 'diagnosis_sha256'}
    counter_fields = {'ast_diffs', 'tests_verified', 'source_sha256', 'candidates_tried', 'kind',
                      'module_source', 'module_updates', 'new_imports'}
    try:
        if not isinstance(receipt, dict) or set(receipt) != fields:
            return False
        _check_json(receipt)
        if receipt['schema'] != 'xaip-workspace-diagnosis-v1' or not isinstance(receipt['root'], str):
            return False
        for field in ('workspace_sha256', 'diagnosis_sha256'):
            if not isinstance(receipt[field], str) or re.fullmatch(r'[a-f0-9]{64}', receipt[field]) is None:
                return False
        ids = receipt['unsatisfied_predicates']
        if (not isinstance(ids, list) or any(not isinstance(item, str) or not item for item in ids)
                or ids != sorted(set(ids))):
            return False
        if receipt['evidence'] != ['zone_snapshot:' + receipt['workspace_sha256']]:
            return False
        checks, faults, plan = receipt['predicate_failures'], receipt['python_faults'], receipt['minimal_repair_plan']
        if any(not isinstance(items, list) or any(not isinstance(item, dict) for item in items)
               for items in (checks, faults, plan)):
            return False
        if [check.get('predicate') for check in checks] != ids:
            return False
        known = {'py_syntax_valid', 'py_function_tests', 'csv_columns', 'csv_min_rows',
                 'json_valid', 'json_fields', 'json_equals', 'markdown_sections'}
        if any(check.get('check') not in known or not _diagnosis_path(check.get('path')) for check in checks):
            return False
        python_checks = {check['predicate']: check for check in checks if check['check'] == 'py_function_tests'}
        if [fault.get('predicate') for fault in faults] != list(python_checks):
            return False
        valid_plans = {}
        for fault in faults:
            if set(fault) != {'predicate', 'path', 'function', 'failing_cases', 'counterfactual',
                             'observed_source_hex', 'module_resolver'}:
                return False
            check = python_checks[fault['predicate']]
            if (set(check) != {'predicate', 'path', 'check', 'function', 'tests'}
                    or fault['path'] != check['path'] or fault['function'] != check['function']):
                return False
            validate_function_tests(check['tests'])
            original = bytes.fromhex(fault['observed_source_hex'])
            resolver = fault['module_resolver']
            if (fault['observed_source_hex'] != original.hex() or not isinstance(resolver, dict)
                    or any(not isinstance(key, str) or not key.isidentifier() or not isinstance(value, str)
                           for key, value in resolver.items())):
                return False
            failures = fault['failing_cases']
            if not isinstance(failures, list) or not failures:
                return False
            indexes = []
            for case in failures:
                if not isinstance(case, dict):
                    return False
                expected_fields = {'index', 'args', 'kwargs', 'expected'}
                if '.' in check['function']:
                    expected_fields.update(('init_args', 'init_kwargs'))
                if set(case) not in (expected_fields | {'actual'}, expected_fields | {'exception_type'}):
                    return False
                index = case['index']
                if type(index) is not int or not 0 <= index < len(check['tests']):
                    return False
                indexes.append(index)
                test = check['tests'][index]
                if '.' in check['function'] and any(not values_equal(case[field], test.get(field,
                        [] if field == 'init_args' else {})) for field in ('init_args', 'init_kwargs')):
                    return False
                if any(not values_equal(case[field], test.get(field, [] if field == 'args' else {}))
                       for field in ('args', 'kwargs')) or not values_equal(case['expected'], test['expected']):
                    return False
                if 'exception_type' in case and (not isinstance(case['exception_type'], str)
                        or not case['exception_type'].isidentifier()):
                    return False
            if indexes != sorted(set(indexes)):
                return False
            if not values_equal(failures, _failing_cases(original, check['function'], check['tests'], resolver)):
                return False
            counter = fault['counterfactual']
            if counter is None:
                continue
            if (not isinstance(counter, dict) or set(counter) not in (counter_fields, counter_fields | {'dataflow'})
                    or not _diagnosis_diffs(counter['ast_diffs'])
                    or type(counter['tests_verified']) is not int or counter['tests_verified'] != len(check['tests'])
                    or counter['candidates_tried'] is not None and (type(counter['candidates_tried']) is not int
                        or not 0 <= counter['candidates_tried'] <= 256)
                    or counter['kind'] not in ('ast_mutation', 'synthesized_body')
                    or not isinstance(counter['module_source'], str)
                    or hashlib.sha256(counter['module_source'].encode('utf-8')).hexdigest() != counter['source_sha256']
                    or not isinstance(counter['module_updates'], dict)
                    or any(not isinstance(key, str) or not key.isidentifier() or not isinstance(value, str)
                           for key, value in counter['module_updates'].items())
                    or not isinstance(counter['new_imports'], list)
                    or counter['new_imports'] != sorted(set(counter['new_imports']))):
                return False
            for statement in counter['new_imports']:
                imported = ast.parse(statement)
                if len(imported.body) != 1 or not isinstance(imported.body[0], ast.ImportFrom):
                    return False
            updated_resolver = dict(resolver, **counter['module_updates'])
            if 'dataflow' in counter:
                from xaip.python_tools import valid_dataflow_evidence
                if not valid_dataflow_evidence(counter['dataflow'], original.decode('utf-8-sig'),
                        check['function'], check['tests'], resolver, counter['module_updates']):
                    return False
            candidate = counter['module_source'].encode('utf-8')
            if not py_function_tests(candidate, check['function'], check['tests'], module_resolver=updated_resolver):
                return False
            old_source, new_source = original.decode('utf-8-sig'), candidate.decode('utf-8-sig')
            expected_diffs = _expression_diffs(old_source, new_source, check['path'])
            for module, source in sorted(counter['module_updates'].items()):
                if module not in resolver:
                    return False
                expected_diffs.extend(_expression_diffs(resolver[module], source, module + '.py'))
            original_imports = {ast.unparse(node) for node in ast.parse(old_source).body
                                if isinstance(node, (ast.Import, ast.ImportFrom))}
            expected_imports = sorted({ast.unparse(node) for node in ast.parse(new_source).body
                                       if isinstance(node, (ast.Import, ast.ImportFrom))} - original_imports)
            if counter['ast_diffs'] != expected_diffs or counter['new_imports'] != expected_imports:
                return False
            valid_plans[fault['predicate']] = {
                'predicate': fault['predicate'], 'path': fault['path'], 'op': 'py_auto_repair',
                'function': fault['function'], 'verified': True,
                'ast_diffs': counter['ast_diffs'], 'module_source': counter['module_source'],
                'module_updates': counter['module_updates'], 'new_imports': counter['new_imports'],
                'source_sha256': counter['source_sha256']}
        seen = set()
        by_id = {check['predicate']: check for check in checks}
        for item in plan:
            predicate = item.get('predicate')
            if predicate not in by_id or predicate in seen:
                return False
            seen.add(predicate)
            if predicate in python_checks:
                if item != valid_plans.get(predicate):
                    return False
            elif (set(item) != {'predicate', 'path', 'actions', 'verified'}
                    or item['path'] != by_id[predicate]['path'] or item['verified'] is not False
                    or not isinstance(item['actions'], list) or not item['actions']
                    or any(not isinstance(action, str) or not action for action in item['actions'])
                    or item['actions'] != sorted(set(item['actions']))):
                return False
        if not set(valid_plans) <= seen:
            return False
        payload = {key: value for key, value in receipt.items() if key != 'diagnosis_sha256'}
        return hashlib.sha256(canon(payload).encode('utf-8')).hexdigest() == receipt['diagnosis_sha256']
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError, SyntaxError, UnicodeError):
        return False


def _source_span(source, node):
    """AST locations are UTF-8 byte columns; retain physical newline widths."""
    lines = io.StringIO(source, newline='').readlines()
    start = sum(len(line.encode('utf-8')) for line in lines[:node.lineno - 1]) + node.col_offset
    end = sum(len(line.encode('utf-8')) for line in lines[:node.end_lineno - 1]) + node.end_col_offset
    return start, end


def _module_skeleton(tree):
    """Counterfactuals may change function bodies, with explicit helper imports."""
    tree = copy.deepcopy(tree)
    tree.body = [node for node in tree.body if not isinstance(node, (ast.FunctionDef, ast.Import, ast.ImportFrom))]
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            node.body = [item for item in node.body if not isinstance(item, ast.FunctionDef)]
    return ast.dump(tree, include_attributes=False)


def _compose_sources(original, candidates):
    """Merge independent complete counterfactuals without losing sibling fixes.

    Every replacement is copied from an already verified candidate. Overlapping
    repairs must agree exactly; ambiguities fail closed rather than choosing a
    last writer. No source normalization or AST pretty-printing is performed.
    """
    candidates = sorted(set(candidates))
    if not candidates:
        return original
    bom = b'\xef\xbb\xbf' if original.startswith(b'\xef\xbb\xbf') else b''
    plain = original[len(bom):].decode('utf-8')
    tree = ast.parse(plain)
    functions = _function_nodes(tree)
    baseline_imports = {ast.unparse(node) for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))}
    replacements, additions, imports = {}, {}, set()
    for candidate in candidates:
        source = candidate.lstrip('\ufeff')
        # Local imports need a resolver during execution; syntax inspection here
        # only compares the AST. The full live resolver is verified by apply.
        updated = ast.parse(source)
        if _module_skeleton(updated) != _module_skeleton(tree):
            raise IntegrityError('counterfactual changes unplanned module or class state')
        new_functions = _function_nodes(updated)
        if not functions.keys() <= new_functions.keys():
            raise IntegrityError('counterfactual removes a sibling function')
        new_imports = {ast.unparse(node) for node in updated.body if isinstance(node, (ast.Import, ast.ImportFrom))}
        if not baseline_imports <= new_imports:
            raise IntegrityError('counterfactual removes existing imports')
        imports.update(new_imports - baseline_imports)
        data = source.encode('utf-8')
        for name, node in sorted(new_functions.items()):
            previous = functions.get(name)
            if previous is not None and ast.dump(previous, include_attributes=False) == ast.dump(node, include_attributes=False):
                continue
            start, end = _source_span(source, node)
            replacement = data[start:end]
            if previous is None:
                if '.' in name:
                    raise IntegrityError('counterfactual cannot introduce a new class method')
                prior = additions.setdefault(name, replacement)
            else:
                span = _source_span(plain, previous)
                prior = replacements.setdefault(span, replacement)
            if prior != replacement:
                raise IntegrityError('conflicting verified counterfactual replacements')
    data = plain.encode('utf-8')
    for (start, end), replacement in sorted(replacements.items(), reverse=True):
        data = data[:start] + replacement + data[end:]
    newline = b'\r\n' if b'\r\n' in original else b'\r' if b'\r' in original and b'\n' not in original else b'\n'
    for name, replacement in sorted(additions.items()):
        if data and not data.endswith((b'\n', b'\r')):
            data += newline
        data += replacement + newline
    if imports:
        data = newline.join(item.encode('utf-8') for item in sorted(imports)) + newline + data
    return bom + data


def _verified_plan_sources(zone, snapshot, diagnosis):
    """Bind every emitted source and sibling repair to live captured inputs."""
    resolver = zone.module_resolver()
    sources, functions = {}, {}
    checks = {check['predicate']: check for check in diagnosis['predicate_failures']}
    live_checks = {name: dict(check, predicate=name) for name, check in zone._spec['predicates'].items()
                   if not zone._predicate(check)}
    if checks != live_checks:
        raise IntegrityError('diagnosis predicates do not match the live workspace contract')
    for fault in diagnosis['python_faults']:
        original = bytes.fromhex(fault['observed_source_hex'])
        if (original != snapshot['files'].get(fault['path'], b'')
                or fault['module_resolver'] != resolver):
            raise IntegrityError('diagnosis observations do not match the live workspace')
        # A self-consistent resealed receipt is not authority for unrelated
        # edits. Replay the bounded deterministic diagnosis on its live inputs.
        if _counterfactual(original, checks[fault['predicate']], resolver) != fault['counterfactual']:
            raise IntegrityError('diagnosis counterfactual does not match its verified repair')
    for item in diagnosis['minimal_repair_plan']:
        if item.get('op') != 'py_auto_repair':
            continue
        path = item['path']
        if path not in snapshot['files']:
            raise IntegrityError('counterfactual target file is absent')
        sources.setdefault(path, []).append(item['module_source'])
        functions.setdefault(path, set()).add(item['function'])
        for module, source in item['module_updates'].items():
            path = module + '.py'
            if path not in snapshot['files'] or path.rsplit('/', 1)[-1].casefold().startswith('test_'):
                raise IntegrityError('counterfactual sibling is not a writable checked module')
            sources.setdefault(path, []).append(source)
    combined = {path: _compose_sources(snapshot['files'][path], candidates) for path, candidates in sorted(sources.items())}
    updated_resolver = dict(resolver)
    for path, data in combined.items():
        if '/' not in path:
            updated_resolver[path[:-3]] = data.decode('utf-8-sig')
    for path, data in combined.items():
        safe_python_ast(data.decode('utf-8-sig'), module_resolver=updated_resolver)
    for predicate, check in checks.items():
        if check['check'] != 'py_function_tests' or check['path'] not in combined:
            continue
        if not py_function_tests(combined[check['path']], check['function'], check['tests'], module_resolver=updated_resolver):
            raise IntegrityError('combined counterfactual does not satisfy its captured tests')
    replacements = []
    for path, data in combined.items():
        before = ast.parse(snapshot['files'][path].decode('utf-8-sig'))
        after = ast.parse(data.decode('utf-8-sig'))
        old, new = _function_nodes(before), _function_nodes(after)
        changed = sorted(name for name, node in new.items() if name not in old
                         or ast.dump(node, include_attributes=False) != ast.dump(old[name], include_attributes=False))
        replacements.append({'path': path, 'source_sha256': hashlib.sha256(data).hexdigest(), 'functions': changed})
    return combined, replacements


_DETERMINISTIC_ACTION_ORDER = {'csv_clean_rows': 10, 'csv_filter_rows': 10,
    'json_merge_defaults': 20, 'write_json': 30, 'json_set_nested': 30,
    'json_aggregate_csv': 40, 'py_transform_json': 50, 'py_tool_transform_json': 50,
    'doc_write_report': 60}


def apply_repair_plan(agent, root_dir, task_name='diagnosed_repair', auth_key=None):
    """Apply grounded counterfactuals and remaining deterministic repairs atomically.

    The caller owns the workspace exclusively, as for any ContainmentZone task.
    Success verifies the original complete predicate contract. Any failure
    restores every disk byte and the complete agent/store state from entry.
    """
    if agent._ep is not None or agent._state in ('stepped', 'acted'):
        raise RuntimeError('diagnosis application cannot take over an episode or pending action')
    if not isinstance(task_name, str) or re.fullmatch(r'[a-zA-Z0-9_-]+', task_name) is None:
        raise ValueError('task_name must be a public task identifier')
    normalize_auth_key(auth_key)
    agent.k.store.verify_integrity()
    from xaip.instructions import capture_agent, restore_agent
    prior = capture_agent(agent)
    zone, snapshot, metadata = None, None, None
    disk_started = False
    try:
        zone = containment_from_directory(root_dir, auth_key=auth_key, agent=agent)
        agent._enforce_zone_epoch(zone, auth_key)
        receipt = agent.k.store.get('working', 'DIAGNOSIS|latest')
        if receipt is not None and not valid_diagnosis_receipt(receipt):
            raise IntegrityError('stored diagnosis integrity or evidence is invalid')
        if receipt is None or receipt['root'] != str(zone.root):
            explain_failure(agent, root_dir, auth_key=auth_key)
            receipt = agent.k.store.get('working', 'DIAGNOSIS|latest')
        if not valid_diagnosis_receipt(receipt):
            raise IntegrityError('diagnosis does not contain a verified counterfactual receipt')
        metadata = copy.deepcopy(zone.__dict__)
        snapshot = zone.snapshot_zone(auth_key=auth_key)
        if snapshot['zone_sha256'] != receipt['workspace_sha256']:
            # This branch must not invoke restore: the live files belong to
            # the caller, and no write has occurred in this transaction.
            snapshot = None
            raise IntegrityError('workspace changed since diagnosis; stale repair plan rejected')
        sources, replacements = _verified_plan_sources(zone, snapshot, receipt)
        agent.bind_zone_tools(zone)
        for path, data in sorted(sources.items()):
            disk_started = True
            zone._write(path, data)
        ordered = []
        for name, operations in zone._spec['actions'].items():
            kinds = [operation['op'] for operation in operations]
            if all(kind in _DETERMINISTIC_ACTION_ORDER for kind in kinds):
                ordered.append((max(_DETERMINISTIC_ACTION_ORDER[kind] for kind in kinds), name, operations))
        actions = []
        for _, name, operations in sorted(ordered):
            destinations = {op.get('path', op.get('json_path', op.get('output_path'))) for op in operations}
            if not any(check['path'] in destinations and not zone._predicate(check)
                       for check in zone._spec['predicates'].values()):
                continue
            disk_started = True
            observation = zone.step(name)
            if observation.reward < 0:
                raise RuntimeError('deterministic diagnosis repair failed: ' + str(zone.last_error))
            actions.append(name)
        unsatisfied = sorted(name for name, check in zone._spec['predicates'].items() if not zone._predicate(check))
        if unsatisfied:
            raise RuntimeError('diagnosis plan leaves unsatisfied predicates: ' + ', '.join(unsatisfied))
        after = zone.snapshot_zone(auth_key=auth_key)
        diff = zone.diff_snapshots(snapshot, after)
        floor = max(zone._min_valid_seq, zone._snapshot_seq + 1)
        task = {'task': task_name.lower(), 'success': True, 'used_skill': False, 'retrieved': None,
                'steps': len(sources) + len(actions), 'calibration_probes': 0, 'expansions': 0, 'rollbacks': 0,
                'diff': diff, 'before_sha256': snapshot['zone_sha256'], 'after_sha256': after['zone_sha256'],
                'epoch_floor': floor}
        evidence = sorted({'working/DIAGNOSIS|latest', 'working/TASK|' + task_name.lower(),
                           'zone_snapshot:' + snapshot['zone_sha256'], 'zone_snapshot:' + after['zone_sha256']})
        agent.k.store.write('WORKSPACE', 'working', 'TASK|' + task_name.lower(), task,
                            'diagnosed_task_verified', evidence)
        from xaip.cognition.experience import distill_verified_workspace, consolidate_experience
        distilled = distill_verified_workspace(agent, zone, task_name, task, snapshot)
        applied = {'schema': 'xaip-applied-diagnosis-v1', 'root': str(zone.root), 'task': task_name.lower(),
                   'success': True, 'done': True, 'diagnosis_sha256': receipt['diagnosis_sha256'],
                   'before_sha256': snapshot['zone_sha256'], 'after_sha256': after['zone_sha256'],
                   'diff': diff, 'python_replacements': replacements, 'actions_applied': actions,
                   'unsatisfied_predicates': [], 'predicates_verified': sorted(zone._spec['predicates']),
                   'epoch_floor': floor, 'distillation': copy.deepcopy(distilled), 'evidence': evidence}
        if distilled is not None:
            applied['evidence'] = sorted(set(evidence + ['working/DISTILLATION|' + task_name.lower()]))
        if not valid_applied_diagnosis_receipt(applied):
            raise IntegrityError('invalid applied diagnosis receipt')
        agent.active['WORKSPACE'] += 1
        proof_key = 'APPLIED_DIAGNOSIS|' + hashlib.sha256(canon(applied).encode('utf-8')).hexdigest()
        agent.k.store.write('WORKSPACE', 'working', proof_key, applied,
                            'diagnosis_application_proof_retained', applied['evidence'])
        agent.k.store.write('WORKSPACE', 'working', 'APPLIED_DIAGNOSIS|latest', applied,
                            'diagnosis_plan_applied', applied['evidence'])
        zone.seal_epoch()
        agent.bind_zone_epoch(zone, auth_key=auth_key)
        if distilled is not None:
            # Ground the distillation in its sealed epoch before publishing it.
            consolidate_experience(agent)
        return copy.deepcopy(dict(applied, state_hash=agent.k.state_hash()))
    except BaseException:
        failure = None
        if snapshot is not None and disk_started:
            try:
                zone._min_valid_seq = metadata['_min_valid_seq']
                zone.restore_zone(snapshot, auth_key=auth_key)
                zone.__dict__.clear()
                zone.__dict__.update(metadata)
            except BaseException as error:
                failure = error
        restore_agent(agent, prior)
        if failure is not None:
            raise RuntimeError('diagnosis rollback could not restore the complete workspace') from failure
        raise


def valid_applied_diagnosis_receipt(receipt):
    """Validate the finite successful application record for grounded language."""
    fields = {'schema', 'root', 'task', 'success', 'done', 'diagnosis_sha256', 'before_sha256', 'after_sha256',
              'diff', 'python_replacements', 'actions_applied', 'unsatisfied_predicates', 'predicates_verified',
              'epoch_floor', 'distillation', 'evidence'}
    try:
        if not isinstance(receipt, dict) or set(receipt) != fields:
            return False
        _check_json(receipt)
        if (receipt['schema'] != 'xaip-applied-diagnosis-v1' or receipt['success'] is not True or receipt['done'] is not True
                or not isinstance(receipt['root'], str) or not receipt['root']
                or not isinstance(receipt['task'], str) or re.fullmatch(r'[a-z0-9_-]+', receipt['task']) is None
                or type(receipt['epoch_floor']) is not int or receipt['epoch_floor'] < 1
                or receipt['unsatisfied_predicates'] != []):
            return False
        for field in ('diagnosis_sha256', 'before_sha256', 'after_sha256'):
            if not isinstance(receipt[field], str) or re.fullmatch(r'[a-f0-9]{64}', receipt[field]) is None:
                return False
        for field in ('actions_applied', 'predicates_verified', 'evidence'):
            values = receipt[field]
            if (not isinstance(values, list) or any(not isinstance(item, str) or not item for item in values)
                    or len(values) != len(set(values))):
                return False
        if not receipt['predicates_verified'] or receipt['predicates_verified'] != sorted(receipt['predicates_verified']):
            return False
        if receipt['evidence'] != sorted(receipt['evidence']):
            return False
        replacements = receipt['python_replacements']
        if not isinstance(replacements, list):
            return False
        paths = []
        for item in replacements:
            if (not isinstance(item, dict) or set(item) != {'path', 'source_sha256', 'functions'}
                    or not _diagnosis_path(item['path']) or not item['path'].endswith('.py')
                    or not isinstance(item['source_sha256'], str) or re.fullmatch(r'[a-f0-9]{64}', item['source_sha256']) is None
                    or not isinstance(item['functions'], list) or any(not _target_name(name) for name in item['functions'])
                    or item['functions'] != sorted(set(item['functions']))):
                return False
            paths.append(item['path'])
        if paths != sorted(set(paths)):
            return False
        diff = receipt['diff']
        if not isinstance(diff, dict) or set(diff) != {'added', 'removed', 'modified', 'unchanged', 'changed'}:
            return False
        all_paths = []
        for field in ('added', 'removed', 'modified', 'unchanged'):
            paths = diff[field]
            if not isinstance(paths, list) or any(not _diagnosis_path(path) for path in paths) or paths != sorted(set(paths)):
                return False
            all_paths.extend(paths)
        if len(all_paths) != len(set(all_paths)) or diff['changed'] is not bool(diff['added'] or diff['removed'] or diff['modified']):
            return False
        required = {'working/DIAGNOSIS|latest', 'working/TASK|' + receipt['task'],
                    'zone_snapshot:' + receipt['before_sha256'], 'zone_snapshot:' + receipt['after_sha256']}
        distilled = receipt['distillation']
        if distilled is not None:
            if (not isinstance(distilled, dict) or distilled.get('schema') != 'xaip-workspace-distillation-v1'
                    or distilled.get('task') != receipt['task'] or distilled.get('root') != receipt['root']):
                return False
            required.add('working/DISTILLATION|' + receipt['task'])
        return receipt['evidence'] == sorted(required)
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
        return False


def valid_applied_diagnosis_references(agent, receipt):
    """Bind application status to the retained diagnosis, task and distillation."""
    if not valid_applied_diagnosis_receipt(receipt):
        return False
    proof_key = 'APPLIED_DIAGNOSIS|' + hashlib.sha256(canon(receipt).encode('utf-8')).hexdigest()
    if agent.k.store.get('working', proof_key) != receipt:
        return False
    diagnosis = agent.k.store.get('working', 'DIAGNOSIS|latest')
    task = agent.k.store.get('working', 'TASK|' + receipt['task'])
    if (not valid_diagnosis_receipt(diagnosis) or diagnosis['root'] != receipt['root']
            or diagnosis['diagnosis_sha256'] != receipt['diagnosis_sha256']
            or diagnosis['workspace_sha256'] != receipt['before_sha256']
            or not isinstance(task, dict) or task.get('success') is not True
            or any(task.get(field) != receipt[field] for field in ('task', 'before_sha256', 'after_sha256', 'diff', 'epoch_floor'))):
        return False
    return (receipt['distillation'] is None or agent.k.store.get('working', 'DISTILLATION|' + receipt['task'])
            == receipt['distillation'])
