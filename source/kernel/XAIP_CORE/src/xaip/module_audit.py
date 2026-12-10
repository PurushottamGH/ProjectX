"""Deterministic boundary observations through the checked Python sandbox.

Reports describe only the finite probes actually executed. Each probe owns a
fresh namespace and one cumulative module-graph budget; exhaustion is an
inconclusive observation, never evidence of totality.
"""
from __future__ import annotations

import ast
import copy
import hashlib
from itertools import islice, product
from pathlib import Path, PurePosixPath
import re

from xaip.directory_perception import infer_python_tests
from xaip.environment.containment import _directory_files, _relative
from xaip.environment.python_sandbox import (
    _Budget, _execution_namespace, call_python_case, function_name, safe_python_ast,
)
from xaip.kernel.kernel import _check_json, canon, sha

CANONICAL_PROBES = (0, 1, -1, '', [], [0], {})
MAX_TARGET_PROBES = 128
MAX_AUDIT_PROBES = 4096
_BOUNDARY_ERRORS = (ZeroDivisionError, IndexError, KeyError, ValueError, TypeError)
_MISSING = object()


def _annotation_shapes(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        try:
            return _annotation_shapes(ast.parse(node.value, mode='eval').body)
        except (SyntaxError, ValueError, RecursionError):
            return []
    if isinstance(node, ast.Name):
        return [node.id] if node.id in {'int', 'float', 'bool', 'str', 'list', 'dict', 'tuple', 'set'} else []
    if isinstance(node, ast.Subscript):
        primary = _annotation_shapes(node.value)
        if primary:
            return primary
        return _annotation_shapes(node.slice)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return list(dict.fromkeys(_annotation_shapes(node.left) + _annotation_shapes(node.right)))
    if isinstance(node, ast.Tuple):
        return list(dict.fromkeys(shape for value in node.elts for shape in _annotation_shapes(value)))
    return []


def _literal(node):
    try:
        value = ast.literal_eval(node)
        _Budget().value(value)
        _check_json(value)
        return value
    except (ValueError, TypeError, RuntimeError, RecursionError):
        return _MISSING


def _domain(annotation, samples):
    shapes = _annotation_shapes(annotation)
    if not shapes:
        shapes = list(dict.fromkeys(type(value).__name__ for value in samples if value is not None))
    probes = []
    for shape in shapes:
        values = {'int': [0, 1, -1], 'float': [0, 1, -1], 'bool': [False, True],
                  'str': ['', '0', 'x'], 'list': [[], [0]], 'tuple': [[], [0]],
                  'set': [[], [0]], 'dict': [{}]}.get(shape, [])
        probes.extend(copy.deepcopy(values))
    if not probes:
        probes = copy.deepcopy(list(CANONICAL_PROBES))
    probes.extend(copy.deepcopy(samples[:2]))
    unique = {}
    for value in probes:
        unique.setdefault(canon(value), value)
    return list(unique.values())


def _parameters(node, examples, *, initialization=False, method=False):
    if node is None:
        return [], None
    if node.args.vararg or node.args.kwarg:
        return [], 'variadic signatures have no finite inferred arity'
    positions = node.args.posonlyargs + node.args.args
    defaults = dict(zip([arg.arg for arg in positions[-len(node.args.defaults):]], node.args.defaults)) if node.args.defaults else {}
    defaults.update({arg.arg: value for arg, value in zip(node.args.kwonlyargs, node.args.kw_defaults) if value is not None})
    if method:
        positions = positions[1:]
    if len(positions) + len(node.args.kwonlyargs) > 16:
        return [], 'signature exceeds the bounded arity of 16'
    result = []
    for index, arg in enumerate(positions + node.args.kwonlyargs):
        keyword = index >= len(positions)
        samples = []
        default = _literal(defaults[arg.arg]) if arg.arg in defaults else _MISSING
        if default is not _MISSING:
            samples.append(default)
        for case in examples:
            values = case.get('init_args' if initialization else 'args', [])
            keywords = case.get('init_kwargs' if initialization else 'kwargs', {})
            if arg.arg in keywords:
                samples.append(keywords[arg.arg])
            elif not keyword and index < len(values):
                samples.append(values[index])
        result.append({'name': arg.arg, 'keyword': keyword, 'initialization': initialization,
                       'optional': arg.arg in defaults, 'values': _domain(arg.annotation, samples)})
    return result, None


def _cases(parameters, method, examples):
    cases, seen = [], set()

    def append(case):
        token = canon(case)
        if token not in seen and len(cases) < MAX_TARGET_PROBES:
            seen.add(token)
            cases.append(copy.deepcopy(case))

    def case_for(vector, omit_defaults=False):
        case = {'args': [], 'kwargs': {}}
        if method:
            case.update(init_args=[], init_kwargs={})
        for parameter, value in zip(parameters, vector):
            if omit_defaults and parameter['optional']:
                continue
            prefix = 'init_' if parameter['initialization'] else ''
            if parameter['keyword']:
                case[prefix + 'kwargs'][parameter['name']] = value
            else:
                case[prefix + 'args'].append(value)
        return case

    domains = [item['values'] for item in parameters]
    base = [values[0] for values in domains]
    append(case_for(base))
    # Cover every domain and every parameter before bounded Cartesian expansion.
    for index in range(max((len(values) for values in domains), default=1)):
        append(case_for([values[index % len(values)] for values in domains]))
    for index, values in enumerate(domains):
        for value in values:
            vector = list(base)
            vector[index] = value
            append(case_for(vector))
    if any(parameter['optional'] for parameter in parameters):
        append(case_for(base, omit_defaults=True))
    for example in examples[:16]:
        case = {key: copy.deepcopy(example.get(key, {} if 'kwargs' in key else []))
                for key in (('args', 'kwargs', 'init_args', 'init_kwargs') if method else ('args', 'kwargs'))}
        append(case)
    for vector in islice(product(*domains), MAX_TARGET_PROBES):
        append(case_for(vector))
    return cases


def _line(error, namespace=None):
    """Locate the deepest frame in the audited module, including caller sites."""
    line, trace = None, error.__traceback__
    while trace is not None:
        if (trace.tb_frame.f_code.co_filename == '<xaip-sandbox>'
                and (namespace is None or trace.tb_frame.f_globals is namespace)):
            line = trace.tb_lineno
        trace = trace.tb_next
    return line


def _observe(tree, target, case):
    budget = _Budget()
    try:
        namespace = _execution_namespace(tree, budget)
    except Exception as error:
        return 'inconclusive', {'exception_type': type(error).__name__, 'line': _line(error), 'stage': 'module_setup'}
    try:
        call_python_case(namespace, budget, target, case)
    except _BOUNDARY_ERRORS as error:
        return 'hazard', {'exception_type': type(error).__name__, 'line': _line(error, namespace)}
    except Exception as error:
        return 'inconclusive', {'exception_type': type(error).__name__, 'line': _line(error, namespace), 'stage': 'probe'}
    return 'total_on_probes', None


def audit_module(agent, module_path: Path | str, root_dir: Path | str | None = None) -> dict:
    """Record bounded boundary probes without changing any directory bytes."""
    agent.k.store.verify_integrity()
    if agent._ep is not None or agent._state in ('stepped', 'acted'):
        raise RuntimeError('module auditing cannot take over an episode or pending action')
    if not isinstance(module_path, (str, Path)) or not str(module_path):
        raise TypeError('module_path must be a nonempty Python path')
    raw = Path(module_path).absolute()
    if raw.suffix.lower() != '.py':
        raise ValueError('module audit requires a regular .py file')
    if root_dir is not None and (not isinstance(root_dir, (str, Path)) or not str(root_dir)):
        raise TypeError('root_dir must be a nonempty directory path')
    root = raw.parent if root_dir is None else Path(root_dir).absolute()
    try:
        relative = _relative(raw.relative_to(root).as_posix())
    except ValueError as error:
        raise PermissionError('audited module must be inside root_dir') from error
    before = _directory_files(root)
    if relative not in before:
        raise FileNotFoundError('audited module is not a regular file in root_dir')
    data = before[relative]
    if len(data) > 1_000_000:
        raise ValueError('audited source exceeds size limit')
    source = data.decode('utf-8-sig')
    parent = PurePosixPath(relative).parent
    resolver = {}
    for name, content in sorted(before.items()):
        path = PurePosixPath(name)
        if path.parent == parent and path.suffix.lower() == '.py' and function_name(path.stem):
            if len(content) > 1_000_000:
                raise ValueError('sibling source exceeds size limit')
            try:
                resolver[path.stem] = content.decode('utf-8-sig')
            except UnicodeError:
                continue  # Invalid unused siblings cannot become executable imports.
    tree = safe_python_ast(source, module_resolver=resolver)
    examples = infer_python_tests(source)
    candidates = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and function_name(node.name):
            candidates.append((node.name, node, None))
        elif isinstance(node, ast.ClassDef):
            constructor = next((item for item in node.body if isinstance(item, ast.FunctionDef) and item.name == '__init__'), None)
            for method in node.body:
                if isinstance(method, ast.FunctionDef) and function_name(method.name):
                    candidates.append((node.name + '.' + method.name, method, constructor))
    hazards, targets, clean, skipped = [], [], [], []
    total_probes = 0
    for name, function, constructor in sorted(candidates, key=lambda item: item[0]):
        if sum(item[0] == name for item in candidates) != 1:
            if not any(item['target'] == name for item in skipped):
                skipped.append({'target': name, 'reason': 'ambiguous repeated definition'})
            continue
        method = '.' in name
        target_examples = examples.get(name, [])
        params, issue = _parameters(function, target_examples, method=method)
        init_params, init_issue = _parameters(constructor, target_examples, initialization=True, method=True)
        if issue or init_issue or total_probes >= MAX_AUDIT_PROBES:
            skipped.append({'target': name, 'reason': issue or init_issue or 'audit probe limit reached'})
            continue
        parameters = init_params + params
        cases = _cases(parameters, method, target_examples)
        target = {'target': name, 'status': 'total_on_probes', 'probes_run': 0,
                  'probes_scheduled': len(cases), 'issues': [],
                  'parameters': [{key: value for key, value in item.items() if key != 'values'} for item in parameters]}
        for case in cases:
            if total_probes >= MAX_AUDIT_PROBES:
                target['issues'].append({'stage': 'audit', 'exception_type': 'ProbeLimit', 'line': None})
                break
            status, observation = _observe(tree, name, case)
            total_probes += 1
            target['probes_run'] += 1
            if status == 'hazard':
                hazards.append(dict(target=name, **copy.deepcopy(case), **observation))
                target['status'] = 'boundary_hazards'
            elif status == 'inconclusive':
                target['issues'].append(dict(**copy.deepcopy(case), **observation))
                if observation.get('stage') == 'module_setup' or len(target['issues']) >= 3:
                    break
        if target['issues']:
            target['status'] = 'inconclusive'
        if target['status'] == 'total_on_probes':
            clean.append(name)
        targets.append(target)
    if _directory_files(root) != before:
        raise RuntimeError('directory changed during module audit')
    digest = hashlib.sha256(data).hexdigest()
    receipt = {'schema': 'xaip-module-audit-v1', 'module': str(raw.resolve()),
               'module_sha256': digest, 'targets_audited': len(targets), 'hazards': hazards,
               'clean_targets': clean, 'targets': targets, 'skipped_targets': skipped,
               'canonical_probes': copy.deepcopy(list(CANONICAL_PROBES)), 'total_probes': total_probes,
               'evidence': ['module_sha256:' + digest]}
    receipt['audit_sha256'] = sha(canon(receipt))
    from xaip.instructions import capture_agent, restore_agent
    snapshot = capture_agent(agent)
    try:
        agent.k.store.write('WORKSPACE', 'working', 'AUDIT|latest', receipt,
                            'module_boundary_audit', receipt['evidence'])
        return copy.deepcopy(dict(receipt, state_hash=agent.k.state_hash()))
    except Exception:
        restore_agent(agent, snapshot)
        raise


def valid_audit_receipt(receipt):
    """Authenticate the report structure and its finite coverage claims."""
    try:
        fields = {'schema', 'module', 'module_sha256', 'targets_audited', 'hazards', 'clean_targets',
                  'targets', 'skipped_targets', 'canonical_probes', 'total_probes', 'evidence', 'audit_sha256'}
        if (not isinstance(receipt, dict) or set(receipt) != fields
                or receipt['schema'] != 'xaip-module-audit-v1'
                or not isinstance(receipt['module'], str) or not receipt['module'].lower().endswith('.py')
                or not isinstance(receipt['module_sha256'], str)
                or re.fullmatch('[a-f0-9]{64}', receipt['module_sha256']) is None
                or receipt['evidence'] != ['module_sha256:' + receipt['module_sha256']]
                or receipt['audit_sha256'] != sha(canon({key: value for key, value in receipt.items() if key != 'audit_sha256'}))):
            return False
        _check_json(receipt)
        targets = receipt['targets']
        if (not isinstance(targets, list) or type(receipt['targets_audited']) is not int
                or receipt['targets_audited'] != len(targets)
                or type(receipt['total_probes']) is not int or not 0 <= receipt['total_probes'] <= MAX_AUDIT_PROBES
                or receipt['total_probes'] != sum(item['probes_run'] for item in targets)):
            return False
        names = [item['target'] for item in targets]
        if names != sorted(set(names)):
            return False
        for target in targets:
            if (target['status'] not in {'total_on_probes', 'boundary_hazards', 'inconclusive'}
                    or type(target['probes_run']) is not int or type(target['probes_scheduled']) is not int
                    or not 1 <= target['probes_run'] <= target['probes_scheduled'] <= MAX_TARGET_PROBES
                    or not isinstance(target['issues'], list)
                    or target['status'] == 'total_on_probes' and (target['issues'] or target['probes_run'] != target['probes_scheduled'])):
                return False
        if receipt['clean_targets'] != [item['target'] for item in targets if item['status'] == 'total_on_probes']:
            return False
        for hazard in receipt['hazards']:
            if (hazard['target'] not in names or hazard['target'] in receipt['clean_targets']
                    or hazard['exception_type'] not in {cls.__name__ for cls in _BOUNDARY_ERRORS}
                    or hazard['line'] is not None and (type(hazard['line']) is not int or hazard['line'] < 1)
                    or not isinstance(hazard['args'], list) or not isinstance(hazard['kwargs'], dict)):
                return False
        return receipt['canonical_probes'] == list(CANONICAL_PROBES)
    except (KeyError, TypeError, ValueError, AttributeError, RecursionError):
        return False
