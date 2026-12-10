"""Authenticated transient workspace DAGs in the instrumented guest interpreter."""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import math
import time

from xaip.kernel.kernel import _check_json
from . import python_sandbox as ps
from . import tool_composition as composition
from .learning_synthesis import HardBudget
from .search_budget import SearchBudget, search_scope, reserve_candidate, current_budget


def _limits(candidates, steps, seconds):
    if (type(candidates) is not int or not 0 <= candidates <= 24
            or type(steps) is not int or not 0 <= steps <= 100000
            or type(seconds) not in (int, float) or not math.isfinite(seconds)
            or not 0 <= seconds <= 1.5):
        raise ValueError('Workspace programs require 0..24 candidates, 0..100000 steps and 0..1.5 seconds.')
    return 'candidates' if candidates == 0 else 'steps' if steps == 0 else 'time' if seconds == 0 else None


def _finite(value, runtime):
    try:
        runtime.value(value)
        _check_json(value)
    except (RuntimeError, TypeError, ValueError, RecursionError) as error:
        if runtime.synthesis.exhausted: raise
        raise ValueError('Workspace program values must be bounded finite JSON.') from error


def _tag(value):
    return {type(None): 'none', bool: 'bool', int: 'int', float: 'float', str: 'str', list: 'list', dict: 'dict'}.get(type(value))


def _action_shape(action, runtime):
    required = {'kind', 'nodes', 'output', 'checks', 'evaluate_inputs', 'reusable', 'teach', 'request', 'span'}
    metadata = {'parameter', 'id', 'depends_on', 'enabled', 'exclusions'}
    if (not isinstance(action, dict) or not required <= action.keys() or action.keys() - required - metadata
            or action['kind'] != 'tool_program' or type(action['reusable']) is not bool or type(action['teach']) is not bool
            or not isinstance(action['request'], str) or not 1 <= len(action['request']) <= 4096
            or not isinstance(action['span'], list) or len(action['span']) != 2
            or any(type(value) is not int or value < 0 for value in action['span'])
            or action['span'][1] < action['span'][0]
            or not isinstance(action['nodes'], list) or not 1 <= len(action['nodes']) <= 16
            or not isinstance(action['checks'], list) or len(action['checks']) > 16
            or not isinstance(action['evaluate_inputs'], list) or len(action['evaluate_inputs']) > 16):
        raise ValueError('Invalid bounded workspace TOOL program action.')
    _finite(action, runtime)
    keys = set(); parameter = None; calls = []; edges = {}
    fields = {'literal': {'key', 'kind', 'value'}, 'parameter': {'key', 'kind'},
              'call': {'key', 'kind', 'tool', 'args'}, 'add': {'key', 'kind', 'args'}}
    for index, node in enumerate(action['nodes']):
        runtime.tick()
        if (not isinstance(node, dict) or not isinstance(node.get('kind'), str) or node['kind'] not in fields
                or set(node) != fields[node['kind']] or node.get('key') != 'v' + str(index)):
            raise ValueError('Invalid workspace program node fields or order.')
        kind, key = node['kind'], node['key']
        if kind == 'parameter':
            if parameter is not None or index != 0: raise ValueError('Workspace program requires one first parameter node.')
            parameter = key
        elif kind == 'literal':
            if type(node['value']) not in (bool, int, float, str, list):
                raise ValueError('Workspace literal nodes require a supported scalar, string or list.')
        else:
            args = node['args']
            if (not isinstance(args, list) or not 1 <= len(args) <= 16
                    or any(not isinstance(arg, str) or arg not in keys for arg in args)):
                raise ValueError('Workspace program references must name prior nodes.')
            if kind == 'add' and len(args) != 2: raise ValueError('Explicit workspace addition requires two operands.')
            if kind == 'call': calls.append(node)
        edges[key] = node.get('args', [])
        keys.add(key)
    if not calls or action['output'] != action['nodes'][-1]['key']:
        raise ValueError('Workspace program must return its last authenticated TOOL result.')
    live = set(); pending = [action['output']]
    while pending:
        key = pending.pop()
        if key not in live: live.add(key); pending.extend(edges[key])
    if live != keys: raise ValueError('Workspace program has unused declared nodes.')
    if (bool(parameter) != action['reusable'] or bool(parameter) != ('parameter' in action)
            or parameter is not None and action['parameter'] != parameter
            or action['teach'] and not action['reusable']):
        raise ValueError('Workspace reusable parameter or teaching shape differs.')
    arity = 1 if parameter else 0
    for case in action['checks']:
        if (not isinstance(case, dict) or set(case) != {'args', 'expected'}
                or not isinstance(case['args'], list) or len(case['args']) != arity):
            raise ValueError('Workspace program check must supply exact bounded positional arguments.')
    for args in action['evaluate_inputs']:
        if not isinstance(args, list) or len(args) != arity:
            raise ValueError('Workspace program evaluation has incompatible argument arity.')
    if not parameter and (action['checks'] or action['evaluate_inputs']):
        raise ValueError('A literal workspace DAG does not accept parameter cases.')
    if parameter and not action['checks']:
        raise ValueError('Reusable workspace programs require supplied finite verification checks.')
    return parameter, calls


def _resolve(agent, calls, runtime):
    from xaip import python_tools
    agent.k.store.verify_integrity()
    records, names, direct = {}, {}, {}
    for node in calls:
        runtime.tick()
        pin = node['tool']
        if (not isinstance(pin, dict) or set(pin) != {'id', 'name', 'version', 'source_sha256', 'type_sig'}
                or not isinstance(pin.get('name'), str) or not ps.function_name(pin['name'])
                or not isinstance(pin.get('id'), str) or not pin['id'].startswith('TOOL|')
                or type(pin.get('version')) is not int or pin['version'] < 1
                or not isinstance(pin.get('source_sha256'), str) or len(pin['source_sha256']) != 64
                or any(c not in '0123456789abcdef' for c in pin['source_sha256'])
                or not python_tools.valid_type_sig(pin.get('type_sig'))):
            raise ValueError('Invalid pinned workspace TOOL identity.')
        record = python_tools.resolve_tool(agent, pin['name'])
        if record is None or composition.binding(record) != pin:
            raise ValueError('Missing, changed or tampered workspace TOOL dependency.')
        graph = composition.resolve_graph(agent, record)
        for key, item in graph.items():
            runtime.tick()
            name = item['content']['name']
            if key in records and records[key] != item or name in names and names[name] != key:
                raise ValueError('Conflicting workspace TOOL dependency graph.')
            records[key] = copy.deepcopy(item); names[name] = key
            if len(records) > 24: raise ValueError('Workspace TOOL graph exceeds twenty-four authenticated dependencies.')
        direct[pin['name']] = copy.deepcopy(pin)
    return records, direct


def _types(action, parameter, calls):
    tags = {}; input_tag = None
    if any(node['tool']['type_sig']['arity'] != len(node['args']) for node in calls):
        raise ValueError('Workspace TOOL call arity mismatch.')
    if parameter:
        required = [node['tool']['type_sig']['inputs'][index]
                    for node in calls for index, key in enumerate(node['args']) if key == parameter]
        if any(parameter in node.get('args', []) for node in action['nodes'] if node['kind'] == 'add'):
            required.append('number')
        if not required: raise ValueError('Workspace parameter has no typed consuming operation.')
        input_tag = next((tag for tag in required if tag != 'any'), 'any')
        for tag in required:
            if composition.compatible(tag, input_tag): input_tag = tag
            elif not composition.compatible(input_tag, tag): raise ValueError('Conflicting workspace parameter type requirements.')
    for node in action['nodes']:
        kind, key = node['kind'], node['key']
        if kind == 'literal': tags[key] = _tag(node['value'])
        elif kind == 'parameter': tags[key] = input_tag
        elif kind == 'add':
            left, right = [tags[arg] for arg in node['args']]
            if left not in ('int', 'float', 'number') or right not in ('int', 'float', 'number'):
                raise ValueError('Workspace numeric addition cannot consume nonnumeric or Boolean values.')
            tags[key] = 'int' if left == right == 'int' else 'float' if 'float' in (left, right) else 'number'
        else:
            signature = node['tool']['type_sig']
            if signature['arity'] != len(node['args']): raise ValueError('Workspace TOOL call arity mismatch.')
            if any(not composition.compatible(tags[arg], required) for arg, required in zip(node['args'], signature['inputs'])):
                raise ValueError('Workspace TOOL call type mismatch.')
            tags[key] = signature['output']
    output_tag = tags[action['output']]
    for case in action['checks']:
        if parameter and not ps.tool_value_matches(case['args'][0], input_tag): raise ValueError('Workspace check input type mismatch.')
        if not ps.tool_value_matches(case['expected'], output_tag): raise ValueError('Workspace check output type mismatch.')
    for args in action['evaluate_inputs']:
        if parameter and not ps.tool_value_matches(args[0], input_tag): raise ValueError('Workspace independent input type mismatch.')
    return input_tag, output_tag


def _source(action, parameter, records, direct):
    occupied = {item['content']['name'] for item in records.values()}
    stem = 'projectx_workspace_program_' + hashlib.sha256(json.dumps(action['nodes'], sort_keys=True).encode()).hexdigest()[:12]
    name = stem
    while name in occupied: name += '_local'
    variable = 'projectx_workspace_value'
    while any(variable + str(i) in occupied for i in range(16)): variable += '_local'
    param = 'projectx_workspace_input'
    while param in occupied: param += '_local'
    # The existing TOOL graph proof requires one fixed public parameter. A
    # literal DAG receives an inert None sentinel, never owner input authority.
    params = [param]
    variables = {node['key']: variable + str(index) for index, node in enumerate(action['nodes'])}
    lines = ['def ' + name + '(' + ', '.join(params) + '):']
    for node in action['nodes']:
        kind = node['kind']
        if kind == 'parameter': expression = param
        elif kind == 'literal': expression = repr(node['value'])
        elif kind == 'add': expression = ' + '.join(variables[key] for key in node['args'])
        else: expression = node['tool']['name'] + '(' + ', '.join(variables[key] for key in node['args']) + ')'
        lines.append('    ' + variables[node['key']] + ' = ' + expression)
    trace = ', '.join("{'key': " + repr(node['key']) + ", 'value': " + variables[node['key']] + '}' for node in action['nodes'])
    lines.append("    return {'result': " + variables[action['output']] + ", 'trace': [" + trace + ']}')
    sources = {item['content']['name']: item['content']['source'] for item in records.values()}
    bindings = composition.source_bindings(records); bindings[name] = sorted(direct)
    return '\n'.join(lines) + '\n', name, params, sources, bindings


def execute_workspace_program(agent, action, *, max_candidates=24, max_steps=100000, timeout_seconds=1.5, learning_enabled=False):
    """Execute one declared DAG, checking finite examples without durable promotion."""
    exhaustion = _limits(max_candidates, max_steps, timeout_seconds)
    if type(learning_enabled) is not bool: raise ValueError('learning_enabled must be Boolean.')
    result = {'status': 'budget_exhausted' if exhaustion else 'verification_failed', 'verified': False,
              'result': None, 'trace': [], 'dependencies': [], 'source': None, 'params': [],
              'program_name': None, 'dependency_sources': {}, 'dependency_bindings': {}, 'checks': [],
              'input_arity': None, 'program_args': None,
              'check_results': [], 'checks_verified': 0, 'evaluations': [], 'tool_id': None, 'promoted': False,
              'transient': True, 'exhaustion': exhaustion,
              'verification_scope': 'declared graph, supplied finite checks and execution of requested independent inputs',
              'resources': {'guest_steps': 0, 'candidates': 0, 'elapsed_seconds': 0.0}}
    if exhaustion: return result
    budget = HardBudget(max_steps, max_candidates, timeout_seconds)
    proposed = SearchBudget(max_candidates=max_candidates, max_steps=max_steps, timeout_seconds=timeout_seconds)
    with search_scope(proposed):
        try:
            runtime = ps._Budget(budget)
            parameter, calls = _action_shape(action, runtime)
            action = copy.deepcopy(action)
            records, direct = _resolve(agent, calls, runtime)
            input_tag, output_tag = _types(action, parameter, calls)
            source, name, params, sources, bindings = _source(action, parameter, records, direct)
            graph, _ = ps.python_tool_graph(source, name, sources, params, dependency_bindings=bindings)
            runtime.tick(sum(1 for _ in ast.walk(graph)))
            result.update(source=source, params=params, program_name=name, dependency_sources=sources,
                          dependency_bindings=bindings, checks=copy.deepcopy(action['checks']),
                          input_arity=1 if parameter else 0, program_args=None if parameter else [None],
                          dependencies=[composition.binding(records[key]) for key in sorted(records)])
            signatures = composition.runtime_metadata(records)
            signatures[name] = (params, [input_tag] if parameter else ['none'], 'dict')
            reserve_candidate(); budget.candidate_evaluations += 1
            def run(cases):
                guest_cases = cases if parameter else [dict(case, args=[None]) for case in cases]
                values = ps.run_python_tool_graph(source, name, guest_cases, sources, params=params,
                                                  type_signatures=signatures, synthesis=budget, dependency_bindings=bindings)
                for value in values:
                    if not isinstance(value, dict) or set(value) != {'result', 'trace'} or not ps.tool_value_matches(value['result'], output_tag):
                        raise ValueError('Workspace guest program returned an invalid typed trace.')
                return values
            if action['checks']:
                observed = run(action['checks'])
                for case, value in zip(action['checks'], observed):
                    passed = ps.values_equal(value['result'], case['expected'])
                    result['check_results'].append(dict(copy.deepcopy(case), result=value['result'], passed=passed, trace=value['trace']))
                    result['checks_verified'] += int(passed)
                if result['checks_verified'] != len(action['checks']):
                    result['error'] = 'The declared workspace program failed a supplied finite check.'
                    return result
                result.update(result=observed[-1]['result'], trace=observed[-1]['trace'])
            evaluations = action['evaluate_inputs'] if parameter else [[]]
            if evaluations:
                observed = run([{'args': args, 'expected': None} for args in evaluations])
                for args, value in zip(evaluations, observed):
                    result['evaluations'].append({'args': copy.deepcopy(args), 'result': value['result'],
                                                  'trace': value['trace'], 'expected_supplied': False})
                result.update(result=observed[-1]['result'], trace=observed[-1]['trace'])
            budget.charge()
            result.update(status='verified', verified=True)
        except RuntimeError as error:
            active = current_budget()
            if active is not None and active.exhausted:
                budget.exhausted, budget.exhaustion = True, active.exhaustion
            result.update(status='budget_exhausted' if budget.exhausted else 'verification_failed',
                          verified=False, result=None, error=str(error), exhaustion=budget.exhaustion)
        finally:
            result['resources'] = {'guest_steps': budget.steps, 'candidates': budget.candidate_evaluations,
                                   'elapsed_seconds': time.perf_counter() - budget.started}
    _check_json(result)
    return result
