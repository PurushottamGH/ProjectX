"""Finite typed procedural search over authenticated source-only TOOL records."""
import ast
import copy
import heapq
import math
import time

from xaip.kernel.kernel import _check_json, sha
from . import python_sandbox as ps
from .learning_synthesis import HardBudget, _example_arguments


def binding(record):
    content = record['content']
    return {'id': record['id'], 'name': content['name'], 'version': record['version'],
            'source_sha256': sha(content['source']), 'type_sig': copy.deepcopy(content['type_sig'])}


def compatible(observed, expected):
    if observed == expected or expected == 'any':
        return True
    if expected == 'number':
        return observed in ('int', 'float', 'number')
    return expected == 'container' and observed in ('list', 'dict', 'tuple', 'set', 'container')


def validate_shape(content):
    """Validate direct typed call syntax without resolving or executing memory."""
    from xaip.python_tools import valid_type_sig, infer_tool_type_sig
    dependencies = content.get('dependencies')
    if (not isinstance(dependencies, list) or not 1 <= len(dependencies) <= 64
            or content.get('composition_schema') != 'projectx-tool-composition-v1'
            or not valid_type_sig(content.get('type_sig'))):
        raise ValueError('invalid composition metadata')
    table = {}
    for item in dependencies:
        if (not isinstance(item, dict) or set(item) != {'id', 'name', 'version', 'source_sha256', 'type_sig'}
                or not ps.function_name(item['name']) or item['name'] == content['name']
                or not isinstance(item['id'], str) or not item['id'].startswith('TOOL|')
                or type(item['version']) is not int or item['version'] < 1
                or not isinstance(item['source_sha256'], str) or len(item['source_sha256']) != 64
                or any(char not in '0123456789abcdef' for char in item['source_sha256'])
                or not valid_type_sig(item['type_sig']) or item['name'] in table):
            raise ValueError('invalid composition dependency identity')
        table[item['name']] = item
    if len({item['id'] for item in dependencies}) != len(dependencies):
        raise ValueError('colliding composition dependency identities')
    tree, params = ps.python_tool_definition(content['source'], content['name'], content['params'])
    body = tree.body[0].body
    if len(body) != 1 or not isinstance(body[0], ast.Return):
        raise ValueError('composition requires a typed return expression')
    inputs = dict(zip(params, content['type_sig']['inputs']))
    used = set()
    def infer(node, depth=0):
        if depth > 4:
            raise ValueError('composition expression exceeds depth four')
        if isinstance(node, ast.Name) and node.id in inputs:
            return inputs[node.id]
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or node.func.id not in table:
            raise ValueError('composition requires bound primitive calls and parameters')
        item = table[node.func.id]
        used.add(node.func.id)
        signature = item['type_sig']
        if node.keywords or len(node.args) != signature['arity']:
            raise ValueError('composition dependency arity mismatch')
        if any(not compatible(infer(arg, depth + 1), expected)
               for arg, expected in zip(node.args, signature['inputs'])):
            raise ValueError('composition dependency type mismatch')
        return signature['output']
    if not compatible(infer(body[0].value), content['type_sig']['output']) or used != set(table):
        raise ValueError('composition output or dependency evidence mismatch')
    if content['type_sig'] != infer_tool_type_sig(content['examples'], params):
        raise ValueError('composition type signature differs from finite examples')


def resolve_graph(agent, record):
    """Resolve every version/hash edge against authenticated current memory."""
    from xaip.python_tools import _resolve_tool_envelope
    records, names, active = {}, {}, set()
    def visit(current):
        key, content = current['id'], current['content']
        if key in active:
            raise ValueError('cyclic tool dependencies')
        if key in records:
            return
        if len(records) + len(active) >= 64:
            raise ValueError('tool dependency graph exceeds bounds')
        if content['name'] in names and names[content['name']] != key:
            raise ValueError('tool dependency name collision')
        names[content['name']] = key
        active.add(key)
        if 'dependencies' in content:
            validate_shape(content)
        for expected in content.get('dependencies', []):
            resolved = _resolve_tool_envelope(agent, expected['name'])
            if resolved is None or binding(resolved) != expected:
                raise ValueError('missing, changed or tampered tool dependency')
            visit(resolved)
        active.remove(key)
        records[key] = current
    visit(record)
    dependencies = {item['content']['name']: item['content']['source']
                    for key, item in records.items() if key != record['id']}
    if 'dependencies' in record['content']:
        ps.python_tool_graph(record['content']['source'], record['content']['name'],
                             dependencies, record['content']['params'],
                             dependency_bindings=source_bindings(records))
    return records


def runtime_metadata(records):
    return {record['content']['name']: (record['content']['params'],
            record['content']['type_sig']['inputs'], record['content']['type_sig']['output'])
            for record in records.values()}


def source_bindings(records):
    """Retain each source's declared calls separately from its builtin names."""
    return {record['content']['name']: [item['name'] for item in
            record['content'].get('dependencies', [])] for record in records.values()}


def validate_bundle(bundle):
    """Recheck an inert detached source graph; guest code sees no resolver."""
    from xaip.python_tools import valid_tool_record
    _check_json(bundle)
    if (not isinstance(bundle, dict) or set(bundle) != {'root_id', 'records'}
            or not isinstance(bundle['records'], dict) or not 1 <= len(bundle['records']) <= 64
            or bundle['root_id'] not in bundle['records']):
        raise ValueError('invalid bound tool bundle')
    records = bundle['records']
    for key, record in records.items():
        if (not isinstance(record, dict) or record.get('id') != key
                or not valid_tool_record(record, record.get('content', {}).get('name'))):
            raise ValueError('invalid bound tool record')
        for expected in record['content'].get('dependencies', []):
            target = records.get(expected['id'])
            if target is None or binding(target) != expected:
                raise ValueError('bound tool dependency changed')
    root = records[bundle['root_id']]
    sources = {record['content']['name']: record['content']['source']
               for key, record in records.items() if key != root['id']}
    if len(sources) != len(records) - 1:
        raise ValueError('bound tool name collision')
    ps.python_tool_graph(root['content']['source'], root['content']['name'], sources, root['content']['params'],
                         dependency_bindings=source_bindings(records))
    return root, sources, runtime_metadata(records)


def execute_bundle(bundle, args):
    root, sources, types = validate_bundle(bundle)
    return ps.run_python_tool_graph(root['content']['source'], root['content']['name'],
        [{'args': args, 'expected': None}], sources, params=root['content']['params'],
        type_signatures=types, synthesis=HardBudget(timeout_seconds=5.0),
        dependency_bindings=source_bindings(bundle['records']))[0]


def execute(agent, record, args=None, kwargs=None, *, max_steps=100000, timeout_seconds=5.0):
    records = resolve_graph(agent, record)
    budget = HardBudget(max_steps, timeout_seconds=timeout_seconds)
    budget.charge()
    sources = {item['content']['name']: item['content']['source']
               for key, item in records.items() if key != record['id']}
    content = record['content']
    return ps.run_python_tool_graph(content['source'], content['name'],
            [{'args': [] if args is None else args, 'kwargs': {} if kwargs is None else kwargs, 'expected': None}],
            sources, params=content['params'], type_signatures=runtime_metadata(records), synthesis=budget,
            dependency_bindings=source_bindings(records))[0]


def composition_examples(examples, param_names=None):
    """Validate bounded distinct inputs and derive independent finite partitions."""
    from xaip.python_tools import validate_tool_examples, infer_tool_type_sig
    params = validate_tool_examples(examples, param_names)
    if len(params) > 16:
        raise ValueError('composition parameters exceed the typed arity ceiling')
    try:
        ps._Budget().value(examples)
    except (RuntimeError, RecursionError) as error:
        raise ValueError('composition inputs exceed the inert value bounds') from error
    if not 2 <= len(examples) <= 16 or len({ps._observation_key(_example_arguments(c, params)) for c in examples}) != len(examples):
        raise ValueError('composition requires two to sixteen distinct finite inputs')
    signature = infer_tool_type_sig(examples, params)
    for case in examples:
        if (any(not ps.tool_value_matches(value, tag) for value, tag in
                zip(_example_arguments(case, params), signature['inputs']))
                or not ps.tool_value_matches(case['expected'], signature['output'])):
            raise ValueError('composition examples have inconsistent types')
    split = (len(examples) + 1) // 2
    teaching, unseen = examples[:split], examples[split:]
    return params, signature, teaching, unseen


def _argument_frontier(choices, limit=128):
    """Visit a bounded diagonal of the Cartesian product, avoiding left bias."""
    if not choices or any(not choice for choice in choices):
        return
    start = (0,) * len(choices)
    pending, seen = [(0, start)], {start}
    for _ in range(limit):
        if not pending:
            break
        _, indices = heapq.heappop(pending)
        yield tuple(choice[index] for choice, index in zip(choices, indices))
        for slot in range(len(indices)):
            following = list(indices)
            following[slot] += 1
            following = tuple(following)
            if following[slot] < len(choices[slot]) and following not in seen:
                seen.add(following)
                heapq.heappush(pending, (sum(following), following))


def _structural_proposals(primitives, params, signature, ranking, budget):
    """Build typed syntax before execution so shallow failures cannot starve hops.

    No outputs or example values select proposals. A finite per-type beam uses
    only primitive contracts and supplied learned preferences. Every accepted
    program still runs against both finite partitions in the shared budget.
    """
    roots = [{'expression': param, 'tag': tag, 'nodes': 0, 'depth': 0,
              'ids': frozenset(), 'inputs': frozenset({i}), 'score': 0.0}
             for i, (param, tag) in enumerate(zip(params, signature['inputs']))]
    pool, complete, seen = list(roots), [], set()
    owner = getattr(ranking, '__self__', ranking)
    batch_score = getattr(owner, 'score_batch', None)
    for depth in range(1, 5):
        proposals = []
        for primitive in primitives:
            content, sig = primitive['content'], primitive['content']['type_sig']
            choices = [[item for item in pool if compatible(item['tag'], expected)] for expected in sig['inputs']]
            for arguments in _argument_frontier(choices):
                budget.charge(steps=1)
                nodes = 1 + sum(item['nodes'] for item in arguments)
                if max(item['depth'] for item in arguments) + 1 != depth or nodes > 7:
                    continue
                expression = content['name'] + '(' + ', '.join(item['expression'] for item in arguments) + ')'
                if expression in seen:
                    continue
                seen.add(expression)
                ids = frozenset({primitive['id']}).union(*(item['ids'] for item in arguments))
                inputs = frozenset().union(*(item['inputs'] for item in arguments))
                outer = sha(primitive['id'])[:16]
                features = {'depth': float(depth), 'calls': float(nodes), 'arity': float(sig['arity']),
                            'dependency_count': float(len(ids)),
                            'output_match': float(compatible(sig['output'], signature['output'])),
                            'input_coverage': len(inputs) / len(params),
                            'uses_all_inputs': float(len(inputs) == len(params)),
                            'fork': float(sum(item['nodes'] > 0 for item in arguments) > 1),
                            'outer|' + outer: 1.0, 'output|' + sig['output']: 1.0,
                            'task_output|' + signature['output']: 1.0}
                for identity in ids:
                    features['primitive|' + sha(identity)[:16]] = 1.0
                for slot, argument in enumerate(arguments):
                    features['argument_depth|' + str(slot)] = float(argument['depth'])
                    features['edge|' + outer + '|' + str(slot) + '|' + argument['tag']] = 1.0
                for tag in signature['inputs']:
                    features['input|' + tag] = features.get('input|' + tag, 0.0) + 1.0
                budget.charge(steps=1, units=len(expression))
                proposals.append({'expression': expression, 'tag': sig['output'], 'nodes': nodes,
                                  'depth': depth, 'ids': ids, 'inputs': inputs, 'features': features})
                if len(proposals) >= 2048:
                    break
            if len(proposals) >= 2048:
                break
        if not proposals:
            break
        if callable(batch_score):
            scores = batch_score([dict(item['features']) for item in proposals])
            if not isinstance(scores, (list, tuple)) or len(scores) != len(proposals):
                raise ValueError('composition ranker batch shape mismatch')
        else:
            scores = [0.0 if ranking is None else ranking(dict(item['features'])) for item in proposals]
        budget.charge(steps=len(proposals))
        for candidate, score in zip(proposals, scores):
            if type(score) not in (int, float) or not math.isfinite(score):
                raise ValueError('composition ranker must return a finite scalar')
            candidate['score'] = float(score)
        proposals.sort(key=lambda item: (-item['score'], item['nodes'], item['expression']))
        complete.extend(item for item in proposals if compatible(item['tag'], signature['output']))
        # Keep roots and a fair per-output beam across every visited depth.
        counts, retained = {}, []
        for item in proposals:
            count = counts.get(item['tag'], 0)
            if count < 24:
                retained.append(item)
                counts[item['tag']] = count + 1
        pool = roots + retained + [item for item in pool if item['depth'] > 0][:96]
        pool.sort(key=lambda item: (item['nodes'], -item['score'], item['expression']))
    # A learned score breaks ties inside a bounded complexity frontier. It
    # cannot extrapolate a preference for two hops into starving every short
    # program behind depth-four expressions. Covering supplied parameters gives
    # independent fork branches a fair hearing before repeated-input variants.
    return sorted(complete, key=lambda item: (-item['features']['input_coverage'],
                  item['nodes'], -item['score'], item['expression']))


def compose(agent, name, examples, param_names=None, *, max_candidates=64,
            max_steps=100000, timeout_seconds=5.0, ranking=None, promote=True):
    from xaip.python_tools import normalize_tool_name, known_tools
    if type(max_candidates) is not int or not 1 <= max_candidates <= 64:
        raise ValueError('composition max_candidates must be from one to 64')
    if type(promote) is not bool or ranking is not None and not callable(ranking):
        raise ValueError('invalid composition promotion or ranking option')
    budget = HardBudget(max_steps, max_candidates, timeout_seconds)
    name = normalize_tool_name(name)
    params, signature, teaching, unseen = composition_examples(examples, param_names)
    agent.k.store.verify_integrity()
    diagnostics = {'status': 'no_solution', 'name': name, 'params': params, 'source': None,
                   'dependencies': [], 'tool_id': None, 'candidates_tested': 0, 'candidates_tried': 0,
                   'teaching_verified': 0, 'unseen_verified': 0, 'examples_verified': 0,
                   'candidate_trace': [], 'exhaustion': None,
                   'verification_scope': 'finite_teaching_and_unseen_inputs'}
    def finish(status):
        diagnostics.update(status=status, interpreter_steps=budget.steps,
                           elapsed_seconds=time.perf_counter() - budget.started,
                           candidates_tested=budget.candidate_evaluations,
                           candidates_tried=budget.candidate_evaluations,
                           exhaustion=budget.exhaustion)
        _check_json(diagnostics)
        return copy.deepcopy(diagnostics)
    try:
        budget.charge()
        primitives = [record for record in known_tools(agent) if record['content']['name'] != name]
        all_records = {}
        # Recheck stored finite verification and pure syntax before candidate use.
        for record in primitives:
            budget.charge()
            try:
                graph = resolve_graph(agent, record)
                sources = {item['content']['name']: item['content']['source']
                           for key, item in graph.items() if key != record['id']}
                actual = ps.run_python_tool_graph(record['content']['source'], record['content']['name'],
                    record['content']['examples'], sources, params=record['content']['params'],
                    type_signatures=runtime_metadata(graph), synthesis=budget,
                    dependency_bindings=source_bindings(graph))
                if not all(ps.values_equal(value, case['expected']) for value, case in zip(actual, record['content']['examples'])):
                    continue
            except Exception:
                if budget.exhausted:
                    raise
                continue
            all_records[record['id']] = record
        primitives = [all_records[key] for key in sorted(all_records)]
        proposals = _structural_proposals(primitives, params, signature, ranking, budget)
        diagnostics['structural_proposals'] = len(proposals)
        for candidate in proposals:
            if budget.candidate_evaluations >= max_candidates:
                budget.exhausted, budget.exhaustion = True, 'candidates'
                return finish('budget_exhausted')
            try:
                ps.reserve_candidate()
            except RuntimeError:
                # Synchronize local diagnostics with the enclosing request's
                # exhausted allowance before the outer finite-search handler.
                budget.charge()
                raise
            budget.candidate_evaluations += 1
            budget.charge(steps=1)
            direct = [all_records[key] for key in sorted(candidate['ids'])]
            references = [binding(record) for record in direct]
            source = 'def ' + name + '(' + ', '.join(params) + '):\n    return ' + candidate['expression'] + '\n'
            trace = {'index': budget.candidate_evaluations, 'source': source, 'source_sha256': sha(source),
                     'dependencies': copy.deepcopy(references), 'features': dict(candidate['features']),
                     'status': 'not_executed', 'teaching_verified': None, 'unseen_verified': None}
            diagnostics['candidate_trace'].append(trace)
            graph = {}
            for record in direct:
                graph.update(resolve_graph(agent, record))
            sources = {item['content']['name']: item['content']['source'] for item in graph.values()}
            types = runtime_metadata(graph)
            types[name] = (params, signature['inputs'], candidate['tag'])
            calls = source_bindings(graph)
            calls[name] = [item['name'] for item in references]
            try:
                actual = ps.run_python_tool_graph(source, name, teaching, sources,
                    params=params, type_signatures=types, synthesis=budget, dependency_bindings=calls)
            except Exception:
                trace['status'] = 'budget_exhausted' if budget.exhausted else 'execution_failed'
                if budget.exhausted:
                    raise
                continue
            candidate['vector'] = tuple(ps._observation_key(value) for value in actual)
            trace['teaching_verified'] = sum(ps.values_equal(value, case['expected']) for value, case in zip(actual, teaching))
            trace['status'] = 'teaching_failed'
            if (compatible(candidate['tag'], signature['output'])
                    and all(ps.values_equal(value, case['expected']) for value, case in zip(actual, teaching))):
                diagnostics.update(source=source, dependencies=references, teaching_verified=len(teaching))
                try:
                    checked = ps.run_python_tool_graph(source, name, unseen, sources,
                        params=params, type_signatures=types, synthesis=budget, dependency_bindings=calls)
                except Exception:
                    trace['status'] = 'budget_exhausted' if budget.exhausted else 'unseen_execution_failed'
                    if budget.exhausted:
                        raise RuntimeError('unseen verification exhausted the shared budget')
                    return finish('verification_failed')
                diagnostics['unseen_verified'] = sum(ps.values_equal(value, case['expected']) for value, case in zip(checked, unseen))
                trace['unseen_verified'] = diagnostics['unseen_verified']
                if diagnostics['unseen_verified'] != len(unseen):
                    trace['status'] = 'unseen_failed'
                    return finish('verification_failed')
                diagnostics['examples_verified'] = len(examples)
                content = {'name': name, 'params': params, 'source': source, 'examples': copy.deepcopy(examples),
                           'type_sig': signature, 'dependencies': references,
                           'composition_schema': 'projectx-tool-composition-v1'}
                validate_shape(content)
                if promote and agent.k.config['learning_enabled']:
                    diagnostics['tool_id'] = agent.learner.promote_composed_tool(name, content, diagnostics, budget)
                trace['status'] = 'verified'
                return finish('verified')
        return finish('no_solution')
    except RuntimeError:
        if not budget.exhausted:
            raise
        return finish('budget_exhausted')
