"""Finite intermediate contracts measured by checked-runtime interventions.

The tracer is a private runtime budget, not a process tracing hook. Candidate
outputs are evidence hypotheses until both the intervention and a synthesized
helper pass the complete caller examples. No function here writes files.
"""
import ast
import copy
import hashlib
import math
import types
from fractions import Fraction
from itertools import product

from xaip.kernel.kernel import _check_json, canon
from .search_budget import reserve_candidate
from .python_sandbox import (
    _Budget, _SynthesisBudget, _execution_namespace, call_python_case,
    _matches_tests, _module_pure_helpers, _module_signature,
    _pipeline_replace_body, _pipeline_synthesized_source, _pipeline_target_pure,
    safe_python_ast, synthesize_module_function, values_equal, SynthesisError,
)

MAX_EVENTS = 128
MAX_CALLS = 4
MAX_COMBINATIONS = 32
MAX_SUBVALUES = 32


def _digest(source):
    return hashlib.sha256(source.encode('utf-8')).hexdigest()


class _TraceBudget(_Budget):
    def __init__(self, synthesis, replacements=None):
        super().__init__(synthesis)
        self.owners = {}
        self.events = []
        self.stack = []
        self.occurrences = {}
        self.case_index = 0
        self.trace_units = 0
        self.replacements = {} if replacements is None else replacements
        self.used = set()

    def snapshot(self, value):
        self.value(value)
        self.trace_units += len(canon(value))
        if self.trace_units > 10000:
            raise RuntimeError('dataflow trace exceeds value bounds')
        _check_json(value)
        return copy.deepcopy(value)

    def invoke(self, fn, /, *args, **kwargs):
        owner = self.owners.get(id(fn)) if type(fn) is types.FunctionType else None
        if owner is None:
            return super().invoke(fn, *args, **kwargs)
        if len(self.events) >= MAX_EVENTS or len(self.stack) >= 32:
            raise RuntimeError('dataflow trace exceeds call bounds')
        module, name = owner
        occurrence_key = (self.case_index, module, name)
        occurrence = self.occurrences.get(occurrence_key, 0)
        self.occurrences[occurrence_key] = occurrence + 1
        event = {'case_index': self.case_index, 'module': module, 'function': name,
                 'occurrence': occurrence, 'depth': len(self.stack),
                 'caller_module': self.stack[-1][0] if self.stack else None,
                 'caller_function': self.stack[-1][1] if self.stack else None,
                 'args': self.snapshot(list(args)), 'kwargs': self.snapshot(kwargs)}
        self.events.append(event)
        key = (self.case_index, module, name, occurrence)
        self.stack.append(owner)
        try:
            if key in self.replacements:
                self.used.add(key)
                actual = self.snapshot(self.replacements[key])
            else:
                actual = super().invoke(fn, *args, **kwargs)
            event['observed'] = self.snapshot(actual)
            return actual
        except Exception as exc:
            event['exception_type'] = type(exc).__name__
            raise
        finally:
            self.stack.pop()


def _trace(tree, function, tests, synthesis, replacements=None):
    budget = _TraceBudget(synthesis, replacements)
    cache = {}
    namespace = _execution_namespace(tree, budget, cache)
    for module, owner_tree, owner_namespace in [(None, tree, namespace)] + [
            (module, tree._xaip_modules[module]['tree'], ns) for module, ns in sorted(cache.items())]:
        for definition in owner_tree.body:
            if isinstance(definition, ast.FunctionDef):
                fn = owner_namespace.get(definition.name)
                if type(fn) is types.FunctionType and fn.__globals__ is owner_namespace:
                    budget.owners[id(fn)] = (module, definition.name)
    outputs = []
    for index, case in enumerate(tests):
        budget.case_index = index
        budget.value(case)
        try:
            value = call_python_case(namespace, budget, function, case)
            outputs.append({'actual': budget.snapshot(value)})
        except (ValueError, TypeError, RuntimeError, ArithmeticError, KeyError, IndexError) as exc:
            if synthesis.exhausted:
                raise
            outputs.append({'exception_type': type(exc).__name__})
    return budget.events, outputs, budget.used


def _graph(events):
    fields = ('case_index', 'module', 'function', 'occurrence', 'depth',
              'caller_module', 'caller_function')
    return [{key: event[key] for key in fields} for event in events]


def _numeric(value):
    return type(value) in (int, float) and math.isfinite(value)


def _subvalues(expected, observed):
    """Only bounded, typed subvalues; paths describe evidence, not code slots."""
    result, seen, pending = [], set(), [(expected, [])]
    inspected = 0
    while pending and inspected < MAX_SUBVALUES:
        value, path = pending.pop(0)
        inspected += 1
        if observed is None or type(value) is type(observed) or _numeric(value) and _numeric(observed):
            key = canon(value)
            if key not in seen:
                result.append((value, path))
                seen.add(key)
        if type(value) is dict:
            pending.extend((value[key], path + [key]) for key in sorted(value))
        elif type(value) is list:
            pending.extend((item, path + [index]) for index, item in enumerate(value[:MAX_SUBVALUES]))
        pending = pending[:MAX_SUBVALUES]
    return result


def _number(value):
    if value.denominator == 1:
        return value.numerator
    number = float(value)
    if not math.isfinite(number):
        raise ValueError('unbounded dataflow numeric hypothesis')
    return number


def _abduce(tree, function, tests, events, target, synthesis, counter, max_candidates):
    constraints, attempts = [], 0
    for index, case in enumerate(tests):
        calls = [e for e in events if e['case_index'] == index and (e['module'], e['function']) == target]
        if not calls:
            continue
        if len(calls) > MAX_CALLS:
            return None
        options = []
        for event in calls:
            choices = _subvalues(case['expected'], event.get('observed'))
            if 'observed' in event and all(not values_equal(event['observed'], value) for value, _ in choices):
                choices.append((event['observed'], None))
            options.append(choices)
        if not all(options) or math.prod(map(len, options)) > MAX_COMBINATIONS:
            return None

        def probe(values):
            nonlocal attempts
            if counter[0] >= max_candidates or synthesis.exhausted:
                raise RuntimeError('dataflow candidate budget exhausted')
            reserve_candidate()
            counter[0] += 1
            attempts += 1
            replacements = {(index, *target, event['occurrence']): value
                            for event, value in zip(calls, values)}
            trace, outputs, used = _trace(tree, function, [case], synthesis,
                {(0, *target, occurrence): value for (_, _, _, occurrence), value in replacements.items()})
            expected_keys = {(0, *target, event['occurrence']) for event in calls}
            if used != expected_keys:
                return None
            # Changed control flow must not alter which intermediate calls the
            # constraint applies to, their ordering, or their private inputs.
            actual_calls = [e for e in trace if (e['module'], e['function']) == target]
            if len(actual_calls) != len(calls) or any(not values_equal(a[field], b[field])
                    for a, b in zip(actual_calls, calls) for field in ('args', 'kwargs')):
                return None
            return outputs[0].get('actual') if 'actual' in outputs[0] else None

        solutions = []
        for combination in product(*options):
            actual = probe([value for value, _ in combination])
            if values_equal(actual, case['expected']):
                solutions.append((combination, 'expected_subvalue'))
                if len(solutions) > 1:
                    return None  # The intermediate contract is not identifiable.
        if not solutions and len(calls) == 1 and _numeric(calls[0].get('observed')) and _numeric(case['expected']):
            measured = [probe([value]) for value in (0, 1, 2)]
            if all(_numeric(value) for value in measured):
                start, slope = Fraction(measured[0]), Fraction(measured[1]) - Fraction(measured[0])
                if slope and Fraction(measured[2]) - Fraction(measured[1]) == slope:
                    inferred = (Fraction(case['expected']) - start) / slope
                    if max(inferred.numerator.bit_length(), inferred.denominator.bit_length()) <= 64:
                        value = _number(inferred)
                        if values_equal(probe([value]), case['expected']):
                            solutions.append((((value, None),), 'scalar_intervention'))
        if len(solutions) != 1:
            return None
        combination, method = solutions[0]
        for event, (value, path) in zip(calls, combination):
            constraints.append({'case_index': index, 'occurrence': event['occurrence'],
                'args': copy.deepcopy(event['args']), 'kwargs': copy.deepcopy(event['kwargs']),
                'expected': copy.deepcopy(value), 'observed': copy.deepcopy(event.get('observed')),
                'expected_path': path, 'method': method, 'intervention_verified': True})
    # An identical finite input cannot imply two different helper outputs.
    seen = {}
    for constraint in constraints:
        key = canon([constraint['args'], constraint['kwargs']])
        if key in seen and not values_equal(seen[key], constraint['expected']):
            return None
        seen[key] = constraint['expected']
    return (constraints, attempts) if len(seen) >= 2 else None


def _affine(pairs):
    if not pairs or any(not _numeric(x) or not _numeric(y) for x, y in pairs):
        return None
    first = pairs[0]
    other = next((pair for pair in pairs if pair[0] != first[0]), None)
    if other is None:
        return None
    slope = (Fraction(other[1]) - Fraction(first[1])) / (Fraction(other[0]) - Fraction(first[0]))
    offset = Fraction(first[1]) - slope * Fraction(first[0])
    if any(max(v.numerator.bit_length(), v.denominator.bit_length()) > 32 for v in (slope, offset)):
        return None
    if any(slope * Fraction(x) + offset != Fraction(y) for x, y in pairs):
        return None
    return slope, offset


def _affine_sources(tree, name, cases):
    """Prioritize data-derived numeric maps; every body still needs execution."""
    original, params, examples = _module_signature(tree, name, cases, None)
    iterator = 'item'
    while iterator in params:
        iterator += 'value'

    def expression(base, fit):
        slope, offset = fit
        scale = str(slope.numerator) if slope.denominator == 1 else f'({slope.numerator} / {slope.denominator})'
        shift = str(offset.numerator) if offset.denominator == 1 else f'({offset.numerator} / {offset.denominator})'
        return f'({base} * {scale} + {shift})'

    for index, param in enumerate(params):
        if all(_numeric(case['expected']) for case in examples):
            fit = _affine([(case['args'][index], case['expected']) for case in examples])
            if fit:
                candidate = copy.deepcopy(original)
                candidate.body = [ast.Return(value=ast.parse(expression(param, fit), mode='eval').body)]
                yield ast.unparse(ast.fix_missing_locations(candidate)) + '\n'
        if not all(type(case['args'][index]) is list and type(case['expected']) is list
                   and len(case['args'][index]) == len(case['expected']) for case in examples):
            continue
        pairs = [(x, y) for case in examples for x, y in zip(case['args'][index], case['expected'])]
        if len(pairs) > 128:
            continue
        features = [(iterator, pairs)]
        if pairs and all(type(x) is dict for x, _ in pairs):
            keys = set.intersection(*(set(x) for x, _ in pairs))
            features = [(f'{iterator}[{key!r}]', [(x[key], y) for x, y in pairs]) for key in sorted(keys)[:16]]
        for base, points in features:
            fit = _affine(points)
            if fit:
                candidate = copy.deepcopy(original)
                value = f'[{expression(base, fit)} for {iterator} in {param}]'
                candidate.body = [ast.Return(value=ast.parse(value, mode='eval').body)]
                yield ast.unparse(ast.fix_missing_locations(candidate)) + '\n'


def _contracts_hold(source, resolver, helper_tests, synthesis):
    from xaip.directory_perception import infer_python_tests
    modules = [(source, helper_tests or {})] + [(value, {}) for _, value in sorted(resolver.items())]
    for module_source, extra in modules:
        cases = infer_python_tests(module_source)
        cases.update(extra)
        if cases:
            tree = safe_python_ast(module_source.lstrip('\ufeff'), module_resolver=resolver)
            if any(not _matches_tests(tree, name, tests, synthesis) for name, tests in sorted(cases.items())):
                return False
    return True


def synthesize_intermediate(source, function, tests, tree, resolver, concepts,
                           synthesis, counter, max_candidates, helper_tests=None):
    """Return one verified, undocumented leaf-helper repair or no proposal."""
    if not isinstance(resolver, dict) or '.' in function or len(resolver) > 64:
        return None
    from xaip.directory_perception import infer_python_tests
    try:
        events, outputs, _ = _trace(tree, function, tests, synthesis)
        if all('actual' in output and values_equal(output['actual'], case['expected'])
               for output, case in zip(outputs, tests)):
            return None
        targets = sorted({(e['module'], e['function']) for e in events if e['module'] is not None})
        # A caller wrapper is not substituted to hide an unexamined callee.
        parents = {(e['caller_module'], e['caller_function']) for e in events if e['caller_function'] is not None}
        for target in targets[:16]:
            module, name = target
            if target in parents or module not in resolver:
                continue
            helper_source = resolver[module]
            helper_tree = tree._xaip_modules[module]['tree']
            helper = next((node for node in helper_tree.body if isinstance(node, ast.FunctionDef) and node.name == name), None)
            documented = infer_python_tests(helper_source)
            if helper is None or name in documented or not _pipeline_target_pure(helper_tree, name):
                continue
            abduced = _abduce(tree, function, tests, events, target, synthesis, counter, max_candidates)
            if abduced is None:
                continue
            constraints, attempts = abduced
            cases = [{key: copy.deepcopy(c[key]) for key in ('args', 'kwargs', 'expected')} for c in constraints]
            # Interventions can explain a caller while contradicting its
            # helper's declared contract. Reject that hypothesis before search.
            if 'postcondition' in (ast.get_docstring(helper) or '').casefold():
                try:
                    contracts = _Budget(synthesis)
                    guest = _execution_namespace(helper_tree, contracts)[name]
                    for case in cases:
                        contracts.check_output_contract(guest, case['args'], case['kwargs'], case['expected'])
                except (ValueError, TypeError, RuntimeError, RecursionError):
                    continue

            def proposals():
                for definition in _affine_sources(helper_tree, name, cases):
                    if counter[0] >= max_candidates or synthesis.exhausted:
                        return
                    reserve_candidate()
                    counter[0] += 1
                    synthesis.charge(units=len(definition))
                    yield _pipeline_replace_body(helper_source, name, definition), []
                if counter[0] < max_candidates and not synthesis.exhausted:
                    try:
                        result = synthesize_module_function(helper_source, name, cases,
                            learned_concepts=concepts, max_candidates=max_candidates - counter[0],
                            module_resolver=resolver, _synthesis_budget=synthesis, _candidate_counter=counter)
                        yield _pipeline_synthesized_source(helper_source, name, result), result.get('concept_ids', [])
                    except SynthesisError:
                        return

            for repaired, ids in proposals():
                updated = dict(resolver, **{module: repaired})
                repaired_tree = safe_python_ast(repaired.lstrip('\ufeff'), module_resolver=updated)
                caller_tree = safe_python_ast(source.lstrip('\ufeff'), module_resolver=updated)
                if (not _pipeline_target_pure(repaired_tree, name)
                        or not _matches_tests(repaired_tree, name, cases, synthesis)
                        or not _matches_tests(caller_tree, function, tests, synthesis)
                        or not _contracts_hold(source, updated, helper_tests, synthesis)):
                    continue
                evidence = {'schema': 'xaip-intermediate-dataflow-v1', 'top_function': function,
                    'module': module, 'function': name, 'constraints': constraints, 'call_graph': _graph(events),
                    'interventions_tried': attempts, 'examples_verified': len(tests), 'verified': True,
                    'source_sha256': _digest(helper_source), 'repaired_source_sha256': _digest(repaired),
                    'caller_source_sha256': _digest(source)}
                _Budget(synthesis).value(evidence)
                _check_json(evidence)
                definition = next(node for node in caller_tree.body if isinstance(node, ast.FunctionDef) and node.name == function)
                return {'name': function, 'params': [arg.arg for arg in definition.args.posonlyargs + definition.args.args + definition.args.kwonlyargs],
                    'source': ast.unparse(definition) + '\n', 'module_source': source,
                    'module_updates': {module: repaired}, 'function_repairs': [{'module': module, 'function': name,
                        'line': helper.lineno, 'faulty_expr': ast.unparse(ast.Module(body=helper.body, type_ignores=[])),
                        'repaired_expr': ast.unparse(ast.Module(body=next(n for n in repaired_tree.body
                            if isinstance(n, ast.FunctionDef) and n.name == name).body, type_ignores=[])), 'kind': 'synthesized_body'}],
                    'dataflow': evidence, 'candidates_tried': counter[0], 'examples_verified': len(tests),
                    'concept_ids': ids, 'mistakes': [], 'candidates_deduplicated': 0, 'cache_hits': 0}
    except (ValueError, TypeError, RuntimeError, RecursionError, ArithmeticError, KeyError, IndexError):
        return None
    return None


def valid_dataflow_evidence(evidence, source, function, tests, resolver, updates):
    """Replay private calls, all interventions and the repaired helper contract."""
    fields = {'schema', 'top_function', 'module', 'function', 'constraints', 'call_graph',
              'interventions_tried', 'examples_verified', 'verified', 'source_sha256',
              'repaired_source_sha256', 'caller_source_sha256'}
    constraint_fields = {'case_index', 'occurrence', 'args', 'kwargs', 'expected', 'observed',
                         'expected_path', 'method', 'intervention_verified'}
    try:
        if not isinstance(evidence, dict) or set(evidence) != fields:
            return False
        _Budget().value(evidence)
        _check_json(evidence)
        module, name = evidence['module'], evidence['function']
        if (evidence['schema'] != 'xaip-intermediate-dataflow-v1' or evidence['top_function'] != function
                or evidence['verified'] is not True or not isinstance(module, str) or module not in resolver
                or module not in updates or not isinstance(name, str) or not name.isidentifier()
                or type(evidence['interventions_tried']) is not int or not 1 <= evidence['interventions_tried'] <= 256
                or type(evidence['examples_verified']) is not int or evidence['examples_verified'] != len(tests)
                or evidence['source_sha256'] != _digest(resolver[module])
                or evidence['repaired_source_sha256'] != _digest(updates[module])
                or evidence['caller_source_sha256'] != _digest(source)):
            return False
        constraints = evidence['constraints']
        if not isinstance(constraints, list) or not 2 <= len(constraints) <= MAX_EVENTS:
            return False
        synthesis = _SynthesisBudget()
        tree = safe_python_ast(source.lstrip('\ufeff'), module_resolver=resolver)
        events, _, _ = _trace(tree, function, tests, synthesis)
        calls = [e for e in events if (e['module'], e['function']) == (module, name)]
        if evidence['call_graph'] != _graph(events) or len(calls) != len(constraints):
            return False
        replacements = {}
        for constraint, event in zip(constraints, calls):
            if (not isinstance(constraint, dict) or set(constraint) != constraint_fields
                    or constraint['intervention_verified'] is not True
                    or type(constraint['case_index']) is not int or type(constraint['occurrence']) is not int
                    or constraint['case_index'] != event['case_index'] or constraint['occurrence'] != event['occurrence']
                    or any(not values_equal(constraint[key], event[key]) for key in ('args', 'kwargs'))
                    or not values_equal(constraint['observed'], event.get('observed'))
                    or constraint['method'] not in ('expected_subvalue', 'scalar_intervention')):
                return False
            path = constraint['expected_path']
            if path is not None:
                if not isinstance(path, list) or len(path) > 64:
                    return False
                value = tests[constraint['case_index']]['expected']
                for key in path:
                    if type(key) not in (str, int) or type(key) is int and key < 0:
                        return False
                    value = value[key]
                if not values_equal(value, constraint['expected']):
                    return False
            replacements[(event['case_index'], module, name, event['occurrence'])] = constraint['expected']
        intervened, outputs, used = _trace(tree, function, tests, synthesis, replacements)
        actual_calls = [e for e in intervened if (e['module'], e['function']) == (module, name)]
        if (used != set(replacements) or len(actual_calls) != len(calls)
                or any(not values_equal(a[key], b[key]) for a, b in zip(actual_calls, calls) for key in ('args', 'kwargs'))
                or any('actual' not in result or not values_equal(result['actual'], case['expected'])
                       for result, case in zip(outputs, tests))):
            return False
        updated = dict(resolver, **updates)
        cases = [{key: copy.deepcopy(c[key]) for key in ('args', 'kwargs', 'expected')} for c in constraints]
        return _matches_tests(safe_python_ast(updates[module].lstrip('\ufeff'), module_resolver=updated), name, cases, synthesis)
    except (ValueError, TypeError, RuntimeError, KeyError, IndexError, RecursionError, ArithmeticError):
        return False
