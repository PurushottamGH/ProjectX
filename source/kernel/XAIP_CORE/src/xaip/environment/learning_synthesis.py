"""One bounded synthesis protocol for cold, retrieval and learned conditions.

This module shares the legacy candidate grammar and instrumented interpreter.
Every outcome is explicitly a finite-example observation; active inquiry can
resolve disagreement in the explored frontier but cannot prove uniqueness.
"""
import ast
from collections import Counter, deque
import copy
import itertools
import math
import operator
import time

from . import python_sandbox as ps
from .value_search import ValueSearch, _decode


class HardBudget(ps._SynthesisBudget):
    def __init__(self, max_steps=100000, evaluation_limit=256, timeout_seconds=None):
        super().__init__()
        if type(max_steps) is not int or not 1 <= max_steps <= ps.MAX_SYNTHESIS_STEPS:
            raise ValueError('max_steps must be an integer within the engine step ceiling')
        self.max_steps = max_steps
        self.evaluation_limit = evaluation_limit
        self.candidate_evaluations = 0
        self.case_evaluations = 0
        if timeout_seconds is not None and (type(timeout_seconds) not in (int, float)
                or not math.isfinite(timeout_seconds) or not 0 < timeout_seconds <= 5.0):
            raise ValueError('timeout_seconds must be positive and at most five seconds')
        self.started = time.perf_counter()
        self.deadline = None if timeout_seconds is None else self.started + timeout_seconds
        self.exhaustion = None

    def charge(self, steps=0, units=0):
        if self.search is not None:
            try:
                self.search.charge(steps, units)
            except RuntimeError:
                self.exhausted, self.exhaustion = True, self.search.exhaustion
                raise
        if self.deadline is not None and time.perf_counter() >= self.deadline:
            self.exhausted, self.exhaustion = True, 'time'
            raise RuntimeError('controlled synthesis exceeded time budget')
        if self.steps + steps > self.max_steps or self.units + units > ps.MAX_SYNTHESIS_UNITS:
            self.exhausted = True
            self.exhaustion = 'steps' if self.steps + steps > self.max_steps else 'units'
            raise RuntimeError('controlled synthesis exceeds resource bounds')
        self.steps += steps
        self.units += units


class FailurePruner:
    """Crash constraints apply only while the same observations remain in scope."""
    def __init__(self):
        self.constraints = set()

    @staticmethod
    def expression(source):
        tree = ast.parse(source)
        body = tree.body[0].body
        return body[0].value if len(body) == 1 and isinstance(body[0], ast.Return) else None

    def observe(self, source, observations):
        if len(self.constraints) >= 128 or not any(v[0] == 'error' for v in observations):
            return
        expression = self.expression(source)
        if expression is not None:
            self.constraints.add(ast.dump(expression))

    def rejects(self, source):
        expression = self.expression(source)
        if expression is None:
            return False
        def unguarded(node):
            yield ast.dump(node)
            if isinstance(node, ast.IfExp):
                yield from unguarded(node.test)
            elif isinstance(node, ast.BoolOp):
                yield from unguarded(node.values[0])
            elif isinstance(node, ast.Compare):
                yield from unguarded(node.left)
                yield from unguarded(node.comparators[0])
            elif isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
                yield from unguarded(node.generators[0].iter)
            elif isinstance(node, ast.Call) and any(isinstance(v, ast.GeneratorExp) for v in node.args):
                yield from unguarded(node.func)
            else:
                for child in ast.iter_child_nodes(node):
                    yield from unguarded(child)
        return any(node in self.constraints for node in unguarded(expression))


def _integer_expression(tree, name, examples):
    """Recognize only inert unary int64 arithmetic; Python overflow stays Python."""
    if (len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef)
            or tree.body[0].name != name):
        return None
    function = tree.body[0]
    arguments = function.args
    params = arguments.posonlyargs + arguments.args
    if (function.decorator_list or function.returns is not None
            or any(param.annotation is not None for param in params)
            or len(params) != 1 or arguments.defaults or arguments.kw_defaults
            or arguments.vararg or arguments.kwarg or arguments.kwonlyargs
            or len(function.body) != 1 or not isinstance(function.body[0], ast.Return)):
        return None
    inputs = []
    for case in examples:
        if case.get('kwargs') or len(case.get('args', [])) != 1:
            return None
        value = case['args'][0]
        if type(value) is not int or not -(2**63) <= value < 2**63:
            return None
        inputs.append(value)
    tokens = []
    def visit(node):
        if isinstance(node, ast.Name) and node.id == params[0].arg:
            tokens.append('x')
        elif isinstance(node, ast.Constant) and type(node.value) is int and -(2**63) <= node.value < 2**63:
            tokens.append(node.value)
        elif isinstance(node, ast.BinOp) and type(node.op) in (ast.Add, ast.Sub, ast.Mult):
            if not visit(node.left) or not visit(node.right):
                return False
            tokens.append({ast.Add: '+', ast.Sub: '-', ast.Mult: '*'}[type(node.op)])
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            tokens.append(0)
            if not visit(node.operand):
                return False
            tokens.append('-')
        else:
            return False
        return len(tokens) <= 64
    if not visit(function.body[0].value):
        return None
    return {'rpn': tokens}, inputs


def _screen_integer_mismatch(tree, name, examples, budget):
    """Accelerate exact negative observations; all possible fits use the sandbox."""
    expression = _integer_expression(tree, name, examples)
    if expression is None:
        return None
    try:
        from .rust_accelerator import eval_poly_int64_batch
    except (ImportError, PermissionError):
        # Restricted learner workers may deny ctypes imports. Acceleration is
        # optional; their existing sandbox remains the execution boundary.
        return None
    candidate, inputs = expression
    budget.charge(steps=1)
    try:
        result = eval_poly_int64_batch([candidate], inputs)
    except (ImportError, PermissionError):
        # A native library denied by the worker airlock grants no new authority.
        return None
    if (any(result['overflow'][0]) or any(value is None for value in result['values'][0])):
        return None
    actual = result['values'][0]
    failures = [i for i, (value, case) in enumerate(zip(actual, examples))
                if not ps.values_equal(value, case['expected'])]
    if not failures:
        return None
    runtime = ps._Budget(budget)
    for case, value in zip(examples, actual):
        runtime.value(case['args'])
        runtime.value(case.get('kwargs', {}))
        runtime.value(case['expected'])
        runtime.value(value)
    budget.charge(steps=len(inputs) * len(candidate['rpn']))
    budget.case_evaluations += len(examples)
    return tuple(('value', ps._observation_key(value)) for value in actual), failures


def _evaluate(source, name, examples, budget, *, candidate_reserved=False):
    if budget.candidate_evaluations >= budget.evaluation_limit:
        budget.exhausted = True
        raise RuntimeError('candidate evaluation ceiling reached')
    if not candidate_reserved:
        ps.reserve_candidate()
    budget.candidate_evaluations += 1
    budget.charge(steps=1, units=len(source))
    tree = ps.safe_python_ast(source)
    budget.charge(steps=sum(1 for _ in ast.walk(tree)))
    screened = _screen_integer_mismatch(tree, name, examples, budget)
    if screened is not None:
        return screened
    runtime = ps._Budget(budget)
    observations, failures = [], []
    try:
        for case in examples:
            runtime.value(case.get('args', []))
            runtime.value(case.get('kwargs', {}))
            runtime.value(case['expected'])
        namespace = ps._execution_namespace(tree, runtime)
    except Exception as error:
        if budget.exhausted:
            raise RuntimeError('controlled initialization exhausted the shared budget') from error
        kind = 'resource_error' if isinstance(error, RuntimeError) else 'error'
        return tuple((kind, type(error).__name__) for _ in examples), list(range(len(examples)))
    for index, case in enumerate(examples):
        budget.case_evaluations += 1
        try:
            actual = ps.call_python_case(namespace, runtime, name, case)
            ps._check_json(actual)
            observations.append(('value', ps._observation_key(actual)))
            if not ps.values_equal(actual, case['expected']):
                failures.append(index)
        except Exception as error:
            if budget.exhausted:
                raise RuntimeError('controlled execution exhausted a resource budget') from error
            observations.append(('resource_error' if isinstance(error, RuntimeError) else 'error', type(error).__name__))
            failures.append(index)
    return tuple(observations), failures


def _value(source, name, args, budget):
    vector, _ = _evaluate(source, name, [{'args': args, 'expected': None}], budget)
    if len(vector) == 1 and vector[0][0] == 'resource_error':
        return vector[0]
    if len(vector) != 1 or vector[0][0] != 'value':
        return ('error', vector)
    return vector[0]


def validate_domain(domain, arity):
    if domain is None:
        return []
    if not isinstance(domain, list) or not 1 <= len(domain) <= 64:
        raise ValueError('input_domain must contain 1 to 64 argument lists')
    for args in domain:
        if not isinstance(args, list) or len(args) != arity:
            raise ValueError('input_domain argument arity differs')
        ps._check_json(args)
        ps._Budget().value(args)
    return copy.deepcopy(domain)


def _example_arguments(case, params):
    positional = list(case.get('args', []))
    return positional + [case.get('kwargs', {})[name] for name in params[len(positional):]]


def derive_input_domain(examples, arity, params=None):
    """Build bounded, type-preserving discovery inputs from supplied examples.

    These are potential questions, not checked reference examples. Change one
    argument at a time so perturbations preserve observed multiargument context.
    """
    params = ps._tool_examples(examples, params)
    domain, seen = [], set()

    def add(args):
        key = ps._observation_key(args)
        if len(domain) >= 64 or key in seen:
            return
        ps._check_json(args)
        try:
            ps._Budget().value(args)
        except (ValueError, RuntimeError):
            return
        domain.append(copy.deepcopy(args))
        seen.add(key)

    for case in examples:
        add(_example_arguments(case, params))
    for case in examples:
        args = _example_arguments(case, params)
        for index, value in enumerate(args):
            if type(value) is bool:
                alternatives = [not value]
            elif type(value) in (int, float):
                unit = 1 if type(value) is int else 1.0
                alternatives = [value - unit, value + unit,
                                type(value)(0), type(value)(-1), type(value)(1)]
            elif isinstance(value, str):
                alternatives = [value.strip(), value.lower(), value.upper(),
                                ' ' + value + ' ', '', value + value,
                                value.replace('-', '_'), value.replace(' ', '-'),
                                ' Aa-b_C ', '\t' + value + '\n']
            elif isinstance(value, list):
                alternatives = [[], value[:1], value[-1:], value[:-1], value + value[:1]]
            elif isinstance(value, dict):
                alternatives = [{}] + [{k: v for k, v in value.items() if k != removed}
                                       for removed in list(value)[:4]]
            else:
                alternatives = []
            for alternative in alternatives:
                if isinstance(alternative, float) and not math.isfinite(alternative):
                    continue
                following = copy.deepcopy(args)
                following[index] = alternative
                add(following)
    return validate_domain(domain, arity)


def inquire_programs(programs, name, examples, domain, oracle=None, max_queries=4, budget=None,
                     already_verified=False, params=None):
    budget = budget or HardBudget()
    if not isinstance(programs, list) or not 1 <= len(programs) <= 256 or any(not isinstance(p, str) for p in programs):
        raise ValueError('programs must be a bounded list of sources')
    if oracle is not None and not callable(oracle):
        raise ValueError('oracle must be callable')
    if type(max_queries) is not int or not 0 <= max_queries <= 4:
        raise ValueError('max_queries must be an integer from 0 to 4')
    _, signature = ps.python_tool_definition(programs[0], name, params)
    params = ps._tool_examples(examples, signature)
    domain = validate_domain(domain, len(params))
    survivors, observed, queries, pruned, crashes = [], copy.deepcopy(examples), [], 0, 0
    inquiry, exhausted, uncheckable, scan_limited = None, False, 0, False
    observed_keys = {ps._observation_key(_example_arguments(case, params)) for case in observed}
    required_keys = {ps._observation_key(args) for args in domain} - observed_keys
    probed_keys = set()
    try:
        for source in dict.fromkeys(programs):
            if already_verified:
                survivors.append(source)
            else:
                _, failures = _evaluate(source, name, examples, budget)
                if not failures:
                    survivors.append(source)
                else:
                    pruned += 1
        while len(survivors) >= 2:
            best = None
            changed = False
            observed_keys = {ps._observation_key(_example_arguments(case, params)) for case in observed}
            unseen = [args for args in domain if ps._observation_key(args) not in observed_keys]
            # Only complete prediction rows fit the remaining shared budget.
            # Keep useful disagreement instead of losing it to an unaffordable scan.
            capacity = max(0, (budget.evaluation_limit - budget.candidate_evaluations) // len(survivors))
            scan_limited = capacity < len(unseen)
            if unseen and capacity == 0:
                exhausted = True
                budget.exhausted = True
                break
            for args in unseen[:capacity]:
                try:
                    predictions = [_value(source, name, args, budget) for source in survivors]
                except RuntimeError:
                    exhausted = True
                    break
                if any(p[0] == 'resource_error' for p in predictions):
                    uncheckable += 1
                    continue
                probed_keys.add(ps._observation_key(args))
                valid = [i for i, p in enumerate(predictions) if p[0] == 'value']
                if len(valid) < len(survivors):
                    crashes += len(survivors) - len(valid)
                    pruned += len(survivors) - len(valid)
                    survivors = [survivors[i] for i in valid]
                    predictions = [predictions[i] for i in valid]
                    best, changed = None, True
                    break  # Recompute all entropy scores for the smaller frontier.
                if len(survivors) < 2:
                    break
                counts = Counter(predictions)
                entropy = -sum(n / len(predictions) * math.log2(n / len(predictions)) for n in counts.values())
                if entropy > 0 and (best is None or entropy > best[0]):
                    best = (entropy, args, predictions, list(survivors))
            if changed:
                continue
            if len(survivors) < 2 or best is None:
                break
            entropy, args, predictions, _ = best
            inquiry = {'args': copy.deepcopy(args), 'information_gain_bits': entropy,
                       'predictions': [_decode(p[1]) for p in predictions], 'basis': 'uniform explored hypotheses'}
            if exhausted:
                break  # Retain completed disagreement; no oracle call after exhaustion.
            if oracle is None or len(queries) >= max_queries:
                break
            budget.charge(steps=1)
            answer = oracle(copy.deepcopy(args))
            ps._check_json(answer)
            ps._Budget().value(answer)
            case = {'args': copy.deepcopy(args), 'expected': copy.deepcopy(answer)}
            observed.append(case)
            queries.append(case)
            # The predictions are already execution observations at this input,
            # paid from the shared budget. Filter atomically before any more work.
            answer_key = ('value', ps._observation_key(answer))
            following = [source for source, prediction in zip(survivors, predictions) if prediction == answer_key]
            pruned += len(survivors) - len(following)
            survivors, inquiry = following, None
    except RuntimeError:
        exhausted = True
    # A complete affordable row can still support an oracle question. Once
    # unresolved hypotheses remain, an unaffordable remainder is exhaustion,
    # rather than evidence that their predictions agree over the whole domain.
    if len(survivors) > 1 and scan_limited and required_keys - probed_keys:
        exhausted = True
    status = ('no_candidate' if not survivors else 'budget_exhausted' if exhausted
              else 'ambiguous' if inquiry or len(survivors) > 1 else 'examples_satisfied')
    return {'status': status, 'survivors': survivors, 'inquiry': inquiry, 'queries': queries,
            'examples_needed': len(observed), 'examples': observed, 'pruned': pruned,
            'domain_crashes_pruned': crashes, 'ast_steps': budget.steps,
            'resource_limited_inquiry_inputs': uncheckable,
            'unprobed_domain_inputs': len(required_keys - probed_keys),
            'domain_search_complete': not (required_keys - probed_keys),
            'candidate_evaluations': budget.candidate_evaluations, 'case_evaluations': budget.case_evaluations,
            'verification_scope': 'finite_examples', 'epistemic_status': 'verified_execution' if survivors else 'unknown',
            'frontier_complete': False, 'budget_exhausted': exhausted or budget.exhausted}


def _interleave(streams):
    active = list(streams)
    while active:
        following = []
        for stream in active:
            try:
                yield next(stream)
                following.append(stream)
            except StopIteration:
                pass
        active = following


def _weighted_interleave(streams, preferred):
    """Give compatible ranked schemas depth, with a 25% breadth floor."""
    breadth, focus, count = deque(streams), deque(preferred), 0
    while breadth:
        queue = focus if focus and count % 4 != 3 else breadth
        stream = queue.popleft()
        try:
            candidate = next(stream)
        except StopIteration:
            continue
        queue.append(stream)
        count += 1
        yield candidate


def _hypothesis_priority(candidate, schemas):
    """Prefer supported retained structure within a finite-example frontier."""
    source, ids = candidate
    retained = max((r['content']['retained_nodes'] for r in schemas if r['id'] in ids), default=0)
    nodes = list(ast.walk(ast.parse(source)))
    return (retained > 0, retained,
            sum(isinstance(n, (ast.IfExp, ast.If, ast.Call)) for n in nodes), -len(nodes))


def _frontier_shape(source):
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant):
            node.value = '<' + type(node.value).__name__ + '>'
    return ast.dump(tree)


def _select_frontier(successes, schemas, predictions, witnesses, limit=8):
    """Retain prediction diversity first, then different supported structures."""
    ranked = sorted(successes, key=lambda item: _hypothesis_priority(item, schemas), reverse=True)
    result, groups, shapes = [], set(), set()
    for item in ranked:
        key = tuple(predictions.get((item[0], witness), ('unprobed',)) for witness in witnesses)
        if witnesses and key not in groups:
            result.append(item)
            groups.add(key)
            shapes.add(_frontier_shape(item[0]))
            if len(result) == limit:
                return result
    for item in ranked:
        shape = _frontier_shape(item[0])
        if item not in result and shape not in shapes:
            result.append(item)
            shapes.add(shape)
            if len(result) == limit:
                return result
    return (result + [item for item in ranked if item not in result])[:limit]


def _singleton_input_lookup(tree, examples, params, budget):
    """Reject small exact-input literal branches, not relational transfer.

    Inspect syntax and bound JSON arguments only: this does not execute another
    guest program. Scalar comparisons and boolean combinations determine path
    support. Unknown predicates retain possible paths without claiming support.
    """
    missing = object()

    def literal(node):
        if isinstance(node, ast.Constant) and type(node.value) in (str, int, float, bool, type(None)):
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            value = literal(node.operand)
            if type(value) in (int, float):
                return -value if isinstance(node.op, ast.USub) else value
        return missing

    distinct = {ps._observation_key(args): dict(zip(params, args))
                for case in examples for args in [_example_arguments(case, params)]}
    if len(distinct) > 4:
        return False
    rows = list(distinct.values())

    def identity_test(test, shadowed):
        if isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], (ast.Eq, ast.NotEq)):
            left, right = test.left, test.comparators[0]
            if not isinstance(left, ast.Name):
                left, right = right, left
            value = literal(right)
            if (isinstance(left, ast.Name) and left.id in params and left.id not in shadowed and value is not missing
                    and any(row[left.id] == value for row in rows)):
                return True
        return False

    def operand(node, row, shadowed):
        if isinstance(node, ast.Name):
            return missing if node.id in shadowed else row.get(node.id, missing)
        return literal(node)

    comparisons = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
                   ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge}

    def truth(test, row, shadowed):
        budget.charge(steps=1)
        if isinstance(test, (ast.List, ast.Tuple, ast.Set)) and not any(isinstance(item, ast.Starred) for item in test.elts):
            return bool(test.elts)
        if isinstance(test, ast.Dict) and None not in test.keys:
            return bool(test.keys)
        if isinstance(test, ast.Lambda):
            return True
        if isinstance(test, ast.IfExp):
            condition = truth(test.test, row, shadowed)
            if condition is not missing:
                return truth(test.body if condition else test.orelse, row, shadowed)
            yes, no = truth(test.body, row, shadowed), truth(test.orelse, row, shadowed)
            return yes if yes is no else missing
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            value = truth(test.operand, row, shadowed)
            return missing if value is missing else not value
        if isinstance(test, ast.BoolOp):
            values = [truth(value, row, shadowed) for value in test.values]
            decisive = isinstance(test.op, ast.Or)
            if any(value is decisive for value in values):
                return decisive
            return missing if any(value is missing for value in values) else not decisive
        if isinstance(test, ast.Compare):
            left, result = operand(test.left, row, shadowed), True
            for operation, following in zip(test.ops, test.comparators):
                budget.charge(steps=1)
                right, value = operand(following, row, shadowed), missing
                compare = comparisons.get(type(operation))
                if compare is not None and left is not missing and right is not missing:
                    try:
                        value = compare(left, right)
                    except (TypeError, ValueError):
                        pass
                if value is False:
                    return False
                if value is missing:
                    result = missing
                left = right
            return result
        value = operand(test, row, shadowed)
        return missing if value is missing else bool(value)

    def split(test, current, shadowed):
        yes, no = [], []
        for row, certain in current:
            value = truth(test, row, shadowed)
            if value is not False:
                yes.append((row, certain and value is True))
            if value is not True:
                no.append((row, certain and value is False))
        return yes, no

    comprehensions = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)

    def lambda_scope(node, shadowed):
        args = node.args
        names = {arg.arg for arg in args.posonlyargs + args.args + args.kwonlyargs}
        names.update(arg.arg for arg in (args.vararg, args.kwarg) if arg is not None)
        return shadowed | names

    def evaluated_children(node, current, shadowed):
        """Traverse expressions in evaluation order, preserving lexical scope."""
        if isinstance(node, ast.IfExp):
            yield node.test, current, shadowed
            yes, no = split(node.test, current, shadowed)
            yield node.body, yes, shadowed
            yield node.orelse, no, shadowed
        elif isinstance(node, ast.BoolOp):
            for value in node.values:
                yield value, current, shadowed
                yes, no = split(value, current, shadowed)
                current = yes if isinstance(node.op, ast.And) else no
        elif isinstance(node, ast.Compare):
            yield node.left, current, shadowed
            previous = node.left
            for operation, value in zip(node.ops, node.comparators):
                yield value, current, shadowed
                comparison = ast.Compare(left=previous, ops=[operation], comparators=[value])
                current, _ = split(comparison, current, shadowed)
                previous = value
        elif isinstance(node, comprehensions):
            # The first iterable is evaluated outside the comprehension's
            # local scope. All targets are local throughout its remaining code.
            local = shadowed | {part.id for generator in node.generators
                                for part in ast.walk(generator.target) if isinstance(part, ast.Name)}
            for index, generator in enumerate(node.generators):
                scope = shadowed if index == 0 else local
                yield generator.iter, current, scope
                current, _ = split(generator.iter, current, scope)
                for condition in generator.ifs:
                    yield condition, current, local
                    current, _ = split(condition, current, local)
            values = [node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]
            for value in values:
                yield value, current, local
        elif isinstance(node, ast.Lambda):
            # Merely constructing a function does not evaluate its body.
            for value in node.args.defaults + [value for value in node.args.kw_defaults if value is not None]:
                yield value, current, shadowed
        else:
            for child in ast.iter_child_nodes(node):
                yield child, current, shadowed
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Lambda):
                yield node.func.body, current, lambda_scope(node.func, shadowed)

    def has_identity(node, current, shadowed):
        budget.charge(steps=1)
        if not current:
            return False
        if isinstance(node, ast.Compare):
            if has_identity(node.left, current, shadowed):
                return True
            previous = node.left
            for operation, value in zip(node.ops, node.comparators):
                if not current:
                    break
                comparison = ast.Compare(left=previous, ops=[operation], comparators=[value])
                if identity_test(comparison, shadowed) or has_identity(value, current, shadowed):
                    return True
                current, _ = split(comparison, current, shadowed)
                previous = value
            return False
        return any(has_identity(child, reached, scope)
                   for child, reached, scope in evaluated_children(node, current, shadowed))

    def expression(node, current, identity=False, shadowed=frozenset(), branch_value=True):
        budget.charge(steps=1)
        if not current:
            return False
        if isinstance(node, ast.IfExp):
            if expression(node.test, current, identity, shadowed, False):
                return True
            yes, no = split(node.test, current, shadowed)
            exact = has_identity(node.test, current, shadowed)
            return (expression(node.body, yes, identity or exact, shadowed)
                    or expression(node.orelse, no, identity or exact, shadowed))
        if (branch_value and identity and sum(certain for _, certain in current) < 2
                and (node is None or literal(node) is not missing)):
            return True
        # Constants inside a nonliteral branch (x + 1, for example) are not
        # branch labels. Still inspect every container for nested conditionals.
        return node is not None and any(expression(child, reached, identity, scope, False)
                    for child, reached, scope in evaluated_children(node, current, shadowed))

    def statements(body, current, identity=False):
        budget.charge(steps=1)
        if len(body) == 1 and isinstance(body[0], ast.Return):
            return expression(body[0].value, current, identity)
        if body and isinstance(body[0], ast.If):
            branch, tail = body[0], body[1:]
            if branch.orelse and tail:
                return False  # Not a return-only tree.
            if expression(branch.test, current, identity, branch_value=False):
                return True
            yes, no = split(branch.test, current, frozenset())
            exact = has_identity(branch.test, current, frozenset())
            return (statements(branch.body, yes, identity or exact)
                    or statements(branch.orelse or tail, no, identity or exact))
        return False

    body = tree.body[0].body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
        body = body[1:]
    return statements(body, [(row, True) for row in rows])


def synthesize(name, examples, params, max_candidates, candidate_source, concepts, schemas, prior,
               intent_hint, max_steps, input_domain, oracle, active_inquiry, *, efficient_search=False,
               inquiry_focus=False, force_inquiry=False):
    """Use legacy discovery unless an explicit caller selects bounded search."""
    if type(efficient_search) is not bool:
        raise ValueError('efficient_search must be a Boolean')
    if type(max_candidates) is not int or not 1 <= max_candidates <= 256:
        raise ValueError('max_candidates must be an integer from 1 to 256')
    domain = (derive_input_domain(examples, len(params), params) if input_domain is None and active_inquiry
              else validate_domain(input_domain, len(params)))
    # A supplied program is supervised training evidence. Verify its examples;
    # inquiry is discovery among invented alternatives, not a prerequisite for
    # accepting an explicitly supplied finite-example program.
    discover = active_inquiry and candidate_source is None
    if oracle is not None and not callable(oracle):
        raise ValueError('oracle must be callable')
    budget, started, cpu = HardBudget(max_steps, evaluation_limit=max_candidates), time.perf_counter(), time.process_time()
    search = (ValueSearch(name, params, examples, [], budget, active_inquiry=discover,
                          intent_hint=intent_hint, min_constant_support=2)
              if max_candidates >= 64 and candidate_source is None else None)
    # Whole-concept reuse only: learned fragments do not enter primitive composition/mutation.
    legacy = ps._tool_sources(name, params, examples, candidate_source, None, intent_hint, None)
    exact_sources = set()
    if candidate_source is not None:
        supplied_tree, _ = ps.python_tool_definition(candidate_source, name, params)
        exact_sources.add(ast.unparse(supplied_tree.body[0]) + '\n')

    # Validate the complete remembered list before an early fit can hide a
    # malformed later entry. Only these reconstructed whole canonical programs
    # earn the lookup exemption; provenance IDs cannot exempt a mutation.
    exact = []
    if candidate_source is None:
        for source, ids in ps._concept_sources(name, params, concepts):
            canonical = ast.unparse(ast.parse(source).body[0]) + '\n'
            exact_sources.add(canonical)
            exact.append((canonical, ids))
    from .schema_learning import schema_sources
    from xaip.learning.search_prior import task_context
    context = task_context(examples, params, intent_hint)
    streams, focused = [], []
    # Generator subchains remain useful inside aggregates, but cannot be the
    # complete return value of a JSON tool. Do not spend executions on them.
    schemas = [record for record in schemas
               if record['content'].get('kind') == 'imperative_loop'
               or not isinstance(ast.parse(record['content']['template'], mode='eval').body, ast.GeneratorExp)]
    if schemas:
        from xaip.python_tools import infer_tool_type_sig, infer_concept_type_sig, _type_priority
        from xaip.cognition.keywords import keyword_tokens
        signature, words = infer_tool_type_sig(examples, params), set(keyword_tokens(intent_hint or ''))
        schemas = sorted(schemas, key=lambda r: (
            _type_priority(infer_concept_type_sig(dict({'arity': r['content']['arity'], 'template': r['content']['support'][0]['template']},
                **({'kind': 'imperative_loop'} if r['content'].get('kind') == 'imperative_loop' else {}))), signature),
            -len(words & set(r['content']['keywords'])), -r['content']['compression_gain'], r['id']))
        # Dropped-term hypotheses reserve an early hearing under tight budgets.
        # They remain source-derived hypotheses checked by the same evaluator.
        schemas.sort(key=lambda r: (r['content'].get('generalization') != 'affine_tail',
                                    len(r['content']['holes']) if r['content'].get('generalization') else 0))
        schema_streams = [iter(schema_sources(name, params, examples, [schema], intent_hint, budget,
                                             prior=prior, context=context)) for schema in schemas[:16]]
        streams.extend(schema_streams)
        focused = schema_streams[:4]
    streams.append(iter(legacy))
    if candidate_source is not None:
        streams = [iter(legacy)]
        focused = []
    candidates = _weighted_interleave(streams, focused) if focused else _interleave(streams)
    if prior is not None and candidate_source is None:
        candidates = prior.order(iter(candidates), context, budget=budget)
    if search is not None:
        # Value search advances from paid observations; prior lookahead must not
        # drain its generator before the caller can feed its first seed vector.
        candidates = _interleave([iter(candidates), iter(search.candidates())])
    # Neither schema focus, prior lookahead nor value-search breadth may
    # precede whole remembered-program evaluations.
    if discover and inquiry_focus:
        # Give common competing arithmetic structures a fair bounded hearing.
        # They are derived from the signature, never from expected fixture answers.
        numeric = all(type(value) in (int, float) for case in examples for value in case.get('args', []))
        if numeric and 1 <= len(params) <= 2:
            p = params[0]
            expressions = [f'{p} * {p}', f'{p} + {p}', f'abs({p})', f'{p} ** 2']
            if len(params) == 2:
                q = params[1]
                expressions = [f'{p} + {q}', f'{p} * {q}', f'{p} - {q}', f'{q} - {p}']
            focused_sources = [(f"def {name}({', '.join(params)}):\n    return {expression}\n", [])
                               for expression in expressions]
            candidates = itertools.chain(focused_sources, candidates)
    candidates = itertools.chain(exact, candidates)
    seen, vectors, successes, mistakes = set(), set(), [], []
    tried = duplicate = equivalent = crashes = singleton_lookups_pruned = 0
    pruner, extensions_pruned = FailurePruner(), 0
    inquiry = None
    observed_examples = copy.deepcopy(examples)
    predictions, witness_args, witness_keys = {}, [], []
    observed_keys = {ps._observation_key(_example_arguments(case, params)) for case in examples}
    potential_witnesses = [args for args in domain if ps._observation_key(args) not in observed_keys]
    distinct = discovery_probes = inquiry_evaluations = provenance_inspected = 0
    first_fit_evaluation = None
    post_fit_frontier_evaluations = 0
    immediate_fit = False
    # Reserve shared executions for prediction/inquiry when discovery has fits.
    discovery_limit = max_candidates - min(32, max_candidates // 4) if discover else max_candidates
    search_step_limit = max_steps - min(10000, max_steps // 4) if discover else max_steps
    try:
        for source, ids in candidates:
            if (tried >= max_candidates or budget.exhausted
                    or discover and successes and (budget.candidate_evaluations >= discovery_limit
                                     or budget.steps >= search_step_limit)):
                break
            budget.charge(steps=1, units=len(source))
            tree, _ = ps.python_tool_definition(source, name, params)
            canonical = ast.unparse(tree.body[0]) + '\n'
            if canonical not in exact_sources and _singleton_input_lookup(tree, examples, params, budget):
                singleton_lookups_pruned += 1
                continue
            if canonical in seen:
                duplicate += 1
                # A later schema instantiation can prove provenance for an
                # already verified identical value-search or base candidate.
                successes = [(s, sorted(set(keys + ids)) if s == canonical else keys)
                             for s, keys in successes]
                continue
            seen.add(canonical)
            if discover:
                budget.charge(steps=sum(1 for _ in ast.walk(tree)))
                if pruner.rejects(canonical):
                    extensions_pruned += 1
                    continue
            tried += 1
            observations, failures = _evaluate(canonical, name, observed_examples, budget)
            if budget.exhausted:
                break
            if not failures:
                successes.append((canonical, ids))
                if first_fit_evaluation is None:
                    first_fit_evaluation = budget.candidate_evaluations
                    if discover and efficient_search:
                        discovery_limit = min(discovery_limit, first_fit_evaluation + 20)
                if not discover or efficient_search and not force_inquiry and (canonical in exact_sources or len(examples) >= 4):
                    immediate_fit = True
                    break
                if discover:
                    if max_candidates > 16 and potential_witnesses and not witness_args:
                        witness_args.append(potential_witnesses[0])
                        witness_keys.append(ps._observation_key(potential_witnesses[0]))
                    # Prediction executions come from the same allowance as
                    # search. A bounded witness detects crowded equivalent fits.
                    for args, key in zip(witness_args, witness_keys):
                        if budget.candidate_evaluations >= discovery_limit:
                            break
                        predictions[(canonical, key)] = _value(canonical, name, args, budget)
                        discovery_probes += 1
                    if len(successes) > 24:
                        successes = _select_frontier(successes, schemas, predictions, witness_keys, 24)
                    vectors_seen = {tuple(predictions.get((s, key), ('unprobed',)) for key in witness_keys)
                                    for s, _ in successes
                                    if all(predictions.get((s, key), ('unprobed',))[0] == 'value' for key in witness_keys)}
                    distinct = len(vectors_seen) if witness_keys else 0
                    # If an early witness cannot separate fits, try the next
                    # domain input after eight fits, without discarding structure.
                    if (distinct < 3 and len(successes) >= 8 and len(witness_args) < min(2, len(potential_witnesses))
                            and discovery_limit - budget.candidate_evaluations >= len(successes)):
                        args = potential_witnesses[len(witness_args)]
                        key = ps._observation_key(args)
                        witness_args.append(args)
                        witness_keys.append(key)
                        for fit, _ in successes:
                            predictions[(fit, key)] = _value(fit, name, args, budget)
                            discovery_probes += 1
                        distinct = len({tuple(predictions[(s, key)] for key in witness_keys) for s, _ in successes
                                        if all(predictions[(s, key)][0] == 'value' for key in witness_keys)})
                if distinct >= 3 and (not schemas or any(k.startswith('SCHEMA|') for _, keys in successes for k in keys)):
                    break
            else:
                if discover:
                    pruner.observe(canonical, observations)
                if any(v[0] == 'error' for v in observations):
                    crashes += 1
                if observations in vectors:
                    equivalent += 1
                vectors.add(observations)
                if len(mistakes) < 16:
                    mistakes.append(ps._mistake(observations, failures[0], observed_examples[failures[0]]))
            if search is not None:
                search.observe(canonical, ids, observations)
        if first_fit_evaluation is not None:
            post_fit_frontier_evaluations = budget.candidate_evaluations - first_fit_evaluation
        if successes and discover and not immediate_fit:
            successes = _select_frontier(successes, schemas, predictions, witness_keys)
            inquiry_start = budget.candidate_evaluations
            inquiry = inquire_programs([s for s, _ in successes], name, observed_examples, domain, oracle,
                                       budget=budget, already_verified=True, params=params)
            inquiry_evaluations = budget.candidate_evaluations - inquiry_start
            budget.exhausted = budget.exhausted or inquiry['budget_exhausted']
            observed_examples = inquiry['examples']
            keep = set(inquiry['survivors'])
            successes = [(s, ids) for s, ids in successes if s in keep]
            if inquiry['queries']:
                # Oracle answers can turn an unseen literal into a newly
                # observed singleton. Clear first so exhaustion cannot return
                # a candidate that has not passed the updated evidence guard.
                pending, successes = successes, []
                for source, ids in pending:
                    if (source not in exact_sources and
                            _singleton_input_lookup(ast.parse(source), observed_examples, params, budget)):
                        singleton_lookups_pruned += 1
                    else:
                        successes.append((source, ids))
                keep = {source for source, _ in successes}
                inquiry['survivors'] = [source for source in inquiry['survivors'] if source in keep]
            if successes and schemas and not any(k.startswith('SCHEMA|') for _, keys in successes for k in keys):
                # Oracle filtering can leave a value-search program that an
                # unexplored schema also reconstructs. A charged bounded source
                # match proves that provenance without repeating its execution.
                reconstruction = _interleave([
                    iter(schema_sources(name, params, observed_examples, [schema], intent_hint,
                                        budget, prior=prior, context=context)) for schema in schemas[:16]])
                for matching_source, matching_ids in itertools.islice(reconstruction, 128):
                    budget.charge(steps=1, units=len(matching_source))
                    tree, _ = ps.python_tool_definition(matching_source, name, params)
                    budget.charge(steps=sum(1 for _ in ast.walk(tree)))
                    provenance_inspected += 1
                    canonical = ast.unparse(tree.body[0]) + '\n'
                    if canonical in keep:
                        successes = [(s, sorted(set(keys + matching_ids)) if s == canonical else keys)
                                     for s, keys in successes]
                        successes.sort(key=lambda item: _hypothesis_priority(item, schemas), reverse=True)
                        break
    except RuntimeError:
        if first_fit_evaluation is not None and inquiry is None:
            post_fit_frontier_evaluations = budget.candidate_evaluations - first_fit_evaluation
    if not successes and budget.candidate_evaluations >= max_candidates:
        budget.exhausted = True
    metrics = {'candidates_tried': tried, 'ast_steps': budget.steps, 'ast_units': budget.units,
               'candidate_evaluations': budget.candidate_evaluations, 'case_evaluations': budget.case_evaluations,
               'cpu_seconds': time.process_time() - cpu, 'wall_seconds': time.perf_counter() - started,
               'candidates_deduplicated': duplicate, 'observationally_equivalent_failures': equivalent,
               'crashing_frontiers_pruned': crashes, 'budget_exhausted': budget.exhausted,
               'crashing_extensions_pruned': extensions_pruned,
               'singleton_lookups_pruned': singleton_lookups_pruned,
               'domain_distinct_hypotheses': distinct,
               'distinct_on_probed_witnesses': distinct,
               'frontier_witness_inputs': len(witness_keys),
               'frontier_domain_search_complete': len(witness_keys) == len(potential_witnesses),
               'discovery_prediction_evaluations': discovery_probes,
               'inquiry_candidate_evaluations': inquiry_evaluations,
               'inquiry_execution_reserve': min(32, max_candidates // 4) if discover else 0,
               'first_fit_candidate_evaluation': first_fit_evaluation,
               'post_fit_frontier_evaluations': post_fit_frontier_evaluations,
               'post_fit_frontier_evaluation_limit': 20 if efficient_search else None,
               'efficient_search': efficient_search,
               'provenance_candidates_inspected': provenance_inspected,
               'provenance_generation_limit': 128,
               'examples_needed': len(observed_examples), 'verification_scope': 'finite_examples',
               'mistakes': mistakes, 'cache_hits': 0}
    if not successes:
        error = ps.SynthesisError('no valid Python tool synthesized within controlled budget', mistakes)
        error.diagnostics.update(metrics)
        raise error
    source, ids = successes[0]
    status = inquiry['status'] if inquiry else 'examples_satisfied'
    if budget.exhausted:
        status = 'budget_exhausted'
    return {'name': name, 'params': params, 'source': source, 'status': status,
            'epistemic_status': 'verified_execution', 'examples_verified': len(observed_examples),
            'verified_examples': observed_examples,
            'concept_ids': [k for k in ids if k.startswith('CONCEPT|')],
            'tool_ids': [k for k in ids if k.startswith('TOOL|')],
            'schema_ids': [k for k in ids if k.startswith('SCHEMA|')],
            'ambiguity': inquiry, **metrics,
            **(search.diagnostics(source) if search is not None else {})}
