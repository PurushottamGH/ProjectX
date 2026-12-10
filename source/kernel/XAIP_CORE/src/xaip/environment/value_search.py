"""Bounded bottom-up search fed by the sandbox's actual observation vectors.

The caller evaluates and counts every yielded program. This module never executes
guest Python. Only distinct, entirely successful vectors enter the composition
frontier; partial vectors remain available for predicate-guided return trees.
"""
import ast
import copy
from functools import lru_cache
import re


def _decode(key):
    kind, value = key
    if kind == 'dict':
        return {_decode(k): _decode(v) for k, v in value}
    if kind in ('list', 'tuple', 'set', 'frozenset'):
        return {'list': list, 'tuple': tuple, 'set': set, 'frozenset': frozenset}[kind](_decode(v) for v in value)
    return value


class ValueSearch:
    def __init__(self, name, params, examples, concepts, budget, active_inquiry=False,
                 intent_hint=None, min_constant_support=1):
        self.name, self.params, self.budget = name, params, budget
        self.examples = [{'args': list(case.get('args', [])) + [case.get('kwargs', {})[p]
                         for p in params[len(case.get('args', [])):]], 'expected': case['expected']}
                         for case in examples]
        self.concepts = [c for c in concepts if c.get('arity') == 1 and c.get('kind') in (None, 'expression')][:32]
        self.pool, self.partial, self.predicates = {}, {}, {}
        self.active_inquiry = active_inquiry
        self.intent_hint = intent_hint or ''
        self.min_constant_support = min_constant_support
        self.alternatives = {}
        self.expanded, self.sent, self.depths = set(), set(), {}
        self.full = (1 << len(examples)) - 1
        self.equivalent = 0
        self.numeric_input = all(type(v) in (int, float) for case in self.examples for v in case['args'])
        self.goal = type(examples[0]['expected'])
        self.goal_items = [v for case in examples if type(case['expected']) is list for v in case['expected']][:64]

    def _constant_expression(self, expression):
        try:
            return type(ast.literal_eval(expression)) in (str, bool, int, float, type(None))
        except (ValueError, TypeError, SyntaxError):
            return False

    def _branch_supported(self, expression, mask):
        if self.min_constant_support <= 1 or not self._constant_expression(expression):
            return True
        from .python_sandbox import _observation_key
        arguments = {_observation_key(case['args']) for i, case in enumerate(self.examples) if mask & (1 << i)}
        return len(arguments) >= self.min_constant_support

    @staticmethod
    def _structure(expression):
        tree = ast.parse(expression, mode='eval')
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant):
                node.value = type(node.value).__name__
        return ast.dump(tree)

    def source(self, expression):
        return f"def {self.name}({', '.join(self.params)}):\n    return {expression}\n"

    def observe(self, source, ids, vector):
        from .python_sandbox import _parse_ast, _observation_key
        tree = _parse_ast(source)
        body = tree.body[0].body
        if len(body) != 1 or not isinstance(body[0], ast.Return) or len(vector) != len(self.examples):
            return
        expression = ast.unparse(body[0].value)
        depth = self.depths.get(expression, 0 if expression in self.params else 1)
        coverage = sum(1 << i for i, (value, case) in enumerate(zip(vector, self.examples))
                       if value == ('value', _observation_key(case['expected'])))
        if coverage and self._branch_supported(expression, coverage):
            previous = self.partial.get(coverage)
            candidate = (expression, list(ids))
            if previous is None or (len(expression), expression) < (len(previous[0]), previous[0]):
                self.partial[coverage] = candidate
        if all(v[0] == 'value' and v[1][0] == 'bool' for v in vector):
            mask = sum(1 << i for i, v in enumerate(vector) if v[1][1])
            if mask not in (0, self.full):
                self.predicates.setdefault(mask, (expression, list(ids)))
        if not all(v[0] == 'value' for v in vector):
            return
        if vector in self.pool:
            self.equivalent += 1
            # Finite-example equivalence is not domain equivalence. Preserve a
            # bounded representative of each AST structure for active discovery.
            if self.active_inquiry and len(self.alternatives) < 128:
                structure = self._structure(expression)
                key = (vector, structure)
                variants = sum(k[0] == vector for k in self.alternatives)
                if (structure != self._structure(self.pool[vector][0])
                        and key not in self.alternatives and variants < 4):
                    self.budget.charge(units=len(expression) + len(vector))
                    self.alternatives[key] = (expression, [_decode(v[1]) for v in vector], list(ids), depth)
            return
        if len(self.pool) >= 256:
            return
        self.budget.charge(units=len(expression) + len(vector))
        values = [_decode(v[1]) for v in vector]
        self.pool[vector] = (expression, values, list(ids), depth)

    def _emit(self, expression, ids=(), depth=1):
        from .python_sandbox import _parse_ast
        expression = ast.unparse(_parse_ast(expression, 'eval').body)
        if expression in self.sent or len(expression) > 3000:
            return
        self.sent.add(expression)
        self.depths[expression] = depth
        yield self.source(expression), list(ids)

    def _string_chains(self, expression, values):
        """Bounded compatible chains from operation hints and a generic grammar."""
        methods = re.findall(r'\b(strip|lstrip|rstrip|lower|upper|replace)\b', self.intent_hint.lower())[:3]
        quoted = [m.group(2) for m in re.finditer(r"(['\"])(.*?)\1", self.intent_hint)][:8]
        pairs = [(quoted[0], quoted[1])] if len(quoted) >= 2 else []
        pairs += [(old, new) for old, new in ((' ', '_'), ('-', '_'), ('_', '-'))
                  if any(old in value for value in values)]
        pairs = list(dict.fromkeys(pairs))[:4]
        if methods:
            result = '(' + expression + ')'
            valid = True
            for method in methods:
                if method == 'replace':
                    if not pairs:
                        valid = False
                        break
                    result += f'.replace({pairs[0][0]!r}, {pairs[0][1]!r})'
                else:
                    result += '.' + method + '()'
            if valid:
                yield result
        for trim in ('strip', 'lstrip', 'rstrip'):
            for case in ('lower', 'upper'):
                result = f'({expression}).{trim}().{case}()'
                yield result
                for old, new in pairs:
                    yield result + f'.replace({old!r}, {new!r})'

    def _transforms(self, expression, values, ids, depth):
        from .python_sandbox import _normalize_expression, _parse_ast
        if depth >= 4:
            return
        wrapped = '(' + expression + ')'
        for concept in self.concepts:
            normalized = _normalize_expression(_parse_ast(concept['template'], 'eval').body,
                                                {'p0': _parse_ast(expression, 'eval').body})
            yield ast.unparse(normalized), sorted(set(ids + [concept['id']]))
        if all(type(v) is str for v in values):
            if self.goal is str and self.min_constant_support > 1:
                for chained in self._string_chains(expression, values):
                    yield chained, ids
            separators = [separator for separator in (',', ';', '|', ':', '/', '\t', ' ')
                          if any(separator in value for value in values)]
            if self.goal in (int, float, list):
                for separator in separators:
                    yield f'{wrapped}.split({separator!r})', ids
                yield f'{wrapped}.split()', ids
                yield f'int({wrapped})', ids
                yield f'float({wrapped})', ids
            methods = ('strip', 'lower', 'upper', 'lstrip', 'rstrip') if self.min_constant_support > 1 else ('strip', 'lower', 'upper')
            for method in methods:
                yield f'{wrapped}.{method}()', ids
            for old, new in ((' ', '_'), ('-', '_'), ('_', '-')):
                if any(old in value for value in values):
                    yield f'{wrapped}.replace({old!r}, {new!r})', ids
            if self.goal is str:
                for separator in separators:
                    yield f'{wrapped}.split({separator!r})', ids
        if all(type(v) in (list, tuple) for v in values):
            items = [item for value in values for item in value]
            local = 'element'
            occupied = {node.id for node in ast.walk(_parse_ast(expression, 'eval')) if isinstance(node, ast.Name)} | set(self.params)
            while local in occupied:
                local += 'value'
            if items and all(type(v) is str for v in items):
                if self.goal in (int, float) or self.goal is list and all(type(v) in (int, float) for v in self.goal_items):
                    for conversion in ('int', 'float'):
                        yield f'[{conversion}({local}.strip()) for {local} in {wrapped} if {local}.strip()]', ids
                for method in ('strip', 'lower', 'upper'):
                    yield f'[{local}.{method}() for {local} in {wrapped}]', ids
                yield f'[{local} for {local} in {wrapped} if {local}]', ids
                if self.goal is str:
                    for separator in (' ', ',', '-', '_', ''):
                        yield f'{separator!r}.join({wrapped})', ids
            if all(type(v) in (int, float) for v in items):
                for operation in ('sum', 'min', 'max'):
                    yield f'{operation}({wrapped})', ids
                if self.goal is list:
                    yield f'sorted({wrapped})', ids
                    yield f'[{local} * {local} for {local} in {wrapped}]', ids
            yield f'len({wrapped})', ids
        if all(type(v) is dict for v in values):
            for method in ('values', 'keys'):
                yield f'list({wrapped}.{method}())', ids
            keys = sorted(set.intersection(*(set(v) for v in values)), key=repr)[:8]
            for key in keys:
                yield f'{wrapped}[{key!r}]', ids
        if self.numeric_input and all(type(v) in (int, float) for v in values) and depth <= 1:
            yield f'-{wrapped}', ids
            for constant in (2, 3, 1, 10, 5, 7):
                yield f'{wrapped} * {constant}', ids
                yield f'{wrapped} + {constant}', ids
                yield f'{wrapped} - {constant}', ids

    def _predicate_expressions(self):
        for index, param in enumerate(self.params):
            values = [case['args'][index] for case in self.examples]
            if all(type(v) in (int, float) for v in values):
                for constant in sorted(set(values), reverse=True)[:16]:
                    yield f'{param} >= {constant!r}'
                for constant in sorted(set(values))[:16]:
                    for operation in ('<', '<=', '>', '=='):
                        yield f'{param} {operation} {constant!r}'
            elif all(type(v) in (str, list, tuple, dict) for v in values):
                yield f'len({param}) == 0'
                if all(type(v) is str for v in values):
                    for value in sorted(set(values))[:8]:
                        yield f'{param} == {value!r}'
                        yield f'{value!r} in {param}'

    def _abduce(self):
        if len(self.partial) < 2 or not self.predicates:
            return None
        partials = sorted(self.partial.items(), key=lambda pair: (len(pair[1][0]), pair[1][0]))
        predicates = list(self.predicates.items())[:64]
        states, work = [0], [0]
        class LocalBound(Exception):
            pass
        def charge():
            work[0] += 1
            self.budget.charge(steps=1)
            if work[0] > 16384:
                raise LocalBound
        @lru_cache(maxsize=256)
        def solve(mask, remaining):
            states[0] += 1
            charge()
            if states[0] > 256:
                raise LocalBound
            for coverage, (expression, ids) in partials:
                charge()
                if mask & coverage == mask and self._branch_supported(expression, mask):
                    return (1, len(expression), ('return', expression, ids))
            if remaining <= 1:
                return None
            best = None
            for truth, (predicate, predicate_ids) in predicates:
                charge()
                yes, no = mask & truth, mask & ~truth
                if not yes or not no:
                    continue
                for coverage, (expression, ids) in partials:
                    charge()
                    if yes & coverage != yes or not self._branch_supported(expression, yes):
                        continue
                    tail = solve(no, remaining - 1)
                    if tail is None:
                        continue
                    candidate = (tail[0] + 1, tail[1] + len(predicate) + len(expression),
                                 ('if', predicate, expression, sorted(set(ids + predicate_ids)), tail[2]))
                    if best is None or candidate[:2] < best[:2]:
                        best = candidate
            return best
        try:
            solution = solve(self.full, 4)
        except LocalBound:
            return None
        if solution is None or solution[0] < 2:
            return None
        ids = set()
        def build(node):
            if node[0] == 'return':
                ids.update(node[2])
                return ast.Return(value=ast.parse(node[1], mode='eval').body)
            _, predicate, expression, references, tail = node
            ids.update(references)
            return ast.If(test=ast.parse(predicate, mode='eval').body,
                          body=[ast.Return(value=ast.parse(expression, mode='eval').body)], orelse=[build(tail)])
        function = ast.parse(self.source('None')).body[0]
        function.body = [build(solution[2])]
        source = ast.unparse(ast.fix_missing_locations(function)) + '\n'
        return source, sorted(ids)

    def _distance(self, values):
        if self.goal in (int, float):
            if all(type(v) in (int, float) for v in values):
                return 4 if not self.numeric_input else 0
            if all(type(v) in (list, tuple) and all(type(x) in (int, float) for x in v) for v in values):
                return 0
            if all(type(v) in (list, tuple) for v in values):
                return 1
            return 2
        if self.goal is list:
            return 0 if all(type(v) in (list, tuple) for v in values) else 1
        return 0 if all(type(v) is self.goal for v in values) else 1

    def candidates(self):
        # Seed constants as partial solutions. They acquire coverage only after
        # being evaluated by the caller's sandbox, just like any other program.
        outputs = [case['expected'] for case in self.examples]
        scalar = (len({type(value) for value in outputs}) == 1
                  and all(type(value) in (str, bool, int, float) or value is None for value in outputs))
        constants = sorted({repr(value) for value in outputs})[:16] if scalar else []
        # Unique numeric observations are regression targets, not evidence for
        # literal output classes. Seeding them would fit arbitrary examples by
        # stitching a lookup table before a reusable expression is discovered.
        if len(constants) > 1 and (self.goal not in (int, float) or len(constants) < len(outputs)):
            for expression in constants:
                mask = sum(1 << i for i, value in enumerate(outputs) if repr(value) == expression)
                if self._branch_supported(expression, mask):
                    yield from self._emit(expression)
        for param in self.params:
            yield from self._emit(param, depth=0)
        # Label classification benefits from partitioning before composition.
        classify = (scalar and 1 < len(constants) <= 8 and (self.goal in (str, bool) or len(constants) < len(outputs))
                    and all(self._branch_supported(expression, sum(1 << i for i, value in enumerate(outputs)
                            if repr(value) == expression)) for expression in constants))
        if classify:
            for predicate in self._predicate_expressions():
                yield from self._emit(predicate)
                solution = self._abduce()
                if solution is not None:
                    yield solution
                    break
        for _ in range(64):
            frontier = [(vector, entry) for vector, entry in self.pool.items()
                        if vector not in self.expanded and entry[3] < 4]
            frontier += [(key, entry) for key, entry in self.alternatives.items()
                         if key not in self.expanded and entry[3] < 4]
            if not frontier:
                break
            vector, (expression, values, ids, depth) = min(frontier, key=lambda pair: (
                self._distance(pair[1][1]), pair[1][3], len(pair[1][0]), pair[1][0]))
            self.expanded.add(vector)
            for transformed, references in self._transforms(expression, values, ids, depth):
                yield from self._emit(transformed, references, depth + 1)
            solution = self._abduce()
            if solution is not None:
                yield solution
        if not classify:
            for predicate in self._predicate_expressions():
                yield from self._emit(predicate)
                solution = self._abduce()
                if solution is not None:
                    yield solution
                    break

    def diagnostics(self, source):
        from .python_sandbox import _parse_ast
        body = _parse_ast(source).body[0].body
        branches = sum(isinstance(node, ast.Return) for statement in body for node in ast.walk(statement))
        expression = ast.unparse(body[0].value) if len(body) == 1 and isinstance(body[0], ast.Return) else ''
        return {'value_vectors_explored': len(self.pool), 'value_vectors_deduplicated': self.equivalent,
                'value_structure_alternatives': len(self.alternatives),
                'composition_depth': self.depths.get(expression, 0),
                'piecewise_branches': branches if branches > 1 else 0}
