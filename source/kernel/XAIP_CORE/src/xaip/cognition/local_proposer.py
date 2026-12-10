"""Deterministic, caller-owned System-1 hypotheses using only the stdlib.

This is a small proposal grammar, not an authority or a general Python solver.
Returned code, patches and SELECTs remain untrusted: callers must send them
through ``system1_bridge.propose_batch`` before publication. No guest Python is
host-executed, no network is used, and this object owns no agent or memory.
"""
import ast
import copy
from fractions import Fraction
import itertools
import math
from pathlib import Path
import re
import json
from xaip.python_tools import RelationalSandbox, values_equal, py_call_function

_IDENTIFIER = re.compile(r'[A-Za-z][A-Za-z0-9_]{0,63}\Z')
_MAX_CASES = 32
_MAX_UNITS = 100000


def _bounded(value):
    pending = [(value, 0)]
    units = 0
    while pending:
        item, depth = pending.pop()
        units += 1
        if depth > 16 or units > _MAX_UNITS:
            return False
        if type(item) is str:
            units += len(item)
        elif type(item) is int:
            if item.bit_length() > 256:
                return False
        elif type(item) is float:
            if not math.isfinite(item):
                return False
        elif type(item) in (bool, type(None)):
            pass
        elif type(item) is list:
            if len(item) > 256:
                return False
            pending.extend((v, depth + 1) for v in item)
        elif type(item) is dict:
            if len(item) > 64 or any(type(k) is not str for k in item):
                return False
            pending.extend((v, depth + 1) for pair in item.items() for v in pair)
        else:
            return False
    return units <= _MAX_UNITS


def _cases(request):
    examples = request.get('examples')
    params = request.get('param_names')
    if not isinstance(examples, list) or not 1 <= len(examples) <= _MAX_CASES or not _bounded(examples):
        return None
    if params is None:
        first = examples[0]
        if not isinstance(first, dict) or not isinstance(first.get('args'), list):
            return None
        params = ['x'] if len(first['args']) == 1 else ['arg' + str(i) for i in range(len(first['args']))]
    if (not isinstance(params, list) or len(params) != 1 or
            any(not isinstance(p, str) or not _IDENTIFIER.fullmatch(p) for p in params)):
        return None
    observations = []
    for case in examples:
        if not isinstance(case, dict) or 'expected' not in case:
            return None
        args, kwargs = case.get('args', []), case.get('kwargs', {})
        if not isinstance(args, list) or not isinstance(kwargs, dict):
            return None
        if len(args) == 1 and not kwargs:
            observations.append((args[0], case['expected']))
        elif not args and set(kwargs) == set(params):
            observations.append((kwargs[params[0]], case['expected']))
        else:
            return None
    return params, observations


def _polynomial(points, variable):
    """Newton divided differences, expanded to a bounded exact polynomial."""
    if any(type(x) is not int or type(y) is not int for x, y in points):
        return None
    unique = {}
    for x, y in points:
        if x in unique and unique[x] != y:
            return None
        unique[x] = y
    points = sorted(unique.items())
    for degree in range(1, min(3, len(points) - 1) + 1):
        chosen = points[:degree + 1]
        differences = [Fraction(y) for _, y in chosen]
        coefficients = []
        for order in range(degree + 1):
            coefficients.append(differences[0])
            differences = [(differences[i + 1] - differences[i]) /
                           (chosen[i + order + 1][0] - chosen[i][0])
                           for i in range(len(differences) - 1)]
        if not coefficients[-1]:
            continue
        def evaluate(x):
            total, factor = Fraction(0), Fraction(1)
            for i, c in enumerate(coefficients):
                total += c * factor
                factor *= x - chosen[i][0]
            return total
        if any(evaluate(x) != y for x, y in points):
            continue
        expanded = [Fraction(0)] * (degree + 1)
        basis = [Fraction(1)]
        for i, c in enumerate(coefficients):
            for power, value in enumerate(basis):
                expanded[power] += value * c
            next_basis = [Fraction(0)] * (len(basis) + 1)
            for power, value in enumerate(basis):
                next_basis[power] -= chosen[i][0] * value
                next_basis[power + 1] += value
            basis = next_basis
        denominator = 1
        for c in expanded:
            denominator = math.lcm(denominator, c.denominator)
        integers = [int(c * denominator) for c in expanded]
        if any(abs(c).bit_length() > 256 for c in integers) or denominator.bit_length() > 256:
            return None
        terms = []
        for power in range(degree, -1, -1):
            c = integers[power]
            if c:
                factor = variable if power == 1 else variable + ' ** ' + str(power)
                terms.append(str(c) if power == 0 else '(' + str(c) + ' * ' + factor + ')')
        expression = ' + '.join(terms)
        return expression if denominator == 1 else '(' + expression + ') // ' + str(denominator)
    return None


def _strings(points, variable):
    if not all(isinstance(x, str) for x, _ in points):
        return None
    # Canonical order avoids filling the inbox with equivalent no-op chains.
    trimming = ['', 'strip', 'lstrip', 'rstrip']
    casing = ['', 'lower', 'upper', 'title', 'capitalize']
    punctuation = sorted({c for x, _ in points for c in x if not c.isalnum() and not c.isspace()})[:8]
    target_punctuation = sorted({c for _, y in points if isinstance(y, str)
                                 for c in y if not c.isalnum() and not c.isspace()})[:8]
    replacements = [(None, None)] + [(left, right) for left in punctuation
                                    for right in target_punctuation + [''] if left != right]
    for trim, case, (left, right) in itertools.product(trimming, casing, replacements):
        expression = variable
        outputs = [x for x, _ in points]
        for method in [trim, case]:
            if method:
                expression += '.' + method + '()'
                outputs = [getattr(x, method)() for x in outputs]
        if left is not None:
            expression += '.replace(' + repr(left) + ', ' + repr(right) + ')'
            outputs = [x.replace(left, right) for x in outputs]
        if all(values_equal(actual, y) for actual, (_, y) in zip(outputs, points)):
            return expression
    for delimiter in punctuation + [None]:
        for trim, case in itertools.product(trimming[:2], casing[:3]):
            expression = variable
            outputs = [x for x, _ in points]
            for method in [trim, case]:
                if method:
                    expression += '.' + method + '()'
                    outputs = [getattr(x, method)() for x in outputs]
            suffix = '.split()' if delimiter is None else '.split(' + repr(delimiter) + ')'
            parts = [x.split(delimiter) for x in outputs]
            if all(values_equal(actual, y) for actual, (_, y) in zip(parts, points)):
                return expression + suffix
            if all(isinstance(y, list) and all(type(v) is int for v in y) for _, y in points):
                try:
                    converted = [[int(v) for v in row] for row in parts]
                except ValueError:
                    continue
                if all(values_equal(actual, y) for actual, (_, y) in zip(converted, points)):
                    return '[int(part) for part in ' + expression + suffix + ']'
    return None


def _affine(equations):
    """Solve total = a * sum(values) + b * count, without output lookup."""
    if not equations:
        return None
    for first, second in itertools.combinations(equations, 2):
        x, n, y = first
        u, m, z = second
        determinant = x * m - u * n
        if determinant:
            a = Fraction(y * m - z * n, determinant)
            b = Fraction(x * z - u * y, determinant)
            if all(a * v + b * count == expected for v, count, expected in equations):
                return a, b
            return None
    x, n, y = equations[0]
    if x:
        a = Fraction(y, x)
        if all(a * v == expected for v, _, expected in equations):
            return a, Fraction(0)
    return None


def _affine_expression(expression, a, b):
    if a.denominator != 1 or b.denominator != 1 or max(abs(a.numerator), abs(b.numerator)).bit_length() > 256:
        return None
    scaled = expression if a == 1 else '(' + expression + ' * ' + str(a.numerator) + ')'
    return scaled if not b else '(' + scaled + ' + ' + str(b.numerator) + ')'


def _accumulator(points, variable):
    if not all(isinstance(rows, list) and isinstance(expected, dict) and
               all(type(v) is int for v in expected.values()) and
               all(isinstance(row, dict) for row in rows) for rows, expected in points):
        return None
    rows = [row for values, _ in points for row in values]
    if not rows:
        return None
    columns = sorted(set.intersection(*(set(row) for row in rows)))[:16]
    keys = [k for k in columns if all(isinstance(row[k], str) for row in rows)][:4]
    numbers = [k for k in columns if all(type(row[k]) is int for row in rows)][:4]
    flags = [k for k in columns if all(type(row[k]) is bool for row in rows)][:4]
    filters = [(None, None)] + [(k, value) for k in flags for value in (True, False)]
    for key, number, (flag, value) in itertools.product(keys, numbers, filters):
        equations = []
        for values, expected in points:
            totals = {}
            for row in values:
                if flag is not None and row[flag] != value:
                    continue
                old = totals.get(row[key], (0, 0))
                totals[row[key]] = (old[0] + row[number], old[1] + 1)
            if set(totals) != set(expected):
                break
            equations.extend((total, count, expected[k]) for k, (total, count) in totals.items())
        else:
            coefficients = _affine(equations)
            if coefficients is None:
                continue
            transformed = _affine_expression('row[' + repr(number) + ']', *coefficients)
            if transformed is None:
                continue
            lines = ['acc = {}', 'for row in ' + variable + ':']
            indent = '    '
            if flag is not None:
                lines.append(indent + 'if row[' + repr(flag) + '] == ' + repr(value) + ':')
                indent += '    '
            lines += [indent + 'key = row[' + repr(key) + ']',
                      indent + 'acc[key] = acc.get(key, 0) + ' + transformed, 'return acc']
            return '\n'.join(lines)
    return None


def _body(points, parameter):
    expression = _polynomial(points, parameter) or _strings(points, parameter)
    return 'return ' + expression if expression is not None else _accumulator(points, parameter)


def default_local_proposer(request):
    """Return untrusted candidates from a fresh caller-owned default grammar."""
    return LocalSystem1Proposer()(request)


class LocalSystem1Proposer:
    """A stateless bounded callable; mutation and promotion remain caller-owned.

    The grammar covers degree 1..3 integer polynomials, common string methods,
    delimiter parsing, owned dictionary reductions, doctested sibling helpers,
    and simple joined/grouped table summaries. Unsupported inputs abstain.
    """
    def __init__(self, max_proposals=24):
        if type(max_proposals) is not int or not 1 <= max_proposals <= 24:
            raise ValueError('max_proposals must be an integer in 1..24')
        self.max_proposals = max_proposals

    def __call__(self, request):
        if not isinstance(request, dict):
            raise ValueError('local proposer request must be a dictionary')
        kind = request.get('kind')
        if kind == 'code':
            result = self._code(request)
        elif kind == 'multifile_patch':
            roots = request.get('roots', [request.get('root_dir')])
            if not isinstance(roots, list) or not 1 <= len(roots) <= 8:
                return []
            result = []
            for root in roots:
                if root is not None:
                    result.extend(self._patch(root, request.get('goals')))
        elif kind == 'relational_sql':
            result = self._sql(request)
        elif kind == 'brain_cycle':
            result = self._brain(request)
        else:
            result = []
        # Every invocation returns independent values; no proposal is retained.
        return copy.deepcopy(result[:self.max_proposals])

    def _code(self, request):
        name = request.get('tool_name')
        cases = _cases(request)
        if cases is None or not isinstance(name, str) or not _IDENTIFIER.fullmatch(name):
            return []
        params, observations = cases
        body = _body(observations, params[0])
        if body is None:
            return []
        source = 'def ' + name + '(' + params[0] + '):\n' + '\n'.join('    ' + line for line in body.splitlines()) + '\n'
        return [{'kind': 'code', 'tool_name': name, 'param_names': params,
                 'source': source, 'examples': copy.deepcopy(request['examples'])}]

    def _patch(self, root, goals):
        from xaip.directory_perception import containment_from_directory, checked_python_function_tests
        zone = containment_from_directory(root, goals=goals)
        files, _ = zone._scan()
        modules = {Path(path).stem: data.decode('utf-8-sig') for path, data in sorted(files.items())
                   if '/' not in path and path.endswith('.py') and not Path(path).name.startswith('test_')
                   and Path(path).name != 'conftest.py' and len(data) <= _MAX_UNITS}
        if not 1 <= len(modules) <= 8:
            return []
        tests = {}
        for check in zone._spec['predicates'].values():
            if check['check'] == 'py_function_tests':
                tests.setdefault(check['path'], {}).setdefault(check['function'], []).extend(copy.deepcopy(check['tests']))
        trees = {}
        for name, source in modules.items():
            try:
                trees[name] = ast.parse(source)
            except SyntaxError:
                return []
        changed = set()
        # First repair grounded leaves; later passes see repaired sibling outputs.
        for _ in range(3):
            progress = False
            for module, tree in trees.items():
                path = module + '.py'
                for function in tree.body:
                    if not isinstance(function, ast.FunctionDef):
                        continue
                    cases = tests.get(path, {}).get(function.name)
                    if not cases or len(cases) > _MAX_CASES:
                        continue
                    params = [arg.arg for arg in function.args.posonlyargs + function.args.args]
                    observations = _cases({'examples': cases, 'param_names': params})
                    if observations is None or function.args.defaults or function.args.kwonlyargs:
                        continue
                    try:
                        if checked_python_function_tests(modules[module].encode(), function.name, cases, module_resolver=modules):
                            continue
                    except (ValueError, TypeError, RuntimeError):
                        pass
                    body = _body(observations[1], params[0])
                    # Preserve an existing helper dependency where its output
                    # explains the target through a general affine operation.
                    helpers = [node for node in ast.walk(function) if isinstance(node, ast.Call) and
                               isinstance(node.func, ast.Name) and node.func.id not in {'sum', 'int', 'len'} and
                               len(node.args) == 1 and isinstance(node.args[0], ast.Name) and node.args[0].id == params[0]]
                    imports = {alias.asname or alias.name: (node.module, alias.name)
                               for node in tree.body if isinstance(node, ast.ImportFrom) for alias in node.names}
                    for helper in helpers[:4]:
                        owner, target = imports.get(helper.func.id, (module, helper.func.id))
                        if owner not in modules:
                            continue
                        features = []
                        try:
                            for value, expected in observations[1]:
                                actual = py_call_function(modules[owner].encode(), target, [value], module_resolver=modules)
                                features.append((actual, expected))
                        except (ValueError, TypeError, RuntimeError):
                            continue
                        if all(type(x) is int and type(y) is int for x, y in features):
                            affine = _affine([(x, 1, y) for x, y in features])
                            expression = _affine_expression(ast.unparse(helper), *affine) if affine else None
                            if expression is not None:
                                body = 'return ' + expression
                                break
                    if body is None:
                        continue
                    old = copy.deepcopy(function.body)
                    doc = function.body[:1] if ast.get_docstring(function, clean=False) is not None else []
                    function.body = doc + ast.parse(body).body
                    proposed = ast.unparse(ast.fix_missing_locations(tree)) + '\n'
                    resolver = dict(modules, **{module: proposed})
                    from xaip.python_tools import reserve_search_candidate
                    reserve_search_candidate()
                    try:
                        valid = checked_python_function_tests(proposed.encode(), function.name, cases, module_resolver=resolver)
                    except (ValueError, TypeError, RuntimeError):
                        valid = False
                    if not valid:
                        function.body = old
                        continue
                    modules[module] = proposed
                    changed.add(module)
                    progress = True
            if not progress:
                break
        if not changed:
            return []
        return [{'kind': 'multifile_patch', 'root_dir': str(zone.root),
                 'patches': {name + '.py': modules[name] for name in sorted(changed)}}]

    def _sql(self, request):
        sources = request.get('sources')
        expected = request.get('expected_rows', request.get('query'))
        if isinstance(expected, dict):
            expected = expected.get('expected')
        if not isinstance(sources, dict) or not 1 <= len(sources) <= 8:
            return []
        if expected is not None and (not isinstance(expected, list) or not expected or not _bounded(expected)):
            return []
        with RelationalSandbox(sources, root=request.get('root'), max_steps=100000, max_input_rows=10000,
                               max_join_rows=100000, max_bytes=4000000) as engine:
            schemas = {table['name']: table['columns'] for table in engine.tables}
            statements = self._selects(engine, schemas, expected)
            proposals = []
            # Proposal discovery has its own finite read-only VM allowance.
            remaining = 100000
            for sql in statements[:24]:
                if remaining < 1:
                    break
                engine.max_steps = remaining
                try:
                    result = engine.execute(sql)
                except (ValueError, RuntimeError):
                    continue
                finally:
                    remaining -= max(1, engine.last_execution_steps)
                rows = result['rows']
                if expected is not None and not values_equal(rows, expected):
                    continue
                proposals.append({'kind': 'relational_sql', 'sql': sql, 'sources': {name: str(path) for name, path in sources.items()},
                                  'expected_rows': copy.deepcopy(rows if expected is None else expected)})
                if expected is not None or len(proposals) >= self.max_proposals:
                    break
            return proposals

    @staticmethod
    def _selects(engine, schemas, expected):
        names = sorted(schemas)
        aliases = {name: 't' + str(i) for i, name in enumerate(names)}
        def column(name, key):
            return aliases[name] + '.' + key
        numeric, text, flags = [], [], []
        for name in names:
            data = engine._data[name.casefold()]
            for key in schemas[name]:
                values = [row[schemas[name].index(key)] for row in data]
                if values and all(type(v) in (int, float, bool) for v in values):
                    if key == 'id' or key.endswith('_id'):
                        continue
                    if set(values) <= {0, 1}:
                        flags.append((name, key))
                    else:
                        numeric.append((name, key))
                elif values and all(isinstance(v, str) for v in values):
                    text.append((name, key))
        numeric, text, flags = numeric[:8], text[:8], flags[:4]
        if expected is None:
            keys = [key for _, key in text[:2]]
            metrics = ['total']
        else:
            keys = [key for key, value in expected[0].items() if isinstance(value, str)]
            metrics = [key for key in expected[0] if key not in keys]
            if len(metrics) != 1 or any(not _IDENTIFIER.fullmatch(key) for key in keys + metrics):
                return []
        groups = [(name, key) for key in keys for name in names if key in schemas[name]]
        if len(groups) != len(keys):
            return []
        root = groups[0][0] if groups else names[0]
        joined = [root]
        joins = []
        while len(joined) < len(names):
            found = None
            for new in names:
                if new in joined:
                    continue
                for old in joined:
                    old_singular = old[:-1] if old.endswith('s') else old
                    new_singular = new[:-1] if new.endswith('s') else new
                    if 'id' in schemas[old] and old_singular + '_id' in schemas[new]:
                        found = (new, old, 'id', old_singular + '_id')
                    elif 'id' in schemas[new] and new_singular + '_id' in schemas[old]:
                        found = (new, old, new_singular + '_id', 'id')
                    else:
                        shared = sorted(set(schemas[old]) & set(schemas[new]) - {'id'})
                        shared = [key for key in shared if key.endswith('_id')]
                        if shared:
                            found = (new, old, shared[0], shared[0])
                    if found:
                        break
                if found:
                    break
            if not found:
                break
            new, old, old_key, new_key = found
            joins.append(' JOIN ' + new + ' ' + aliases[new] + ' ON ' +
                         column(old, old_key) + ' = ' + column(new, new_key))
            joined.append(new)
        # Name-grounded differences come first for conventional net summaries.
        differences = [(a, b) for a, b in itertools.permutations(numeric, 2)
                       if a[0] != b[0] and a[1] == b[1]]
        expressions = ['SUM(' + column(*a) + ' - ' + column(*b) + ')' for a, b in differences]
        expressions += ['SUM(' + column(*item) + ')' for item in numeric]
        expressions += ['COUNT(*)']
        if expected is None or metrics[0].casefold() not in {'net', 'balance', 'profit'}:
            expressions = ['SUM(' + column(*item) + ')' for item in numeric] + expressions
        where = [' WHERE ' + column(name, key) + ' = 1' for name, key in flags]
        where += ['', *[' WHERE ' + column(name, key) + ' = 0' for name, key in flags]]
        selected = ', '.join(column(*group) + ' AS ' + group[1] for group in groups)
        suffix = (' GROUP BY ' + ', '.join(column(*group) for group in groups) +
                  ' ORDER BY ' + ', '.join(column(*group) for group in groups)) if groups else ''
        statements = []
        for expression, condition in itertools.product(expressions, where):
            required = [name for name in names if aliases[name] + '.' in expression + condition + selected]
            if any(name not in joined for name in required):
                continue
            sql = 'SELECT ' + (selected + ', ' if selected else '') + expression + ' AS ' + metrics[0]
            sql += ' FROM ' + root + ' ' + aliases[root] + ''.join(joins) + condition + suffix
            if sql not in statements:
                statements.append(sql)
            if len(statements) >= 24:
                break
        return statements

    def _brain(self, request):
        from xaip.cli import _checked_path
        root = _checked_path(request.get('workspace'), directory=True, must_exist=True)
        paths = [_checked_path(p, must_exist=True) for p in sorted((root / 'inbox/tables').iterdir())
                 if p.is_file() and p.suffix.lower() in {'.csv', '.json'}]
        fresh = request.get('fresh_tables')
        if fresh is not None:
            paths = [p for p in paths if p.relative_to(root).as_posix() in fresh]
        result = []
        for path in paths[:8]:
            if not _IDENTIFIER.fullmatch(path.stem):
                continue
            proposals = self._sql({'sources': {path.stem: path}, 'kind': 'relational_sql'})
            for proposal in proposals[:2]:
                proposal['sources'] = {path.stem: path.relative_to(root).as_posix()}
                result.append(proposal)
        if len(paths) > 1:
            sources = {p.stem: p for p in paths[:8] if _IDENTIFIER.fullmatch(p.stem)}
            for proposal in self._sql({'sources': sources, 'kind': 'relational_sql'})[:2]:
                proposal['sources'] = {name: Path(p).relative_to(root).as_posix() for name, p in sources.items()}
                result.append(proposal)
        return result
