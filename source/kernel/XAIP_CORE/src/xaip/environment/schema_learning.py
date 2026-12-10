"""Bounded typed anti-unification of canonical pure expressions.

Schema holes are AST substitutions, never text replacement. Correlated differences
share a slot. Library identities exclude learned support and binding frequencies.
"""
import ast
import copy
import heapq
import re

from xaip.kernel.kernel import canon, sha

MAX_SCHEMAS = 64
MAX_PROGRAMS = 64
MAX_HOLES = 12
MAX_SUBTREES = 24
DESCRIPTION_LENGTH = 'reusable-symbol-v1'
STRING_METHOD_ARITIES = {
    'strip': (0, 1), 'lstrip': (0, 1), 'rstrip': (0, 1),
    'lower': (0,), 'upper': (0,), 'casefold': (0,),
    'capitalize': (0,), 'title': (0,), 'swapcase': (0,),
    'replace': (2, 3), 'isdigit': (0,), 'isalpha': (0,),
    'split': (0, 1, 2), 'rsplit': (0, 1, 2),
}


def _size(node):
    return sum(1 for _ in ast.walk(node)) if isinstance(node, ast.AST) else 1


def _type(node):
    if isinstance(node, ast.Constant):
        return {int: 'int', float: 'float', str: 'str', bool: 'bool', type(None): 'none'}.get(type(node.value), 'any')
    if isinstance(node, ast.Compare) or isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return 'bool'
    if isinstance(node, ast.BoolOp):
        # Python and/or return an operand, not a coerced boolean. Mixed or
        # unknown operands must remain permissive for receiver validation.
        tags = {_type(value) for value in node.values}
        return next(iter(tags)) if len(tags) == 1 else 'number' if tags <= {'int', 'float', 'number', 'bool'} else 'any'
    if isinstance(node, (ast.List, ast.ListComp)):
        return 'list'
    if isinstance(node, ast.BinOp):
        left, right = _type(node.left), _type(node.right)
        if {left, right} <= {'int', 'float', 'number', 'bool'}:
            return 'number'
        if isinstance(node.op, ast.Add) and left == right and left in ('str', 'list'):
            return left
        if isinstance(node.op, ast.Mult):
            if left in ('str', 'list') and right in ('int', 'bool'):
                return left
            if right in ('str', 'list') and left in ('int', 'bool'):
                return right
        if isinstance(node.op, ast.Mod) and left == 'str':
            return 'str'
        return 'any'
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        tag = _type(node.operand)
        return tag if tag in ('int', 'float', 'number') else 'any'
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        return {'int': 'int', 'float': 'float', 'abs': 'number', 'sum': 'number', 'len': 'int'}.get(node.func.id, 'any')
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in STRING_METHOD_ARITIES:
        return ('bool' if node.func.attr in ('isdigit', 'isalpha') else
                'list' if node.func.attr in ('split', 'rsplit') else 'str')
    return 'any'


def _source_programs(source):
    """Lower pure return-only conditionals without executing observed source."""
    from .python_sandbox import extract_ast_concepts, safe_python_ast
    result = extract_ast_concepts(source)
    tree = safe_python_ast(source)

    def expression(body):
        if len(body) == 1 and isinstance(body[0], ast.Return) and body[0].value is not None:
            return copy.deepcopy(body[0].value)
        if body and isinstance(body[0], ast.If):
            branch, tail = body[0], body[1:]
            # Branches must return; only a missing else may fall through.
            if branch.orelse and tail:
                raise ValueError('conditional has statements after its else')
            return ast.IfExp(test=copy.deepcopy(branch.test), body=expression(branch.body),
                             orelse=expression(branch.orelse or tail))
        raise ValueError('conditional is not a pure return tree')

    for function in tree.body:
        if not isinstance(function, ast.FunctionDef):
            continue
        body = list(function.body)
        if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
            body = body[1:]
        if not any(isinstance(node, ast.If) for node in body):
            continue
        try:
            lowered = copy.deepcopy(function)
            lowered.body = [ast.Return(value=expression(body))]
            lowered_source = ast.unparse(ast.fix_missing_locations(ast.Module(body=[lowered], type_ignores=[])))
            for program in extract_ast_concepts(lowered_source):
                if program not in result:
                    result.append(program)
        except ValueError:
            continue
    return result


def _expression(source, arity):
    try:
        return ast.parse(source, mode='eval').body
    except SyntaxError:
        programs = _source_programs(source)
        if len(programs) != 1 or programs[0]['arity'] != arity or programs[0].get('kind') == 'imperative_loop':
            raise ValueError('schema input requires one pure expression or function')
        return ast.parse(programs[0]['template'], mode='eval').body


def _template_cost(template, holes, model=None):
    tree = ast.parse(template, mode='eval').body
    # A typed substitution symbol has one AST token. Load contexts on generated
    # placeholder Names are encoding details, not extra learned structure.
    names = {hole['name'] for hole in holes if hole['kind'] == 'expression'}
    cost = _size(tree) - sum(isinstance(node, ast.Name) and node.id in names for node in ast.walk(tree))
    # The reusable-symbol codebook assigns a slot reference half an AST token;
    # its typed payload is charged in each binding. This is a declared structural
    # description-length score, not a claim about serialized JSON byte savings.
    if model == DESCRIPTION_LENGTH:
        cost -= 0.5 * sum(len(hole['paths']) for hole in holes)
    return cost


def _useful_structure(template, retained):
    if retained >= 8:
        return True
    tree = ast.parse(template, mode='eval').body
    # A comparison and its two branches form a reusable relational skeleton.
    # A single constant wrapper (x + slot, abs(slot), etc.) still has no such
    # structure and cannot qualify merely by changing the scoring convention.
    return (isinstance(tree, ast.IfExp) and isinstance(tree.test, ast.Compare)
            and any(isinstance(node, ast.Name) and re.fullmatch(r'p\d+', node.id)
                    for node in ast.walk(tree.test)))


def anti_unify(left, right, arity=1):
    """Return a schema or None when no useful structural compression exists."""
    from . import imperative_schema
    if imperative_schema.block(left, arity) is not None or imperative_schema.block(right, arity) is not None:
        return imperative_schema.anti_unify(left, right, arity)
    a, b = _expression(left, arity), _expression(right, arity)
    if ast.dump(a) == ast.dump(b):
        return None
    holes, memo, bindings = [], {}, [[], []]
    retained = [0]

    def hole(x, y, path, kind='expression'):
        if kind == 'expression':
            tx, ty = _type(x), _type(y)
            tag = tx if tx == ty else 'number' if {tx, ty} <= {'int', 'float', 'number'} else 'any'
            values = [ast.unparse(x), ast.unparse(y)]
        else:
            tag, values = kind, [type(x).__name__, type(y).__name__] if kind == 'operator' else [x, y]
        identity = (kind, tag, tuple(values))
        index = memo.get(identity)
        if index is None:
            index = len(holes)
            memo[identity] = index
            holes.append({'name': 'slot_' + str(index), 'type': tag, 'kind': kind, 'paths': []})
            if kind == 'operator':
                holes[-1]['family'] = type(x).__bases__[0].__name__
            for i, value in enumerate(values):
                bindings[i].append(value)
        holes[index]['paths'].append(list(path))
        if kind == 'expression':
            return ast.Name(id=holes[index]['name'], ctx=ast.Load())
        if kind == 'operator':
            return copy.deepcopy(x)
        return holes[index]['name']

    def walk(x, y, path=()):
        if isinstance(x, ast.AST) and isinstance(y, ast.AST):
            if ast.dump(x) == ast.dump(y):
                retained[0] += _size(x)
                return copy.deepcopy(x)
            if isinstance(x, (ast.operator, ast.cmpop, ast.unaryop)) and isinstance(y, type(x).__bases__[0]):
                return hole(x, y, path, 'operator')
            if isinstance(x, ast.Constant) or type(x) is not type(y):
                if isinstance(x, ast.expr) and isinstance(y, ast.expr):
                    return hole(x, y, path)
                raise ValueError('incompatible AST fields')
            if isinstance(x, ast.Name):
                if path and path[-1] == 'func' and re.fullmatch(r'[pc]\d+', x.id) is None:
                    node = copy.deepcopy(x)
                    node.id = hole(x.id, y.id, path + ('id',), 'callable')
                    return node
                return hole(x, y, path)
            retained[0] += 1
            node = copy.deepcopy(x)
            for field, value in ast.iter_fields(x):
                other = getattr(y, field)
                if isinstance(value, ast.AST):
                    setattr(node, field, walk(value, other, path + (field,)))
                elif isinstance(value, list):
                    if len(value) != len(other):
                        raise ValueError('different sequence shape')
                    setattr(node, field, [walk(v, w, path + (field, i)) if isinstance(v, ast.AST)
                                         else v if v == w else (_ for _ in ()).throw(ValueError('scalar list differs'))
                                         for i, (v, w) in enumerate(zip(value, other))])
                elif value != other:
                    if isinstance(x, ast.Attribute) and field == 'attr':
                        setattr(node, field, hole(value, other, path + (field,), 'method'))
                    else:
                        raise ValueError('unsupported scalar hole')
            return node
        raise ValueError('incompatible AST values')

    try:
        template = ast.unparse(ast.fix_missing_locations(walk(a, b)))
    except (ValueError, TypeError, AttributeError, RecursionError):
        return None
    if not 1 <= len(holes) <= MAX_HOLES or not _useful_structure(template, retained[0]):
        return None
    binding_cost = sum(_size(ast.parse(v, mode='eval').body) if h['kind'] == 'expression' else 1
                       for row in bindings for h, v in zip(holes, row))
    gain = _size(a) + _size(b) - (_template_cost(template, holes, DESCRIPTION_LENGTH) + binding_cost)
    if gain <= 0:
        return None
    return {'arity': arity, 'template': template, 'holes': holes, 'bindings': bindings,
            'compression_gain': gain, 'retained_nodes': retained[0], 'description_length': DESCRIPTION_LENGTH}


def schema_core(content):
    if content.get('kind') == 'imperative_loop':
        from .imperative_schema import core
        return core(content)
    fields = ('arity', 'template', 'holes') + (('generalization',) if 'generalization' in content else ())
    return {k: copy.deepcopy(content[k]) for k in fields}


def instantiate(schema, values):
    if schema.get('kind') == 'imperative_loop':
        from .imperative_schema import instantiate as instantiate_block
        return instantiate_block(schema, values)
    if len(values) != len(schema['holes']):
        raise ValueError('incorrect schema binding count')
    tree = ast.parse(schema['template'], mode='eval').body
    # Paths refer to the representative AST; replace deepest paths first.
    changes = []
    for hole, value in zip(schema['holes'], values):
        if hole['kind'] == 'callable' and isinstance(value, str) and '(' in value:
            slot = _numeric_slot(hole, schema)
            node = ast.parse(value, mode='eval').body
            if slot is None or not _numeric_composition(node, slot['bases']) or not _slot_scope(node, slot, schema):
                raise ValueError('invalid numeric callable composition')
            # A composed callable binding replaces its complete unary Call.
            # Original identifier bindings still reconstruct the stored support.
            changes.extend((path, dict(hole, kind='expression', type='number', numeric_bases=slot['bases']), value)
                           for path in slot['paths'])
        else:
            changes.extend((path, hole, value) for path in hole['paths'])
    for path, hole, value in sorted(changes, key=lambda x: -len(x[0])):
        parent = tree
        for part in path[:-1]:
            parent = parent[part] if type(part) is int else getattr(parent, part)
        if hole['kind'] == 'expression':
            replacement = ast.parse(value, mode='eval').body
            if 'numeric_bases' in hole:
                receiver = _at_path(tree, path)

                class ResolveReceiver(ast.NodeTransformer):
                    def visit_Call(self, node):
                        if ast.unparse(node) in hole['numeric_bases']:
                            parsed = copy.deepcopy(node)
                            parsed.args = copy.deepcopy(receiver.args)
                            return parsed
                        return self.generic_visit(node)

                resolver = ResolveReceiver()
                replacement = resolver.visit(replacement)
                bases = [resolver.visit(ast.parse(base, mode='eval').body) for base in hole['numeric_bases']]
                if (not all(_parsed_number(base) for base in bases)
                        or not _numeric_composition(replacement, [ast.unparse(base) for base in bases])
                        or not _slot_scope(replacement, dict(hole, paths=[path]), schema)):
                    raise ValueError('incompatible resolved numeric receiver')
            tag = _type(replacement)
            if hole['type'] not in ('any', tag) and not (hole['type'] == 'number' and tag in ('int', 'float', 'number')):
                raise ValueError('schema hole type mismatch')
        elif hole['kind'] == 'operator':
            cls = getattr(ast, value, None)
            family = getattr(ast, hole['family'], None)
            if cls is None or family not in (ast.operator, ast.cmpop, ast.unaryop) or not issubclass(cls, family):
                raise ValueError('invalid operator')
            replacement = cls()
        else:
            if not isinstance(value, str) or re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*', value) is None or value.startswith('_'):
                raise ValueError('invalid callable/method binding')
            replacement = value
        if not path:
            tree = replacement
        elif type(path[-1]) is int:
            parent[path[-1]] = replacement
        else:
            setattr(parent, path[-1], replacement)
    _validate_string_calls(tree)
    return ast.unparse(ast.fix_missing_locations(tree))


def _slot_scope(node, hole, schema):
    """Require each filler to be closed at every correlated substitution path."""
    def free_names(part, bound=frozenset()):
        if isinstance(part, ast.Name):
            return ({part.id} if isinstance(part.ctx, ast.Load) and part.id not in bound
                    and re.fullmatch(r'[pc]\d+', part.id) else set())
        if isinstance(part, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            result, local = set(), set(bound)
            for generator in part.generators:
                result.update(free_names(generator.iter, local))
                local.update(name.id for name in ast.walk(generator.target) if isinstance(name, ast.Name))
                for condition in generator.ifs:
                    result.update(free_names(condition, local))
            for field in ('elt', 'key', 'value'):
                if hasattr(part, field):
                    result.update(free_names(getattr(part, field), local))
            return result
        return set().union(*(free_names(child, bound) for child in ast.iter_child_nodes(part)))

    free = free_names(node)
    tree = ast.parse(schema['template'], mode='eval').body
    for path in hole['paths']:
        allowed = {'p' + str(i) for i in range(schema['arity'])}
        current, offset = tree, 0
        while offset < len(path):
            if isinstance(current, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
                tail = path[offset:]
                count = len(current.generators)
                if tail[0] == 'generators':
                    index = tail[1]
                    count = index + (len(tail) > 2 and tail[2] != 'iter')
                for generator in current.generators[:count]:
                    allowed.update(part.id for part in ast.walk(generator.target) if isinstance(part, ast.Name))
            part = path[offset]
            current = current[part] if type(part) is int else getattr(current, part)
            offset += 1
        if not free <= allowed:
            return False
    return True


def _parsed_number(node):
    return (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id in ('int', 'float') and len(node.args) == 1 and not node.keywords
            and _type(node.args[0]) in ('str', 'any'))


def _numeric_slot(hole, schema):
    """Describe a numeric expression slot or an observed unary parsing callable."""
    index = int(hole['name'].split('_')[1])
    rows = [item['bindings'] for item in schema.get('support', [])] or schema.get('bindings', [])
    observed = list(dict.fromkeys(row[index] for row in rows))
    slot = dict(hole)
    if hole['kind'] == 'callable':
        if not observed or not set(observed) <= {'int', 'float'}:
            return None
        tree = ast.parse(schema['template'], mode='eval').body
        calls = [_at_path(tree, path[:-2]) for path in hole['paths']]
        if any(not isinstance(call, ast.Call) or len(call.args) != 1 or call.keywords
               or _type(call.args[0]) not in ('str', 'any') for call in calls):
            return None
        if len({ast.dump(call.args[0]) for call in calls}) != 1:
            # Correlation belongs to the callee identity; different receivers
            # cannot be replaced by one complete expression binding.
            return None
        slot.update(kind='expression', type='number', paths=[path[:-2] for path in hole['paths']])
        observed = []
        for value in dict.fromkeys(row[index] for row in rows):
            call = copy.deepcopy(calls[0])
            call.func = ast.Name(id=value, ctx=ast.Load())
            observed.append(ast.unparse(call))
    elif hole['kind'] != 'expression' or hole['type'] not in ('int', 'float', 'number', 'any'):
        return None
    bases = []
    for value in observed:
        for node in ast.walk(ast.parse(value, mode='eval').body):
            if _parsed_number(node) and _slot_scope(node, slot, schema):
                source = ast.unparse(node)
                if source not in bases:
                    bases.append(source)
    if not bases:
        return None
    slot['bases'] = bases[:2]
    return slot


def _numeric_composition(node, bases, depth=0):
    """Recognize the declared at-most-two-operation numeric binding language."""
    if ast.unparse(node) in bases:
        return True
    if depth >= 2:
        return False
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'abs'
            and len(node.args) == 1 and not node.keywords):
        return _numeric_composition(node.args[0], bases, depth + 1)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return _numeric_composition(node.operand, bases, depth + 1)
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.Pow):
            right = isinstance(node.right, ast.Constant) and type(node.right.value) is int and node.right.value == 2
        else:
            right = (_numeric_literal(node.right) is not None or ast.unparse(node.right) in bases)
        return (isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Pow)) and right
                and _numeric_composition(node.left, bases, depth + 1))
    return False


def _numeric_literal(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _numeric_literal(node.operand)
        if value is not None:
            return -value if isinstance(node.op, ast.USub) else value
    return None


def _numeric_intent(hint):
    """Read general numeric operation intent, independently of task identities."""
    pattern = r'\b(abs|absolute|square|squared|multiply|multiplied|times|add|plus|subtract|minus)\b|(?<!\*)\*(?!\*)|\+|(?<!\w)-(?=\s)'
    operations = []
    for match in re.finditer(pattern, (hint or '').lower()):
        token = match.group(0)
        kind = ('abs' if token in ('abs', 'absolute') else 'square' if token in ('square', 'squared')
                else '*' if token in ('multiply', 'multiplied', 'times', '*')
                else '+' if token in ('add', 'plus', '+') else '-')
        value = None
        if kind in ('*', '+', '-'):
            following = re.match(r'\s*(?:by\s+)?(-?\d+(?:\.\d+)?)', hint[match.end():])
            if following is None:
                continue
            value = _numeric_literal(ast.parse(following.group(1), mode='eval').body)
        operations.append((kind, value))
    return operations[:2]


def _numeric_apply(value, operation):
    kind, constant = operation
    if kind == 'abs':
        return f'abs({value})'
    if kind == 'square':
        return f'({value}) ** 2'
    if kind == 'negate':
        return f'-({value})'
    return f'({value}) {kind} {constant!r}'


def _numeric_fragments(hole, schema, hint, budget=None):
    slot = _numeric_slot(hole, schema)
    if slot is None:
        return []
    bases = slot['bases']
    parser = next((token for token in re.findall(r'\b(int|float)\b', hint or '')), None)
    if parser:
        bases = sorted(bases, key=lambda value: not value.startswith(parser + '('))
    constants = [_numeric_literal(ast.parse(token, mode='eval').body)
                 for token in re.findall(r'(?<!\w)-?\d+(?:\.\d+)?', hint or '')][:16]
    for item in schema.get('support', []):
        for value, part in zip(item['bindings'], schema['holes']):
            if part['kind'] == 'expression':
                constants.extend(number for node in ast.walk(ast.parse(value, mode='eval'))
                                 if (number := _numeric_literal(node)) is not None)
    constants = list(dict.fromkeys(constants))[:8]
    requested = _numeric_intent(hint)
    operations = list(dict.fromkeys(requested + [('abs', None), ('square', None), ('negate', None)]
                                   + [(operator, value) for value in constants for operator in ('*', '+', '-')]))
    result = []

    def add(value):
        node = ast.parse(value, mode='eval').body
        value = ast.unparse(node)
        if value not in result and _numeric_composition(node, slot['bases']) and _slot_scope(node, slot, schema):
            if budget is not None:
                budget.charge(steps=_size(node), units=len(value))
            result.append(value)

    # Explicit operation order enters the same ranked pool as every alternative.
    if requested:
        for base in bases:
            value = base
            for operation in requested:
                value = _numeric_apply(value, operation)
            add(value)
    for base in bases:
        add(base)
    for operation in operations:
        for base in bases:
            add(_numeric_apply(base, operation))
    for first in operations:
        for second in operations:
            for base in bases:
                add(_numeric_apply(_numeric_apply(base, first), second))
    return result


def _validate_string_calls(tree):
    from .pure_stdlib import CALLS
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        method = node.func.attr
        if isinstance(node.func.value, ast.Name) and node.func.value.id in ('math', 're'):
            if (node.func.value.id, method) not in CALLS:
                raise ValueError('method is unavailable on the pure module receiver')
            continue
        if method in STRING_METHOD_ARITIES:
            if len(node.args) not in STRING_METHOD_ARITIES[method]:
                raise ValueError('string method arity mismatch')
            # split/rsplit accept optional sep and maxsplit keywords in the
            # supported runtime. Other listed methods are positional-only.
            names = ('sep', 'maxsplit') if method in ('split', 'rsplit') else ()
            bound = set(names[:len(node.args)])
            for keyword in node.keywords:
                if keyword.arg not in names or keyword.arg in bound:
                    raise ValueError('string method arity mismatch')
                bound.add(keyword.arg)
            if _type(node.func.value) not in ('any', 'str'):
                raise ValueError('string method receiver type mismatch')


def _shared_chain_schema(expression, arity):
    """Abstract an actually shared receiver chain supported by distinct parents."""
    tree = ast.parse(expression, mode='eval').body
    receiver, depth = tree, 0
    while (isinstance(receiver, ast.Call) and isinstance(receiver.func, ast.Attribute)
           and receiver.func.attr in STRING_METHOD_ARITIES and _type(receiver) == 'str'):
        depth += 1
        receiver = receiver.func.value
    if depth < 2 or not isinstance(receiver, ast.Name) or re.fullmatch(r'p\d+', receiver.id) is None:
        return None
    method = tree.func.attr
    retained = _size(tree)
    tree.func.attr = 'slot_0'
    hole = {'name': 'slot_0', 'kind': 'method', 'type': 'method', 'paths': [['func', 'attr']]}
    schema = {'arity': arity, 'template': ast.unparse(tree), 'holes': [hole],
              'bindings': [[method], [method]], 'retained_nodes': retained,
              'description_length': DESCRIPTION_LENGTH}
    schema['compression_gain'] = 2 * retained - (_template_cost(schema['template'], [hole], DESCRIPTION_LENGTH) + 2)
    return schema


def _derive_pair(left, right, arity):
    return (_shared_chain_schema(left, arity) if left == right else anti_unify(left, right, arity))


def _affine_parts(expression):
    """Recognize an exact arithmetic head plus an integer affine tail.

    Only Add/Sub association is normalized; there is no evaluation of observed
    source and no equivalence claim for division, calls, strings or floats.
    """
    terms = []
    def flatten(node, sign=1):
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
            flatten(node.left, sign)
            flatten(node.right, sign if isinstance(node.op, ast.Add) else -sign)
        else:
            terms.append((node, sign))
    flatten(ast.parse(expression, mode='eval').body)
    if len(terms) < 2 or terms[0][1] != 1:
        return None
    head = terms[0][0]
    nodes = list(ast.walk(head))
    if (_size(head) < 8 or not any(isinstance(n, ast.Name) and n.id == 'p0' for n in nodes)
            or any(not isinstance(n, (ast.BinOp, ast.Mult, ast.Pow, ast.Name, ast.Load,
                                      ast.Constant, ast.UnaryOp, ast.USub, ast.UAdd)) for n in nodes)
            or any(isinstance(n, ast.Name) and n.id != 'p0' for n in nodes)
            or any(isinstance(n, ast.Constant) and type(n.value) is not int for n in nodes)):
        return None
    def integer(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            value = integer(node.operand)
            if value is not None:
                return -value if isinstance(node.op, ast.USub) else value
        return None
    linear = constant = 0
    for node, sign in terms[1:]:
        value = integer(node)
        if value is not None:
            constant += sign * value
        elif isinstance(node, ast.Name) and node.id == 'p0':
            linear += sign
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            variable, literal = ((node.left, node.right) if isinstance(node.left, ast.Name)
                                 else (node.right, node.left))
            coefficient = integer(literal)
            if not isinstance(variable, ast.Name) or variable.id != 'p0' or coefficient is None:
                return None
            linear += sign * coefficient
        else:
            return None
    return ast.unparse(head), linear, constant


def _affine_tail_schemas(left, right, arity):
    if arity != 1 or left == right:
        return []
    a, b = _affine_parts(left), _affine_parts(right)
    if a is None or b is None or a[0] != b[0]:
        return []
    head = a[0]
    result = []
    for template, bindings in [
            (head + ' + slot_0', [[f'p0 * {p[1]} + {p[2]}'] for p in (a,b)]),
            (head + ' + p0 * slot_0 + slot_1', [[str(p[1]), str(p[2])] for p in (a,b)])]:
        tree = ast.parse(template, mode='eval').body
        holes = []
        for i in range(len(bindings[0])):
            name = 'slot_' + str(i)
            pending, paths = [(tree, [])], []
            while pending:
                node, path = pending.pop()
                if isinstance(node, ast.Name) and node.id == name:
                    paths.append(path)
                for field, child in ast.iter_fields(node):
                    if isinstance(child, ast.AST):
                        pending.append((child, path + [field]))
            holes.append({'name': name, 'kind': 'expression',
                          'type': 'any' if len(bindings[0]) == 1 else 'int', 'paths': paths})
        schema = {'arity': arity, 'template': template, 'holes': holes, 'bindings': bindings,
                  'generalization': 'affine_tail', 'description_length': DESCRIPTION_LENGTH,
                  'retained_nodes': _size(tree) - 2 * len(holes)}
        provisional = dict(schema, support=[{'template': t, 'bindings': v}
                                           for t,v in zip((left,right),bindings)])
        schema['compression_gain'] = compression_gain(provisional)
        if schema['compression_gain'] > 0:
            result.append(schema)
    return result


def _derive_pairs(left, right, arity):
    exact = _derive_pair(left, right, arity)
    return ([exact] if exact is not None else []) + _affine_tail_schemas(left, right, arity)


def _support_parent(item, arity):
    """Validate the path and bind concept evidence to its content-derived ID."""
    if 'parent_template' not in item and 'path' not in item:
        return item['template']  # Legacy whole-expression evidence.
    parent, path = item['parent_template'], item['path']
    if (not isinstance(parent, str) or len(parent) > 100000 or not isinstance(path, list)
            or len(path) > 64 or any(not (type(p) is int and p >= 0 or
                type(p) is str and re.fullmatch(r'[a-z][a-z_]*', p)) for p in path)):
        raise ValueError('invalid subtree evidence path')
    node = _at_path(ast.parse(parent, mode='eval').body, path)
    if not isinstance(node, ast.expr) or ast.unparse(node) != item['template']:
        raise ValueError('subtree does not match its parent path')
    if item['id'].startswith('CONCEPT|') and item['id'] != 'CONCEPT|' + sha(canon({'arity': arity, 'template': parent}))[:16]:
        raise ValueError('subtree parent identity mismatch')
    return parent


def valid_schema_record(record):
    if isinstance(record, dict) and isinstance(record.get('content'), dict) and record['content'].get('kind') == 'imperative_loop':
        from .imperative_schema import valid_record
        return valid_record(record)
    from xaip.python_tools import _valid_learning_envelope, extract_ast_concepts
    if not _valid_learning_envelope(record, 'code_schema', 'SCHEMA|'):
        return False
    c = record['content']
    try:
        if (record['id'] != 'SCHEMA|' + sha(canon(schema_core(c)))[:16]
                or not 1 <= c['arity'] <= 16 or not 1 <= len(c['holes']) <= MAX_HOLES
                or not _useful_structure(c['template'], c['retained_nodes']) or c['compression_gain'] <= 0
                or not 2 <= len(c['support']) <= MAX_PROGRAMS
                or len({_support_parent(s, c['arity']) for s in c['support']}) < 2
                or c.get('description_length') not in (None, DESCRIPTION_LENGTH)):
            return False
        derived = next((d for d in _derive_pairs(c['support'][0]['template'], c['support'][1]['template'], c['arity'])
                        if schema_core(d) == schema_core(c)), None)
        if (derived is None or schema_core(derived) != schema_core(c)
                or derived['retained_nodes'] != c['retained_nodes']
                or compression_gain(c) != c['compression_gain']
                or not {s['id'] for s in c['support']} <= set(record['provenance'])):
            return False
        for item in c['support']:
            expression = instantiate(c, item['bindings'])
            if expression != item['template'] and not (c.get('generalization') == 'affine_tail'
                    and _affine_parts(expression) is not None
                    and _affine_parts(expression) == _affine_parts(item['template'])):
                return False
            params = ', '.join('p' + str(i) for i in range(c['arity']))
            extract_ast_concepts(f'def f({params}):\n    return {expression}\n')
        return True
    except (KeyError, ValueError, TypeError, AttributeError, IndexError, RecursionError, SyntaxError):
        return False


def compression_gain(content):
    if content.get('kind') == 'imperative_loop':
        from .imperative_schema import compression_gain as block_gain
        return block_gain(content)
    total = sum(_size(ast.parse(s['template'], mode='eval').body) for s in content['support'])
    cost = sum(_size(ast.parse(v, mode='eval').body) if h['kind'] == 'expression' else 1
               for s in content['support'] for h, v in zip(content['holes'], s['bindings']))
    return total - (_template_cost(content['template'], content['holes'], content.get('description_length')) + cost)


def schema_specificity(schema):
    """Number of retained AST constraints, for ordering finite-example fits."""
    return schema['retained_nodes']


def _programs(owner):
    from xaip.python_tools import known_concepts, known_tools
    result = [{'id': r['id'], **r['content']} for r in known_concepts(owner) if r['content'].get('kind') != 'imperative_loop']
    for record in known_tools(owner):
        try:
            for c in _source_programs(record['content']['source']):
                if c.get('kind') != 'imperative_loop':
                    result.append(dict(c, id=record['id'], keywords=record['content'].get('keywords', [])))
        except ValueError:
            continue
    distinct = {}
    for program in result:
        distinct.setdefault((program['arity'], program['template']), program)
    return list(distinct.values())[:MAX_PROGRAMS]


def _support_available(owner, support, arity):
    from xaip.python_tools import valid_concept_record, valid_tool_record
    key = support['id']
    parent = support.get('parent_template', support['template'])
    if key.startswith('CONCEPT|'):
        record = owner.k.store.get('semantic', key)
        return (valid_concept_record(record) and record['id'] == key
                and record['content']['arity'] == arity and record['content']['template'] == parent)
    if key.startswith('TOOL|'):
        record = owner.k.store.get('procedural', key)
        if (not valid_tool_record(record, key.removeprefix('TOOL|')) or record['id'] != key
                or not owner.mem.valid(record)):
            return False
        try:
            return any(p['arity'] == arity and p['template'] == parent
                       for p in _source_programs(record['content']['source']))
        except (ValueError, TypeError, SyntaxError):
            return False
    return False


def normalize_schema_support(owner):
    """Audit legacy tool aliases to exact canonical concepts on restore.

    Historical source records and provenance remain stored. Revoked or absent
    supports are never repaired by substitution.
    """
    repaired = []
    for key in owner.k.store.keys('semantic', 'SCHEMA|'):
        record = owner.k.store.get('semantic', key)
        if not valid_schema_record(record) or record['content'].get('kind') == 'imperative_loop':
            continue
        content = copy.deepcopy(record['content'])
        changed = []
        for item in content['support']:
            if item['id'].startswith('TOOL|') and _support_available(owner,item,content['arity']):
                parent = item.get('parent_template', item['template'])
                concept_id = 'CONCEPT|' + sha(canon({'arity': content['arity'], 'template': parent}))[:16]
                replacement = dict(item, id=concept_id)
                if _support_available(owner,replacement,content['arity']):
                    changed.extend((item['id'], concept_id))
                    item['id'] = concept_id
        if changed:
            # Memory caps provenance at 64. Put every current support identity
            # last so an alias-heavy migration cannot evict required evidence.
            support_ids = {s['id'] for s in content['support']}
            evidence = sorted(set(changed) - support_ids) + sorted(support_ids)
            owner.mem.update('LEARNING','semantic',key,content,reason='schema_support_identity_normalized',
                             evidence=evidence)
            repaired.append(key)
    return repaired


def known_schemas(owner):
    result = []
    for key in owner.k.store.keys('semantic', 'SCHEMA|'):
        r = owner.k.store.get('semantic', key)
        if (valid_schema_record(r) and r['id'] == key
                and all(_support_available(owner,p,r['content']['arity']) for p in r['content']['support'])):
            result.append(r)
    from .imperative_schema import known
    result.extend(known(owner))
    return sorted(result, key=lambda r: (-r['content']['compression_gain'], r['id']))


def _subprograms(program):
    """Bounded, deterministic, closed subexpressions with exact parent paths."""
    tree = ast.parse(program['template'], mode='eval').body
    pending, result = [(tree, [])], []
    while pending and len(result) < MAX_SUBTREES:
        node, path = pending.pop(0)
        if isinstance(node, ast.expr) and not isinstance(node, (ast.Name, ast.Constant, ast.Attribute)):
            bound = {n.id for generator in ast.walk(node) if isinstance(generator, ast.comprehension)
                     for n in ast.walk(generator.target) if isinstance(n, ast.Name)}
            free = {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)} - bound
            # A receiver containing a comprehension-local variable cannot be
            # pulled out of its lexical scope and used as a complete function.
            if not any(re.fullmatch(r'c\d+', name) for name in free):
                result.append(dict(program, template=ast.unparse(node), parent_template=program['template'], path=path))
        for field, child in ast.iter_fields(node):
            if isinstance(child, ast.AST):
                pending.append((child, path + [field]))
            elif isinstance(child, list):
                pending.extend((part, path + [field, index]) for index, part in enumerate(child) if isinstance(part, ast.AST))
    return result


def induce_schemas(owner, new_ids):
    if not owner.k.config['learning_enabled'] or not owner.k.config['structural_learning']:
        return []
    programs, entries = _programs(owner), {}
    fragments = {id(program): _subprograms(program) for program in programs}
    for i, a in enumerate(programs):
        for b in programs[i + 1:]:
            if not ({a['id'], b['id']} & set(new_ids)) or a['arity'] != b['arity']:
                continue
            for left in fragments[id(a)]:
                for right in fragments[id(b)]:
                    for schema in _derive_pairs(left['template'], right['template'], a['arity']):
                        _collect_schema(owner, entries, schema, left, right, a, b)
    published = []
    existing = set(owner.k.store.keys('semantic', 'SCHEMA|'))
    for key, entry in sorted(entries.items()):
        if key not in existing and len(existing) >= MAX_SCHEMAS:
            continue
        content = entry['content']
        evidence = [s['id'] for s in content['support']]
        if key in existing:
            if owner.k.store.get('semantic', key)['content'] != content:
                owner.mem.update('LEARNING', 'semantic', key, content, reason='schema_support', evidence=evidence)
        else:
            owner.mem.store('LEARNING', 'semantic', 'code_schema', content, source='anti_unification',
                            provenance=evidence, reason='schema_compression', key=key)
            record = dict(owner.k.store.get('semantic', key), kind='code_schema')
            owner.k.store.write('LEARNING', 'semantic', key, record, 'schema_kind_bound', evidence)
            existing.add(key)
        published.append(key)
    from .imperative_schema import induce
    return published + induce(owner, new_ids)


def _collect_schema(owner, entries, schema, left, right, a, b):
    key = 'SCHEMA|' + sha(canon(schema_core(schema)))[:16]
    support = [dict(id=p['id'], template=p['template'], parent_template=p['parent_template'],
                    path=p['path'], bindings=v)
               for p, v in zip((left, right), schema.pop('bindings'))]
    previous = entries.get(key) or owner.k.store.get('semantic', key)
    content = copy.deepcopy(previous['content']) if previous else dict(schema, support=[], keywords=[], uses=0,
                     epistemic_status='source_claim', verification_scope='inductive_hypothesis')
    for s in support:
        if not any((p['id'], p.get('parent_template', p['template']), p.get('path', [])) ==
                   (s['id'], s['parent_template'], s['path']) for p in content['support']):
            content['support'].append(s)
    content['support'] = content['support'][:MAX_PROGRAMS]
    content['compression_gain'] = compression_gain(content)
    content['keywords'] = sorted(set(content['keywords']) | set(a.get('keywords', [])) | set(b.get('keywords', [])))[:128]
    entries[key] = {'content': content}


def _at_path(tree, path):
    for part in path:
        tree = tree[part] if type(part) is int else getattr(tree, part)
    return tree


def _literal_position(hole, schema, role):
    """Read a constant's structural role from AST fields, not task names."""
    tree = ast.parse(schema['template'], mode='eval').body

    def matches(slot):
        if slot['kind'] != 'expression':
            return False
        for path in slot['paths']:
            if role == 'numeric' and slot['type'] in ('int', 'float', 'number'):
                return True
            if (role == 'threshold' and slot['type'] in ('int', 'float', 'number')
                    and path and isinstance(_at_path(tree, path[:-2] if len(path) >= 2 and path[-2] == 'comparators' else path[:-1]), ast.Compare)):
                return True
            if (role == 'label' and slot['type'] == 'str' and path and path[-1] in ('body', 'orelse')
                    and isinstance(_at_path(tree, path[:-1]), ast.IfExp)):
                return True
        return False

    ordered = [slot['name'] for slot in schema['holes'] if matches(slot)]
    return ordered.index(hole['name']) if hole['name'] in ordered else None


def _filler_options(hole, schema, examples, hint):
    observed = list(dict.fromkeys(s['bindings'][int(hole['name'].split('_')[1])] for s in schema['support']))
    if hole['kind'] in ('method', 'callable'):
        generic = (['strip', 'lower', 'upper', 'lstrip', 'rstrip', 'isdigit', 'isalpha', 'isqrt', 'sqrt', 'floor', 'ceil', 'fabs']
                   if hole['kind'] == 'method' else ['sum', 'max', 'min', 'len', 'int', 'float', 'abs', 'sorted'])
        if hole['kind'] == 'method':
            tree = ast.parse(schema['template'], mode='eval').body
            calls = [_at_path(tree, path[:-2]) for path in hole['paths']]
            if all(isinstance(call.func.value, ast.Name) and call.func.value.id == 'math' for call in calls):
                generic = [method for method in ('isqrt', 'sqrt', 'floor', 'ceil', 'fabs')
                           if all(len(call.args) == 1 and not call.keywords for call in calls)]
                mentioned = [value for value in generic + observed if re.search(r'\b' + re.escape(value) + r'\b', hint or '')]
                return list(dict.fromkeys(mentioned + observed + generic))
            string_arities = STRING_METHOD_ARITIES
            if any(value in string_arities for value in observed):
                tree = ast.parse(schema['template'], mode='eval').body
                calls = [_at_path(tree, path[:-2]) for path in hole['paths']]
                chained = any(path[:-2] and path[-3] == 'value' for path in hole['paths'])
                generic = [method for method, arities in string_arities.items()
                           if all(isinstance(call, ast.Call) and len(call.args) in arities for call in calls)
                           and not (chained and method in ('isdigit', 'isalpha', 'split', 'rsplit'))]
                observed = [value for value in observed if value in generic]
        mentioned = [v for v in generic if re.search(r'\b' + re.escape(v) + r'\b', (hint or '').lower())]
        return list(dict.fromkeys([v for v in observed if v in mentioned] + observed + mentioned + generic))
    if hole['kind'] == 'operator':
        generic = {'operator': ['Add', 'Sub', 'Mult', 'Div', 'Mod', 'Pow'],
                   'cmpop': ['Gt', 'GtE', 'Lt', 'LtE', 'Eq', 'NotEq'], 'unaryop': ['UAdd', 'USub', 'Not', 'Invert']}[hole['family']]
        return list(dict.fromkeys(observed + generic))
    constants = [repr(float(n) if '.' in n else int(n)) for n in re.findall(r'(?<!\w)-?\d+(?:\.\d+)?', hint or '')][:16]
    literal_nodes = [ast.parse(value, mode='eval').body for value in observed]
    numeric_literals = all(isinstance(node, ast.Constant) or isinstance(node, ast.UnaryOp)
                           and isinstance(node.op, (ast.UAdd, ast.USub)) and isinstance(node.operand, ast.Constant)
                           for node in literal_nodes)
    if hole['type'] in ('int', 'float', 'number') and numeric_literals:
        position = _literal_position(hole, schema, 'numeric')
        preferred = [constants[position]] if position is not None and position < len(constants) else []
        return list(dict.fromkeys(preferred + constants + observed + [repr(i) for i in (0, 1, 2, 3, 5, 7, 10, 17, 19)]))
    if hole['type'] == 'str' and all(isinstance(ast.parse(value, mode='eval').body, ast.Constant) for value in observed):
        quoted = [repr(m.group(2)) for m in re.finditer(r"(['\"])(.*?)\1", hint or '')]
        # Hints commonly describe a call's literal arguments in positional order.
        # Preserve that relation instead of starting all string slots at argument 0.
        positions = {path[-1] for path in hole['paths'] if len(path) >= 2 and path[-2] == 'args' and type(path[-1]) is int}
        preferred = [quoted[i] for i in sorted(positions) if i < len(quoted)]
        labels = list(dict.fromkeys(repr(case['expected']) for case in examples if type(case.get('expected')) is str))
        position = _literal_position(hole, schema, 'label')
        described = quoted or labels
        if position is not None and position < len(described):
            preferred.insert(0, described[position])
        return list(dict.fromkeys(preferred + quoted + observed + labels + [repr(v) for v in (',', ';', '|', ':', ' ', '', '_', '-', r'\d+', r'-?\d+', r'\d+\.\d+')]))
    # Whole subexpression holes may use free/bound names already in the schema.
    names = sorted({n.id for expression in [schema['template']] + observed
                    for n in ast.walk(ast.parse(expression, mode='eval'))
                    if isinstance(n, ast.Name) and re.fullmatch(r'[pc]\d+', n.id)})
    fragments = [v for name in names for v in (name, f'{name}.strip()', f'int({name})', f'float({name})',
                 f'abs({name})', f'int({name}.strip())', f'float({name}.strip())',
                 f'abs(int({name}.strip()))', f'int({name}.strip()) ** 2')]
    if hole['type'] == 'bool':
        fragments = [v for name in names for v in (f'{name} > 0', f'{name} >= 0', f'{name}.strip()')]
    transformed = [f'{function}({value})' for value in observed
                   if _type(ast.parse(value, mode='eval').body) in ('int', 'float', 'number')
                   for function in ('abs', 'int', 'float')]
    if hole['type'] == 'str':
        transformed = _string_fragments(names, observed, hint)
    return list(dict.fromkeys(observed + transformed + fragments + constants))


def _string_fragments(names, observed, hint):
    """Compose bounded two/three-step string transforms without changing arity."""
    quoted = [repr(match.group(2)) for match in re.finditer(r"(['\"])(.*?)\1", hint or '')]
    mentioned = re.findall(r'\b[A-Za-z][A-Za-z0-9_]*\b', hint or '')
    observed_methods = [node.func.attr for expression in observed for node in ast.walk(ast.parse(expression, mode='eval'))
                        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)]

    def suffix(method):
        if method == 'replace' and len(quoted) >= 2:
            return '.replace(' + ', '.join(quoted[:2]) + ')'
        if method in STRING_METHOD_ARITIES and 0 in STRING_METHOD_ARITIES[method] and method not in ('isdigit', 'isalpha', 'split', 'rsplit'):
            return '.' + method + '()'
        return None

    requested = [part for method in mentioned if (part := suffix(method)) is not None][:3]
    steps = list(dict.fromkeys(part for method in mentioned + observed_methods + ['strip', 'lower', 'upper']
                               if (part := suffix(method)) is not None))[:8]
    result = [name + ''.join(requested) for name in names] if requested else []
    frontier = [(name, None) for name in names]
    for _ in range(3):
        following = []
        for expression, previous in frontier:
            for step in steps:
                if step == previous:
                    continue
                value = expression + step
                result.append(value)
                following.append((value, step))
                if len(result) >= 64:
                    return list(dict.fromkeys(result))
        frontier = following
    return list(dict.fromkeys(result))


def _options(hole, schema, examples, hint, prior=None, context=None, budget=None):
    if schema.get('generalization') == 'affine_tail':
        index = int(hole['name'].split('_')[1])
        small = [str(i) for i in (0,1,-1,2,-2,3,-3,4,-4,5,-5,6,7,8,9,10)]
        observed = [item['bindings'][index] for item in schema['support']]
        return list(dict.fromkeys(small + observed))[:24]
    numeric = _numeric_slot(hole, schema)
    composed = _numeric_fragments(hole, schema, hint, budget)
    values = (_filler_options(hole, schema, examples, hint)
              if hole['kind'] != 'callable' or numeric is None else [])
    index = int(hole['name'].split('_')[1])
    observed = ([item['bindings'][index] for item in schema['support']]
                if hole['kind'] == 'expression' or numeric is not None else [])
    values = list(dict.fromkeys(observed + composed + values))
    effective = numeric if numeric is not None and hole['kind'] == 'callable' else hole
    if effective['kind'] == 'expression':
        compatible = []
        for value in values:
            if hole['kind'] == 'callable' and value in observed:
                compatible.append(value)
                continue
            node = ast.parse(value, mode='eval').body
            tag = _type(node)
            if (effective['type'] not in ('any', tag)
                    and not (effective['type'] == 'number' and tag in ('int', 'float', 'number'))):
                continue
            if not _slot_scope(node, effective, schema):
                continue
            if value not in observed and any(isinstance(part, ast.Call) and isinstance(part.func, ast.Name)
                    and part.func.id in ('int', 'float') and (len(part.args) != 1 or part.keywords)
                    for part in ast.walk(node)):
                continue
            compatible.append(value)
        values = compatible
    # Bound the collected grammar independently of its scoring. All observed
    # bindings (at most MAX_PROGRAMS) enter this pool; learned ordering is applied
    # before the narrower option cap and before the Cartesian frontier cap.
    preferred = _preferred_values(hole, schema, hint, values)
    preferred = [value for value in preferred if value in values]
    if prior is not None:
        slot_context = dict(context or {}, preferred_values=preferred)
        values = list(prior.order_fillers(values, effective['kind'], slot_context, budget=budget))
    elif preferred:
        values = list(dict.fromkeys(preferred + values))
    return values[:128][:24]


def _preferred_values(hole, schema, hint, values=None):
    """Explicit slot intent is local evidence, separate from learned frequencies."""
    if values is not None and (slot := _numeric_slot(hole, schema)) is not None:
        operations = _numeric_intent(hint)
        if operations:
            parser = next(iter(re.findall(r'\b(int|float)\b', hint or '')), None)
            bases = sorted(slot['bases'], key=lambda value: bool(parser) and not value.startswith(parser + '('))
            preferred = []
            for base in bases:
                value = base
                for operation in operations:
                    value = _numeric_apply(value, operation)
                value = ast.unparse(ast.parse(value, mode='eval').body)
                if value in values:
                    preferred.append(value)
            return preferred
    if hole['kind'] in ('method', 'callable'):
        mentioned = re.findall(r'\b[A-Za-z][A-Za-z0-9_]*\b', hint or '')
        index = int(hole['name'].split('_')[1])
        observed = [item['bindings'][index] for item in schema['support']]
        return list(dict.fromkeys([value for value in observed if value in mentioned] + mentioned))
    if hole['kind'] == 'operator':
        operators = ({'>=': 'GtE', '<=': 'LtE', '==': 'Eq', '!=': 'NotEq', '>': 'Gt', '<': 'Lt'}
                     if hole['family'] == 'cmpop' else
                     {'**': 'Pow', '+': 'Add', '-': 'Sub', '*': 'Mult', '/': 'Div', '%': 'Mod'}
                     if hole['family'] == 'operator' else {})
        return [operators[token] for token in re.findall(r'>=|<=|==|!=|\*\*|[><+*/%\-]', hint or '') if token in operators]
    if hole['type'] in ('int', 'float', 'number'):
        constants = [repr(float(n) if '.' in n else int(n)) for n in re.findall(r'(?<!\w)-?\d+(?:\.\d+)?', hint or '')][:16]
        position = _literal_position(hole, schema, 'numeric')
        return [constants[position]] if position is not None and position < len(constants) else []
    if hole['type'] == 'str':
        quoted = [repr(match.group(2)) for match in re.finditer(r"(['\"])(.*?)\1", hint or '')]
        position = _literal_position(hole, schema, 'label')
        if position is not None:
            return [quoted[position]] if position < len(quoted) else []
        positions = sorted({path[-1] for path in hole['paths'] if len(path) >= 2 and path[-2] == 'args' and type(path[-1]) is int})
        return [quoted[index] for index in positions if index < len(quoted)]
    return []


def schema_sources(name, params, examples, schemas, hint, budget, prior=None, context=None):
    from .python_sandbox import _normalize_expression, _parse_ast, python_tool_definition
    if prior is not None and context is None:
        from xaip.learning.search_prior import task_context
        context = task_context(examples, params, hint)
    for record in schemas:
        schema = record['content']
        if schema['arity'] != len(params):
            continue
        if schema.get('kind') == 'imperative_loop':
            from .imperative_schema import sources
            yield from sources(name, params, examples, record, hint, budget, prior, context)
            continue
        options = [_options(h, schema, examples, hint, prior, context, budget) for h in schema['holes']]
        if any(not v for v in options):
            continue
        preferred = [set(_preferred_values(hole, schema, hint, values)) & set(values)
                     for hole, values in zip(schema['holes'], options)]

        def priority(indices):
            # Explore unknown slots inside concrete intent before departing from
            # that intent. The parallel breadth queue below reserves exploration.
            departures = sum(bool(wanted) and options[i][index] not in wanted
                             for i, (index, wanted) in enumerate(zip(indices, preferred)))
            return departures, sum(indices)

        origin = (0,) * len(options)
        queue, breadth, seen, processed = [(priority(origin), origin)], [(0, origin)], {origin}, set()
        emitted = 0
        while queue and emitted < 512:
            selected = breadth if emitted % 4 == 3 else queue
            while selected and selected[0][1] in processed:
                heapq.heappop(selected)
            if not selected:
                selected = queue
                while selected and selected[0][1] in processed:
                    heapq.heappop(selected)
                if not selected:
                    break
            _, indices = heapq.heappop(selected)
            processed.add(indices)
            budget.charge(steps=1, units=1)
            values = [options[i][j] for i, j in enumerate(indices)]
            try:
                expression = instantiate(schema, values)
                mapped = _normalize_expression(_parse_ast(expression, 'eval').body,
                         {'p' + str(i): ast.Name(id=p, ctx=ast.Load()) for i, p in enumerate(params)})
                source = f"def {name}({', '.join(params)}):\n    return {ast.unparse(mapped)}\n"
                python_tool_definition(source, name, params)
                emitted += 1
                yield source, [record['id']]
            except (ValueError, TypeError, AttributeError, IndexError):
                pass
            for i in range(len(indices)):
                following = list(indices)
                following[i] += 1
                following = tuple(following)
                if following[i] < len(options[i]) and following not in seen:
                    seen.add(following)
                    heapq.heappush(queue, (priority(following), following))
                    heapq.heappush(breadth, (sum(following), following))
