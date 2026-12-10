"""Typed anti-unification and bounded instantiation of owned imperative blocks.

The canonical extractor remains the purity and ownership boundary. Schema
bindings replace AST fields, and are checked at each lexical substitution site.
"""
import ast
import copy
import heapq
import re

from xaip.kernel.kernel import canon, sha

MODEL = 'imperative-symbol-v1'


def block(source, arity):
    from . import python_sandbox as ps
    if not isinstance(source, str) or len(source) > 100000:
        return None
    try:
        tree = ps._parse_ast(source)
        if not any(isinstance(n, ast.For) for n in ast.walk(tree)):
            return None
        if not any(isinstance(n, ast.FunctionDef) for n in tree.body):
            source = f"def concept({', '.join('p' + str(i) for i in range(arity))}):\n" + ''.join(
                '    ' + line + '\n' for line in source.splitlines())
        programs = ps.extract_ast_concepts(source)
        if len(programs) == 1 and programs[0].get('kind') == 'imperative_loop' and programs[0]['arity'] == arity:
            return programs[0]['template']
    except (ValueError, SyntaxError, TypeError, RecursionError):
        pass
    return None


def _tree(template):
    from .python_sandbox import _parse_ast
    return _parse_ast(template)


def _size(node):
    return sum(1 for _ in ast.walk(node))


def core(content):
    return {k: copy.deepcopy(content[k]) for k in ('arity', 'template', 'holes', 'kind')}


def _cost(template, holes):
    return _size(_tree(template)) - sum(len(h['paths']) * 1.5 for h in holes if h['kind'] == 'expression')


def compression_gain(content):
    total = sum(_size(_tree(s['template'])) for s in content['support'])
    payload = sum(_size(ast.parse(v, mode='eval')) if h['kind'] == 'expression' else 1
                  for s in content['support'] for h, v in zip(content['holes'], s['bindings']))
    return total - (_cost(content['template'], content['holes']) + payload)


def anti_unify(left, right, arity):
    from .schema_learning import _type, MAX_HOLES
    left, right = block(left, arity), block(right, arity)
    if left is None or right is None or left == right:
        return None
    a, b = _tree(left), _tree(right)
    holes, bindings, memo, retained = [], [[], []], {}, [0]
    keys = {n.slice.id for t in (a, b) for n in ast.walk(t)
            if isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Store) and isinstance(n.slice, ast.Name)}

    def hole(x, y, path, role, kind='expression'):
        if kind == 'expression':
            tx, ty = _type(x), _type(y)
            # Python guards accept truthy values as well as Boolean ASTs.
            # Keep the filter role, but do not invent a Boolean type for a
            # record subscript whose value type is unknown until execution.
            tag = tx if tx == ty else 'number' if {tx, ty} <= {'int', 'float', 'number'} else 'any'
            values = [ast.unparse(x), ast.unparse(y)]
        else:
            tag, values = kind, [type(x).__name__, type(y).__name__]
        identity = kind, tag, role, tuple(values)
        index = memo.get(identity)
        if index is None:
            index = len(holes)
            memo[identity] = index
            item = {'name': 'slot_' + str(index), 'kind': kind, 'type': tag, 'role': role, 'paths': []}
            if kind == 'operator':
                item['family'] = type(x).__bases__[0].__name__
            holes.append(item)
            for i, value in enumerate(values):
                bindings[i].append(value)
        holes[index]['paths'].append(list(path))
        return ast.Name(id=holes[index]['name'], ctx=ast.Load()) if kind == 'expression' else copy.deepcopy(x)

    def walk(x, y, path=(), role='value'):
        if ast.dump(x) == ast.dump(y):
            retained[0] += _size(x)
            return copy.deepcopy(x)
        if isinstance(x, ast.expr) and isinstance(y, ast.expr) and role in ('filter', 'key'):
            return hole(x, y, path, role)
        if isinstance(x, (ast.operator, ast.cmpop, ast.unaryop)) and isinstance(y, type(x).__bases__[0]):
            return hole(x, y, path, role, 'operator')
        if isinstance(x, ast.Constant) or type(x) is not type(y) or isinstance(x, ast.Name):
            if isinstance(x, ast.expr) and isinstance(y, ast.expr) and isinstance(getattr(x, 'ctx', ast.Load()), ast.Load):
                return hole(x, y, path, role)
            raise ValueError('imperative statement topology differs')
        retained[0] += 1
        result = copy.deepcopy(x)
        for field, value in ast.iter_fields(x):
            other = getattr(y, field)
            field_role = role
            if isinstance(x, ast.If) and field == 'test':
                field_role = 'filter'
            elif isinstance(x, ast.Assign) and field == 'value':
                field_role = 'key' if len(x.targets) == 1 and isinstance(x.targets[0], ast.Name) and x.targets[0].id in keys else 'accumulator'
            elif isinstance(x, ast.Call) and isinstance(x.func, ast.Attribute) and x.func.attr == 'append' and field == 'args':
                field_role = 'accumulator'
            if isinstance(value, ast.AST):
                setattr(result, field, walk(value, other, path + (field,), field_role))
            elif isinstance(value, list):
                if len(value) != len(other):
                    raise ValueError('imperative sequence topology differs')
                items = []
                for i, (v, w) in enumerate(zip(value, other)):
                    if isinstance(v, ast.AST):
                        items.append(walk(v, w, path + (field, i), field_role))
                    elif v == w:
                        items.append(v)
                    else:
                        raise ValueError('imperative scalar field differs')
                setattr(result, field, items)
            elif value != other:
                raise ValueError('imperative field differs')
        return result

    try:
        template = ast.unparse(ast.fix_missing_locations(walk(a, b)))
        content = {'arity': arity, 'kind': 'imperative_loop', 'template': template, 'holes': holes,
                   'bindings': bindings, 'retained_nodes': retained[0], 'description_length': MODEL}
        content['compression_gain'] = compression_gain(dict(content, support=[
            {'template': left, 'bindings': bindings[0]}, {'template': right, 'bindings': bindings[1]}]))
        if not 1 <= len(holes) <= MAX_HOLES or retained[0] < 8 or content['compression_gain'] <= 0:
            return None
        return content
    except (ValueError, TypeError, AttributeError, RecursionError):
        return None


def _stored(node):
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}


def _scope(tree, path, arity):
    from .python_sandbox import _BUILTINS, _PURE_NAMESPACES
    allowed = {'p' + str(i) for i in range(arity)} | set(_BUILTINS) | set(_PURE_NAMESPACES)
    current, i = tree, 0
    while i < len(path):
        field = path[i]
        if isinstance(current, (ast.Module, ast.For, ast.If)) and field in ('body', 'orelse'):
            if isinstance(current, ast.For) and field == 'body':
                allowed.update(_stored(current.target))
            index = path[i + 1]
            statements = getattr(current, field)
            for statement in statements[:index]:
                if isinstance(statement, ast.Assign):
                    allowed.update(n.id for target in statement.targets for n in ast.walk(target)
                                   if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store))
            current = statements[index]
            i += 2
        else:
            current = current[field] if type(field) is int else getattr(current, field)
            i += 1
    return allowed


def _free(node):
    if isinstance(node, (ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp)):
        bound, free = set(), set()
        for generator in node.generators:
            free.update(_free(generator.iter) - bound)
            bound.update(_stored(generator.target))
            for condition in generator.ifs:
                free.update(_free(condition) - bound)
        for name in ('elt', 'key', 'value'):
            if hasattr(node, name):
                free.update(_free(getattr(node, name)) - bound)
        return free
    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
        return {node.id}
    return set().union(*(_free(child) for child in ast.iter_child_nodes(node)))


def instantiate(schema, values):
    from .schema_learning import _type
    if len(values) != len(schema['holes']):
        raise ValueError('incorrect imperative binding count')
    tree = _tree(schema['template'])
    changes = []
    for hole, value in zip(schema['holes'], values):
        for path in hole['paths']:
            if hole['kind'] == 'expression':
                from .python_sandbox import _parse_ast
                replacement = _parse_ast(value, 'eval').body
                tag = _type(replacement)
                if not _free(replacement) <= _scope(tree, path, schema['arity']):
                    raise ValueError('imperative binding is outside lexical scope')
                if hole['type'] not in ('any', tag) and not (hole['type'] == 'number' and tag in ('int', 'float', 'number')):
                    raise ValueError('imperative binding type mismatch')
            elif hole['kind'] == 'operator':
                cls, family = getattr(ast, value, None), getattr(ast, hole['family'], None)
                if not isinstance(cls, type) or family not in (ast.operator, ast.cmpop, ast.unaryop) or not issubclass(cls, family):
                    raise ValueError('invalid imperative operator')
                replacement = cls()
            else:
                raise ValueError('unsupported imperative hole')
            changes.append((path, replacement))
    for path, replacement in sorted(changes, key=lambda x: -len(x[0])):
        parent = tree
        for part in path[:-1]:
            parent = parent[part] if type(part) is int else getattr(parent, part)
        if type(path[-1]) is int:
            parent[path[-1]] = copy.deepcopy(replacement)
        else:
            setattr(parent, path[-1], copy.deepcopy(replacement))
    result = ast.unparse(ast.fix_missing_locations(tree))
    if block(result, schema['arity']) != result:
        raise ValueError('imperative binding violates purity or canonical ownership')
    return result


def programs(owner):
    from xaip.python_tools import known_concepts, known_tools, extract_ast_concepts
    result = [{'id': r['id'], **r['content']} for r in known_concepts(owner) if r['content'].get('kind') == 'imperative_loop']
    for record in known_tools(owner):
        for concept in extract_ast_concepts(record['content']['source']):
            if concept.get('kind') == 'imperative_loop':
                result.append(dict(concept, id=record['id'], keywords=record['content'].get('keywords', [])))
    distinct = {}
    for p in result:
        distinct.setdefault((p['arity'], p['template']), p)
    return list(distinct.values())[:64]


def valid_record(record):
    from xaip.python_tools import _valid_learning_envelope
    try:
        if not _valid_learning_envelope(record, 'code_schema', 'SCHEMA|'):
            return False
        c = record['content']
        if (c.get('kind') != 'imperative_loop' or c.get('description_length') != MODEL
                or record['id'] != 'SCHEMA|' + sha(canon(core(c)))[:16]
                or type(c['arity']) is not int or not 1 <= c['arity'] <= 16
                or not 1 <= len(c['holes']) <= 12 or not 2 <= len(c['support']) <= 64
                or len({s['template'] for s in c['support']}) < 2
                or not {s['id'] for s in c['support']} <= set(record['provenance'])):
            return False
        derived = anti_unify(c['support'][0]['template'], c['support'][1]['template'], c['arity'])
        if derived is None or core(derived) != core(c) or derived['retained_nodes'] != c['retained_nodes']:
            return False
        if compression_gain(c) != c['compression_gain'] or c['compression_gain'] <= 0:
            return False
        for s in c['support']:
            if (block(s['template'], c['arity']) != s['template'] or instantiate(c, s['bindings']) != s['template']
                    or not isinstance(s['id'], str) or not s['id'].startswith(('CONCEPT|', 'TOOL|'))):
                return False
        return True
    except (KeyError, ValueError, TypeError, AttributeError, IndexError, RecursionError):
        return False


def known(owner):
    observed = {(p['id'], p['template']) for p in programs(owner)}
    return [r for key in owner.k.store.keys('semantic', 'SCHEMA|')
            if (r := owner.k.store.get('semantic', key)) and r['id'] == key and valid_record(r)
            and all((s['id'], s['template']) in observed for s in r['content']['support'])]


def induce(owner, new_ids):
    from .schema_learning import MAX_SCHEMAS
    observed, published = programs(owner), []
    existing = set(owner.k.store.keys('semantic', 'SCHEMA|'))
    for i, a in enumerate(observed):
        for b in observed[i + 1:]:
            if not {a['id'], b['id']} & set(new_ids) or a['arity'] != b['arity']:
                continue
            c = anti_unify(a['template'], b['template'], a['arity'])
            if c is None:
                continue
            key = 'SCHEMA|' + sha(canon(core(c)))[:16]
            support = [dict(id=p['id'], template=p['template'], bindings=v)
                       for p, v in zip((a, b), c.pop('bindings'))]
            if key in existing:
                continue  # Existing support remains immutable and sufficient.
            if len(existing) >= MAX_SCHEMAS:
                return published
            c.update(support=support, keywords=sorted(set(a.get('keywords', [])) | set(b.get('keywords', [])))[:128],
                     uses=0, epistemic_status='source_claim', verification_scope='inductive_hypothesis')
            evidence = [a['id'], b['id']]
            owner.mem.store('LEARNING', 'semantic', 'code_schema', c, source='anti_unification',
                            provenance=evidence, reason='imperative_schema_compression', key=key)
            record = dict(owner.k.store.get('semantic', key), kind='code_schema')
            owner.k.store.write('LEARNING', 'semantic', key, record, 'schema_kind_bound', evidence)
            existing.add(key)
            published.append(key)
    return published


def _options(hole, schema, examples, hint, prior, context, budget):
    observed = list(dict.fromkeys(s['bindings'][int(hole['name'].split('_')[1])] for s in schema['support']))
    values, preferred = [], []
    locals_ = sorted(set.intersection(*(_scope(_tree(schema['template']), p, schema['arity']) for p in hole['paths'])))
    loop_names = [n for n in locals_ if re.fullmatch(r'c\d+', n) and any(
        isinstance(t, ast.For) and n in _stored(t.target) for t in ast.walk(_tree(schema['template'])))]
    rows = [row for case in examples for arg in case.get('args', []) if type(arg) is list for row in arg[:32]][:128]
    fields = sorted(set.intersection(*(set(r) for r in rows)))[:16] if rows and all(type(r) is dict for r in rows) else []
    text = hint or ''
    role = hole['role']
    if hole['kind'] == 'operator':
        values = observed + {'operator': ['Add', 'Sub', 'Mult', 'Div'], 'cmpop': ['Eq', 'NotEq', 'Gt', 'Lt', 'GtE', 'LtE'],
                             'unaryop': ['UAdd', 'USub', 'Not']}[hole['family']]
    elif role == 'key':
        match = re.search(r'\bgroup\s+(?:by|key)\s+[\'"]([^\'"]+)[\'"]', text, re.I)
        preferred = [f'{n}[{match.group(1)!r}]' for n in loop_names] if match else []
        values = [f'{n}[{f!r}]' for n in loop_names for f in fields]
    elif role == 'filter':
        match = re.search(r'\bfilter\s+[\'"]([^\'"]+)[\'"]\s*(==|!=|>=|<=|>|<)\s*(True|False|-?\d+(?:\.\d+)?|[\'"][^\'"]*[\'"])', text, re.I)
        preferred = [f'{n}[{match.group(1)!r}] {match.group(2)} {match.group(3)}' for n in loop_names] if match else []
        for n in loop_names:
            for f in fields:
                if all(type(r[f]) is bool for r in rows):
                    values += [f'{n}[{f!r}] == True', f'{n}[{f!r}] == False']
                elif all(type(r[f]) in (int, float) for r in rows):
                    values += [f'{n}[{f!r}] > 0', f'{n}[{f!r}] >= 0']
        values.append('True')
    elif role == 'accumulator':
        match = re.search(r'\b(?:sum|total)\s+[\'"]([^\'"]+)[\'"]', text, re.I)
        preferred = [f'{n}[{match.group(1)!r}]' for n in loop_names] if match else ['1'] if re.search(r'\bcount\b', text, re.I) else []
        values = [f'{n}[{f!r}]' for n in loop_names for f in fields if all(type(r[f]) in (int, float) for r in rows)] + ['0', '1']
    elif hole['kind'] == 'expression':
        # Inner expressions need fresh record keys and numeric constants, not
        # only the two support bindings. Hints rank AST fillers; examples still
        # decide acceptance in the shared checked interpreter.
        if hole['type']=='str':
            values=[repr(f) for f in fields]
        elif hole['type'] in ('int','float','number'):
            values=[str(i) for i in range(-1,11)]
    words=set(re.findall(r'[A-Za-z_][A-Za-z0-9_]*',text.casefold()))
    if not preferred and role=='filter':
        preferred=[f'{n}[{f!r}] == True' for n in loop_names for f in fields
                   if f.casefold() in words and all(type(r[f]) is bool for r in rows)]
    if not preferred and role=='key':
        preferred=[f'{n}[{f!r}]' for n in loop_names for f in fields
                   if f.casefold() in words and all(type(r[f]) is str for r in rows)]
    if not preferred and hole['kind']=='expression':
        if hole['type']=='str':
            preferred=[repr(f) for f in fields if f.casefold() in words and
                       (role!='accumulator' or all(type(r[f]) in (int,float) for r in rows))]
        elif hole['type'] in ('int','float','number'): preferred=re.findall(r'(?<![\w.])-?\d+(?:\.\d+)?(?![\w.])',text)
    if hole['kind']=='operator' and hole['family']=='operator':
        preferred=[op for word,op in [('subtract','Sub'),('multiply','Mult'),('divide','Div'),('add','Add')]
                   if word in words]
    values = list(dict.fromkeys(preferred + observed + values))
    if hole['kind'] == 'expression':
        from .schema_learning import _type
        allowed = set.intersection(*(_scope(_tree(schema['template']), p, schema['arity']) for p in hole['paths']))
        values = [v for v in values if _free(ast.parse(v, mode='eval').body) <= allowed
                  and (hole['type'] in ('any', _type(ast.parse(v, mode='eval').body))
                       or hole['type'] == 'number' and _type(ast.parse(v, mode='eval').body) in ('int', 'float', 'number'))]
    if prior is not None:
        values = list(prior.order_fillers(values, hole['kind'], dict(context or {}, preferred_values=preferred), budget=budget))
    return values[:24], set(preferred)


def sources(name, params, examples, record, hint, budget, prior=None, context=None):
    from .python_sandbox import python_tool_definition
    schema = record['content']
    pairs = [_options(h, schema, examples, hint, prior, context, budget) for h in schema['holes']]
    options, preferred = [p[0] for p in pairs], [p[1] for p in pairs]
    if any(not o for o in options):
        return
    def priority(indices):
        return sum(bool(preferred[i]) and options[i][j] not in preferred[i] for i, j in enumerate(indices)), sum(indices)
    origin = (0,) * len(options)
    queue, seen, emitted = [(priority(origin), origin)], {origin}, 0
    while queue and emitted < 256:
        _, indices = heapq.heappop(queue)
        budget.charge(steps=1, units=1)
        try:
            body = instantiate(schema, [options[i][j] for i, j in enumerate(indices)])
            tree = _tree(body)
            mapping = {'p' + str(i): p for i, p in enumerate(params)}
            occupied = set(params) | {name}
            for local in sorted({n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and re.fullmatch(r'c\d+', n.id)}):
                fresh = 'local' + local[1:]
                while fresh in occupied:
                    fresh += 'value'
                mapping[local] = fresh
                occupied.add(fresh)
            class Rename(ast.NodeTransformer):
                def visit_Name(self, node):
                    return ast.copy_location(ast.Name(id=mapping.get(node.id, node.id), ctx=node.ctx), node)
            body = ast.unparse(ast.fix_missing_locations(Rename().visit(tree)))
            source = f"def {name}({', '.join(params)}):\n" + ''.join('    ' + line + '\n' for line in body.splitlines())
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
