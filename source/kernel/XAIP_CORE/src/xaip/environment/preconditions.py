"""Conservative, path-sensitive necessary domain conditions for pure ASTs."""
import ast
import copy
import re


def extract_preconditions(expression, parameters):
    from .python_sandbox import _parse_ast
    try:
        tree = _parse_ast(expression, 'eval').body
    except ValueError:
        tree = _parse_ast(expression)
    allowed = set(parameters)
    conditions = []

    def add(predicate, guards, reason, loops=(), **metadata):
        if loops:
            # A record condition is universal over actual iterations, never a
            # requirement that a possibly empty input contain a record.
            guarded = f'not ({" and ".join("(" + g + ")" for g in guards)}) or ({predicate})' if guards else predicate
            predicate = f'all(({guarded}) ' + ' '.join(f'for {name} in {iterator}' for name, iterator in loops) + ')'
            guards, metadata = [], {}
        nodes = [ast.parse(item, mode='eval') for item in [predicate] + guards]
        bound = {n.id for node in nodes for generator in ast.walk(node) if isinstance(generator, ast.comprehension)
                 for n in ast.walk(generator.target) if isinstance(n, ast.Name)}
        names = {n.id for node in nodes for n in ast.walk(node) if isinstance(n, ast.Name)} - bound
        if names - allowed - {'len', 'int', 'float', 'bool', 'str', 'isinstance', 'dict', 'list', 'tuple', 'all'}:
            return  # A comprehension-local constraint is not a condition on the whole input.
        item = {'predicate': predicate, 'when': list(guards), 'reason': reason, **metadata}
        if item not in conditions:
            conditions.append(item)

    def visit(node, guards, loops=()):
        if isinstance(node, ast.For):
            visit(node.iter, guards, loops)
            if isinstance(node.target, ast.Name):
                active = loops + ((node.target.id, ast.unparse(node.iter)),)
                for statement in node.body:
                    visit(statement, guards, active)
                for statement in node.orelse:
                    visit(statement, guards, loops)
            return
        if isinstance(node, ast.If):
            visit(node.test, guards, loops)
            test = ast.unparse(node.test)
            for statement in node.body:
                visit(statement, guards + [test], loops)
            for statement in node.orelse:
                visit(statement, guards + [f'not ({test})'], loops)
            return
        if isinstance(node, ast.IfExp):
            visit(node.test, guards, loops)
            test = ast.unparse(node.test)
            visit(node.body, guards + [test], loops)
            visit(node.orelse, guards + [f'not ({test})'], loops)
            return
        if isinstance(node, ast.BoolOp):
            active = list(guards)
            for value in node.values:
                visit(value, active, loops)
                text = ast.unparse(value)
                active.append(text if isinstance(node.op, ast.And) else f'not ({text})')
            return
        if isinstance(node, ast.Compare):
            visit(node.left, guards, loops)
            active, left = list(guards), node.left
            for operation, right in zip(node.ops, node.comparators):
                visit(right, active, loops)
                predicate = ast.Compare(left=copy.deepcopy(left), ops=[copy.deepcopy(operation)], comparators=[copy.deepcopy(right)])
                active.append(ast.unparse(predicate))
                left = right
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            active = list(guards)
            for generator in node.generators:
                visit(generator.iter, active, loops)
                active.append(f'len({ast.unparse(generator.iter)}) > 0')
                for condition in generator.ifs:
                    visit(condition, active, loops)
                    active.append(ast.unparse(condition))
            for field in ('elt', 'key', 'value'):
                if hasattr(node, field):
                    visit(getattr(node, field), active, loops)
            return
        if isinstance(node, ast.Subscript):
            # Parent shape/key checks precede the child access and every
            # denominator that reads it. Integer indices retain mapping support.
            visit(node.value, guards, loops)
            visit(node.slice, guards, loops)
            if isinstance(node.slice, ast.Constant):
                container, index = ast.unparse(node.value), node.slice.value
                if type(index) is str:
                    add(f'isinstance({container}, dict)', guards, 'record is a dictionary', loops)
                    add(f'{index!r} in {container}', guards, 'mapping key exists', loops)
                elif type(index) is int:
                    add(f'len({container}) >= {index + 1 if index >= 0 else -index}', guards, 'sequence index or mapping key',
                        loops, container=container, index=index)
            return
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)):
            visit(node.left, guards, loops)
            visit(node.right, guards, loops)
            denominator = node.right
            if (isinstance(denominator, ast.BinOp) and isinstance(denominator.op, ast.Sub)
                    and isinstance(denominator.right, ast.Constant)):
                predicate = f'{ast.unparse(denominator.left)} != {ast.unparse(denominator.right)}'
            else:
                predicate = f'({ast.unparse(denominator)}) != 0'
            add(predicate, guards, 'nonzero denominator', loops)
            return
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in ('get', 'keys', 'items', 'values'):
            visit(node.func.value, guards, loops)
            add(f'isinstance({ast.unparse(node.func.value)}, dict)', guards, 'record is a dictionary', loops)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.args:
            if isinstance(node.func.value, ast.Name) and node.func.value.id == 'math':
                value = ast.unparse(node.args[0])
                if node.func.attr in ('sqrt', 'isqrt', 'factorial'):
                    add(f'({value}) >= 0', guards, 'nonnegative math domain', loops)
                elif node.func.attr in ('log', 'log2', 'log10'):
                    add(f'({value}) > 0', guards, 'positive logarithm domain', loops)
        for child in ast.iter_child_nodes(node):
            visit(child, guards, loops)

    visit(tree, [])
    return conditions[:128]


def concept_preconditions(concept):
    return extract_preconditions(concept['template'], ['p' + str(i) for i in range(concept['arity'])])


def stored_preconditions_match(content, concept):
    """Accept authenticated v13 metadata while executing freshly derived guards."""
    current = concept_preconditions(concept)
    if content['preconditions'] == current:
        return True
    if 'postconditions' in content:
        return False  # v14 records carry the complete contract metadata.
    if concept.get('kind') == 'imperative_loop':
        return content['preconditions'] == []
    legacy = [c for c in current if c['reason'] != 'record is a dictionary']
    from xaip.kernel.kernel import canon
    return sorted(map(canon, content['preconditions'])) == sorted(map(canon, legacy))


def validate_postconditions(conditions, arity):
    """Validate finite output predicates in the ordinary checked guest language."""
    from . import python_sandbox as ps
    if conditions is None:
        return []
    if not isinstance(conditions, list) or len(conditions) > 16:
        raise ValueError('postconditions must be a list of at most 16 predicates')
    params = ['p' + str(i) for i in range(arity)]
    result = []
    for condition in conditions:
        predicate = condition if isinstance(condition, str) else condition.get('predicate') if isinstance(condition, dict) else None
        if not isinstance(predicate, str) or not 1 <= len(predicate) <= 1000:
            raise ValueError('invalid output postcondition')
        node = ps._parse_ast(predicate, 'eval').body
        names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
        bound = {n.id for g in ast.walk(node) if isinstance(g, ast.comprehension) for n in ast.walk(g.target) if isinstance(n, ast.Name)}
        if 'result' not in names or names - bound - set(params) - {'result'} - set(ps._BUILTINS) - set(ps._PURE_NAMESPACES):
            raise ValueError('output contract has an unbound name or no result')
        canonical = ast.unparse(node)
        ps.safe_python_ast(f"def contract({', '.join(params + ['result'])}):\n    return bool({canonical})\n")
        item = {'predicate': canonical, 'when': [], 'reason': 'output postcondition'}
        if not isinstance(condition, str) and condition != item:
            raise ValueError('noncanonical output contract')
        if item not in result:
            result.append(item)
    return result


def declared_postconditions(docstring, parameters):
    values = [match.group(1).strip() for line in (docstring or '').splitlines()
              if (match := re.fullmatch(r'\s*postcondition\s*:\s*(.*)', line, flags=re.I))]
    if any(not value for value in values):
        raise ValueError('output postcondition cannot be empty')
    mapping = {p: 'p' + str(i) for i, p in enumerate(parameters)}
    class Rename(ast.NodeTransformer):
        def visit_Name(self, node):
            return ast.copy_location(ast.Name(id=mapping.get(node.id, node.id), ctx=node.ctx), node)
    try:
        normalized = [ast.unparse(Rename().visit(ast.parse(value, mode='eval').body)) for value in values]
    except (SyntaxError, RecursionError) as exc:
        raise ValueError('invalid output postcondition') from exc
    return validate_postconditions(normalized, len(parameters))


def merge_postconditions(arity, *groups):
    """Retain every checked claim when canonical programs share an identity."""
    result = []
    for group in groups:
        for condition in validate_postconditions(group, arity):
            if condition not in result:
                result.append(condition)
    return validate_postconditions(sorted(result, key=lambda c: c['predicate']), arity)


def tool_postconditions(source, name):
    from .python_sandbox import python_tool_definition, extract_ast_concepts
    tree, params = python_tool_definition(source, name)
    declared = declared_postconditions(ast.get_docstring(tree.body[0]), params)
    patterns = extract_ast_concepts(source)
    inferred = concept_postconditions(patterns[0]) if len(patterns) == 1 else []
    return merge_postconditions(len(params), declared, inferred)


def concept_postconditions(concept):
    if 'postconditions' in concept:
        return validate_postconditions(concept['postconditions'], concept['arity'])
    if concept.get('kind') != 'imperative_loop':
        tree = ast.parse(concept['template'], mode='eval').body
        if isinstance(tree, ast.Call) and isinstance(tree.func, ast.Name) and tree.func.id == 'abs':
            return validate_postconditions(['result >= 0'], concept['arity'])
    return []


def check_postconditions(conditions, bindings, result):
    checked = check_preconditions(conditions, dict(bindings, result=result))
    return {'status': 'postcondition_violation' if checked['violations'] else 'postcondition_uncheckable'
            if checked['uncheckable'] else 'ok', 'postcondition_violations': checked['violations'],
            'postcondition_uncheckable': checked['uncheckable']}


def check_preconditions(conditions, bindings):
    from . import python_sandbox as ps
    failures, unknown = [], []
    params = list(bindings)
    args = [copy.deepcopy(bindings[p]) for p in params]

    def evaluate(expression):
        source = f"def domain({', '.join(params)}):\n    return bool({expression})\n"
        return ps.py_call_function(source.encode(), 'domain', args)

    for condition in conditions:
        try:
            active = all(evaluate(guard) for guard in condition['when'])
            valid = True
            if active and 'index' in condition:
                source = f"def domain({', '.join(params)}):\n    return {condition['container']}\n"
                container = ps.py_call_function(source.encode(), 'domain', args)
                valid = condition['index'] in container if type(container) is dict else (
                    -len(container) <= condition['index'] < len(container))
            elif active:
                valid = evaluate(condition['predicate'])
            if active and not valid:
                failures.append(copy.deepcopy(condition))
        except (ValueError, TypeError, RuntimeError):
            unknown.append(copy.deepcopy(condition))
    return {'status': 'out_of_domain' if failures else 'unknown' if unknown else 'in_domain',
            'violations': failures, 'uncheckable': unknown, 'sufficient_for_correctness': False}
