"""Hierarchical pure-expression decomposition with stable legacy identities."""
import ast
import copy

from xaip.cognition.keywords import keyword_tokens


def decompose(source):
    # Lazy imports keep the sandbox as the single validation/execution boundary.
    from . import python_sandbox as ps
    tree = ps.safe_python_ast(source)
    functions = {}
    for statement in tree.body:
        if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant) and isinstance(statement.value.value, str):
            continue
        if not isinstance(statement, ast.FunctionDef) or statement.name in functions:
            raise ValueError('concept source requires distinct pure top-level functions')
        functions[statement.name] = statement
    if len(functions) > 128:
        raise ValueError('too many observed functions')
    shadowed = set(functions)
    result = {}
    work = [0]

    def tick(node):
        work[0] += len(list(ast.walk(node)))
        if work[0] > 20000:
            raise ValueError('hierarchical decomposition exceeds resource bounds')

    def parameters(function):
        args = function.args
        if function.decorator_list:
            raise ValueError('unsafe concept definition')
        ps._strip_module_annotations(function, shadowed)
        params = [arg.arg for arg in args.posonlyargs + args.args]
        if (not 1 <= len(params) <= 16 or args.defaults or args.kw_defaults or args.kwonlyargs
                or args.vararg or args.kwarg or getattr(function, 'type_params', [])):
            return None
        return params

    all_params = {name: parameters(function) for name, function in functions.items()}

    def normalize(node, bindings, stack):
        tick(node)
        scope = dict(bindings)
        occupied = set(scope) | {item.id for item in ast.walk(node) if isinstance(item, ast.Name)}
        class Inline(ast.NodeTransformer):
            def visit_Call(self, call):
                if isinstance(call.func, ast.Name) and call.func.id in functions:
                    name = call.func.id
                    if name in stack or len(stack) >= 16 or all_params[name] is None:
                        raise ValueError('recursive or unsupported concept helper')
                    params = all_params[name]
                    if len(call.args) > len(params) or any(isinstance(arg, ast.Starred) for arg in call.args):
                        raise ValueError('unsupported concept helper arguments')
                    bound = {param: normalize(arg, bindings, stack) for param, arg in zip(params, call.args)}
                    for keyword in call.keywords:
                        if keyword.arg not in params or keyword.arg in bound:
                            raise ValueError('unsupported concept helper keywords')
                        bound[keyword.arg] = normalize(keyword.value, bindings, stack)
                    if set(bound) != set(params):
                        raise ValueError('missing concept helper arguments')
                    value = walk(functions[name].body, bound, stack + (name,), [])
                    placeholder = 'inlinedvalue'
                    while placeholder in occupied:
                        placeholder += 'value'
                    occupied.add(placeholder)
                    scope[placeholder] = value
                    return ast.Name(id=placeholder, ctx=ast.Load())
                return self.generic_visit(call)
        expanded = Inline().visit(copy.deepcopy(node))
        # A fresh placeholder is substituted once, without interpreting its
        # canonical slots again as names in the caller's lexical scope.
        value = ps._normalize_expression(expanded, scope)
        ps._parse_ast(ast.unparse(value), 'eval')
        return value

    def walk(body, bindings, stack, pieces):
        for index, statement in enumerate(body):
            tick(statement)
            if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant) and isinstance(statement.value.value, str):
                continue
            if isinstance(statement, ast.Assign):
                if len(statement.targets) != 1 or not isinstance(statement.targets[0], ast.Name):
                    raise ValueError('concept assignments require local names')
                value = normalize(statement.value, bindings, stack)
                bindings[statement.targets[0].id] = value
                pieces.append(value)
            elif isinstance(statement, ast.Return):
                if statement.value is None:
                    raise ValueError('concept return needs a value')
                if index != len(body) - 1:
                    raise ValueError('unreachable concept statements')
                value = normalize(statement.value, bindings, stack)
                pieces.append(value)
                return value
            elif isinstance(statement, ast.If):
                condition = normalize(statement.test, bindings, stack)
                pieces.append(condition)
                rest = body[index + 1:]
                # A branch ending in return does not execute the trailing tail.
                def branch(statements):
                    combined = statements if statements and isinstance(statements[-1], ast.Return) else statements + rest
                    return walk(combined, dict(bindings), stack, pieces)
                yes, no = branch(statement.body), branch(statement.orelse)
                return ast.fix_missing_locations(ast.IfExp(test=condition, body=yes, orelse=no))
            else:
                raise ValueError('unsupported pure concept statement')
        raise ValueError('every concept branch must return a value')

    for name, function in functions.items():
        params = all_params[name]
        statements = [node for node in function.body if not (isinstance(node, ast.Expr)
                      and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str))]
        if all(isinstance(node, ast.Pass) for node in statements):
            continue
        if params is None:
            # Preserve the legacy omission of unsupported signatures, but still
            # validate every call and statement through the canonical extractor.
            ps.extract_ast_concepts(ast.unparse(function))
            continue
        words = keyword_tokens(name + ' ' + ' '.join(params) + ' ' + (ast.get_docstring(function) or ''))
        if any(isinstance(node, ast.For) for node in ast.walk(function)):
            concepts = ps.extract_ast_concepts(ast.unparse(function))
        else:
            bindings = {param: ast.Name(id='p' + str(i), ctx=ast.Load()) for i, param in enumerate(params)}
            pieces = []
            expression = walk(function.body, bindings, (name,), pieces)
            # One final lexical pass eliminates comprehension-slot collisions.
            slots = {'p' + str(i): ast.Name(id='p' + str(i), ctx=ast.Load()) for i in range(len(params))}
            hierarchical = (sum(isinstance(node, ast.Assign) for node in ast.walk(function)) >= 2
                            or any(isinstance(node, ast.If) for node in ast.walk(function)))
            expressions = [expression] + (pieces if hierarchical else [])
            concepts = []
            for value in expressions:
                normalized = ps._normalize_expression(value, slots)
                template = ast.unparse(normalized)
                core = {'arity': len(params), 'template': template}
                canonical = ps.extract_ast_concepts(ps.concept_function_source('concept', list(slots), core))
                if canonical != [core]:
                    raise ValueError('invalid hierarchical canonical expression')
                concepts.append(core)
        from .preconditions import declared_postconditions
        contracts = declared_postconditions(ast.get_docstring(function), params)
        if contracts and concepts:
            concepts[0] = dict(concepts[0], postconditions=contracts)
        for concept in concepts:
            identity = (concept['arity'], concept['template'], concept.get('kind'))
            if identity in result:
                result[identity]['keywords'] = sorted(set(result[identity]['keywords']) | set(words))[:128]
                from .preconditions import merge_postconditions
                merged = merge_postconditions(concept['arity'], result[identity].get('postconditions', []),
                                              concept.get('postconditions', []))
                if merged:
                    result[identity]['postconditions'] = merged
            else:
                result[identity] = dict(concept, keywords=words)
            if len(result) > 512:
                raise ValueError('hierarchical concepts exceed memory bounds')
    return sorted(result.values(), key=lambda item: (item['arity'], item['template']))
