"""Deterministic, resource-bounded execution of structurally safe Python ASTs.

This is a restricted task language in an exclusively owned sandbox, not an
OS isolation boundary. No process-global tracing hooks or user callbacks enter
the host namespace. Runtime guards also bound work performed inside builtins.
"""
import ast
import builtins
import copy
from collections import OrderedDict
from contextlib import contextmanager
import gc
import keyword
import io
import math
import operator
import re
import sys
import types
import tokenize
from itertools import combinations, islice
from collections.abc import Mapping

from xaip.kernel.kernel import _check_json
from .search_budget import current_budget, reserve_candidate
from .pure_stdlib import (NAMESPACES as _PURE_NAMESPACES, MATH_FUNCTIONS, REGEX_FUNCTIONS,
                         PureNamespace, PureCall, trusted_value, pure_attribute, pure_call)

MAX_NODES = 2000
MAX_STEPS = 10000
MAX_UNITS = 10000
MAX_BITS = 4096
MAX_DEPTH = 64
MAX_SYNTHESIS_STEPS = 100000
MAX_SYNTHESIS_UNITS = 1000000
_AST_CACHE = OrderedDict()
_AST_CACHE_LIMIT = 512
_AST_PARSER = ast.parse


def _parse_ast(source, mode="exec"):
    """Cache bounded pristine syntax trees; callers always own a deep copy."""
    global _AST_PARSER
    if ast.parse is not _AST_PARSER:
        _AST_CACHE.clear()
        _AST_PARSER = ast.parse
    if not isinstance(source, str) or len(source) > 1_000_000:
        raise ValueError("invalid Python syntax")
    key = (source, mode)
    if key in _AST_CACHE:
        tree = _AST_CACHE.pop(key)
        _AST_CACHE[key] = tree
        return copy.deepcopy(tree)
    try:
        tree = ast.parse(source, mode=mode)
        nodes = list(ast.walk(tree))
    except (SyntaxError, ValueError, TypeError, RecursionError) as exc:
        raise ValueError("invalid Python syntax") from exc
    if len(nodes) > MAX_NODES:
        raise ValueError("Python AST exceeds 2000 nodes")
    pending = [(tree, 0)]
    while pending:
        node, depth = pending.pop()
        if depth > MAX_DEPTH:
            raise ValueError("Python AST exceeds resource bounds")
        pending.extend((child, depth + 1) for child in ast.iter_child_nodes(node))
    _AST_CACHE[key] = copy.deepcopy(tree)
    while len(_AST_CACHE) > _AST_CACHE_LIMIT:
        _AST_CACHE.popitem(last=False)
    return tree

_FORBIDDEN_NODES = (
    ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.AsyncFunctionDef,
    ast.Await, ast.Yield, ast.YieldFrom, ast.Try, getattr(ast, "TryStar", ast.Try), ast.With,
)
_FORBIDDEN_CALLS = {
    "eval", "exec", "compile", "open", "getattr", "setattr", "delattr",
    "globals", "locals", "vars", "input", "__import__", "breakpoint", "exit", "quit",
}
_BUILTINS = {name: getattr(builtins, name) for name in (
    "abs", "all", "any", "bool", "dict", "enumerate", "float", "int", "len",
    "list", "max", "min", "pow", "range", "reversed", "round", "set", "sorted",
    "str", "sum", "tuple", "zip", "isinstance",
)}
_OPS = {name: getattr(operator, name) for name in (
    "add", "sub", "mul", "truediv", "floordiv", "mod", "pow", "lshift", "rshift",
    "and_", "or_", "xor",
)}
_AST_OPS = {
    ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul", ast.Div: "truediv",
    ast.FloorDiv: "floordiv", ast.Mod: "mod", ast.Pow: "pow",
    ast.LShift: "lshift", ast.RShift: "rshift", ast.BitAnd: "and_",
    ast.BitOr: "or_", ast.BitXor: "xor",
}
_STRING_METHODS = {
    "capitalize", "casefold", "center", "count", "endswith", "expandtabs",
    "find", "index", "isalnum", "isalpha", "isascii", "isdecimal", "isdigit",
    "isidentifier", "islower", "isnumeric", "isprintable", "isspace", "istitle",
    "isupper", "join", "ljust", "lower", "lstrip", "partition", "removeprefix",
    "removesuffix", "replace", "rfind", "rindex", "rjust", "rpartition", "rsplit",
    "rstrip", "split", "splitlines", "startswith", "strip", "swapcase", "title",
    "upper", "zfill",
}
_METHODS = {
    str: _STRING_METHODS | {"encode"},
    bytes: (_STRING_METHODS - {"casefold", "isdecimal", "isidentifier", "isnumeric", "isprintable"})
           | {"decode", "hex"},
    list: {"append", "clear", "copy", "count", "extend", "index", "insert",
           "pop", "remove", "reverse", "sort"},
    tuple: {"count", "index"},
    dict: {"clear", "copy", "get", "items", "keys", "pop", "popitem", "setdefault", "update", "values"},
    set: {"add", "clear", "copy", "difference", "difference_update", "discard",
          "intersection", "intersection_update", "isdisjoint", "issubset", "issuperset",
          "pop", "remove", "symmetric_difference", "symmetric_difference_update", "union", "update"},
    int: {"as_integer_ratio", "bit_count", "bit_length", "to_bytes"},
    float: {"as_integer_ratio", "hex", "is_integer"},
    complex: {"conjugate"},
}
_MUTATING_METHODS = {
    list: {"append", "clear", "extend", "insert", "pop", "remove", "reverse", "sort"},
    dict: {"clear", "pop", "popitem", "setdefault", "update"},
    set: {"add", "clear", "difference_update", "discard", "intersection_update",
          "pop", "remove", "symmetric_difference_update", "update"},
}
_VIEWS = (type({}.keys()), type({}.values()), type({}.items()))
_ITERATORS = (types.GeneratorType, enumerate, zip, type(iter(range(0))),
              type(reversed(())), type(reversed([])))
# Only these native retention carriers may be inspected. In particular, generic
# referent traversal must never reach a function's globals or the host namespace.
_RETAINED_ITERATORS = frozenset((enumerate, zip, type(iter([])), type(iter(())),
    type(iter({})), type(iter({}.values())), type(iter({}.items())),
    type(iter(set())), type(iter("")), type(iter(b"")), type(iter(range(0))),
    type(iter(range(0, 1 << 100))), type(reversed(())), type(reversed([])),
    type(reversed({})), type(reversed({}.values())), type(reversed({}.items()))))
_PERCENT_WIDTH = re.compile(r"%(?:\([^)]*\))?[#0 +\-]*(\d+)?(?:\.(\d+))?")
_CODECS = {"utf-8", "utf-8-sig", "utf8", "ascii", "latin-1", "latin1", "iso-8859-1"}


def function_name(name):
    return (isinstance(name, str) and name.isidentifier()
            and not keyword.iskeyword(name) and not name.startswith("_"))


def callable_target_name(name):
    """Public functions and one public class/method qualification only."""
    return (isinstance(name, str) and 1 <= len(name.split('.')) <= 2
            and all(function_name(part) for part in name.split('.')))


def locate_function(tree, name):
    """Find an unambiguous function or public method in the pristine AST."""
    if not callable_target_name(name):
        return None
    parts = name.split('.')
    body = tree.body
    if len(parts) == 2:
        classes = [node for node in body if isinstance(node, ast.ClassDef) and node.name == parts[0]]
        if len(classes) != 1:
            return None
        body = classes[0].body
    targets = [node for node in body if isinstance(node, ast.FunctionDef) and node.name == parts[-1]]
    return targets[0] if len(targets) == 1 else None


class _PureInstance:
    """Private owned values; user class hooks are never compiled or invoked."""
    __slots__ = ('budget', 'name', 'attributes', 'namespace')

    def __init__(self, budget, name, attributes, namespace):
        self.budget, self.name = budget, name
        self.attributes, self.namespace = attributes, namespace


class _PureBoundMethod:
    __slots__ = ('owner', 'function')

    def __init__(self, owner, function):
        self.owner, self.function = owner, function


def _class_components(tree, prove_methods=True):
    """Prove the bounded class subset before any sandbox compilation."""
    classes = [node for node in tree.body if isinstance(node, ast.ClassDef)]
    all_classes = [node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)]
    if len(all_classes) != len(classes):
        raise ValueError('nested classes are forbidden')
    names = [node.name for node in classes]
    other_bindings = {node.id for statement in tree.body if not isinstance(statement, ast.ClassDef)
                      for node in ast.walk(statement) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)}
    other_bindings.update(node.name for node in tree.body if isinstance(node, ast.FunctionDef))
    result = {}
    imported_helpers = getattr(tree, '_xaip_imported_helpers', {})
    # Every flattened method shares one proof graph. Reserve generated names
    # across that complete graph so AB.c cannot overwrite the proof for A.Bc.
    occupied = set(_BUILTINS) | set(imported_helpers) | set(getattr(tree, '_xaip_imported_classes', {}))
    occupied.update(node.id for node in ast.walk(tree) if isinstance(node, ast.Name))
    occupied.update(node.arg for node in ast.walk(tree) if isinstance(node, ast.arg))
    occupied.update(node.name for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.ClassDef)))
    for cls in classes:
        if (not function_name(cls.name) or names.count(cls.name) != 1 or cls.name in other_bindings
                or cls.bases or cls.keywords or cls.decorator_list or getattr(cls, 'type_params', [])):
            raise ValueError('classes require a unique public name without inheritance or hooks')
        methods, constructor = {}, None
        for node in cls.body:
            if isinstance(node, ast.Pass) or (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
                    and isinstance(node.value.value, str)):
                continue
            if not isinstance(node, ast.FunctionDef):
                raise ValueError('classes may only contain a docstring and checked methods')
            args = node.args
            positions = args.posonlyargs + args.args
            parameters = positions + args.kwonlyargs
            if (not positions or positions[0].arg != 'self' or node.decorator_list or args.vararg or args.kwarg
                    or getattr(node, 'type_params', []) or len(parameters) > 17
                    or len(args.defaults) >= len(positions)
                    or len({arg.arg for arg in parameters}) != len(parameters)
                    or any(not function_name(arg.arg) for arg in parameters)):
                raise ValueError('methods require self and a fixed public signature')
            if node.name == '__init__':
                if constructor is not None:
                    raise ValueError('duplicate constructor')
                constructor = node
            elif not function_name(node.name) or node.name in methods:
                raise ValueError('private hooks and duplicate methods are forbidden')
            else:
                methods[node.name] = node
        attributes = {}
        if constructor is not None:
            for statement in constructor.body:
                if isinstance(statement, ast.Pass) or (isinstance(statement, ast.Expr)
                        and isinstance(statement.value, ast.Constant) and isinstance(statement.value.value, str)):
                    continue
                if (not isinstance(statement, ast.Assign) or len(statement.targets) != 1
                        or not isinstance(statement.targets[0], ast.Attribute)
                        or not isinstance(statement.targets[0].value, ast.Name)
                        or statement.targets[0].value.id != 'self'
                        or not function_name(statement.targets[0].attr)
                        or statement.targets[0].attr in attributes or statement.targets[0].attr in methods):
                    raise ValueError('constructors only assign unique public attributes from parameters')
                if any(isinstance(node, ast.Name) and node.id == 'self' for node in ast.walk(statement.value)):
                    raise ValueError('constructor expressions must be independent of instance state')
                attributes[statement.targets[0].attr] = statement.value
            probe = copy.deepcopy(constructor)
            probe.name = 'xaipconstructor'
            if probe.args.posonlyargs:
                probe.args.posonlyargs.pop(0)
            else:
                probe.args.args.pop(0)
            probe.body = [ast.Return(value=ast.Tuple(elts=list(attributes.values()), ctx=ast.Load()))]
            module_bindings = {node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
            for node in tree.body:
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    module_bindings.update(alias.asname or alias.name for alias in node.names)
                elif not isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                    module_bindings.update(item.id for item in ast.walk(node)
                                           if isinstance(item, ast.Name) and isinstance(item.ctx, ast.Store))
            inputs = {arg.arg for arg in probe.args.posonlyargs + probe.args.args + probe.args.kwonlyargs}
            if any(isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
                   and node.id in module_bindings - inputs for node in ast.walk(probe)):
                raise ValueError('constructor expressions cannot depend on module bindings')
            graph = ast.Module(body=[probe], type_ignores=[])
            if not _module_pure_helpers(graph, ''):
                raise ValueError('constructor expressions require a pure parameter expression')
        method_names = {}
        for name in methods:
            public = 'xaipmethod' + cls.name + name
            while public in occupied:
                public += 'helper'
            occupied.add(public)
            method_names[name] = public
        flattened_methods, field_parameters = {}, {}
        for name, method in methods.items():
            flattened, fields = _flatten_method(method, attributes, method_names)
            flattened.name = method_names[name]
            flattened_methods[name], field_parameters[name] = flattened, fields
        # Keep every module binding in the proof, including impure helpers and
        # classes named like builtins. Dropping them would incorrectly restore
        # the builtin meaning of a shadowed call in a method.
        result[cls.name] = {'class': cls, 'constructor': constructor, 'attributes': attributes,
                           'methods': methods, 'method_names': method_names,
                           'flattened_methods': flattened_methods, 'field_parameters': field_parameters}
    if prove_methods and result:
        flattened = [method for spec in result.values() for method in spec['flattened_methods'].values()]
        graph = ast.Module(body=[*tree.body, *flattened], type_ignores=[])
        graph._xaip_class_specs = result
        graph._xaip_imported_classes = getattr(tree, '_xaip_imported_classes', {})
        if len(list(ast.walk(graph))) > MAX_NODES:
            raise ValueError('class method graph exceeds resource bounds')
        if not {node.name for node in flattened} <= {
                node.name for node in _module_pure_helpers(graph, '', imported_helpers)}:
            raise ValueError('class methods require an acyclic pure graph without borrowed mutations')
    return result


def _flatten_method(method, attributes, method_names=None):
    """Replace instance fields by explicit borrowed inputs for purity/synthesis."""
    result = copy.deepcopy(method)
    field_names = {}
    occupied = {node.id for node in ast.walk(result) if isinstance(node, ast.Name)}
    occupied.update(arg.arg for arg in result.args.posonlyargs + result.args.args + result.args.kwonlyargs)
    for name in attributes:
        synthetic = 'xaipfield' + name
        while synthetic in occupied:
            synthetic += 'field'
        occupied.add(synthetic)
        field_names[name] = synthetic
    class Replace(ast.NodeTransformer):
        def visit_Call(self, node):
            if (method_names is not None and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name) and node.func.value.id == 'self'
                    and node.func.attr in method_names):
                return ast.copy_location(ast.Call(
                    func=ast.Name(id=method_names[node.func.attr], ctx=ast.Load()),
                    args=[ast.Name(id=field, ctx=ast.Load()) for field in field_names.values()]
                         + [self.visit(arg) for arg in node.args],
                    keywords=[ast.keyword(arg=kw.arg, value=self.visit(kw.value)) for kw in node.keywords]), node)
            return self.generic_visit(node)

        def visit_Attribute(self, node):
            if isinstance(node.value, ast.Name) and node.value.id == 'self':
                if not isinstance(node.ctx, ast.Load) or node.attr not in field_names:
                    raise ValueError('method may only read declared public instance attributes')
                return ast.copy_location(ast.Name(id=field_names[node.attr], ctx=ast.Load()), node)
            return self.generic_visit(node)

        def visit_Name(self, node):
            if node.id == 'self':
                raise ValueError('instance aliases may not escape pure methods')
            return node
    result.body = [Replace().visit(node) for node in result.body]
    if result.args.posonlyargs:
        result.args.posonlyargs.pop(0)
    else:
        result.args.args.pop(0)
    # Field parameters precede the ordinary signature and cannot have defaults.
    result.args.posonlyargs[:0] = [ast.arg(arg=value) for value in field_names.values()]
    return ast.fix_missing_locations(result), field_names


def _literal_class_assert(node, classes):
    """Inline literal method assertions are convention specs, not module effects."""
    if not isinstance(node, ast.Assert) or node.msg is not None:
        return False
    test = node.test
    if not (isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq)
            and isinstance(test.left, ast.Call) and isinstance(test.left.func, ast.Attribute)
            and isinstance(test.left.func.value, ast.Call)):
        return False
    call, init = test.left, test.left.func.value
    if (not isinstance(init.func, ast.Name) or init.func.id not in classes
            or call.func.attr not in classes[init.func.id]['methods']):
        return False
    try:
        for value in [*init.args, *call.args, *[kw.value for kw in init.keywords + call.keywords], test.comparators[0]]:
            _Budget().value(ast.literal_eval(value))
        return all(kw.arg is not None for kw in init.keywords + call.keywords)
    except (ValueError, TypeError, RuntimeError, RecursionError):
        return False


def _lower_classes(tree, budget, namespace):
    """Lower checked class definitions into ordinary instrumented functions."""
    classes = _class_components(tree)
    if not classes:
        return tree
    result, body = copy.copy(tree), []
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            if not _literal_class_assert(node, classes):
                body.append(node)
            continue
        spec = classes[node.name]
        constructor = spec['constructor']
        if constructor is None:
            constructor = ast.FunctionDef(name=node.name, args=ast.arguments(posonlyargs=[], args=[],
                kwonlyargs=[], kw_defaults=[], defaults=[]), body=[], decorator_list=[])
        else:
            constructor = copy.deepcopy(constructor)
            constructor.name = node.name
            if constructor.args.posonlyargs:
                constructor.args.posonlyargs.pop(0)
            else:
                constructor.args.args.pop(0)
        mapping = ast.Dict(keys=[ast.Constant(name) for name in spec['attributes']],
                           values=list(copy.deepcopy(spec['attributes']).values()))
        constructor.body = [ast.Return(value=_trusted('_new_instance', [ast.Constant(node.name), mapping]))]
        body.append(ast.copy_location(constructor, node))
        method_names = {}
        for name, method in spec['methods'].items():
            method = copy.deepcopy(method)
            # User identifiers cannot start with an underscore. A position in
            # this single lowered module is unique even for A_B.c vs A.B_c.
            method.name = '_class_method_' + str(len(body))
            method_names[name] = method.name
            body.append(method)
        budget.classes[(id(namespace), node.name)] = method_names
    result.body = body
    return ast.fix_missing_locations(result)


def _safe_python_ast_local(source, allow_imports=False):
    """Return a parsed safe module, or raise ValueError without executing it."""
    try:
        tree = _parse_ast(source)
        nodes = list(ast.walk(tree))
    except (SyntaxError, ValueError, TypeError, RecursionError) as exc:
        raise ValueError("invalid Python syntax") from exc
    if len(nodes) > MAX_NODES:
        raise ValueError("Python AST exceeds 2000 nodes")
    classes = _class_components(tree, prove_methods=not (allow_imports and
                                any(isinstance(node, ast.ImportFrom) for node in tree.body)))
    constructors = {id(spec['constructor']) for spec in classes.values() if spec['constructor'] is not None}
    for node in nodes:
        if isinstance(node, ast.ImportFrom) and allow_imports:
            if (node not in tree.body or node.level != 0 or not function_name(node.module)
                    or node.module in getattr(sys, "stdlib_module_names", frozenset())
                    or any(not function_name(alias.name) or alias.asname is not None and not function_name(alias.asname)
                           for alias in node.names)):
                raise ValueError("unsafe sibling module import")
        elif isinstance(node, _FORBIDDEN_NODES):
            raise ValueError("unsafe Python statement")
        names = []
        # Identifier fields also cover newer parser binding nodes such as
        # TypeVar/ParamSpec without requiring version-specific AST classes.
        for field in ("id", "attr", "name", "arg", "rest", "asname"):
            value = getattr(node, field, None)
            if isinstance(value, str):
                names.append(value)
        for field in ("names", "kwd_attrs"):
            names.extend(value for value in getattr(node, field, ()) if isinstance(value, str))
        if any(name.startswith("_") for name in names) and id(node) not in constructors:
            raise ValueError("private Python identifiers are forbidden")
        if isinstance(node, ast.Call):
            target = node.func
            name = target.id if isinstance(target, ast.Name) else target.attr if isinstance(target, ast.Attribute) else None
            if name in _FORBIDDEN_CALLS:
                raise ValueError("unsafe Python call")
    return tree


def safe_python_ast(source, module_resolver=None):
    """Validate a complete restricted sibling graph without Python imports."""
    if module_resolver is None:
        return _safe_python_ast_local(source)
    if not isinstance(module_resolver, Mapping) and not callable(module_resolver):
        raise ValueError("module_resolver must be a mapping or callable")
    graph, active, total_nodes = {}, [], [0]
    def validate(tree, sibling=False):
        total_nodes[0] += len(list(ast.walk(tree)))
        if total_nodes[0] > MAX_NODES:
            raise ValueError("Python module graph exceeds resource bounds")
        if sibling and any(not isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.ImportFrom))
                           and not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
                                    and isinstance(node.value.value, str)) for node in tree.body):
            raise ValueError("sibling modules require pure top-level functions and classes")
        imported, imported_classes, bindings = {}, {}, []
        occupied = {node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
        occupied.update(node.id for statement in tree.body if not isinstance(statement, (ast.FunctionDef, ast.ImportFrom))
                        for node in ast.walk(statement) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store))
        for statement in tree.body:
            if not isinstance(statement, ast.ImportFrom):
                continue
            name = statement.module
            if name in active:
                raise ValueError("circular module import")
            if name not in graph:
                if len(active) >= MAX_DEPTH or len(graph) >= 64:
                    raise ValueError("Python module graph exceeds resource bounds")
                try:
                    resolved = module_resolver.get(name) if isinstance(module_resolver, Mapping) else module_resolver(name)
                except Exception as exc:
                    raise ValueError("sibling module resolution failed") from exc
                if not isinstance(resolved, str):
                    raise ValueError("unknown sibling module import")
                active.append(name)
                module = _safe_python_ast_local(resolved.lstrip("\ufeff"), allow_imports=True)
                validate(module, sibling=True)
                active.pop()
                classes = _class_components(module)
                classes.update(getattr(module, '_xaip_imported_classes', {}))
                pure = {node.name: node for node in _module_pure_helpers(module, "", getattr(module, "_xaip_imported_helpers", {}))}
                pure.update(getattr(module, '_xaip_imported_helpers', {}))
                graph[name] = {"tree": module, "pure": pure, "classes": classes}
                module._xaip_allowed_functions = set(pure)
            for alias in statement.names:
                local = alias.asname or alias.name
                if (local in occupied or local in imported or local in imported_classes
                        or alias.name not in graph[name]["pure"] and alias.name not in graph[name]['classes']):
                    raise ValueError("missing, impure or shadowed sibling helper")
                if alias.name in graph[name]['classes']:
                    imported_classes[local] = graph[name]['classes'][alias.name]
                else:
                    imported[local] = graph[name]["pure"][alias.name]
                bindings.append((name, alias.name, local))
        tree._xaip_imports = bindings
        tree._xaip_imported_helpers = imported
        tree._xaip_imported_classes = imported_classes
        tree._xaip_modules = graph
    tree = _safe_python_ast_local(source, allow_imports=True)
    validate(tree)
    _class_components(tree)
    return tree


def validate_python_source(source, module_resolver=None):
    """Public syntax validator; a resolver never grants host import authority."""
    return safe_python_ast(source, module_resolver=module_resolver)


def py_syntax_valid(data, module_resolver=None):
    try:
        safe_python_ast(data.decode("utf-8-sig"), module_resolver=module_resolver)
        return True
    except (ValueError, UnicodeError, TypeError, RecursionError):
        return False


class _SynthesisBudget:
    """Shared deterministic ceilings across fresh candidate runtimes."""
    def __init__(self, candidate_limit=256):
        if type(candidate_limit) is not int or candidate_limit not in (256, 512):
            raise ValueError('candidate limit must be 256 or 512')
        self.candidate_limit = candidate_limit
        self.steps = 0
        self.units = 0
        self.exhausted = False

    @property
    def search(self):
        # A reusable local budget must follow the active request, not retain
        # the allowance of an earlier request after its ContextVar resets.
        return current_budget()

    def charge(self, steps=0, units=0):
        if self.search is not None:
            try:
                self.search.charge(steps, units)
            except RuntimeError:
                self.exhausted = True
                raise
        self.steps += steps
        self.units += units
        if self.steps > MAX_SYNTHESIS_STEPS or self.units > MAX_SYNTHESIS_UNITS:
            self.exhausted = True
            raise RuntimeError("AST synthesis exceeds resource bounds")


def _validate_candidate_count(value, synthesis=None):
    """Keep raw APIs at 256; explicit directory actions share a 512 ceiling."""
    limit = 256 if synthesis is None else synthesis.candidate_limit
    if type(value) is not int or not 1 <= value <= limit:
        raise ValueError(f'max_candidates must be an integer from 1 to {limit}')


class _Budget:
    def __init__(self, synthesis=None):
        self._synthesis = synthesis
        self.verify_output_contracts = False
        self.output_contracts = {}
        self.steps = 0
        self.namespace = {}
        self.namespaces = []
        self.module_mode = False
        self.module_units = 0
        self.active_functions = []
        self.active_values = []
        self.inspection_units = 0
        self.mutations = 0
        self.classes = {}
        self.function_type_sigs = {}

    @property
    def synthesis(self):
        return current_budget() if self._synthesis is None else self._synthesis

    def tick(self, count=1):
        self.steps += count
        if self.synthesis is not None:
            self.synthesis.charge(steps=count)
        if self.steps > MAX_STEPS:
            raise RuntimeError("Python execution exceeds 10000 steps")

    def value(self, value):
        """Bound nested values, cycles, integer growth, and iterable sizes."""
        units = self.measure(value)
        if self.module_mode:
            self.module_units += units
            if self.module_units > MAX_UNITS:
                raise RuntimeError("Python module graph exceeds memory bounds")
        return value

    def owns_namespace(self, namespace):
        return namespace is self.namespace or any(namespace is item for item in self.namespaces)

    def inspect(self, count=1):
        """Charge retained-value inspection to the shared deterministic budget."""
        previous = self.inspection_units // 100
        self.inspection_units += count
        self.tick(self.inspection_units // 100 - previous)

    @contextmanager
    def holding(self, *values):
        """Retain native-call and builder roots only during their active scope."""
        position = len(self.active_values)
        self.active_values.extend(values)
        try:
            yield
        finally:
            del self.active_values[position:]

    def measure(self, value, depth=0, ancestors=frozenset(), replacements=None, checked=None):
        pending = [(value, depth, ancestors)]
        units = 0
        while pending:
            item, depth, ancestors = pending.pop()
            identity = id(item)
            if replacements is not None:
                self.inspect()
                item = replacements.get(identity, item)
            if checked is not None:
                checked.add(identity)
            units += 1
            if self.synthesis is not None:
                self.synthesis.charge(units=1)
            if depth > MAX_DEPTH or units > MAX_UNITS:
                raise RuntimeError("Python value exceeds resource bounds")
            kind = type(item)
            if item is None or kind is bool:
                continue
            if kind is int:
                if item.bit_length() > MAX_BITS:
                    raise RuntimeError("Python integer exceeds resource bounds")
            elif kind in (float, complex):
                if not (math.isfinite(item.real) and math.isfinite(item.imag)):
                    raise RuntimeError("nonfinite Python value")
            elif kind in (str, bytes):
                if len(item) > MAX_UNITS:
                    raise RuntimeError("Python string exceeds resource bounds")
                units += max(0, len(item) - 1)
                if self.synthesis is not None:
                    self.synthesis.charge(units=max(0, len(item) - 1))
                if units > MAX_UNITS:
                    raise RuntimeError("Python value exceeds resource bounds")
            elif kind in (list, tuple, dict, set):
                if len(item) > MAX_UNITS or identity in ancestors:
                    raise RuntimeError("Python collection exceeds resource bounds")
                children = list(item.items()) if kind is dict else item
                if replacements is not None:
                    self.inspect(len(children))
                next_ancestors = ancestors | {identity}
                if kind is dict:
                    # dict.items() creates temporary pair tuples. Their ids can
                    # be reused after release, so they cannot be cycle roots.
                    # Keep the established pair cost/depth without retaining
                    # synthetic identities in the actual object ancestry.
                    units += len(children)
                    if self.synthesis is not None:
                        self.synthesis.charge(units=len(children))
                    if replacements is not None:
                        # Preserve the original pair-node and two-child
                        # inspection charges without using temporary ids.
                        self.inspect(3 * len(children))
                    pending.extend((child, depth + 2, next_ancestors)
                                   for pair in children for child in pair)
                else:
                    pending.extend((child, depth + 1, next_ancestors) for child in children)
            elif kind is _PureInstance and item.budget is self:
                if identity in ancestors or (id(item.namespace), item.name) not in self.classes:
                    raise RuntimeError('invalid pure instance value')
                pending.append((item.attributes, depth + 1, ancestors | {identity}))
            elif kind is _PureBoundMethod and item.owner.budget is self:
                pending.extend(((item.owner, depth + 1, ancestors | {identity}),
                                (item.function, depth + 1, ancestors | {identity})))
            elif trusted_value(item):
                continue
            elif kind is range or isinstance(item, _VIEWS):
                if len(item) > MAX_UNITS:
                    raise RuntimeError("Python iterable exceeds resource bounds")
            elif (isinstance(item, _ITERATORS)
                  or replacements is not None and kind in _RETAINED_ITERATORS):
                continue
            elif (isinstance(item, types.FunctionType) and self.owns_namespace(item.__globals__)
                  or any(item is fn for fn in _BUILTINS.values())):
                continue
            elif isinstance(item, (types.BuiltinMethodType, types.BuiltinFunctionType)):
                owner = getattr(item, "__self__", None)
                name = getattr(item, "__name__", "")
                if name not in _METHODS.get(type(owner), set()):
                    raise RuntimeError("unsupported Python callable")
            else:
                raise RuntimeError("unsupported Python value")
        return units

    def retained(self, item):
        """Read only sandbox retention edges without retaining frames or globals."""
        kind = type(item)
        if kind in (list, tuple, set):
            yield from item
        elif kind is dict:
            for key, value in item.items():
                yield key
                yield value
        elif kind is _PureInstance and item.budget is self:
            yield item.attributes
        elif kind is _PureBoundMethod and item.owner.budget is self:
            yield item.owner
            yield item.function
        elif kind is types.FunctionType and self.owns_namespace(item.__globals__):
            for metadata in (item.__defaults__, item.__kwdefaults__, item.__annotations__):
                if metadata:
                    yield metadata
            for cell in item.__closure__ or ():
                try:
                    yield cell.cell_contents
                except ValueError:
                    pass  # An empty recursive closure has no retained value yet.
        elif kind in (types.BuiltinMethodType, types.BuiltinFunctionType):
            owner = getattr(item, "__self__", None)
            if type(owner) in _METHODS:
                yield owner
        elif kind is types.GeneratorType:
            frame = item.gi_frame
            try:
                if frame is not None and (self.owns_namespace(frame.f_globals)
                        or frame.f_globals is globals() and frame.f_locals.get("self") is self):
                    for value in frame.f_locals.values():
                        if value is not self:
                            yield value
                    if item.gi_yieldfrom is not None:
                        yield item.gi_yieldfrom
            finally:
                del frame
        elif kind in _RETAINED_ITERATORS or kind in _VIEWS:
            yield from gc.get_referents(item)

    def preflight(self, owner, candidate, replacements=None):
        """Validate live parents using virtual replacements before any mutation.

        Shared references retain their original logical identities, so every
        alias contributes to its parent's bound and cycles still fail. The walk
        is private and bounded; it installs no trace hook or object registry.
        """
        replacements = dict(replacements or {})
        replacements[id(owner)] = candidate
        pending = [owner, *self.active_functions, *self.active_values]
        for namespace in self.namespaces or [self.namespace]:
            for name, value in namespace.items():
                self.inspect()
                if not name.startswith("_"):
                    pending.append(value)
        frame = sys._getframe(1)
        try:
            while frame is not None:
                self.inspect()
                if self.owns_namespace(frame.f_globals):
                    for value in frame.f_locals.values():
                        self.inspect()
                        pending.append(value)
                frame = frame.f_back
        finally:
            del frame
        seen, checked = set(), set()
        while pending:
            self.inspect()
            item = pending.pop()
            identity = id(item)
            if identity in seen:
                continue
            seen.add(identity)
            if identity not in checked:
                self.measure(item, replacements=replacements, checked=checked)
            item = replacements.get(identity, item)
            for retained in self.retained(item):
                self.inspect()
                pending.append(retained)

    def iterate(self, source):
        self.value(source)
        for item in source:
            self.tick()
            yield self.value(item)

    def collect(self, source):
        return self.sequence(self.iterate(source))

    def sequence(self, source, kind=list):
        """Check cumulative nested units before inserting each produced item."""
        values = set() if kind is set else []
        units = 1
        version = self.mutations
        with self.holding(values, source):
            for item in source:
                if version != self.mutations:
                    # Earlier inserted children can grow or shrink while the
                    # next expression is evaluated. Invalidate their cached cost.
                    units = self.measure(values, replacements={})
                    version = self.mutations
                if kind is set and item in values:
                    continue
                cost = self.measure(item, 1, frozenset({id(values)}))
                if units + cost > MAX_UNITS:
                    raise RuntimeError("Python collection exceeds resource bounds")
                self.tick()
                if kind is set:
                    values.add(item)
                else:
                    values.append(item)
                units += cost
            return tuple(values) if kind is tuple else values

    def mapping(self, source=(), keywords=None):
        pairs = source.items() if type(source) is dict else source
        values, units = {}, 1
        version = self.mutations
        with self.holding(values, pairs):
            for pair in self.iterate(pairs):
                pair = self.collect(pair)
                if len(pair) != 2:
                    raise ValueError("dictionary entries must contain two items")
                key, value = pair
                if version != self.mutations:
                    units = self.measure(values, replacements={})
                    version = self.mutations
                cost = self.measure((key, value), 1, frozenset({id(values)}))
                previous = self.measure((key, values[key]), 1) if key in values else 0
                if units - previous + cost > MAX_UNITS:
                    raise RuntimeError("Python collection exceeds resource bounds")
                values[key], units = value, units - previous + cost
            for key, value in (keywords or {}).items():
                self.set_item(values, key, value)
            return values

    def literal(self, kind, parts):
        # A generated comprehension preserves enclosing walrus bindings and
        # evaluates each expression/expansion in its original order.
        def items():
            for expanded, value in self.iterate(parts):
                if expanded:
                    if kind == "dict":
                        if type(value) is not dict:
                            raise TypeError("dictionary expansion needs a mapping")
                        value = value.items()
                    yield from self.iterate(value)
                else:
                    yield self.value(value)
        if kind == "dict":
            return self.mapping(items())
        return self.sequence(items(), {"list": list, "tuple": tuple, "set": set}[kind])

    def item_candidate(self, owner, key, right, replacements=None):
        self.value(owner)
        self.value(right)
        if type(owner) is list:
            if isinstance(key, slice):
                right = self.collect(right)
                removed = len(range(*key.indices(len(owner))))
                if (key.step is None or key.step == 1) and len(owner) - removed + len(right) > MAX_UNITS:
                    raise RuntimeError("Python collection exceeds resource bounds")
            else:
                self.value(key)
            candidate = owner.copy()
        elif type(owner) is dict:
            self.value(key)
            if key not in owner and len(owner) == MAX_UNITS:
                raise RuntimeError("Python collection exceeds resource bounds")
            candidate = owner.copy()
        else:
            raise TypeError("unsupported Python item assignment")
        candidate[key] = right
        self.measure(candidate, ancestors=frozenset({id(owner)}))
        self.preflight(owner, candidate, replacements)
        return candidate, right

    def set_item(self, owner, key, right):
        self.tick()
        _, right = self.item_candidate(owner, key, right)
        owner[key] = right
        self.mutations += 1

    def delete_item(self, owner, key):
        self.tick()
        self.value(owner)
        if type(owner) not in (list, dict):
            raise TypeError("unsupported Python item deletion")
        if isinstance(key, slice):
            for part in (key.start, key.stop, key.step):
                self.value(part)
        else:
            self.value(key)
        del owner[key]
        self.mutations += 1

    def inplace(self, name, left, right, owner=None, key=None):
        if type(left) is list and name == "add":
            candidate = left.copy()
            self.method(candidate.extend, (right,), {})
        else:
            candidate = self.binary(name, left, right)
        mutable = type(left) in (list, dict, set) and type(candidate) is type(left)
        replacements = {id(left): candidate} if mutable else None
        if owner is not None:
            self.item_candidate(owner, key, candidate, replacements)
        if mutable:
            self.measure(candidate, ancestors=frozenset({id(left)}))
            self.preflight(left, candidate)
            if type(left) is list:
                left[:] = candidate
            else:
                left.clear()
                left.update(candidate)
            self.mutations += 1
            return left
        return candidate

    def render_bound(self, value):
        """Bound repr/format work, including repeated shared substructures."""
        self.value(value)
        todo, size = [value], 0
        while todo:
            item = todo.pop()
            if type(item) in (list, tuple, set):
                size += 2 + len(item) * 2
                todo.extend(item)
            elif type(item) is dict:
                size += 2 + len(item) * 4
                todo.extend(x for pair in item.items() for x in pair)
            elif type(item) in (str, bytes):
                size += len(item) * 4 + 3
            elif type(item) in (bool, int, float, complex) or item is None:
                size += len(str(item)) + 3
            else:
                raise RuntimeError("only plain values can be rendered")
            if size > MAX_UNITS:
                raise RuntimeError("Python rendering exceeds resource bounds")
        return size

    def attribute(self, owner, name):
        self.value(owner)
        if type(owner) is PureNamespace:
            return pure_attribute(owner, name)
        if type(owner) is _PureInstance and owner.budget is self:
            if name in owner.attributes:
                return self.value(owner.attributes[name])
            method = self.classes[(id(owner.namespace), owner.name)].get(name)
            if method is not None:
                return _PureBoundMethod(owner, owner.namespace[method])
            raise AttributeError('unknown pure instance attribute')
        allowed = _METHODS.get(type(owner), set())
        if name in allowed:
            return getattr(owner, name)
        if type(owner) in (bool, int, float, complex) and name in ("real", "imag"):
            return getattr(owner, name)
        if owner is dict and name == "fromkeys":
            return dict.fromkeys
        raise RuntimeError("unsupported Python attribute")

    def new_instance(self, name, attributes, namespace):
        self.tick()
        self.value(attributes)
        if (id(namespace), name) not in self.classes:
            raise RuntimeError('unregistered pure class')
        instance = _PureInstance(self, name, attributes, namespace)
        return self.value(instance)

    def binary(self, name, left, right):
        self.tick()
        self.value(left)
        self.value(right)
        if name == "mul":
            if type(left) in (str, bytes, list, tuple) and type(right) in (int, bool):
                if len(left) * max(0, right) > MAX_UNITS:
                    raise RuntimeError("Python repetition exceeds resource bounds")
                if type(left) in (list, tuple) and 1 + (self.measure(left) - 1) * max(0, right) > MAX_UNITS:
                    raise RuntimeError("Python repetition exceeds resource bounds")
            if type(right) in (str, bytes, list, tuple) and type(left) in (int, bool):
                if len(right) * max(0, left) > MAX_UNITS:
                    raise RuntimeError("Python repetition exceeds resource bounds")
                if type(right) in (list, tuple) and 1 + (self.measure(right) - 1) * max(0, left) > MAX_UNITS:
                    raise RuntimeError("Python repetition exceeds resource bounds")
            if type(left) in (int, bool) and type(right) in (int, bool) and left.bit_length() + right.bit_length() > MAX_BITS + 1:
                raise RuntimeError("Python multiplication exceeds resource bounds")
        if name == "add" and type(left) is type(right) and type(left) in (str, bytes, list, tuple):
            if len(left) + len(right) > MAX_UNITS:
                raise RuntimeError("Python concatenation exceeds resource bounds")
            if type(left) in (list, tuple) and self.measure(left) + self.measure(right) - 1 > MAX_UNITS:
                raise RuntimeError("Python concatenation exceeds resource bounds")
        if name == "pow":
            if type(right) in (int, bool) and right >= 0 and type(left) in (int, bool):
                if abs(left) > 1 and left.bit_length() * right > MAX_BITS:
                    raise RuntimeError("Python power exceeds resource bounds")
                self.tick(max(1, right.bit_length()))
        if name == "lshift" and type(right) in (int, bool) and right >= 0:
            if type(left) in (int, bool) and left.bit_length() + right > MAX_BITS:
                raise RuntimeError("Python shift exceeds resource bounds")
        if name == "mod" and type(left) in (str, bytes):
            self.render_bound(right)
            text = left.decode("ascii") if type(left) is bytes else left
            for match in _PERCENT_WIDTH.finditer(text):
                if any(int(digits) > MAX_UNITS for digits in match.groups() if digits):
                    raise RuntimeError("Python format width exceeds resource bounds")
            if "*" in text and (type(right) is not tuple
                                or any(type(x) is int and abs(x) > MAX_UNITS for x in right)):
                raise RuntimeError("Python dynamic format width exceeds resource bounds")
            # Bound every formatted field before the stdlib can expand it.
            fields = text.count("%")
            if fields * (self.render_bound(right) + max(
                    [int(x) for m in _PERCENT_WIDTH.finditer(text) for x in m.groups() if x] or [0])) > MAX_UNITS:
                raise RuntimeError("Python formatting exceeds resource bounds")
        return self.value(_OPS[name](left, right))

    def assign_item(self, owner, key, previous, name, right):
        result = self.inplace(name, previous, right, owner, key)
        self.set_item(owner, key, result)

    def formatted(self, value, conversion, spec):
        self.tick()
        self.render_bound(value)
        if (not isinstance(spec, str) or len(spec) > MAX_UNITS
                or any(int(x) > MAX_UNITS for x in re.findall(r"\d+", spec))):
            raise RuntimeError("Python format width exceeds resource bounds")
        if conversion == 115:
            value = str(value)
        elif conversion == 114:
            value = repr(value)
        elif conversion == 97:
            value = ascii(value)
        return self.value(format(value, spec))

    def joined(self, parts):
        self.value(parts)
        if sum(len(part) for part in parts) > MAX_UNITS:
            raise RuntimeError("Python string exceeds resource bounds")
        return "".join(parts)

    def method(self, fn, args, kwargs):
        owner, name = fn.__self__, fn.__name__
        if owner is dict and name == "fromkeys":
            bound = self.arguments(args, kwargs, ("iterable", "value"), 1, {"value": None}, 2)
            return self.mapping((key, bound["value"]) for key in self.iterate(bound["iterable"]))
        self.attribute(owner, name)
        if name in ("extend", "update", "union", "intersection", "difference",
                    "intersection_update", "difference_update", "symmetric_difference",
                    "symmetric_difference_update", "isdisjoint", "issubset", "issuperset"):
            args = tuple(self.collect(x) if isinstance(x, _ITERATORS) else x for x in args)
        if type(owner) in (str, bytes):
            if name == "join":
                parts = self.collect(args[0])
                if len(owner) * max(0, len(parts) - 1) + sum(len(x) for x in parts) > MAX_UNITS:
                    raise RuntimeError("Python join exceeds resource bounds")
                args = (parts,) + args[1:]
            if name in ("center", "ljust", "rjust", "zfill", "expandtabs"):
                width = args[0] if args else kwargs.get("width", kwargs.get("tabsize", 8))
                if type(width) is not int or abs(width) > MAX_UNITS:
                    raise RuntimeError("Python width exceeds resource bounds")
                if name == "expandtabs" and len(owner) * max(1, width) > MAX_UNITS:
                    raise RuntimeError("Python expansion exceeds resource bounds")
            if name == "replace" and len(args) >= 2:
                old, new = args[:2]
                count = args[2] if len(args) > 2 else kwargs.get("count", -1)
                replacements = owner.count(old) if count < 0 else min(count, owner.count(old))
                if len(owner) + replacements * max(0, len(new) - len(old)) > MAX_UNITS:
                    raise RuntimeError("Python replacement exceeds resource bounds")
            if name in ("encode", "decode"):
                encoding = args[0] if args else kwargs.get("encoding", "utf-8")
                if not isinstance(encoding, str) or encoding.lower().replace("_", "-") not in _CODECS:
                    raise RuntimeError("unsupported Python codec")
                errors = args[1] if len(args) > 1 else kwargs.get("errors", "strict")
                if errors not in ("strict", "ignore", "replace"):
                    raise RuntimeError("unsupported Python codec error handler")
        if type(owner) is int and name == "to_bytes":
            length = args[0] if args else kwargs.get("length", 1)
            if type(length) is not int or not 0 <= length <= MAX_UNITS:
                raise RuntimeError("Python byte allocation exceeds resource bounds")
        if type(owner) is list and name == "sort":
            self.tick(max(1, len(owner) * max(1, len(owner).bit_length())))
            key = kwargs.get("key")
            if key is not None:
                kwargs = dict(kwargs, key=lambda item: self.call(key, item))
        if type(owner) is list and name in ("append", "insert", "extend"):
            if name == "extend" and args:
                args = (self.collect(args[0]),) + args[1:]
            growth = len(args[0]) if name == "extend" and args else 1
            if len(owner) + growth > MAX_UNITS:
                raise RuntimeError("Python collection exceeds resource bounds")
            candidate = owner.copy()
            getattr(candidate, name)(*args, **kwargs)
            self.measure(candidate, ancestors=frozenset({id(owner)}))
            self.preflight(owner, candidate)
            self.tick(max(1, growth))
        if type(owner) is dict and name in ("update", "setdefault"):
            if name == "update":
                if len(args) > 1:
                    raise TypeError("too many dictionary update arguments")
                incoming = self.mapping(args[0] if args else (), kwargs)
                candidate = self.mapping((pair for mapping in (owner, incoming) for pair in mapping.items()))
                self.measure(candidate, ancestors=frozenset({id(owner)}))
                self.preflight(owner, candidate)
                args, kwargs = (incoming,), {}
            else:
                candidate = owner.copy()
                candidate.setdefault(*args, **kwargs)
                self.measure(candidate, ancestors=frozenset({id(owner)}))
                self.preflight(owner, candidate)
        if type(owner) is set and name in ("add", "update", "union"):
            sources = (args,) if name == "add" else args
            candidate = self.sequence((item for source in (owner,) + sources
                                       for item in self.iterate(source)), set)
            self.measure(candidate, ancestors=frozenset({id(owner)}))
            if name in ("add", "update"):
                self.preflight(owner, candidate)
        if type(owner) is set and name in ("symmetric_difference", "symmetric_difference_update"):
            if len(args) != 1 or kwargs:
                raise TypeError("symmetric difference needs one positional iterable")
            other = self.sequence(self.iterate(args[0]), set)
            candidate = self.sequence((item for source, excluded in ((owner, other), (other, owner))
                                       for item in self.iterate(source) if item not in excluded), set)
            self.measure(candidate, ancestors=frozenset({id(owner)}))
            if name == "symmetric_difference_update":
                self.preflight(owner, candidate)
            args = (other,)
        # Native list.sort temporarily hides its elements while invoking keys.
        # Preserve their aliases until the native operation completes or fails.
        roots = (owner.copy(),) if type(owner) is list and name == "sort" else ()
        with self.holding(*roots):
            result = fn(*args, **kwargs)
        if name in _MUTATING_METHODS.get(type(owner), set()):
            self.mutations += 1
        self.value(owner)
        return self.value(result)

    def call(self, fn, /, *args, **kwargs):
        self.tick()
        self.value(args)
        self.value(kwargs)
        with self.holding(fn, args, kwargs):
            return self.invoke(fn, *args, **kwargs)

    def check_output_contract(self, fn, args, kwargs, result):
        """Check guest declarations using this same namespace/work budget."""
        if not isinstance(fn, types.FunctionType) or not self.owns_namespace(fn.__globals__):
            raise ValueError('output contracts require an owned guest function')
        if fn not in self.output_contracts:
            from .preconditions import declared_postconditions
            import inspect
            signature = inspect.signature(fn, follow_wrapped=False)
            params = list(signature.parameters)
            conditions = declared_postconditions(fn.__doc__, params)
            evaluator = None
            if conditions:
                names = ['p' + str(i) for i in range(len(params))] + ['result']
                predicate = ' and '.join('bool(' + c['predicate'] + ')' for c in conditions)
                source = f"def output_contract({', '.join(names)}):\n    return {predicate}\n"
                evaluator = _execution_namespace(safe_python_ast(source), self)['output_contract']
            self.output_contracts[fn] = (signature, evaluator)
        signature, evaluator = self.output_contracts[fn]
        if evaluator is not None:
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            values = [bound.arguments[name] for name in signature.parameters] + [result]
            if not self.call(evaluator, *values):
                raise ValueError('declared output postcondition violated')

    def invoke(self, fn, /, *args, **kwargs):
        if type(fn) is PureCall:
            return pure_call(self, fn, args, kwargs)
        if type(fn) is _PureBoundMethod and fn.owner.budget is self:
            return self.call(fn.function, fn.owner, *args, **kwargs)
        if isinstance(fn, types.FunctionType) and self.owns_namespace(fn.__globals__):
            signature = self.function_type_sigs.get(fn.__name__)
            if signature is not None:
                names, tags, output = signature
                bound = self.arguments(args, kwargs, names, len(names), {})
                if any(not tool_value_matches(bound[name], tag) for name, tag in zip(names, tags)):
                    raise ValueError('tool argument type mismatch')
            self.active_functions.append(fn)
            try:
                result = self.value(fn(*args, **kwargs))
                if signature is not None and not tool_value_matches(result, output):
                    raise ValueError('tool output type mismatch')
                if self.verify_output_contracts and 'postcondition' in (fn.__doc__ or '').casefold():
                    self.check_output_contract(fn, args, kwargs, result)
                return result
            finally:
                self.active_functions.pop()
        if not any(fn is builtin for builtin in _BUILTINS.values()):
            if (isinstance(fn, (types.BuiltinMethodType, types.BuiltinFunctionType))
                    and getattr(fn, "__self__", None) is not None):
                return self.method(fn, args, kwargs)
            raise RuntimeError("unsupported Python call")
        if fn in (list, tuple, set):
            bound = self.arguments(args, kwargs, ("iterable",), 0, {"iterable": ()}, 1)
            return self.sequence(self.iterate(bound["iterable"]), fn)
        if fn is dict:
            if len(args) > 1:
                raise TypeError("too many dictionary arguments")
            return self.mapping(args[0] if args else (), kwargs)
        if fn is range:
            return self.value(range(*args, **kwargs))
        if fn is zip:
            return self.value(zip(*(self.iterate(x) for x in args), **kwargs))
        if fn is enumerate:
            bound = self.arguments(args, kwargs, ("iterable", "start"), 1, {"start": 0})
            return self.value(enumerate(self.iterate(bound["iterable"]), bound["start"]))
        if fn is reversed:
            bound = self.arguments(args, kwargs, ("sequence",), 1, {}, 1)
            return self.value(self.iterate(reversed(bound["sequence"])))
        if fn in (all, any):
            bound = self.arguments(args, kwargs, ("iterable",), 1, {}, 1)
            return fn(self.iterate(bound["iterable"]))
        if fn is sum:
            bound = self.arguments(args, kwargs, ("iterable", "start"), 1, {"start": 0}, 1)
            total = bound["start"]
            if type(total) in (str, bytes):
                raise TypeError("sum cannot concatenate strings or bytes")
            for item in self.iterate(bound["iterable"]):
                total = self.binary("add", total, item)
            return self.value(total)
        if fn in (min, max):
            if len(args) == 1:
                args = (self.collect(args[0]),)
            key = kwargs.get("key")
            if key is not None:
                kwargs = dict(kwargs, key=lambda item: self.call(key, item))
            with self.holding(args):
                return self.value(fn(*args, **kwargs))
        if fn is sorted:
            bound = self.arguments(args, kwargs, ("iterable",), 1, {}, 1,
                                   keyword_only=("key", "reverse"))
            values = self.collect(bound["iterable"])
            self.tick(max(1, len(values) * max(1, len(values).bit_length())))
            key = kwargs.get("key")
            if key is not None:
                kwargs = dict(kwargs, key=lambda item: self.call(key, item))
            with self.holding(values):
                return self.value(sorted(values, **kwargs))
        if fn is pow:
            bound = self.arguments(args, kwargs, ("base", "exp", "mod"), 2, {"mod": None})
            if bound["mod"] is None:
                return self.binary("pow", bound["base"], bound["exp"])
            # Three-argument modular power is bounded by integer sizes and
            # an explicit budget for exponent-bit work.
            exponent = bound["exp"]
            if type(exponent) is int:
                self.tick(max(1, exponent.bit_length()))
            return self.value(pow(*args, **kwargs))
        if fn is round:
            bound = self.arguments(args, kwargs, ("number", "ndigits"), 1, {"ndigits": None})
            number, digits = bound["number"], bound["ndigits"]
            if type(number) in (bool, int) and type(digits) in (bool, int) and digits < 0:
                # Far negative integer rounding otherwise constructs 10**abs(digits).
                # 30103/100000 is an upper bound on log10(2), so this shortcut
                # retains native rounding while bounding all remaining powers.
                decimal_bound = max(1, (number.bit_length() * 30103 + 99999) // 100000)
                if -digits > decimal_bound:
                    return 0
                self.tick(max(1, -digits))
        if fn is str:
            bound = self.arguments(args, kwargs, ("object", "encoding", "errors"), 0,
                                   {"object": "", "encoding": "utf-8", "errors": "strict"})
            self.render_bound(bound["object"])
            if len(args) > 1 or "encoding" in kwargs or "errors" in kwargs:
                encoding, errors = bound["encoding"], bound["errors"]
                if not isinstance(encoding, str) or encoding.lower().replace("_", "-") not in _CODECS:
                    raise RuntimeError("unsupported Python codec")
                if errors not in ("strict", "ignore", "replace"):
                    raise RuntimeError("unsupported Python codec error handler")
        return self.value(fn(*args, **kwargs))

    @staticmethod
    def arguments(args, kwargs, names, required, defaults, positional_only=0, keyword_only=()):
        """Bind wrapped builtin arguments before iteration or allocation."""
        if len(args) > len(names):
            raise TypeError("too many positional builtin arguments")
        bound = dict(zip(names, args))
        for name, value in kwargs.items():
            if name in names[:positional_only] or name not in names and name not in keyword_only:
                raise TypeError("unsupported builtin keyword argument")
            if name in bound:
                raise TypeError("duplicate builtin argument")
            bound[name] = value
        if any(name not in bound for name in names[:required]):
            raise TypeError("missing builtin argument")
        for name, value in defaults.items():
            bound.setdefault(name, value)
        return bound


def _trusted(name, args):
    return ast.Call(func=ast.Name(id=name, ctx=ast.Load()), args=args, keywords=[])


class _Instrument(ast.NodeTransformer):
    def __init__(self):
        self.temporary = 0

    def fresh(self):
        self.temporary += 1
        return "_assigned" + str(self.temporary)

    @staticmethod
    def item_key(key):
        if isinstance(key, ast.Slice):
            return _trusted("_slice", [part if part is not None else ast.Constant(None)
                                       for part in (key.lower, key.upper, key.step)])
        return key

    def store_pattern(self, target, value, origin):
        if isinstance(target, ast.Name):
            return [ast.copy_location(ast.Assign(targets=[target], value=value), origin)]
        if isinstance(target, ast.Subscript):
            return [ast.copy_location(ast.Expr(value=_trusted("_set_item", [
                target.value, self.item_key(target.slice), value])), origin)]
        if isinstance(target, (ast.Tuple, ast.List)):
            names, destinations = [], []
            for part in target.elts:
                name = self.fresh()
                binding = ast.Name(id=name, ctx=ast.Store())
                destinations.append((part.value if isinstance(part, ast.Starred) else part, name))
                names.append(ast.Starred(value=binding, ctx=ast.Store())
                             if isinstance(part, ast.Starred) else binding)
            if any(isinstance(part, ast.Starred) for part in target.elts):
                value = _trusted("_collect", [value])
            unpack = ast.Tuple(elts=names, ctx=ast.Store())
            statements = [ast.copy_location(ast.Assign(targets=[unpack], value=value), origin)]
            for part, name in destinations:
                statements.extend(self.store_pattern(part, ast.Name(id=name, ctx=ast.Load()), origin))
            return statements
        raise ValueError("unsupported Python assignment target")

    def visit_Assign(self, node):
        self.generic_visit(node)
        value = _trusted("_value", [node.value])
        if all(isinstance(target, ast.Name) for target in node.targets):
            node.value = value
            return node
        name = self.fresh()
        statements = [ast.copy_location(ast.Assign(targets=[ast.Name(id=name, ctx=ast.Store())], value=value), node)]
        for target in node.targets:
            statements.extend(self.store_pattern(target, ast.Name(id=name, ctx=ast.Load()), node))
        return statements

    def visit_AnnAssign(self, node):
        self.generic_visit(node)
        if node.value is not None:
            if isinstance(node.target, ast.Subscript):
                return self.store_pattern(node.target, _trusted("_value", [node.value]), node)
            node.value = _trusted("_value", [node.value])
        return node

    def visit_Delete(self, node):
        self.generic_visit(node)
        statements = []
        def delete(target):
            if isinstance(target, ast.Name):
                statements.append(ast.copy_location(ast.Delete(targets=[target]), node))
            elif isinstance(target, ast.Subscript):
                statements.append(ast.copy_location(ast.Expr(value=_trusted("_del_item", [
                    target.value, self.item_key(target.slice)])), node))
            elif isinstance(target, (ast.Tuple, ast.List)):
                for part in target.elts:
                    delete(part)
            else:
                raise ValueError("unsupported Python deletion target")
        for target in node.targets:
            delete(target)
        return statements

    def visit_NamedExpr(self, node):
        self.generic_visit(node)
        node.value = _trusted("_value", [node.value])
        return node

    def container(self, node, kind):
        if not isinstance(node.ctx, ast.Load):
            return self.generic_visit(node)
        parts = []
        for element in node.elts:
            expanded = isinstance(element, ast.Starred)
            value = self.visit(element.value if expanded else element)
            parts.append(ast.Tuple(elts=[ast.Constant(expanded), value], ctx=ast.Load()))
        return self.literal_node(node, kind, parts)

    def literal_node(self, node, kind, parts):
        name = self.fresh()
        def choose(low, high):
            if high - low == 1:
                return parts[low]
            middle = (low + high) // 2
            return ast.IfExp(test=ast.Compare(left=ast.Name(id=name, ctx=ast.Load()),
                                             ops=[ast.Lt()], comparators=[ast.Constant(middle)]),
                             body=choose(low, middle), orelse=choose(middle, high))
        expression = choose(0, len(parts)) if parts else ast.Constant(None)
        indices = ast.Tuple(elts=[ast.Constant(i) for i in range(len(parts))], ctx=ast.Load())
        generated = ast.GeneratorExp(elt=expression, generators=[ast.comprehension(
            target=ast.Name(id=name, ctx=ast.Store()), iter=indices, ifs=[], is_async=0)])
        return ast.copy_location(_trusted("_literal", [ast.Constant(kind), generated]), node)

    def visit_List(self, node):
        return self.container(node, "list")

    def visit_Tuple(self, node):
        return self.container(node, "tuple")

    def visit_Set(self, node):
        node.ctx = ast.Load()
        return self.container(node, "set")

    def visit_Dict(self, node):
        parts = []
        for key, value in zip(node.keys, node.values):
            expression = self.visit(value) if key is None else ast.Tuple(
                elts=[self.visit(key), self.visit(value)], ctx=ast.Load())
            parts.append(ast.Tuple(elts=[ast.Constant(key is None), expression], ctx=ast.Load()))
        return self.literal_node(node, "dict", parts)

    def visit_ListComp(self, node):
        self.generic_visit(node)
        return ast.copy_location(_trusted("_collect", [ast.GeneratorExp(elt=node.elt, generators=node.generators)]), node)

    def visit_SetComp(self, node):
        self.generic_visit(node)
        return ast.copy_location(_trusted("_set_collect", [ast.GeneratorExp(elt=node.elt, generators=node.generators)]), node)

    def visit_DictComp(self, node):
        self.generic_visit(node)
        pair = ast.Tuple(elts=[node.key, node.value], ctx=ast.Load())
        return ast.copy_location(_trusted("_mapping", [ast.GeneratorExp(elt=pair, generators=node.generators)]), node)

    def visit_Call(self, node):
        self.generic_visit(node)
        if isinstance(node.func, ast.Name) and node.func.id == '_new_instance':
            return node
        for argument in node.args:
            if isinstance(argument, ast.Starred):
                argument.value = _trusted("_collect", [argument.value])
        return ast.copy_location(ast.Call(func=ast.Name(id="_call", ctx=ast.Load()),
                                          args=[node.func] + node.args, keywords=node.keywords), node)

    def visit_BinOp(self, node):
        self.generic_visit(node)
        if type(node.op) not in _AST_OPS:
            raise ValueError("unsupported Python arithmetic")
        return ast.copy_location(_trusted("_binary", [ast.Constant(_AST_OPS[type(node.op)]),
                                                       node.left, node.right]), node)

    def visit_AugAssign(self, node):
        self.generic_visit(node)
        name = _AST_OPS.get(type(node.op))
        if name is None:
            raise ValueError("unsupported Python arithmetic")
        if isinstance(node.target, ast.Name):
            value = _trusted("_inplace", [ast.Constant(name),
                                         ast.Name(id=node.target.id, ctx=ast.Load()), node.value])
            return ast.copy_location(ast.Assign(targets=[node.target], value=value), node)
        if isinstance(node.target, ast.Subscript):
            owner, key, previous = self.fresh(), self.fresh(), self.fresh()
            assignments = [
                ast.Assign(targets=[ast.Name(id=owner, ctx=ast.Store())], value=node.target.value),
                ast.Assign(targets=[ast.Name(id=key, ctx=ast.Store())], value=self.item_key(node.target.slice)),
                ast.Assign(targets=[ast.Name(id=previous, ctx=ast.Store())], value=_trusted("_value", [
                    ast.Subscript(value=ast.Name(id=owner, ctx=ast.Load()),
                                  slice=ast.Name(id=key, ctx=ast.Load()), ctx=ast.Load())])),
                ast.Expr(value=_trusted("_assign_item", [ast.Name(id=owner, ctx=ast.Load()),
                    ast.Name(id=key, ctx=ast.Load()), ast.Name(id=previous, ctx=ast.Load()),
                    ast.Constant(name), node.value])),
            ]
            return [ast.copy_location(statement, node) for statement in assignments]
        raise ValueError("unsupported Python augmented assignment")

    def visit_Attribute(self, node):
        self.generic_visit(node)
        if isinstance(node.ctx, ast.Load):
            return ast.copy_location(_trusted("_attribute", [node.value, ast.Constant(node.attr)]), node)
        raise ValueError("unsupported Python attribute assignment")

    def visit_For(self, node):
        self.generic_visit(node)
        node.iter = _trusted("_iterate", [node.iter])
        if not isinstance(node.target, ast.Name):
            name = self.fresh()
            node.body[:0] = self.store_pattern(node.target, ast.Name(id=name, ctx=ast.Load()), node)
            node.target = ast.Name(id=name, ctx=ast.Store())
        return node

    def visit_While(self, node):
        self.generic_visit(node)
        node.body.insert(0, ast.copy_location(ast.Expr(value=_trusted("_tick", [])), node))
        return node

    def visit_comprehension(self, node):
        self.generic_visit(node)
        if any(isinstance(part, (ast.Subscript, ast.Attribute, ast.Starred)) for part in ast.walk(node.target)):
            raise ValueError("unsupported Python comprehension target")
        node.iter = _trusted("_iterate", [node.iter])
        return node

    def visit_FunctionDef(self, node):
        self.generic_visit(node)
        prefix = int(bool(node.body) and isinstance(node.body[0], ast.Expr)
                     and isinstance(node.body[0].value, ast.Constant)
                     and isinstance(node.body[0].value.value, str))
        node.body.insert(prefix, ast.copy_location(ast.Expr(value=_trusted("_tick", [])), node))
        return node

    def visit_Return(self, node):
        self.generic_visit(node)
        if node.value is not None:
            node.value = _trusted("_value", [node.value])
        return node

    def visit_JoinedStr(self, node):
        parts = []
        for item in node.values:
            if isinstance(item, ast.Constant):
                parts.append(item)
            else:
                spec = self.visit(item.format_spec) if item.format_spec is not None else ast.Constant("")
                parts.append(_trusted("_formatted", [self.visit(item.value), ast.Constant(item.conversion), spec]))
        return ast.copy_location(_trusted("_joined", [ast.List(elts=parts, ctx=ast.Load())]), node)


def _equality_key(value):
    """Hashable comparison keys retain nested Boolean/numeric distinctions."""
    if type(value) is bool:
        return (bool, value)
    if type(value) is tuple:
        return (tuple, tuple(_equality_key(item) for item in value))
    if type(value) is frozenset:
        return (frozenset, frozenset(_equality_key(item) for item in value))
    return (None, value)


def values_equal(actual, expected):
    """Exact values, including Boolean/numeric distinctions inside containers."""
    if type(actual) is bool or type(expected) is bool:
        return type(actual) is type(expected) and actual == expected
    if type(actual) in (list, tuple) or type(expected) in (list, tuple):
        return (type(actual) is type(expected) and len(actual) == len(expected)
                and all(values_equal(a, b) for a, b in zip(actual, expected)))
    if type(actual) is dict or type(expected) is dict:
        if type(actual) is not type(expected):
            return False
        left = {_equality_key(key): value for key, value in actual.items()}
        right = {_equality_key(key): value for key, value in expected.items()}
        return left.keys() == right.keys() and all(values_equal(value, right[key]) for key, value in left.items())
    if type(actual) is set or type(expected) is set:
        return (type(actual) is type(expected)
                and {_equality_key(value) for value in actual} == {_equality_key(value) for value in expected})
    return actual == expected


def validate_function_tests(tests):
    if not isinstance(tests, list) or not tests:
        raise ValueError("Python tests must be a nonempty test list")
    for case in tests:
        if (not isinstance(case, dict) or "expected" not in case
                or set(case) - {"args", "kwargs", "expected", "init_args", "init_kwargs"}
                or not isinstance(case.get("args", []), list)
                or not isinstance(case.get("kwargs", {}), dict)
                or not isinstance(case.get("init_args", []), list)
                or not isinstance(case.get("init_kwargs", {}), dict)
                or any(not isinstance(key, str) for key in case.get("kwargs", {}))
                or any(not isinstance(key, str) for key in case.get("init_kwargs", {}))):
            raise ValueError("invalid Python function test case")


def call_python_case(namespace, budget, function, case):
    """Invoke a public function or an isolated constructed instance method."""
    if not callable_target_name(function):
        raise ValueError('invalid Python callable target')
    for key, default in (('args', []), ('kwargs', {}), ('init_args', []), ('init_kwargs', {})):
        budget.value(case.get(key, default))
    args, kwargs, init_args, init_kwargs = copy.deepcopy((case.get('args', []), case.get('kwargs', {}),
                                                       case.get('init_args', []), case.get('init_kwargs', {})))
    if '.' not in function:
        if 'init_args' in case or 'init_kwargs' in case or (id(namespace), function) in budget.classes:
            raise ValueError('initialization is only valid for qualified method targets')
        return budget.call(namespace.get(function), *args, **kwargs)
    class_name, method = function.split('.')
    if (id(namespace), class_name) not in budget.classes:
        raise ValueError('unknown pure class target')
    owner = budget.call(namespace.get(class_name), *init_args, **init_kwargs)
    return budget.call(budget.attribute(owner, method), *args, **kwargs)


def _execution_namespace(tree, budget, module_cache=None):
    """The sole instrumented compilation path; the supplied AST stays pristine."""
    module_cache = {} if module_cache is None else module_cache
    bindings = getattr(tree, "_xaip_imports", [])
    graph = getattr(tree, "_xaip_modules", {})
    if bindings:
        budget.module_mode = True
    allowed = getattr(tree, "_xaip_allowed_functions", None)
    executable = copy.copy(tree)
    executable.body = [node for node in tree.body if not isinstance(node, ast.ImportFrom)
                       and (allowed is None or not isinstance(node, ast.FunctionDef) or node.name in allowed)]
    imported = {}
    for module, function, local in bindings:
        if module not in module_cache:
            module_cache[module] = _execution_namespace(graph[module]["tree"], budget, module_cache)
        imported[local] = module_cache[module][function]
    namespace = {"__builtins__": dict(_BUILTINS, **_PURE_NAMESPACES)}
    for module, exported, local in bindings:
        sibling_namespace = module_cache[module]
        methods = budget.classes.get((id(sibling_namespace), exported))
        if methods is not None:
            budget.classes[(id(namespace), local)] = methods
    executable = _lower_classes(executable, budget, namespace)
    nodes = list(ast.walk(executable))
    if budget.synthesis is not None:
        budget.synthesis.charge(units=2 * len(nodes))
    for node in nodes:
        if isinstance(node, ast.Constant):
            budget.value(node.value)
    instrumented = ast.fix_missing_locations(_Instrument().visit(copy.deepcopy(executable)))
    namespace.update({
        "_call": budget.call, "_tick": budget.tick, "_value": budget.value,
        "_iterate": budget.iterate, "_binary": budget.binary, "_attribute": budget.attribute,
        "_assign_item": budget.assign_item, "_formatted": budget.formatted, "_joined": budget.joined,
        "_collect": budget.collect, "_literal": budget.literal, "_mapping": budget.mapping,
        "_set_collect": lambda source: budget.sequence(budget.iterate(source), set),
        "_set_item": budget.set_item, "_slice": slice, "_inplace": budget.inplace,
        "_del_item": budget.delete_item,
        "_new_instance": lambda name, attributes: budget.new_instance(name, attributes, namespace),
    })
    namespace.update(imported)
    budget.namespace = namespace
    budget.namespaces.append(namespace)
    exec(compile(instrumented, "<xaip-sandbox>", "exec"), namespace, namespace)
    return namespace


def _matches_tests(tree, function, tests, synthesis=None, finite_json=False):
    try:
        budget = _Budget(synthesis)
        budget.verify_output_contracts = True
        for case in tests:
            budget.value(case.get("args", []))
            budget.value(case.get("kwargs", {}))
            budget.value(case.get('init_args', []))
            budget.value(case.get('init_kwargs', {}))
            budget.value(case["expected"])
        namespace = _execution_namespace(tree, budget)
        for case in tests:
            actual = call_python_case(namespace, budget, function, case)
            if finite_json:
                _check_json(actual)
            if not values_equal(actual, case["expected"]):
                return False
        return True
    except Exception:
        return False


def py_function_tests(data, function, tests, module_resolver=None):
    """Verify all cases within one isolated namespace and shared work budget."""
    try:
        if not callable_target_name(function):
            return False
        validate_function_tests(tests)
        tree = safe_python_ast(data.decode("utf-8-sig"), module_resolver=module_resolver)
        return _matches_tests(tree, function, tests)
    except Exception:
        return False


def run_python_function_tests(data, function, tests, module_resolver=None):
    """Compatibility spelling for the bounded function-test entry point."""
    return py_function_tests(data.encode("utf-8") if isinstance(data, str) else data,
                             function, tests, module_resolver=module_resolver)


def py_call_function(data, function, args=None, kwargs=None, module_resolver=None,
                     init_args=None, init_kwargs=None):
    """Call a safe module function on private arguments in a fresh runtime."""
    args = [] if args is None else args
    kwargs = {} if kwargs is None else kwargs
    if (not callable_target_name(function) or not isinstance(args, list) or not isinstance(kwargs, dict)
            or any(not isinstance(key, str) for key in kwargs)
            or init_args is not None and not isinstance(init_args, list)
            or init_kwargs is not None and (not isinstance(init_kwargs, dict)
                                           or any(not isinstance(key, str) for key in init_kwargs))):
        raise ValueError("invalid sandboxed Python function call")
    try:
        tree = safe_python_ast(data.decode("utf-8-sig"), module_resolver=module_resolver)
        budget = _Budget()
        # Reject oversized/cyclic input before copying or executing module code.
        budget.value(args)
        budget.value(kwargs)
        budget.value([] if init_args is None else init_args)
        budget.value({} if init_kwargs is None else init_kwargs)
        namespace = _execution_namespace(tree, budget)
        case = {'args': args, 'kwargs': kwargs}
        if init_args is not None:
            case['init_args'] = init_args
        if init_kwargs is not None:
            case['init_kwargs'] = init_kwargs
        return call_python_case(namespace, budget, function, case)
    except Exception as exc:
        if isinstance(exc, ValueError) and str(exc) == "circular module import":
            raise
        raise ValueError("sandboxed Python function execution failed") from exc


def _preorder(node, path=()):
    yield path, node
    for field, value in ast.iter_fields(node):
        if isinstance(value, ast.AST):
            yield from _preorder(value, path + ((field, None),))
        elif isinstance(value, list):
            for index, child in enumerate(value):
                if isinstance(child, ast.AST):
                    yield from _preorder(child, path + ((field, index),))


_PURE_METHODS = (_STRING_METHODS | {"get", "items", "keys", "values", "copy", "count", "index",
                 "bit_count", "bit_length", "as_integer_ratio", "is_integer"} | MATH_FUNCTIONS | REGEX_FUNCTIONS)
_PURE_EXPRESSIONS = (ast.Constant, ast.Name, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare,
    ast.IfExp, ast.Call, ast.Attribute, ast.Subscript, ast.Slice, ast.List, ast.Tuple,
    ast.Dict, ast.Set, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp,
    ast.JoinedStr, ast.FormattedValue)


def _normalize_expression(expression, bindings, counter=None):
    """Inline expression bindings and rename each comprehension's lexical scope."""
    counter = [0] if counter is None else counter
    reserved = {node.id for value in bindings.values() for node in ast.walk(value)
                if isinstance(node, ast.Name)}

    def visit(node, scope):
        if isinstance(node, ast.Name):
            if node.id in scope:
                return copy.deepcopy(scope[node.id])
            if node.id in _BUILTINS or node.id in _PURE_NAMESPACES:
                return copy.deepcopy(node)
            raise ValueError("concept expression contains an unbound name")
        if not isinstance(node, _PURE_EXPRESSIONS):
            raise ValueError("concept requires a pure return expression")
        if isinstance(node, ast.Call):
            if (isinstance(node.func, ast.Name) and
                    (node.func.id not in _BUILTINS or node.func.id in scope)):
                raise ValueError("unsafe concept call")
            if (isinstance(node.func, ast.Attribute) and node.func.attr not in _PURE_METHODS
                    or not isinstance(node.func, (ast.Name, ast.Attribute))
                    or any(keyword.arg is None for keyword in node.keywords)):
                raise ValueError("unsafe concept call")
        if isinstance(node, ast.Constant):
            _Budget().value(node.value)
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            result, local = copy.deepcopy(node), dict(scope)

            def bind(target):
                if isinstance(target, ast.Name):
                    name = "c" + str(counter[0])
                    while name in reserved:
                        counter[0] += 1
                        name = "c" + str(counter[0])
                    counter[0] += 1
                    reserved.add(name)
                    local[target.id] = ast.Name(id=name, ctx=ast.Load())
                    return ast.Name(id=name, ctx=ast.Store())
                if isinstance(target, (ast.Tuple, ast.List)):
                    return type(target)(elts=[bind(child) for child in target.elts], ctx=ast.Store())
                raise ValueError("unsafe comprehension binding")

            for original, generator in zip(node.generators, result.generators):
                if original.is_async:
                    raise ValueError("unsafe comprehension")
                generator.iter = visit(original.iter, local)
                generator.target = bind(original.target)
                generator.ifs = [visit(condition, local) for condition in original.ifs]
            if isinstance(node, ast.DictComp):
                result.key, result.value = visit(node.key, local), visit(node.value, local)
            else:
                result.elt = visit(node.elt, local)
            return result
        result = copy.copy(node)
        for field, value in ast.iter_fields(node):
            if isinstance(value, ast.expr):
                setattr(result, field, visit(value, scope))
            elif isinstance(value, list):
                children = []
                for child in value:
                    if isinstance(child, ast.expr):
                        children.append(visit(child, scope))
                    elif isinstance(child, ast.keyword):
                        children.append(ast.keyword(arg=child.arg, value=visit(child.value, scope)))
                    else:
                        children.append(copy.deepcopy(child))
                setattr(result, field, children)
            else:
                setattr(result, field, copy.deepcopy(value))
        return result

    normalized = ast.fix_missing_locations(visit(expression, bindings))
    if len(list(ast.walk(normalized))) > MAX_NODES:
        raise ValueError("concept expression exceeds resource bounds")
    return normalized


def concept_function_source(name, params, concept):
    """Reconstruct either canonical concept form without changing its identity."""
    if not function_name(name) or not isinstance(concept, dict) or not isinstance(params, list):
        raise ValueError("invalid concept function")
    if (type(concept.get("arity")) is not int or concept["arity"] != len(params)
            or not isinstance(concept.get("template"), str)
            or any(not function_name(param) for param in params) or len(params) != len(set(params))):
        raise ValueError("invalid concept function")
    template = concept["template"]
    if concept.get("kind") == "imperative_loop":
        source = f"def {name}({', '.join(params)}):\n" + "".join("    " + line + "\n" for line in template.splitlines())
        tree = safe_python_ast(source)
        canonical = {"p" + str(i): param for i, param in enumerate(params)}
        locals_ = {node.id for node in ast.walk(tree.body[0]) if isinstance(node, ast.Name)
                   and isinstance(node.ctx, ast.Store) and node.id not in canonical}
        reserved = set(params) | locals_ | set(_BUILTINS)
        for local in sorted(locals_ & set(params)):
            replacement = "local"
            while replacement in reserved:
                replacement += "value"
            canonical[local] = replacement
            reserved.add(replacement)
        class Rename(ast.NodeTransformer):
            def visit_Name(self, node):
                return ast.copy_location(ast.Name(id=canonical.get(node.id, node.id), ctx=node.ctx), node)
        tree = Rename().visit(tree)
        return ast.unparse(ast.fix_missing_locations(tree)) + "\n"
    if concept.get("kind") not in (None, "expression"):
        raise ValueError("unknown Python concept kind")
    expression = _normalize_expression(_parse_ast(template, "eval").body,
        {"p" + str(i): ast.Name(id=param, ctx=ast.Load()) for i, param in enumerate(params)})
    return f"def {name}({', '.join(params)}):\n    return {ast.unparse(expression)}\n"


def infer_concept_type_sig(concept):
    """Infer stable coarse value shapes from syntax without evaluating code."""
    if (not isinstance(concept, dict) or type(concept.get("arity")) is not int
            or not 1 <= concept["arity"] <= 16 or not isinstance(concept.get("template"), str)):
        raise ValueError("invalid concept type inference")
    params = ["p" + str(i) for i in range(concept["arity"])]
    tree = safe_python_ast(concept_function_source("concept", params, concept))
    tags, inputs = {}, {param: "any" for param in params}
    def constrain(name, tag):
        if name in inputs and inputs[name] == "any":
            inputs[name] = tag
    def shape(node):
        if isinstance(node, ast.Constant):
            return {type(None): "none", bool: "bool", int: "int", float: "float", str: "str"}.get(type(node.value), "any")
        if isinstance(node, (ast.Dict, ast.DictComp)):
            return "dict"
        if isinstance(node, (ast.List, ast.ListComp)):
            return "list"
        if isinstance(node, (ast.Tuple, ast.Set, ast.SetComp)):
            return "tuple" if isinstance(node, ast.Tuple) else "set"
        if isinstance(node, ast.Name):
            return tags.get(node.id, inputs.get(node.id, "any"))
        if isinstance(node, ast.BoolOp):
            operands = [shape(value) for value in node.values]
            return operands[0] if len(set(operands)) == 1 else "number" if set(operands) <= {"int", "float", "number"} else "any"
        if isinstance(node, ast.Compare) or isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return "bool"
        if isinstance(node, (ast.BinOp, ast.UnaryOp)):
            if isinstance(node, ast.BinOp):
                for side in (node.left, node.right):
                    if isinstance(side, ast.Name):
                        constrain(side.id, "number")
                left, right = shape(node.left), shape(node.right)
                if left == right and left in {"str", "list", "tuple"} and isinstance(node.op, ast.Add):
                    return left
            elif isinstance(node.operand, ast.Name):
                constrain(node.operand.id, "number")
            return "number"
        if isinstance(node, ast.IfExp):
            left, right = shape(node.body), shape(node.orelse)
            return left if left == right else "number" if {left, right} <= {"int", "float", "number"} else "any"
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                name = node.func.id
                if name in {"sum", "abs", "min", "max", "round", "pow"}:
                    return "number"
                if name in {"int", "float", "str", "bool", "dict", "list", "tuple", "set"}:
                    return name
                if name == "len":
                    return "int"
                if name in {"any", "all"}:
                    return "bool"
                if name in {"sorted", "reversed"}:
                    return "list"
            if isinstance(node.func, ast.Attribute):
                if node.func.attr in _STRING_METHODS:
                    method = node.func.attr
                    if method.startswith("is") or method in {"startswith", "endswith"}:
                        return "bool"
                    if method in {"count", "find", "index", "rfind", "rindex"}:
                        return "int"
                    if method in {"partition", "rpartition"}:
                        return "tuple"
                    return "list" if method in {"split", "splitlines", "rsplit"} else "str"
        return "any"
    for node in ast.walk(tree):
        if isinstance(node, (ast.For, ast.comprehension)):
            iterator = node.iter
            if isinstance(iterator, ast.Name):
                constrain(iterator.id, "list")
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            if node.attr in {"get", "items", "keys", "values"}:
                constrain(node.value.id, "dict")
            elif node.attr in _STRING_METHODS:
                constrain(node.value.id, "str")
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            constrain(node.value.id, "dict" if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str) else "list")
        if isinstance(node, ast.Compare):
            for part in [node.left] + node.comparators:
                if isinstance(part, ast.Name):
                    constrain(part.id, "number")
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    tags[target.id] = shape(node.value)
    returns = [shape(node.value) for node in ast.walk(tree) if isinstance(node, ast.Return) and node.value is not None]
    output = returns[-1] if returns and len(set(returns)) == 1 else "any"
    return {"arity": concept["arity"], "inputs": [inputs[param] for param in params], "output": output}


def _canonical_imperative(function):
    """Prove fresh local accumulator ownership before canonicalizing a loop."""
    if not any(isinstance(node, ast.For) for node in ast.walk(function)):
        return None
    args = function.args
    parameters = [arg.arg for arg in args.posonlyargs + args.args]
    if (not 1 <= len(parameters) <= 16 or args.defaults or args.kwonlyargs or args.vararg or args.kwarg
            or function.decorator_list or getattr(function, "type_params", [])):
        return None
    nodes = [node for statement in function.body for node in ast.walk(statement)]
    stores = {node.id for node in nodes if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)}
    if _module_shared_augassign(function, set(parameters) | stores):
        raise ValueError("imperative concept mutates an input alias")
    owned, contaminated, ownership_writes, list_accumulators = set(), set(), set(), set()
    def empty(value):
        return isinstance(value, (ast.Dict, ast.List)) and not (value.keys if isinstance(value, ast.Dict) else value.elts)
    for node in nodes:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and empty(node.value):
                    if target.id in parameters:
                        raise ValueError("imperative accumulator cannot alias a parameter")
                    owned.add(target.id)
                    ownership_writes.add(id(target))
                    if isinstance(node.value, ast.List):
                        list_accumulators.add(target.id)
    def fresh_concatenation(value, name):
        # List addition allocates a new outer container. Elements may still be
        # borrowed; the existing nested-write and method guards protect those.
        def operand(part):
            if isinstance(part, ast.List):
                return True
            if isinstance(part, ast.Name):
                return part.id == name
            return (isinstance(part, ast.BinOp) and isinstance(part.op, ast.Add)
                    and operand(part.left) and operand(part.right))
        return (name in list_accumulators and isinstance(value, ast.BinOp)
                and isinstance(value.op, ast.Add) and operand(value))
    def root(value):
        while isinstance(value, (ast.Attribute, ast.Subscript, ast.Call)):
            value = value.func if isinstance(value, ast.Call) else value.value
        return value.id if isinstance(value, ast.Name) else None
    child_parents = set()
    for node in nodes:
        if isinstance(node, ast.Assign):
            if (len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                    and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute)
                    and node.value.func.attr == "setdefault" and len(node.value.args) == 2
                    and empty(node.value.args[1])):
                child_parents.add((node.targets[0].id, root(node.value.func.value)))
            for target in node.targets:
                if isinstance(target, ast.Subscript):
                    contaminated.add(root(target.value))
                if isinstance(target, ast.Name) and target.id in owned and not empty(node.value):
                    if len(node.targets) == 1 and fresh_concatenation(node.value, target.id):
                        ownership_writes.add(id(target))
                    else:
                        raise ValueError("imperative accumulator must remain fresh")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "update":
            contaminated.add(root(node.func.value))
    # Repeated setdefault lookups can return the same child under different
    # local names. A borrowed descendant invalidates every parent lookup,
    # including aliases acquired before the write and nested parent chains.
    while True:
        inherited = {parent for child, parent in child_parents if child in contaminated}
        if inherited <= contaminated:
            break
        contaminated.update(inherited)
    for node in nodes:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute)
                and node.value.func.attr == "setdefault" and root(node.value.func.value) in owned
                and root(node.value.func.value) not in contaminated and len(node.value.args) == 2
                and empty(node.value.args[1])):
            owned.add(node.targets[0].id)
            ownership_writes.add(id(node.targets[0]))
    if owned & set(parameters):
        raise ValueError("imperative child cannot alias a parameter")
    for node in nodes:
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and node.id in owned and id(node) not in ownership_writes:
            raise ValueError("imperative owned containers cannot be rebound")
    bound = set(parameters) | stores | set(_BUILTINS) | set(_PURE_NAMESPACES)
    for node in nodes:
        if isinstance(node, (ast.While, ast.FunctionDef, ast.ClassDef, ast.Lambda, ast.NamedExpr,
                             ast.Delete, ast.Raise, ast.AnnAssign)):
            raise ValueError("unsupported imperative concept statement")
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id not in bound:
            raise ValueError("imperative concept contains an unbound name")
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
            raise ValueError("imperative concept cannot write attributes")
        if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store):
            if not isinstance(node.value, ast.Name) or node.value.id not in owned:
                raise ValueError("imperative concept cannot mutate input containers")
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id not in _BUILTINS or node.func.id in set(parameters) | stores:
                    raise ValueError("imperative concept cannot call external functions")
            elif isinstance(node.func, ast.Attribute):
                method, receiver = node.func.attr, node.func.value
                if method not in _PURE_METHODS:
                    direct = isinstance(receiver, ast.Name) and receiver.id in owned
                    fresh_child = (isinstance(receiver, ast.Call) and isinstance(receiver.func, ast.Attribute)
                                   and receiver.func.attr == "setdefault" and root(receiver.func.value) in owned
                                   and root(receiver.func.value) not in contaminated
                                   and len(receiver.args) == 2 and empty(receiver.args[1]))
                    if method not in {"append", "setdefault", "update"} or not (direct or method == "append" and fresh_child):
                        raise ValueError("imperative concept mutates an input alias")
                    if method == "setdefault" and (len(node.args) != 2 or not empty(node.args[1])
                                                    or root(receiver) in contaminated):
                        raise ValueError("imperative child must be a fresh container")
            else:
                raise ValueError("unsafe imperative call")
            if any(keyword.arg is None for keyword in node.keywords):
                raise ValueError("imperative concept cannot expand keyword arguments")
    body = list(function.body)
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
        body = body[1:]
    if not body or not isinstance(body[-1], ast.Return) or body[-1].value is None:
        return None
    mapping = {param: "p" + str(index) for index, param in enumerate(parameters)}
    for _, node in _preorder(ast.Module(body=body, type_ignores=[])):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and node.id not in mapping:
            mapping[node.id] = "c" + str(len(mapping) - len(parameters))
    class Rename(ast.NodeTransformer):
        def visit_Name(self, node):
            return ast.copy_location(ast.Name(id=mapping.get(node.id, node.id), ctx=node.ctx), node)
    module = Rename().visit(copy.deepcopy(ast.Module(body=body, type_ignores=[])))
    concept = {"arity": len(parameters), "template": ast.unparse(ast.fix_missing_locations(module)),
               "kind": "imperative_loop"}
    concept["type_sig"] = infer_concept_type_sig(concept)
    return concept


def extract_ast_concepts(source, hierarchical=False):
    """Extract canonical pure function expressions without executing the source."""
    if hierarchical:
        from .concept_learning import decompose
        return decompose(source)
    tree = safe_python_ast(source)
    shadowed = {node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
    shadowed.update(node.id for statement in tree.body if not isinstance(statement, ast.FunctionDef)
                    for node in ast.walk(statement) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            if node.decorator_list:
                raise ValueError("unsafe concept definition")
            _strip_module_annotations(node, shadowed)
    imperative = {id(function): _canonical_imperative(function) for function in tree.body if isinstance(function, ast.FunctionDef)}
    imperative_nodes = {id(node) for function in tree.body if isinstance(function, ast.FunctionDef) and imperative[id(function)]
                        for node in ast.walk(function)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and id(node) not in imperative_nodes:
            if (isinstance(node.func, ast.Name) and node.func.id not in _BUILTINS
                    or isinstance(node.func, ast.Attribute) and node.func.attr not in _PURE_METHODS
                    or not isinstance(node.func, (ast.Name, ast.Attribute))):
                raise ValueError("unsafe concept call")
        if isinstance(node, (ast.ClassDef, ast.Lambda, ast.NamedExpr, ast.AnnAssign)):
            raise ValueError("unsafe concept statement")
    concepts, seen = [], set()
    for function in tree.body:
        if isinstance(function, ast.Expr) and isinstance(function.value, ast.Constant) and isinstance(function.value.value, str):
            continue
        if not isinstance(function, ast.FunctionDef):
            raise ValueError("concept source requires top-level functions")
        if imperative.get(id(function)) is not None:
            concept = imperative[id(function)]
            key = (concept["arity"], concept["template"], concept["kind"])
            if key not in seen:
                concepts.append(concept)
                seen.add(key)
            continue
        args = function.args
        parameters = args.posonlyargs + args.args
        if (not 1 <= len(parameters) <= 16 or args.defaults or args.kw_defaults
                or args.kwonlyargs or args.vararg or args.kwarg or getattr(function, "type_params", [])):
            continue
        bindings = {arg.arg: ast.Name(id="p" + str(index), ctx=ast.Load())
                    for index, arg in enumerate(parameters)}
        body = list(function.body)
        if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
            body = body[1:]
        if not body or not isinstance(body[-1], ast.Return) or body[-1].value is None:
            continue
        if any(not isinstance(node, ast.Assign) or len(node.targets) != 1
               or not isinstance(node.targets[0], ast.Name) for node in body[:-1]):
            continue
        for assignment in body[:-1]:
            bindings[assignment.targets[0].id] = _normalize_expression(assignment.value, bindings)
        normalized = _normalize_expression(body[-1].value, bindings)
        # Re-normalize the fully inlined expression in one lexical traversal.
        # Assignment-local traversals may have reused comprehension slot names.
        normalized = _normalize_expression(normalized, {
            "p" + str(index): ast.Name(id="p" + str(index), ctx=ast.Load())
            for index in range(len(parameters))})
        template = ast.unparse(normalized)
        canonical_params = ", ".join("p" + str(i) for i in range(len(parameters)))
        safe_python_ast(f"def concept({canonical_params}):\n    return {template}\n")
        key = (len(parameters), template)
        if key not in seen:
            seen.add(key)
            concepts.append({"arity": key[0], "template": template})
    return sorted(concepts, key=lambda item: (item["arity"], item["template"]))


class SynthesisError(ValueError):
    """Legacy synthesis failures with defensive counterexample diagnostics."""
    def __init__(self, message, mistakes=None):
        super().__init__(message)
        self.mistakes = copy.deepcopy(mistakes or [])
        self.diagnostics = {"mistakes": copy.deepcopy(self.mistakes)}


def _candidate_observations(tree, function, tests, synthesis, finite_json=False):
    observations, failures = [], []
    budget = _Budget(synthesis)
    budget.verify_output_contracts = True
    try:
        for case in tests:
            budget.value(case.get("args", []))
            budget.value(case.get("kwargs", {}))
            budget.value(case.get('init_args', []))
            budget.value(case.get('init_kwargs', {}))
            budget.value(case["expected"])
        namespace = _execution_namespace(tree, budget)
    except Exception as exc:
        return tuple(("error", type(exc).__name__) for _ in tests), list(range(len(tests)))
    for index, case in enumerate(tests):
        try:
            actual = call_python_case(namespace, budget, function, case)
            if finite_json:
                _check_json(actual)
            # Recursive type tags distinguish bool/int and list/tuple, including dict keys.
            observations.append(("value", _observation_key(actual)))
            if not values_equal(actual, case["expected"]):
                failures.append(index)
        except Exception as exc:
            observations.append(("error", type(exc).__name__))
            failures.append(index)
        if synthesis.exhausted:
            return tuple(observations), list(range(len(tests)))
    return tuple(observations), failures


def _observation_key(value):
    kind = type(value)
    if kind is dict:
        return ("dict", tuple(sorted(((_observation_key(k), _observation_key(v))
                                    for k, v in value.items()), key=repr)))
    if kind in (list, tuple, set, frozenset):
        items = tuple(_observation_key(child) for child in value)
        return (kind.__name__, tuple(sorted(items, key=repr)) if kind in (set, frozenset) else items)
    return (kind.__name__, value)


def _mistake(observations, index, case, guard=None, resolved=False):
    failure = observations[index]
    kind = failure[1] if failure[0] == "error" else "value_mismatch"
    return {"failure_kind": kind, "counterexample_args": copy.deepcopy(case.get("args", [])),
            "guard_applied": guard, "resolved": resolved}


def _guard_candidates(tree, target, params, tests, failures, allow_module_calls=False):
    """Wrap a majority-passing pure expression with one or two simple guards."""
    function = tree.body[target]
    if (allow_module_calls and len(function.body) == 1
            and isinstance(function.body[0], ast.Return) and function.body[0].value is not None):
        # The complete module candidate already passed safe AST validation. Keep
        # sibling calls intact rather than forcing a self-contained CONCEPT.
        expression = copy.deepcopy(function.body[0].value)
    else:
        try:
            concepts = extract_ast_concepts(ast.unparse(function))
        except (ValueError, RuntimeError, RecursionError):
            return
        if len(concepts) != 1 or concepts[0].get("kind") == "imperative_loop":
            return
        expression = _normalize_expression(_parse_ast(concepts[0]["template"], "eval").body,
            {"p" + str(i): ast.Name(id=name, ctx=ast.Load()) for i, name in enumerate(params)})
    expressions = [(expression, [])]
    for failure in failures:
        case = tests[failure]
        values = list(case.get("args", [])) + [case.get("kwargs", {})[name] for name in params[len(case.get("args", [])):]]
        conditions = []
        specific_conditions = []
        for name, value in zip(params, values):
            if type(value) in (int, float):
                if value == 0:
                    conditions.append(name + " == 0")
                if value < 0:
                    conditions.append(name + " < 0")
                if value != 0:
                    specific_conditions.append(name + " == " + repr(value))
            elif type(value) in (str, bool, type(None)) and value != "":
                specific_conditions.append(name + " == " + repr(value))
            if type(value) in (list, dict, str, tuple) and not value:
                conditions.append("len(" + name + ") == 0")
        for left, right in combinations(range(len(params)), 2):
            if type(values[left]) is type(values[right]) and values_equal(values[left], values[right]):
                conditions.append(params[left] + " == " + params[right])
        if not allow_module_calls:
            conditions.extend(specific_conditions)
        if not conditions:
            return
        try:
            replacement = _parse_ast(repr(case["expected"]), "eval").body
        except ValueError:
            return
        next_expressions = []
        for base, guards in expressions:
            for condition in conditions[:16]:
                wrapped = ast.IfExp(test=_parse_ast(condition, "eval").body,
                                    body=copy.deepcopy(replacement), orelse=copy.deepcopy(base))
                next_expressions.append((wrapped, guards + [condition]))
                if len(next_expressions) >= 32:
                    break
            if len(next_expressions) >= 32:
                break
        expressions = next_expressions
    for expression, guards in expressions:
        candidate = copy.deepcopy(tree)
        candidate.body[target].body = [ast.Return(value=expression)]
        yield ast.fix_missing_locations(candidate), guards


def _mutations(function):
    arithmetic = (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod)
    comparisons = (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)
    for path, node in _preorder(function):
        alternatives = []
        if isinstance(node, (ast.BinOp, ast.AugAssign)) and type(node.op) in arithmetic:
            alternatives.extend(("arithmetic:" + kind.__name__, "op", None, kind)
                                for kind in arithmetic if kind is not type(node.op))
        elif isinstance(node, ast.Compare):
            alternatives.extend((f"comparison:{index}:" + kind.__name__, "ops", index, kind)
                                for index, op in enumerate(node.ops) for kind in comparisons
                                if type(op) in comparisons and kind is not type(op))
        elif isinstance(node, ast.BoolOp):
            kind = ast.Or if isinstance(node.op, ast.And) else ast.And
            alternatives.append(("boolean:" + kind.__name__, "op", None, kind))
        if isinstance(node, (ast.If, ast.While, ast.IfExp, ast.Assert)):
            alternatives.append(("condition:not", "test", None, "toggle_not"))
        elif isinstance(node, ast.comprehension):
            alternatives.extend((f"condition:{index}:not", "ifs", index, "toggle_not")
                                for index in range(len(node.ifs)))
        if isinstance(node, ast.Constant) and type(node.value) is int and abs(node.value) <= 1000:
            replacements = {node.value + 1, node.value - 1, 0, 1, -node.value} - {node.value}
            alternatives.extend(("integer:" + repr(value), "value", None, value) for value in replacements)
        if not alternatives:
            continue
        # A parent condition toggle can replace a node along a later mutation's
        # path. Retain its original AST families without changing site ordering.
        owner, families = function, [type(function)]
        for part, offset in path:
            owner = getattr(owner, part)
            if offset is not None:
                owner = owner[offset]
            families.append(type(owner))
        for _, field, index, replacement in sorted(alternatives, key=lambda item: item[0]):
            yield path, field, index, replacement, tuple(families)


def _mutate(function, mutation):
    """Apply a compatible descriptor, returning False for a stale AST path."""
    if len(mutation) not in (4, 5):
        return False
    path, field, index, replacement = mutation[:4]
    families = mutation[4] if len(mutation) == 5 else None
    if families is not None and (len(families) != len(path) + 1 or type(function) is not families[0]):
        return False
    node = function
    try:
        for depth, (part, offset) in enumerate(path, 1):
            node = getattr(node, part)
            if offset is not None:
                if type(offset) is not int or offset < 0:
                    return False
                node = node[offset]
            if families is not None and type(node) is not families[depth]:
                return False
        current = getattr(node, field)
        if index is not None:
            if type(index) is not int or index < 0:
                return False
            current = current[index]
    except (AttributeError, IndexError, TypeError):
        return False
    if replacement == "toggle_not":
        if not ((field == "test" and index is None
                 and isinstance(node, (ast.If, ast.While, ast.IfExp, ast.Assert)))
                or (field == "ifs" and index is not None and isinstance(node, ast.comprehension))):
            return False
        if not isinstance(current, ast.expr):
            return False
        replacement = (current.operand if isinstance(current, ast.UnaryOp) and isinstance(current.op, ast.Not)
                       else ast.copy_location(ast.UnaryOp(op=ast.Not(), operand=current), current))
    elif isinstance(replacement, type):
        family = None
        if field == "op" and index is None:
            if isinstance(node, (ast.BinOp, ast.AugAssign)):
                family = ast.operator
            elif isinstance(node, ast.UnaryOp):
                family = ast.unaryop
            elif isinstance(node, ast.BoolOp):
                family = ast.boolop
        elif field == "ops" and index is not None and isinstance(node, ast.Compare):
            family = ast.cmpop
        if family is None or not isinstance(current, family) or not issubclass(replacement, family):
            return False
        replacement = replacement()
    elif not (isinstance(node, ast.Constant) and field == "value" and index is None
              and type(current) is int and type(replacement) is int):
        return False
    if index is None:
        setattr(node, field, replacement)
    else:
        getattr(node, field)[index] = replacement
    return True


def synthesize_function(data, function, tests, max_candidates=64, diagnostics=None,
                        _synthesis_budget=None, _candidate_counter=None):
    """Return a passing single-site definition, or None for unchanged code."""
    if not function_name(function):
        raise ValueError("repair requires a public Python function name")
    _validate_candidate_count(max_candidates, _synthesis_budget)
    validate_function_tests(tests)
    try:
        tree = safe_python_ast(data.decode("utf-8-sig"))
    except (UnicodeError, AttributeError) as exc:
        raise ValueError("invalid Python module") from exc
    targets = [index for index, node in enumerate(tree.body)
               if isinstance(node, ast.FunctionDef) and node.name == function]
    if len(targets) != 1:
        raise ValueError("repair requires one top-level definition of the requested function")
    target = targets[0]
    synthesis = _SynthesisBudget() if _synthesis_budget is None else _synthesis_budget
    counter = [0] if _candidate_counter is None else _candidate_counter
    limit = counter[0] + max_candidates
    mistakes = []
    if diagnostics is not None:
        if not isinstance(diagnostics, dict):
            raise ValueError("diagnostics must be a dict")
        diagnostics.clear()
        diagnostics["mistakes"] = []
    try:
        observations, failures = _candidate_observations(tree, function, tests, synthesis)
        if not failures:
            if diagnostics is not None:
                diagnostics['candidates_tried'] = counter[0]
            return None
        mistakes = [_mistake(observations, index, tests[index]) for index in failures[:16]]
        params = [arg.arg for arg in tree.body[target].args.posonlyargs + tree.body[target].args.args]
        if 1 <= len(failures) <= 2 and len(failures) < len(tests) / 2:
            for candidate, guards in _guard_candidates(tree, target, params, tests, failures):
                if counter[0] >= limit or synthesis.exhausted:
                    break
                reserve_candidate()
                counter[0] += 1
                if _matches_tests(candidate, function, tests, synthesis):
                    mistakes = [_mistake(observations, index, tests[index], guards[offset], True)
                                for offset, index in enumerate(failures)]
                    if diagnostics is not None:
                        diagnostics["mistakes"] = copy.deepcopy(mistakes)
                        diagnostics['candidates_tried'] = counter[0]
                    return ast.unparse(candidate.body[target]) + "\n"
        vectors = {observations}
        for mutation in _mutations(tree.body[target]):
            if counter[0] >= limit or synthesis.exhausted:
                break
            synthesis.charge(units=len(list(ast.walk(tree))))
            candidate = copy.deepcopy(tree)
            _mutate(candidate.body[target], mutation)
            source = ast.unparse(candidate)
            synthesis.charge(units=len(source))
            safe_candidate = safe_python_ast(source)
            reserve_candidate()
            counter[0] += 1
            vector, failed = _candidate_observations(safe_candidate, function, tests, synthesis)
            if vector in vectors:
                continue
            vectors.add(vector)
            if not failed:
                for mistake in mistakes:
                    mistake["resolved"] = True
                if diagnostics is not None:
                    diagnostics["mistakes"] = copy.deepcopy(mistakes)
                    diagnostics['candidates_tried'] = counter[0]
                return ast.unparse(candidate.body[target]) + "\n"
            if 1 <= len(failed) <= 2 and len(failed) < len(tests) / 2:
                for guarded, guards in _guard_candidates(safe_candidate, target, params, tests, failed):
                    if counter[0] >= limit or synthesis.exhausted:
                        break
                    reserve_candidate()
                    counter[0] += 1
                    if _matches_tests(guarded, function, tests, synthesis):
                        mistakes = [_mistake(vector, i, tests[i], guards[j], True) for j, i in enumerate(failed)]
                        if diagnostics is not None:
                            diagnostics["mistakes"] = copy.deepcopy(mistakes)
                            diagnostics['candidates_tried'] = counter[0]
                        return ast.unparse(guarded.body[target]) + "\n"
    except (RuntimeError, RecursionError):
        pass
    if diagnostics is not None:
        diagnostics["mistakes"] = copy.deepcopy(mistakes)
        diagnostics['candidates_tried'] = counter[0]
    error = SynthesisError("no valid AST repair found", mistakes)
    error.diagnostics['candidates_tried'] = counter[0]
    raise error


def python_tool_definition(source, name, params=None):
    """Validate one self-contained public function and its fixed signature."""
    if not function_name(name) or not isinstance(source, str) or len(source) > MAX_SYNTHESIS_UNITS:
        raise ValueError("invalid Python tool source or name")
    tree = safe_python_ast(source)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef) or tree.body[0].name != name:
        raise ValueError("tool source must define exactly the requested public function")
    function = tree.body[0]
    arguments = function.args
    names = [arg.arg for arg in arguments.posonlyargs + arguments.args]
    if (function.decorator_list or function.returns is not None
            or any(arg.annotation is not None for arg in arguments.posonlyargs + arguments.args)
            or not names or arguments.vararg or arguments.kwarg or arguments.kwonlyargs or arguments.defaults
            or any(not function_name(param) for param in names) or len(names) != len(set(names))
            or params is not None and names != params):
        raise ValueError("tool requires matching distinct fixed public parameters")
    return tree, names


def tool_value_matches(value, tag):
    """Exact inert type checks: booleans never acquire numeric authority."""
    if tag == 'any':
        return type(value) in (type(None), bool, int, float, str, list, dict, tuple, set)
    if tag == 'number':
        return type(value) in (int, float)
    if tag == 'container':
        return type(value) in (list, dict, tuple, set)
    return type(value) is {'none': type(None), 'bool': bool, 'int': int, 'float': float,
                          'str': str, 'list': list, 'dict': dict, 'tuple': tuple, 'set': set}.get(tag)


def _bound_tool_definitions(definitions, dependency_bindings):
    """Give declared source calls hygienic names without capturing builtins."""
    occupied = {node.name for node in definitions}
    if (not isinstance(dependency_bindings, dict) or set(dependency_bindings) != occupied
            or any(not isinstance(calls, list) or len(calls) > 64
                   or any(not function_name(call) or call not in occupied or call == owner for call in calls)
                   or len(calls) != len(set(calls)) for owner, calls in dependency_bindings.items())):
        raise ValueError('invalid source-bound tool dependencies')
    reserved = occupied | set(_BUILTINS) | set(_PURE_NAMESPACES)
    reserved.update(node.id for function in definitions for node in ast.walk(function) if isinstance(node, ast.Name))
    reserved.update(node.arg for function in definitions for node in ast.walk(function) if isinstance(node, ast.arg))
    renamed = {}
    for owner in sorted(occupied):
        index = len(renamed)
        alias = 'projectx_bound_tool_' + str(index)
        while alias in reserved:
            index += 1
            alias = 'projectx_bound_tool_' + str(index)
        renamed[owner] = alias
        reserved.add(alias)
    for function in definitions:
        owner = function.name
        calls = set(dependency_bindings[owner])
        local = {arg.arg for arg in function.args.posonlyargs + function.args.args}
        local.update(node.id for node in ast.walk(function) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store))
        used = set()
        for node in ast.walk(function):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id not in local:
                if node.id == owner:
                    raise ValueError('cyclic source-bound tool dependency')
                if node.id in calls:
                    used.add(node.id)
                    node.id = renamed[node.id]
        if used != calls:
            raise ValueError('unused or lexically shadowed tool dependency')
        function.name = renamed[owner]
    return renamed


def python_tool_graph(source, name, dependency_sources=None, params=None, *, dependency_bindings=None):
    """Prove source-only tools in one bounded acyclic guest graph.

    Sources retain separate memory identities. Combining pristine AST nodes here
    never permits host callbacks, imports, or unrestricted compilation.
    """
    dependency_sources = {} if dependency_sources is None else dependency_sources
    if (not isinstance(dependency_sources, dict) or len(dependency_sources) > 64
            or name in dependency_sources):
        raise ValueError('invalid or colliding tool dependency sources')
    tree, names = python_tool_definition(source, name, params)
    definitions = []
    for helper, helper_source in sorted(dependency_sources.items()):
        helper_tree, _ = python_tool_definition(helper_source, helper)
        definitions.extend(helper_tree.body)
    definitions.extend(tree.body)
    occupied = [node.name for node in definitions]
    if len(set(occupied)) != len(occupied):
        raise ValueError('tool dependency name collision')
    if dependency_bindings is None:
        if set(occupied) & (set(_BUILTINS) | set(_PURE_NAMESPACES)):
            raise ValueError('tool dependency name collision')
        renamed = dict(zip(occupied, occupied))
    else:
        renamed = _bound_tool_definitions(definitions, dependency_bindings)
        occupied = [node.name for node in definitions]
    graph = ast.Module(body=definitions, type_ignores=[])
    graph._xaip_tool_names = renamed
    if len(list(ast.walk(graph))) > MAX_NODES:
        raise ValueError('tool dependency graph exceeds resource bounds')
    # The same purity proof used by checked sibling modules rejects borrowed
    # mutation, unbound globals, dynamic calls and source-call cycles.
    if {node.name for node in _module_pure_helpers(graph, '')} != set(occupied):
        raise ValueError('tool graph requires acyclic pure functions')
    signatures = {node.name: [arg.arg for arg in node.args.posonlyargs + node.args.args]
                  for node in definitions}
    for node in ast.walk(graph):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in signatures:
            expected = signatures[node.func.id]
            supplied = [keyword.arg for keyword in node.keywords]
            if (any(isinstance(arg, ast.Starred) for arg in node.args) or len(node.args) > len(expected)
                    or supplied != list(dict.fromkeys(supplied))
                    or set(supplied) != set(expected[len(node.args):])):
                raise ValueError('tool dependency arity mismatch')
    return graph, names


def run_python_tool_graph(source, name, cases, dependency_sources=None, *,
                          params=None, type_signatures=None, synthesis=None, dependency_bindings=None):
    """Run finite cases and nested tools with one instrumented budget."""
    validate_function_tests(cases)
    graph, _ = python_tool_graph(source, name, dependency_sources, params,
                               dependency_bindings=dependency_bindings)
    runtime = _Budget(synthesis)
    runtime.verify_output_contracts = True
    runtime.function_type_sigs = {} if type_signatures is None else {
        graph._xaip_tool_names.get(function, function): signature
        for function, signature in type_signatures.items()}
    for case in cases:
        _check_json(case.get('args', []))
        _check_json(case.get('kwargs', {}))
        runtime.value(case.get('args', []))
        runtime.value(case.get('kwargs', {}))
    namespace = _execution_namespace(graph, runtime)
    results = []
    for case in cases:
        value = call_python_case(namespace, runtime, graph._xaip_tool_names[name], case)
        _check_json(value)
        results.append(value)
    return results


def _tool_examples(examples, param_names):
    validate_function_tests(examples)
    for case in examples:
        try:
            _check_json(case.get("args", []))
            _check_json(case.get("kwargs", {}))
            _check_json(case["expected"])
        except (TypeError, ValueError, RecursionError) as exc:
            raise ValueError("tool examples require finite JSON values") from exc
    if param_names is None:
        first = examples[0]
        count = len(first.get("args", []))
        param_names = list(("x", "y", "z")[:count]) if count <= 3 else [f"x{i + 1}" for i in range(count)]
        param_names += sorted(first.get("kwargs", {}))
    if (not isinstance(param_names, list) or not param_names
            or any(not function_name(name) for name in param_names) or len(set(param_names)) != len(param_names)):
        raise ValueError("params must be distinct public Python identifiers")
    for case in examples:
        count, kwargs = len(case.get("args", [])), case.get("kwargs", {})
        if count > len(param_names) or set(kwargs) != set(param_names[count:]):
            raise ValueError("examples must bind one consistent parameter signature")
    return list(param_names)


def _tool_expressions(params, examples):
    """Finite template families in deterministic arity/schema/complexity order."""
    first = examples[0]
    values = list(first.get("args", [])) + [first.get("kwargs", {})[name] for name in params[len(first.get("args", [])):]]
    atoms, row_keys = list(params), {}
    constants = {0, 1, -1, 2, 3, 5, 10}

    def projections(value, expression, depth=0):
        if type(value) is dict and depth < 3:
            for key in sorted(value)[:16]:
                child = expression + "[" + repr(key) + "]"
                yield child
                yield from projections(value[key], child, depth + 1)

    for param, value in zip(params, values):
        atoms.extend(islice(projections(value, param), 64))
        if type(value) in (int, float) and abs(value) <= 1000:
            constants.add(value)
        if type(value) is list:
            row_keys[param] = sorted({key for row in value[:8] if type(row) is dict for key in row})[:16]
    constants = sorted(constants, key=lambda value: (abs(value), value))
    object_output = all(type(case["expected"]) is dict for case in examples)
    list_output = all(type(case["expected"]) is list for case in examples)
    bool_output = all(type(case["expected"]) is bool for case in examples)

    def basic():
        if len(params) == 3:
            x, y, z = params
            yield from sorted((f"({x} - {y}) - {z}", f"({x} + {y}) - {z}", f"({x} * {y}) + {z}"))
        yield from sorted(atoms, key=lambda text: (len(list(ast.walk(_parse_ast(text, mode="eval")))), text))
        if bool_output:
            for x, y in combinations(params, 2):
                for op in ("==", "!=", ">=", ">", "<=", "<"):
                    yield f"{x} {op} {y}"
        for param, keys in sorted(row_keys.items()):
            for key in keys:
                for operation in ("sum", "min", "max"):
                    yield f"{operation}(r[{key!r}] for r in {param})"
                if list_output:
                    yield f"[r[{key!r}] for r in {param}]"
                    for constant in constants:
                        for op in (">", ">=", "<", "<=", "==", "!="):
                            yield f"[r[{key!r}] for r in {param} if r[{key!r}] {op} {constant!r}]"
                            yield f"[r for r in {param} if r[{key!r}] {op} {constant!r}]"
        for param in params:
            for operation in ("sum", "min", "max", "len", "abs"):
                yield f"{operation}({param})"
        for param, value in zip(params, values):
            if type(value) is str:
                for method in ("strip", "lower", "upper", "title", "capitalize", "casefold", "split"):
                    yield f"{param}.{method}()"
                yield f"{param}.strip().lower()"
                yield f"{param}.strip().upper()"
                yield f"' '.join({param}.split())"
                yield f"{param}[::-1]"
                for other in params:
                    if other != param:
                        yield f"{param}.split({other})"
                        yield f"{other}.join({param}.split())"
            if type(value) is list:
                yield f"sorted({param})"
                yield f"list(reversed({param}))"
                if list_output:
                    for method in ("strip", "lower", "upper", "title"):
                        yield f"[r.{method}() for r in {param}]"
                    for constant in constants:
                        for op in (">", ">=", "<", "<=", "==", "!="):
                            yield f"[r for r in {param} if r {op} {constant!r}]"
                        yield f"[r * {constant!r} for r in {param}]"
                        yield f"[r + {constant!r} for r in {param}]"
                for other in params:
                    if other != param:
                        for op in (">", ">=", "<", "<=", "==", "!="):
                            if list_output:
                                yield f"[r for r in {param} if r {op} {other}]"
                            yield f"sum(r for r in {param} if r {op} {other})"
        for x, y in combinations(atoms, 2):
            for expression in sorted((f"{x} + {y}", f"{x} - {y}", f"{y} - {x}", f"{x} * {y}",
                                      f"{x} / {y}", f"{y} / {x}",
                                      f"{x} // {y}", f"{y} // {x}", f"{x} % {y}", f"{y} % {x}")):
                yield expression
        for param in params:
            for constant in constants:
                for expression in sorted((f"{param} * {constant!r}", f"{param} + {constant!r}",
                                          f"{param} - {constant!r}", f"{param} >= {constant!r}",
                                          f"{param} == {constant!r}")):
                    yield expression
            for digits in range(6):
                yield f"round({param}, {digits})"
        for x, y in combinations(params, 2):
            for op in (">", ">=", "<", "<=", "==", "!="):
                yield f"{x} if {x} {op} {y} else {y}"

    if object_output:
        keys = sorted(examples[0]["expected"])
        if all(sorted(case["expected"]) == keys for case in examples):
            if len(keys) == 1:
                for expression in basic():
                    yield "{" + repr(keys[0]) + ": " + expression + "}"
            elif keys:
                for param, value in zip(params, values):
                    if type(value) is dict and sorted(value) == keys:
                        for constant in constants:
                            yield f"{{k: v * {constant!r} for k, v in {param}.items()}}"
                            yield f"{{k: v + {constant!r} for k, v in {param}.items()}}"
                    operations = {"total": "sum", "sum": "sum", "count": "len", "min": "min", "max": "max"}
                    if all(key in operations for key in keys):
                        yield "{" + ", ".join(f"{key!r}: {operations[key]}({param})" for key in keys) + "}"
    yield from basic()


def _concept_sources(name, params, concepts, mutations_only=False):
    if concepts is None:
        return
    if not isinstance(concepts, list) or len(concepts) > 512:
        raise ValueError("concepts must be a bounded list")
    for concept in concepts:
        if (not isinstance(concept, dict) or not {"id", "arity", "template"} <= set(concept)
                or set(concept) - {"id", "arity", "template", "kind", "type_sig", "uses", "times_used", "keywords"}
                or not isinstance(concept["id"], str) or not concept["id"]
                or type(concept["arity"]) is not int or not 1 <= concept["arity"] <= 16
                or not isinstance(concept["template"], str)):
            raise ValueError("invalid Python concept")
        from xaip.cognition.keywords import valid_keywords
        if 'keywords' in concept and not valid_keywords(concept['keywords']):
            raise ValueError('invalid concept keywords')
        arity, template = concept["arity"], concept["template"]
        source = concept_function_source("concept", ["p" + str(i) for i in range(arity)], concept)
        extracted = extract_ast_concepts(source)
        core = {"arity": arity, "template": template}
        if concept.get("kind") == "imperative_loop":
            core.update(kind="imperative_loop", type_sig=infer_concept_type_sig(concept))
        if extracted != [core] or "type_sig" in concept and concept["type_sig"] != infer_concept_type_sig(concept):
            raise ValueError("invalid canonical Python concept")
        for field in ("uses", "times_used"):
            if field in concept and (type(concept[field]) is not int or not 0 <= concept[field] <= 2**63 - 1):
                raise ValueError("invalid concept use count")
        if arity != len(params):
            continue
        source = concept_function_source(name, params, concept)
        tree, _ = python_tool_definition(source, name, params)
        if not mutations_only:
            yield source, [concept["id"]]
        else:
            for mutation in islice(_mutations(tree.body[0]), 256):
                candidate = copy.deepcopy(tree.body[0])
                _mutate(candidate, mutation)
                yield ast.unparse(candidate) + "\n", [concept["id"]]


def _imperative_sources(name, params, examples):
    """Finite shape-directed loop families, each verified in the normal sandbox."""
    occupied = set(params) | {name} | set(_BUILTINS)
    def fresh(stem):
        while stem in occupied:
            stem += "value"
        occupied.add(stem)
        return stem
    result, item, key = fresh("result"), fresh("item"), fresh("key")
    def source(body):
        return f"def {name}({', '.join(params)}):\n" + "".join("    " + line + "\n" for line in body.splitlines())
    objects = all(type(case["expected"]) is dict for case in examples)
    lists = all(type(case["expected"]) is list for case in examples)
    numeric = all(type(case["expected"]) in (int, float) for case in examples)
    def values(index):
        return [case["args"][index] for case in examples]
    if len(params) == 2 and objects and all(type(value) is dict for index in range(2) for value in values(index)):
        left, right = params
        for first, second in ((left, right), (right, left)):
            yield source(f"{result} = {{}}\nfor {key} in {first}:\n    {result}[{key}] = {first}[{key}]\nfor {key} in {second}:\n    {result}[{key}] = {second}[{key}]\nreturn {result}")
        for operation in ("+", "-"):
            yield source(f"{result} = {{}}\nfor {key} in {left}:\n    {result}[{key}] = {left}[{key}]\nfor {key} in {right}:\n    {result}[{key}] = {result}.get({key}, 0) {operation} {right}[{key}]\nreturn {result}")
    for index, param in enumerate(params):
        inputs = values(index)
        if not all(type(value) is list for value in inputs):
            continue
        rows = [row for value in inputs for row in value[:16]][:64]
        if objects:
            if all(type(row) in (str, int, float, bool) for row in rows):
                yield source(f"{result} = {{}}\nfor {item} in {param}:\n    {result}[{item}] = {result}.get({item}, 0) + 1\nreturn {result}")
            if rows and all(type(row) is dict for row in rows):
                keys = sorted(set.intersection(*(set(row) for row in rows)))[:8]
                group_keys = [field for field in keys if all(type(row[field]) is str for row in rows)]
                outputs = [value for case in examples for value in case["expected"].values()]
                grouped_lists = bool(outputs) and all(type(value) is list for value in outputs)
                for group in group_keys:
                    lookup = f"{item}[{group!r}]"
                    if not grouped_lists:
                        yield source(f"{result} = {{}}\nfor {item} in {param}:\n    {key} = {lookup}\n    {result}[{key}] = {result}.get({key}, 0) + 1\nreturn {result}")
                    for field in [field for field in keys if field != group]:
                        value = f"{item}[{field!r}]"
                        if grouped_lists:
                            yield source(f"{result} = {{}}\nfor {item} in {param}:\n    {result}.setdefault({lookup}, []).append({value})\nreturn {result}")
                        else:
                            if all(type(row[field]) in (int, float) for row in rows):
                                yield source(f"{result} = {{}}\nfor {item} in {param}:\n    {key} = {lookup}\n    {result}[{key}] = {result}.get({key}, 0) + {value}\nreturn {result}")
                            yield source(f"{result} = {{}}\nfor {item} in {param}:\n    {result}[{lookup}] = {value}\nreturn {result}")
                    if grouped_lists:
                        yield source(f"{result} = {{}}\nfor {item} in {param}:\n    {result}.setdefault({lookup}, []).append({item})\nreturn {result}")
        if (lists or numeric) and all(type(row) in (int, float) for row in rows):
            conditions = [None, f"{item} > 0", f"{item} >= 0", f"{item} < 0", f"{item} <= 0"]
            for other_index, other in enumerate(params):
                if other_index != index and all(type(value) in (int, float) for value in values(other_index)):
                    conditions += [f"{item} {op} {other}" for op in (">", ">=", "<", "<=", "==", "!=")]
            for condition in conditions:
                initialization = "[]" if lists else "0"
                action = f"{result}.append({item})" if lists else f"{result} += {item}"
                loop = (f"    {action}" if condition is None else f"    if {condition}:\n        {action}")
                yield source(f"{result} = {initialization}\nfor {item} in {param}:\n{loop}\nreturn {result}")


def _tool_sources(name, params, examples, candidate_source, concepts=None, intent_hint=None, search=None):
    bound = [{"args": list(case.get("args", [])) + [case.get("kwargs", {})[param]
                      for param in params[len(case.get("args", [])):]], "expected": case["expected"]} for case in examples]
    if concepts:
        concepts = validate_python_concepts(concepts)
        from xaip.python_tools import rank_concepts_for_examples
        concepts = rank_concepts_for_examples(concepts, bound, intent_hint=intent_hint)
    yield from _concept_sources(name, params, concepts)
    if candidate_source is not None:
        tree, _ = python_tool_definition(candidate_source, name, params)
        yield ast.unparse(tree.body[0]) + "\n", []
    yield from _concept_sources(name, params, concepts, mutations_only=True)
    if candidate_source is not None:
        mutations = list(islice(_mutations(tree.body[0]), 256))
        for mutation in mutations:
            candidate = copy.deepcopy(tree.body[0])
            _mutate(candidate, mutation)
            yield ast.unparse(candidate) + "\n", []
        for first, second in combinations(mutations, 2):
            if first[:3] == second[:3]:
                continue
            candidate = copy.deepcopy(tree.body[0])
            if not _mutate(candidate, first) or not _mutate(candidate, second):
                continue
            yield ast.unparse(candidate) + "\n", []
    for source in _imperative_sources(name, params, bound):
        yield source, []
    primitive_prefix = 48 if search is not None and search.numeric_input and search.goal in (int, float) else 16
    for index, expression in enumerate(_tool_expressions(params, examples)):
        if index == primitive_prefix and search is not None:
            yield from search.candidates()
        yield f"def {name}({', '.join(params)}):\n    return {expression}\n", []


def synthesize_python_tool(func_name, examples, param_names=None, max_candidates=128, candidate_source=None,
                           concepts=None, intent_hint=None):
    """Invent a bounded example-verified function without writing any files."""
    if not function_name(func_name):
        raise ValueError("tool name must be a public Python identifier")
    from xaip.cognition.keywords import validate_intent
    validate_intent(intent_hint)
    if type(max_candidates) is not int or not 1 <= max_candidates <= 256:
        raise ValueError("max_candidates must be an integer from 1 to 256")
    synthesis, tried, seen = _SynthesisBudget(), 0, set()
    vectors, mistakes, parse_seen = set(), [], set()
    counters = {"candidates_deduplicated": 0, "cache_hits": 0}
    search = None

    def parse(source):
        # Count reuse within this call so a warm process returns identical diagnostics.
        if source in parse_seen:
            counters["cache_hits"] += 1
        parse_seen.add(source)
        return python_tool_definition(source, func_name, params)

    def result(canonical, concept_ids):
        extra = search.diagnostics(canonical) if search is not None else {}
        return {"name": func_name, "params": list(params), "source": canonical,
                "candidates_tried": tried, "examples_verified": len(examples),
                "concept_ids": [key for key in concept_ids if not key.startswith('TOOL|')],
                "tool_ids": [key for key in concept_ids if key.startswith('TOOL|')],
                "mistakes": copy.deepcopy(mistakes), **counters, **extra}
    try:
        _Budget(synthesis).value(examples)
        if param_names is not None:
            _Budget(synthesis).value(param_names)
        params = _tool_examples(examples, param_names)
        if max_candidates >= 64 and candidate_source is None:
            from .value_search import ValueSearch
            search = ValueSearch(func_name, params, examples, concepts or [], synthesis)
        if candidate_source is not None:
            parse(candidate_source)
        for source, concept_ids in _tool_sources(func_name, params, examples, candidate_source, concepts,
                                                 intent_hint=intent_hint, search=search):
            synthesis.charge(units=len(source))
            tree, _ = parse(source)
            canonical = ast.unparse(tree.body[0]) + "\n"
            parse(canonical)
            if canonical in seen:
                counters["candidates_deduplicated"] += 1
                continue
            seen.add(canonical)
            reserve_candidate()
            tried += 1
            observations, failures = _candidate_observations(tree, func_name, examples, synthesis, finite_json=True)
            if search is not None:
                search.observe(canonical, concept_ids, observations)
            if not failures:
                for mistake in mistakes:
                    mistake["resolved"] = True
                return result(canonical, concept_ids)
            if observations in vectors:
                counters["candidates_deduplicated"] += 1
            else:
                vectors.add(observations)
                if len(mistakes) < 16:
                    mistakes.append(_mistake(observations, failures[0], examples[failures[0]]))
                if 1 <= len(failures) <= 2 and len(failures) < len(examples) / 2:
                    for guarded, guards in _guard_candidates(tree, 0, params, examples, failures):
                        if synthesis.exhausted or tried >= max_candidates:
                            break
                        source = ast.unparse(guarded) + "\n"
                        synthesis.charge(units=len(source))
                        guarded, _ = parse(source)
                        reserve_candidate()
                        tried += 1
                        if _matches_tests(guarded, func_name, examples, synthesis, finite_json=True):
                            mistakes = [_mistake(observations, index, examples[index], guards[offset], True)
                                        for offset, index in enumerate(failures)]
                            return result(source, concept_ids)
            if tried >= max_candidates or synthesis.exhausted:
                break
    except (RuntimeError, RecursionError):
        pass
    raise SynthesisError("no valid Python tool synthesized within budget", mistakes)


def validate_python_concepts(concepts):
    """Validate every canonical entry, including entries of unused arities."""
    if concepts is None:
        return []
    # Iteration validates even mismatching arities without executing expressions.
    list(_concept_sources("concept", ["p0"] * 17, concepts))
    ids = [entry["id"] for entry in concepts]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate Python concept identifiers")
    return copy.deepcopy(concepts)


_MODULE_ANNOTATION_TYPES = frozenset(("bool", "dict", "float", "int", "list", "set", "str", "tuple"))


def _module_safe_annotation(annotation, shadowed, depth=0):
    """Accept inert builtin type syntax, never annotation callbacks or attributes."""
    if annotation is None:
        return True
    if depth > MAX_DEPTH:
        return False
    if isinstance(annotation, ast.Name):
        return annotation.id in _MODULE_ANNOTATION_TYPES and annotation.id not in shadowed
    if isinstance(annotation, ast.Constant):
        if annotation.value is None:
            return True
        if isinstance(annotation.value, str):
            try:
                _Budget().value(annotation.value)
                quoted = _parse_ast(annotation.value, "eval").body
            except (ValueError, RuntimeError, RecursionError):
                return False
            return _module_safe_annotation(quoted, shadowed, depth + 1)
        return False
    if (isinstance(annotation, ast.Subscript) and isinstance(annotation.value, ast.Name)
            and annotation.value.id in {"dict", "list", "set", "tuple"}
            and annotation.value.id not in shadowed):
        elements = annotation.slice.elts if isinstance(annotation.slice, ast.Tuple) else [annotation.slice]
        return bool(elements) and all(_module_safe_annotation(element, shadowed, depth + 1) for element in elements)
    return False


def _module_annotations_valid(function, shadowed):
    args = function.args
    return all(_module_safe_annotation(annotation, shadowed) for annotation in
               [function.returns] + [arg.annotation for arg in args.posonlyargs + args.args + args.kwonlyargs])


def _strip_module_annotations(function, shadowed):
    """Erase only validated inert annotations from a private function AST copy."""
    args = function.args
    parameters = args.posonlyargs + args.args + args.kwonlyargs
    parameters += [arg for arg in (args.vararg, args.kwarg) if arg is not None]
    if (not _module_annotations_valid(function, shadowed)
            or any(not _module_safe_annotation(arg.annotation, shadowed) for arg in parameters)):
        raise ValueError("unsafe concept definition")
    function.returns = None
    for arg in parameters:
        arg.annotation = None


def _module_signature(tree, name, tests, param_names):
    targets = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name]
    if len(targets) > 1:
        raise ValueError("module synthesis requires at most one requested definition")
    original = targets[0] if targets else None
    if original is not None:
        args = original.args
        params = [arg.arg for arg in args.posonlyargs + args.args + args.kwonlyargs]
        if (original.decorator_list or args.vararg or args.kwarg or getattr(original, "type_params", [])):
            raise ValueError("module synthesis requires an undecorated fixed signature")
        shadowed = {node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
        shadowed.update(node.id for statement in tree.body if not isinstance(statement, ast.FunctionDef)
                        for node in ast.walk(statement) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store))
        if not _module_annotations_valid(original, shadowed):
            raise ValueError("module synthesis requires safe builtin type annotations")
        if param_names is not None and param_names != params:
            raise ValueError("params must match the existing module signature")
    else:
        if param_names is None:
            # The case with the fewest positional arguments exposes the largest
            # named suffix; positional-only examples retain canonical p0 slots.
            named_case = min(tests, key=lambda case: (len(case.get("args", [])),
                                                      -len(case.get("kwargs", {}))))
            positional = len(named_case.get("args", []))
            params = ["p" + str(index) for index in range(positional)]
            params += sorted(named_case.get("kwargs", {}))
        else:
            params = param_names
        if (not isinstance(params, list) or len(params) > 16
                or any(not function_name(param) for param in params) or len(params) != len(set(params))):
            raise ValueError("params must be distinct public Python identifiers")
        original = safe_python_ast(f"def {name}({', '.join(params)}):\n    pass\n").body[0]
    if (not isinstance(params, list) or len(params) > 16
            or any(not function_name(param) for param in params) or len(params) != len(set(params))):
        raise ValueError("params must be distinct public Python identifiers")
    # Bind examples structurally, preserving defaults and keyword-only arguments.
    args = original.args
    positions = args.posonlyargs + args.args
    defaults = {}
    try:
        for arg, value in zip(positions[len(positions) - len(args.defaults):], args.defaults):
            defaults[arg.arg] = ast.literal_eval(value)
        for arg, value in zip(args.kwonlyargs, args.kw_defaults):
            if value is not None:
                defaults[arg.arg] = ast.literal_eval(value)
    except (ValueError, TypeError, RecursionError) as exc:
        raise ValueError("module synthesis requires literal defaults") from exc
    bound_examples = []
    for case in tests:
        supplied, keywords = case.get("args", []), case.get("kwargs", {})
        if (len(supplied) > len(positions)
                or any(key not in params or key in params[:len(args.posonlyargs)] for key in keywords)
                or set(params[:len(supplied)]) & set(keywords)):
            raise ValueError("examples must bind one consistent module signature")
        values = dict(defaults)
        values.update(zip(params, supplied))
        values.update(keywords)
        if set(values) != set(params):
            raise ValueError("examples must bind one consistent module signature")
        bound_examples.append({"args": [values[param] for param in params], "expected": case["expected"]})
    return original, params, bound_examples


def _module_immutable_default(value):
    """A tuple is immutable only when every retained default object is immutable."""
    return (type(value) in (type(None), bool, int, float, complex, str, bytes)
            or type(value) is tuple and all(_module_immutable_default(item) for item in value))


def _module_shared_augassign(function, shadowed):
    """Conservatively trace input aliases before allowing in-place operations."""
    args = function.args
    shared = {arg.arg for arg in args.posonlyargs + args.args + args.kwonlyargs}
    nodes = [node for statement in function.body for node in ast.walk(statement)]
    scalar_calls = {"abs", "all", "any", "bool", "float", "int", "len", "pow", "round", "str", "sum"} - shadowed

    def scalar(expression):
        return (isinstance(expression, ast.Constant)
                and type(expression.value) in (type(None), bool, int, float, complex, str, bytes)
                or isinstance(expression, ast.Call) and isinstance(expression.func, ast.Name)
                and expression.func.id in scalar_calls
                and (expression.func.id != "sum" or len(expression.args) == 1 and not expression.keywords))

    assignments = {}
    for node in nodes:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                for binding in ast.walk(target):
                    if isinstance(binding, ast.Name) and isinstance(binding.ctx, ast.Store):
                        assignments.setdefault(binding.id, []).append(node.value)
    scalar_locals = {name for name, expressions in assignments.items() if all(scalar(value) for value in expressions)}

    def aliases(expression):
        if scalar(expression):
            return False
        if (isinstance(expression, ast.Call) and isinstance(expression.func, ast.Name)
                and expression.func.id == "range" and "range" not in shadowed):
            return False  # Range iteration yields fresh immutable integers.
        return any(isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in shared
                   for node in ast.walk(expression))

    def bind(target):
        shared.update(node.id for node in ast.walk(target)
                      if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store))

    previous = -1
    while previous != len(shared):
        previous = len(shared)
        for node in nodes:
            if isinstance(node, ast.Assign) and aliases(node.value):
                for target in node.targets:
                    bind(target)
            elif isinstance(node, ast.For) and aliases(node.iter):
                bind(node.target)
            elif (isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name)
                  and (node.target.id not in scalar_locals or isinstance(node.op, ast.Mult))
                  and aliases(node.value)):
                # int *= list can replace a scalar with a shallow list carrying
                # input objects. Later loop/subscript aliases must retain them.
                shared.add(node.target.id)
    return any(isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name)
               and node.target.id in shared for node in nodes)


def _module_pure_helpers(tree, name, external_helpers=None):
    """Prove local helper call graphs without executing or trusting globals."""
    definitions = [node.name for node in tree.body if isinstance(node, ast.FunctionDef)]
    other_bindings = {node.id for statement in tree.body if not isinstance(statement, ast.FunctionDef)
                      for node in ast.walk(statement) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)}
    helpers = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)
               and node.name != name and definitions.count(node.name) == 1 and node.name not in other_bindings}
    external_helpers = {} if external_helpers is None else external_helpers
    helpers.update(external_helpers)
    classes = getattr(tree, '_xaip_class_specs', None)
    if classes is None:
        classes = _class_components(tree, prove_methods=False) if any(
            isinstance(node, ast.ClassDef) for node in tree.body) else {}
    for spec in classes.values():
        helpers.update((node.name, node) for node in spec['flattened_methods'].values())
    external_classes = getattr(tree, '_xaip_imported_classes', {})
    class_specs = dict(classes, **external_classes)
    shadowed = set(definitions) | other_bindings | set(external_helpers) | {node.name for node in tree.body if isinstance(node, ast.ClassDef)}
    shadowed.update(class_specs)
    proven, rejected, active = set(external_helpers), set(), set()
    class_proven, class_active = set(external_classes), set()

    def pure_class(class_name):
        if class_name in class_proven:
            return True
        if class_name in class_active or class_name not in class_specs:
            return False
        class_active.add(class_name)
        valid = all(pure(method.name) for method in class_specs[class_name]['flattened_methods'].values())
        class_active.remove(class_name)
        if valid:
            class_proven.add(class_name)
        return valid

    def pure(helper_name):
        if helper_name in proven:
            return True
        if helper_name in rejected or helper_name in active or helper_name not in helpers:
            return False
        helper = helpers[helper_name]
        args = helper.args
        parameters = args.posonlyargs + args.args + args.kwonlyargs
        if (helper.decorator_list or args.vararg or args.kwarg or getattr(helper, "type_params", [])
                or not _module_annotations_valid(helper, shadowed) or _module_shared_augassign(helper, shadowed)
                or any(isinstance(node, ast.Match) for node in ast.walk(helper))):
            rejected.add(helper_name)
            return False
        try:
            for default in args.defaults + [value for value in args.kw_defaults if value is not None]:
                value = ast.literal_eval(default)
                _Budget().value(value)
                if not _module_immutable_default(value):
                    raise ValueError("pure helpers require immutable defaults")
        except (ValueError, TypeError, RuntimeError, RecursionError):
            rejected.add(helper_name)
            return False
        try:
            imperative = _canonical_imperative(helper)
        except ValueError:
            imperative = None
        if imperative is not None and not any(isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
                                              and node.id in shadowed for node in ast.walk(helper)):
            proven.add(helper_name)
            return True
        active.add(helper_name)
        local = {arg.arg for arg in parameters}
        local.update(node.id for statement in helper.body for node in ast.walk(statement)
                     if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store))
        # A receiver is owned only when its binding is unique and traced to a
        # checked constructor. Parameters, loop bindings and rebinding are
        # deliberately excluded; runtime values alone never grant purity.
        assignments, binding_counts = {}, {}
        for statement in helper.body:
            for node in ast.walk(statement):
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                    binding_counts[node.id] = binding_counts.get(node.id, 0) + 1
                if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                    assignments[node.targets[0].id] = node.value
        inputs = {arg.arg for arg in parameters}
        def instance_class(expression, seen=frozenset()):
            if isinstance(expression, ast.Call) and isinstance(expression.func, ast.Name):
                candidate = expression.func.id
                return candidate if candidate in class_specs and candidate not in local else None
            if (isinstance(expression, ast.Name) and expression.id not in inputs
                    and expression.id not in seen and binding_counts.get(expression.id) == 1
                    and expression.id in assignments):
                return instance_class(assignments[expression.id], seen | {expression.id})
            return None
        parents = {id(child): node for statement in helper.body for node in ast.walk(statement)
                   for child in ast.iter_child_nodes(node)}
        valid = True
        for statement in helper.body:
            for node in ast.walk(statement):
                if isinstance(node, (ast.FunctionDef, ast.Lambda, ast.ClassDef, ast.NamedExpr,
                                     ast.Delete, ast.Raise, ast.AnnAssign)):
                    valid = False
                if isinstance(node, (ast.Attribute, ast.Subscript)) and isinstance(node.ctx, ast.Store):
                    valid = False
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                    # Helpers passed as callbacks or assigned to aliases need
                    # the same recursive proof as directly invoked helpers.
                    if node.id not in local and not (node.id in helpers and pure(node.id)
                            or node.id in class_specs and pure_class(node.id)
                            or node.id in _BUILTINS and node.id not in shadowed
                            or node.id in _PURE_NAMESPACES and node.id not in shadowed):
                        valid = False
                if isinstance(node, ast.Attribute):
                    owner = instance_class(node.value)
                    if owner is not None and node.attr in class_specs[owner]['methods']:
                        parent = parents.get(id(node))
                        if not isinstance(parent, ast.Call) or parent.func is not node:
                            valid = False  # Bound method aliases cannot escape.
                if isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Name):
                        call = node.func.id
                        if call in local or not (call in _BUILTINS and call not in shadowed
                                or pure(call) or call in class_specs and pure_class(call)):
                            valid = False
                    elif isinstance(node.func, ast.Attribute):
                        owner = instance_class(node.func.value)
                        if owner is not None:
                            if node.func.attr not in class_specs[owner]['methods'] or not pure_class(owner):
                                valid = False
                        elif node.func.attr not in _PURE_METHODS:
                            valid = False
                    else:
                        valid = False
                    if any(keyword.arg is None for keyword in node.keywords):
                        valid = False
        active.remove(helper_name)
        (proven if valid else rejected).add(helper_name)
        return valid

    return [helper for helper in tree.body if isinstance(helper, ast.FunctionDef) and pure(helper.name)]


def _module_helper_expressions(tree, name, params, examples):
    """Compose public pure siblings, with fresh comprehension binding names."""
    reserved = set(params) | {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    reserved.update(node.name for node in tree.body if isinstance(node, ast.FunctionDef))
    iterator, suffix = "item", 0
    while iterator in reserved:
        iterator = "item" + str(suffix)
        suffix += 1
    external = getattr(tree, "_xaip_imported_helpers", {})
    helpers = list(_module_pure_helpers(tree, name, external))
    classes = _class_components(tree)
    classes.update(getattr(tree, '_xaip_imported_classes', {}))
    for class_name, spec in sorted(classes.items()):
        if class_name in params:
            continue
        constructor = spec['constructor']
        init_positions = [] if constructor is None else (constructor.args.posonlyargs + constructor.args.args)[1:]
        init_defaults = [] if constructor is None else constructor.args.defaults
        if constructor is not None and any(value is None for value in constructor.args.kw_defaults):
            continue
        for method_name, method in sorted(spec['methods'].items()):
            positions = (method.args.posonlyargs + method.args.args)[1:]
            if any(value is None for value in method.args.kw_defaults):
                continue
            for initial in range(len(init_positions) - len(init_defaults), len(init_positions) + 1):
                remaining = len(params) - initial
                if len(positions) - len(method.args.defaults) <= remaining <= len(positions):
                    yield (f"{class_name}({', '.join(params[:initial])}).{method_name}"
                           f"({', '.join(params[initial:])})")
    for alias, imported in sorted(external.items()):
        helper = copy.deepcopy(imported)
        helper.name = alias
        helpers.append(helper)
    for helper in helpers:
        if helper.name in params:
            continue
        args = helper.args
        arity = len(args.posonlyargs + args.args)
        required = arity - len(args.defaults)
        if any(value is None for value in args.kw_defaults):
            continue
        if required <= len(params) <= arity:
            yield f"{helper.name}({', '.join(params)})"
            for index, param in enumerate(params):
                if all(type(case["args"][index]) is list for case in examples):
                    arguments = list(params)
                    arguments[index] = iterator
                    call = f"{helper.name}({', '.join(arguments)})"
                    yield f"[{call} for {iterator} in {param}]"
                    yield f"sum({call} for {iterator} in {param})"
        if required <= 1 <= arity:
            for param in params:
                yield f"{helper.name}({param})"
                yield f"[{helper.name}({iterator}) for {iterator} in {param}]"
                yield f"sum({helper.name}({iterator}) for {iterator} in {param})"


def _module_base_expressions(params, examples):
    """Small shape-directed families complement the shared tool templates."""
    values = examples[0]["args"]
    list_output = all(type(case["expected"]) is list for case in examples)
    numeric_output = all(type(case["expected"]) in (int, float) for case in examples)
    for param, value in zip(params, values):
        if type(value) in (int, float) and numeric_output:
            yield f"{param} * {param}"
            yield f"-{param}"
        if type(value) is list:
            if list_output:
                if all(type(item) in (int, float) for item in value):
                    yield f"[r + 1 for r in {param}]"
                    yield f"[r - 1 for r in {param}]"
                yield f"[r * r for r in {param}]"
                yield f"[r.strip().lower() for r in {param}]"
                yield f"[r.strip().upper() for r in {param}]"
            if numeric_output:
                yield f"sum(r * r for r in {param})"
                yield f"sum(r for r in {param} if r > 0)"
                yield f"sum({param}) / len({param})"


def _module_ranked_concepts(concepts, params, examples, intent_hint=None):
    """Rank canonical patterns against structurally bound module examples."""
    from xaip.python_tools import _value_type_tag, _type_priority
    from xaip.cognition.keywords import validate_intent
    intent = set(validate_intent(intent_hint))
    target_types = {'arity': len(params), 'inputs': [_value_type_tag(value) for value in examples[0]['args']],
                    'output': _value_type_tag(examples[0]['expected'])}
    ranked = sorted(concepts, key=lambda concept: (
        _type_priority(infer_concept_type_sig(concept), target_types),
        -len(intent & set(concept.get('keywords', []))),
        -concept.get('times_used', concept.get('uses', 0)), concept['id']))
    compatible = [concept for concept in ranked
                  if _type_priority(infer_concept_type_sig(concept), target_types) < 2]
    return compatible, [concept for concept in ranked if concept not in compatible]


def _module_mapped_concept_sources(name, params, examples, concepts):
    """Compose bounded unary expression patterns over a single list input."""
    if (not concepts or len(params) != 1
            or not all(type(case['args'][0]) is list and type(case['expected']) is list for case in examples)):
        return
    from xaip.python_tools import _value_type_tag, _type_priority
    # Empty leading examples provide no element type. Use the first available
    # type observation without evaluating any proposed expression or output.
    input_type = next((_value_type_tag(item) for case in examples for item in case['args'][0]), 'any')
    output_type = next((_value_type_tag(item) for case in examples for item in case['expected']), 'any')
    target = {'arity': 1, 'inputs': [input_type], 'output': output_type}
    compatible = [concept for concept in concepts
                  if concept['arity'] == 1 and concept.get('kind') in (None, 'expression')
                  and _type_priority(infer_concept_type_sig(concept), target) < 2]
    compatible.sort(key=lambda concept: (
        _type_priority(infer_concept_type_sig(concept), target),
        -concept.get('times_used', concept.get('uses', 0)), concept['id']))
    for concept in compatible[:16]:
        template = _parse_ast(concept['template'], 'eval')
        if any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
               and node.func.id in _BUILTINS and node.func.id in params for node in ast.walk(template)):
            continue
        occupied = set(params) | {node.id for node in ast.walk(template)
                                  if isinstance(node, ast.Name)}
        iterator = 'item'
        while iterator in occupied:
            iterator += 'value'
        function = safe_python_ast(concept_function_source(name, [iterator], concept)).body[0]
        expression = ast.ListComp(elt=function.body[0].value,
            generators=[ast.comprehension(target=ast.Name(id=iterator, ctx=ast.Store()),
                iter=ast.Name(id=params[0], ctx=ast.Load()), ifs=[], is_async=0)])
        yield f"def {name}({params[0]}):\n    return {ast.unparse(ast.fix_missing_locations(expression))}\n", [concept['id']]


def synthesize_module_function(module_source, func_name, tests, param_names=None,
                               learned_concepts=None, max_candidates=80, module_resolver=None,
                               _synthesis_budget=None, _candidate_counter=None):
    """Verify bounded candidates in a complete module, preserving untouched text."""
    if isinstance(func_name, str) and '.' in func_name:
        return _synthesize_module_method(module_source, func_name, tests, param_names,
                    learned_concepts, max_candidates, module_resolver=module_resolver,
                    _synthesis_budget=_synthesis_budget, _candidate_counter=_candidate_counter)
    if not isinstance(module_source, str) or not function_name(func_name):
        raise ValueError("module synthesis requires source text and a public function name")
    _validate_candidate_count(max_candidates, _synthesis_budget)
    validate_function_tests(tests)
    tree = safe_python_ast(module_source[1:] if module_source.startswith("\ufeff") else module_source,
                           module_resolver=module_resolver)
    concepts = validate_python_concepts(learned_concepts)
    synthesis, tried, mistakes, seen, vectors = (_SynthesisBudget() if _synthesis_budget is None
                                               else _synthesis_budget), 0, [], set(), set()
    counters = {"candidates_deduplicated": 0, "cache_hits": 0}
    try:
        _Budget(synthesis).value(tests)
        original, params, examples = _module_signature(tree, func_name, tests, param_names)
        search = None
        if max_candidates >= 32 and params:
            from .value_search import ValueSearch
            search = ValueSearch(func_name, params, examples, concepts, synthesis)
        if concepts:
            if _matches_tests(tree, func_name, tests, synthesis):
                return {'name': func_name, 'params': list(params), 'source': ast.unparse(original) + '\n',
                        'module_source': module_source, 'candidates_tried': 0,
                        'examples_verified': len(tests), 'concept_ids': [], 'mistakes': [], **counters}
            if original in tree.body:
                # Preflight already observed this exact definition failing. A
                # remembered clone is not a new candidate to evaluate or count.
                seen.add(ast.unparse(original) + '\n')
        # Module contracts retain the legacy Python value domain (including
        # tuples and non-string dictionary keys); tool JSON validation does not
        # apply to this boundary. Use the same deterministic ranking buckets.
        intent_hint = (func_name + ' ' + (ast.get_docstring(original) or ''))[:4096]
        compatible, incompatible = _module_ranked_concepts(concepts, params, examples, intent_hint=intent_hint)
        mutations = list(islice(_mutations(original), 256))

        def definition(expression):
            candidate = copy.deepcopy(original)
            candidate.body = [ast.Return(value=_parse_ast(expression, "eval").body)]
            return ast.unparse(ast.fix_missing_locations(candidate)) + "\n"

        def concept_definition(source):
            candidate = copy.deepcopy(original)
            candidate.body = safe_python_ast(source).body[0].body
            return ast.unparse(ast.fix_missing_locations(candidate)) + "\n"

        def sources():
            # Reuse a compatible proven pattern before spending mutation attempts.
            for source, ids in _concept_sources(func_name, params, compatible):
                yield concept_definition(source), ids
            for source, ids in _module_mapped_concept_sources(func_name, params, examples, concepts):
                yield concept_definition(source), ids
            yield ast.unparse(original) + "\n", []
            # Bound the initial mutation families so invention retains a budget.
            for mutation in mutations[:16]:
                candidate = copy.deepcopy(original)
                _mutate(candidate, mutation)
                yield ast.unparse(candidate) + "\n", []
            def pairs():
                # Try coordinated operator/constant corrections before unrelated pairs.
                for matching in (True, False):
                    for first, second in combinations(mutations, 2):
                        if first[:3] != second[:3] and (first[3] == second[3]) == matching:
                            yield first, second
            for first, second in islice(pairs(), 16):
                candidate = copy.deepcopy(original)
                if not _mutate(candidate, first) or not _mutate(candidate, second):
                    continue
                yield ast.unparse(candidate) + "\n", []
            for expression in _module_helper_expressions(tree, func_name, params, examples):
                yield definition(expression), []
            if all(type(case['expected']) is list for case in examples):
                for expression in _module_base_expressions(params, examples):
                    yield definition(expression), []
            for source, ids in islice(_concept_sources(func_name, params, compatible, mutations_only=True), 8):
                yield concept_definition(source), ids
            if isinstance(module_resolver, Mapping):
                if len(module_resolver) > 512:
                    raise ValueError("module resolver mapping exceeds synthesis bounds")
                occupied = set(params) | {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
                occupied.update(getattr(tree, "_xaip_imported_helpers", {}))
                for module in sorted(key for key in module_resolver if function_name(key))[:64]:
                    if module in getattr(sys, "stdlib_module_names", frozenset()):
                        continue
                    try:
                        module_tree = _safe_python_ast_local(module_resolver[module].lstrip("\ufeff"), allow_imports=True)
                    except (ValueError, AttributeError):
                        continue
                    for helper in [node for node in module_tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))][:32]:
                        alias = helper.name
                        while alias in occupied:
                            alias += "helper"
                        line = f"from {module} import {helper.name}" + (f" as {alias}" if alias != helper.name else "")
                        try:
                            probe = safe_python_ast(line + "\n", module_resolver=module_resolver)
                        except ValueError:
                            continue
                        for expression in _module_helper_expressions(probe, func_name, params, examples):
                            yield definition(expression), [], [line]
            for source in _imperative_sources(func_name, params, examples):
                yield concept_definition(source), []
            if not all(type(case['expected']) is list for case in examples):
                for expression in _module_base_expressions(params, examples):
                    yield definition(expression), []
            primitives = iter(_tool_expressions(params, examples))
            for expression in islice(primitives, 40):
                yield definition(expression), []
            if search is not None:
                for source, ids in search.candidates():
                    yield concept_definition(source), ids
            for expression in primitives:
                yield definition(expression), []
            for source, ids in _concept_sources(func_name, params, incompatible):
                yield concept_definition(source), ids

        def evaluate(source, ids, guard=None, new_imports=None):
            nonlocal tried, mistakes
            # Local import avoids a module cycle; this is the single byte splice implementation.
            from .file_repair import py_replace_function
            synthesis.charge(units=len(source))
            canonical = ast.unparse(safe_python_ast(source).body[0]) + "\n"
            definition_tree = safe_python_ast(canonical)
            shadowed = {node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
            shadowed.update(node.id for statement in tree.body if not isinstance(statement, ast.FunctionDef)
                            for node in ast.walk(statement)
                            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store))
            if any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                   and node.func.id in _BUILTINS and node.func.id in shadowed
                   for node in ast.walk(definition_tree)):
                return None, None, None
            if canonical in seen:
                counters["candidates_deduplicated"] += 1
                return None, None, None
            seen.add(canonical)
            new_imports = [] if new_imports is None else new_imports
            base = module_source
            if new_imports:
                bom = "\ufeff" if base.startswith("\ufeff") else ""
                base = bom + "\n".join(new_imports) + "\n" + base[len(bom):]
            options = {} if module_resolver is None else {"module_resolver": module_resolver}
            combined = py_replace_function(base.encode("utf-8"), func_name, canonical, **options).decode("utf-8")
            candidate_tree = safe_python_ast(combined[1:] if combined.startswith("\ufeff") else combined,
                                             module_resolver=module_resolver)
            reserve_candidate()
            tried += 1
            if _candidate_counter is not None:
                _candidate_counter[0] += 1
            observations, failures = _candidate_observations(candidate_tree, func_name, tests, synthesis)
            if search is not None:
                search.observe(canonical, ids, observations)
            if not failures:
                for mistake in mistakes:
                    mistake["resolved"] = True
                return {"name": func_name, "params": list(params), "source": canonical,
                        "module_source": combined, "candidates_tried": tried,
                        "examples_verified": len(tests), "concept_ids": list(ids),
                        "mistakes": copy.deepcopy(mistakes), **counters,
                        **(search.diagnostics(canonical) if search is not None else {})}, None, None
            if observations in vectors:
                counters["candidates_deduplicated"] += 1
            else:
                vectors.add(observations)
                if len(mistakes) < 16:
                    mistakes.append(_mistake(observations, failures[0], tests[failures[0]], guard))
            return None, candidate_tree, (observations, failures)

        for entry in sources():
            source, ids = entry[:2]
            new_imports = entry[2] if len(entry) > 2 else []
            if tried >= max_candidates or synthesis.exhausted:
                break
            result, candidate, observed = evaluate(source, ids, new_imports=new_imports)
            if result is not None:
                if new_imports:
                    result["new_imports"] = list(new_imports)
                return result
            if observed is None:
                continue
            observations, failures = observed
            if 1 <= len(failures) <= 2 and len(failures) < len(tests):
                target = next(i for i, node in enumerate(candidate.body)
                              if isinstance(node, ast.FunctionDef) and node.name == func_name)
                for guarded, guards in _guard_candidates(candidate, target, params, examples, failures,
                                                        allow_module_calls=True):
                    if tried >= max_candidates or synthesis.exhausted:
                        break
                    result, _, _ = evaluate(ast.unparse(guarded.body[target]) + "\n", ids, guards[0], new_imports)
                    if result is not None:
                        if new_imports:
                            result["new_imports"] = list(new_imports)
                        result["mistakes"] = [_mistake(observations, index, tests[index], guards[offset], True)
                                              for offset, index in enumerate(failures)]
                        return result
    except (RuntimeError, RecursionError):
        pass
    raise SynthesisError("no valid module function synthesized within budget", mistakes)


def _pipeline_offset(source, line, column):
    """AST columns count UTF-8 bytes, including non-ASCII source comments."""
    lines = io.StringIO(source, newline="").readlines()
    return sum(len(item.encode("utf-8")) for item in lines[:line - 1]) + column


def _pipeline_splice(source, start, end, replacement):
    data = source.encode("utf-8")
    begin = _pipeline_offset(source, *start)
    finish = _pipeline_offset(source, *end)
    return (data[:begin] + replacement.encode("utf-8") + data[finish:]).decode("utf-8")


def _pipeline_node_source(source, node):
    data = source.encode("utf-8")
    return data[_pipeline_offset(source, node.lineno, node.col_offset):
                _pipeline_offset(source, node.end_lineno, node.end_col_offset)].decode("utf-8")


def _pipeline_mutation_source(source, function, mutation):
    """Splice a single AST change while retaining all comment and BOM bytes."""
    bom = "\ufeff" if source.startswith("\ufeff") else ""
    plain = source[len(bom):]
    owner = function
    for field, index in mutation[0]:
        owner = getattr(owner, field)
        if index is not None:
            owner = owner[index]
    changed = copy.deepcopy(function)
    _mutate(changed, mutation)
    replacement_owner = changed
    for field, index in mutation[0]:
        replacement_owner = getattr(replacement_owner, field)
        if index is not None:
            replacement_owner = replacement_owner[index]
    field, index = mutation[1:3]
    before, after = ast.unparse(owner), ast.unparse(replacement_owner)
    changes = []
    operators = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.FloorDiv: "//",
                 ast.Mod: "%", ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">",
                 ast.GtE: ">=", ast.Eq: "==", ast.NotEq: "!=",
                 ast.And: "and", ast.Or: "or"}
    intervals = []
    if field == "op" and isinstance(owner, (ast.BinOp, ast.AugAssign)):
        left = owner.left if isinstance(owner, ast.BinOp) else owner.target
        right = owner.right if isinstance(owner, ast.BinOp) else owner.value
        intervals = [(left, right)]
        original_symbol = operators[type(owner.op)] + ("=" if isinstance(owner, ast.AugAssign) else "")
        symbol = operators[type(replacement_owner.op)] + ("=" if isinstance(owner, ast.AugAssign) else "")
    elif field == "op" and isinstance(owner, ast.BoolOp):
        intervals = list(zip(owner.values, owner.values[1:]))
        original_symbol = operators[type(owner.op)]
        symbol = operators[type(replacement_owner.op)]
    elif field == "ops" and isinstance(owner, ast.Compare):
        parts = [owner.left] + owner.comparators
        intervals = [(parts[index], parts[index + 1])]
        original_symbol = operators[type(owner.ops[index])]
        symbol = operators[type(replacement_owner.ops[index])]
    if intervals:
        normalized = plain.replace("\r\n", "\n").replace("\r", "\n")
        tokens = list(tokenize.generate_tokens(io.StringIO(normalized).readline))
        lines = io.StringIO(plain, newline="").readlines()
        for left, right in intervals:
            begin = (left.end_lineno, left.end_col_offset)
            finish = (right.lineno, right.col_offset)
            for token in tokens:
                if token.type not in (tokenize.OP, tokenize.NAME) or token.string != original_symbol:
                    continue
                start = (token.start[0], len(lines[token.start[0] - 1][:token.start[1]].encode("utf-8")))
                end = (token.end[0], len(lines[token.end[0] - 1][:token.end[1]].encode("utf-8")))
                if begin <= start < end <= finish:
                    changes.append((start, end, symbol))
                    break
        if len(changes) != len(intervals):
            raise ValueError("cannot preserve source span for AST operator")
    elif field == "value" and isinstance(owner, ast.Constant):
        changes = [((owner.lineno, owner.col_offset), (owner.end_lineno, owner.end_col_offset),
                    repr(replacement_owner.value))]
    else:
        original = getattr(owner, field)
        replacement = getattr(replacement_owner, field)
        if index is not None:
            original, replacement = original[index], replacement[index]
        text = _pipeline_node_source(plain, original)
        if isinstance(original, ast.UnaryOp) and isinstance(original.op, ast.Not):
            # Remove only the keyword. The operand's parentheses, whitespace
            # and comments between ``not`` and its operand remain intact.
            changes = [((original.lineno, original.col_offset),
                        (original.lineno, original.col_offset + 3), "")]
        else:
            text = "not (" + text + ")"
            changes = [((original.lineno, original.col_offset),
                        (original.end_lineno, original.end_col_offset), text)]
    for start, end, replacement in sorted(changes, reverse=True):
        plain = _pipeline_splice(plain, start, end, replacement)
    # ``ast.comprehension`` has no source location of its own. Its changed
    # guard is located, and supplies a precise line for the evidence record.
    line = getattr(owner, 'lineno', changes[0][0][0] if changes else function.lineno)
    return bom + plain, {"function": function.name, "line": line,
                         "faulty_expr": before, "repaired_expr": after, "kind": "ast_mutation"}


def _pipeline_replace_defaults(source, function, replacement):
    """Splice changed literal defaults without replacing their header trivia."""
    def signature(arguments):
        arguments = copy.deepcopy(arguments)
        arguments.defaults = []
        arguments.kw_defaults = [None] * len(arguments.kwonlyargs)
        return ast.dump(arguments, include_attributes=False)

    if signature(function.args) != signature(replacement.args):
        raise ValueError("body synthesis cannot change parameter names or argument kinds")
    original = function.args.defaults + function.args.kw_defaults
    repaired = replacement.args.defaults + replacement.args.kw_defaults
    if len(original) != len(repaired):
        raise ValueError("body synthesis cannot change the number of defaults")

    def differences(before, after):
        if ast.dump(before, include_attributes=False) == ast.dump(after, include_attributes=False):
            return []
        if type(before) is not type(after):
            return [(before, after)]
        changes = []
        for field, value in ast.iter_fields(before):
            other = getattr(after, field)
            if isinstance(value, ast.AST):
                if not hasattr(value, 'lineno'):
                    if ast.dump(value) != ast.dump(other):
                        return [(before, after)]
                else:
                    changes.extend(differences(value, other))
            elif isinstance(value, list) and all(isinstance(item, ast.AST) for item in value):
                if len(value) != len(other):
                    return [(before, after)]
                for left, right in zip(value, other):
                    changes.extend(differences(left, right))
            elif value != other:
                return [(before, after)]
        return changes

    changes = []
    for before, after in zip(original, repaired):
        if before is None or after is None:
            if before is not after:
                raise ValueError("body synthesis cannot add or remove keyword defaults")
            continue
        changes.extend(differences(before, after))
    for before, after in sorted(changes, key=lambda pair: (pair[0].lineno, pair[0].col_offset), reverse=True):
        source = _pipeline_splice(source, (before.lineno, before.col_offset),
                                  (before.end_lineno, before.end_col_offset), ast.unparse(after))
    return source


def _pipeline_replace_body(source, name, definition):
    """Apply body/default changes while preserving docstrings and source trivia."""
    bom = "\ufeff" if source.startswith("\ufeff") else ""
    plain = source[len(bom):]
    tree = _parse_ast(plain)
    function = locate_function(tree, name)
    if function is None:
        if '.' in name:
            raise ValueError('method body replacement requires an existing checked method')
        return source + ("" if source.endswith(("\n", "\r")) or not source else "\n") + definition
    body = list(function.body)
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
        body = body[1:]
    replacement = safe_python_ast(definition).body[0]
    new_body = list(replacement.body)
    if new_body and isinstance(new_body[0], ast.Expr) and isinstance(new_body[0].value, ast.Constant) and isinstance(new_body[0].value.value, str):
        new_body = new_body[1:]
    text = ast.unparse(ast.Module(body=new_body, type_ignores=[]))
    newline = "\r\n" if "\r\n" in plain else "\r" if "\r" in plain and "\n" not in plain else "\n"
    if not body:
        # A docstring alone is a valid stub. Insert the new statements after
        # its complete physical line, retaining any trailing comment.
        document = function.body[-1]
        lines = io.StringIO(plain, newline="").readlines()
        column = len(lines[document.end_lineno - 1].rstrip("\r\n").encode("utf-8"))
        prefix = lines[document.lineno - 1].encode('utf-8')[:document.col_offset].decode('utf-8')
        inline = bool(prefix.strip())
        if inline:
            prefix = lines[function.lineno - 1].encode('utf-8')[:function.col_offset].decode('utf-8')
            indent = prefix + ('\t' if '\t' in prefix else '    ')
        else:
            indent = prefix
        text = newline + indent + text.replace("\n", newline + indent)
        location = (document.end_lineno, column)
        repaired = _pipeline_splice(plain, location, location, text)
        if inline:
            # A simple suite cannot be followed by an indented suite. Move the
            # retained docstring onto its own line before adding statements.
            location = (document.lineno, document.col_offset)
            repaired = _pipeline_splice(repaired, location, location, newline + indent)
        return bom + _pipeline_replace_defaults(repaired, function, replacement)
    # Body replacement may discard statement spans containing inline or
    # standalone comments. Retain their exact token text as comment lines in
    # the new body; comments outside the replaced span stay byte-identical.
    comments = []
    lines = io.StringIO(plain, newline="").readlines()
    normalized = plain.replace("\r\n", "\n").replace("\r", "\n")
    begin = (body[0].lineno, body[0].col_offset)
    finish = (body[-1].end_lineno, body[-1].end_col_offset)
    for token in tokenize.generate_tokens(io.StringIO(normalized).readline):
        if token.type != tokenize.COMMENT:
            continue
        start = (token.start[0], len(lines[token.start[0] - 1][:token.start[1]].encode("utf-8")))
        end = (token.end[0], len(lines[token.end[0] - 1][:token.end[1]].encode("utf-8")))
        if begin <= start < end <= finish:
            comments.append(token.string)
    if comments:
        text = "\n".join(comments) + "\n" + text
    text = text.replace("\n", newline + " " * body[0].col_offset)
    repaired = _pipeline_splice(plain, (body[0].lineno, body[0].col_offset),
                                (body[-1].end_lineno, body[-1].end_col_offset), text)
    return bom + _pipeline_replace_defaults(repaired, function, replacement)


def _pipeline_synthesized_source(source, name, result):
    """Apply an independently verified body while keeping original source trivia."""
    if result.get("new_imports"):
        bom = "\ufeff" if source.startswith("\ufeff") else ""
        newline = "\r\n" if "\r\n" in source else "\r" if "\r" in source and "\n" not in source else "\n"
        source = bom + newline.join(result["new_imports"]) + newline + source[len(bom):]
    return _pipeline_replace_body(source, name, result["source"])


def _synthesize_module_method(module_source, name, tests, param_names=None,
                               learned_concepts=None, max_candidates=80, module_resolver=None,
                               _synthesis_budget=None, _candidate_counter=None):
    """Search pure method expressions and re-prove the exact preserved module."""
    if not isinstance(module_source, str) or not callable_target_name(name) or '.' not in name:
        raise ValueError('method synthesis requires a qualified public target')
    _validate_candidate_count(max_candidates, _synthesis_budget)
    validate_function_tests(tests)
    plain = module_source.lstrip('\ufeff')
    tree = safe_python_ast(plain, module_resolver=module_resolver)
    method = locate_function(tree, name)
    if method is None:
        raise ValueError('method synthesis requires one existing checked method')
    class_name = name.split('.')[0]
    spec = _class_components(tree)[class_name]
    params = [arg.arg for arg in method.args.posonlyargs + method.args.args + method.args.kwonlyargs][1:]
    if param_names is not None and param_names != params:
        raise ValueError('params must match the existing method signature excluding self')
    concepts = validate_python_concepts(learned_concepts)
    synthesis = _SynthesisBudget() if _synthesis_budget is None else _synthesis_budget
    counter = [0] if _candidate_counter is None else _candidate_counter
    start, limit = counter[0], counter[0] + max_candidates
    mistakes = []
    try:
        _Budget(synthesis).value(tests)
        observed, failed = _candidate_observations(tree, name, tests, synthesis)
        if not failed:
            return {'name':name, 'params':params, 'source':ast.unparse(method) + '\n',
                    'module_source':module_source, 'candidates_tried':0,
                    'examples_verified':len(tests), 'concept_ids':[], 'mistakes':[],
                    'candidates_deduplicated':0, 'cache_hits':0}
        mistakes = [_mistake(observed, index, tests[index]) for index in failed[:16]]
        # Concept signatures are limited to 16 inputs, including flattened fields.
        # Larger checked methods can still use the ordinary mutation search.
        if concepts and len(params) + len(spec['field_parameters'][method.name]) <= 16:
            flattened = spec['flattened_methods'][method.name]
            fields = spec['field_parameters'][method.name]
            init_budget = _Budget(synthesis)
            namespace = _execution_namespace(tree, init_budget)
            flat_tests = []
            for case in tests:
                init_args, init_kwargs = copy.deepcopy((case.get('init_args', []), case.get('init_kwargs', {})))
                owner = init_budget.call(namespace[class_name], *init_args, **init_kwargs)
                flat_tests.append({'args': [copy.deepcopy(owner.attributes[field]) for field in fields]
                                          + copy.deepcopy(case.get('args', [])),
                                   'kwargs': copy.deepcopy(case.get('kwargs', {})),
                                   'expected': copy.deepcopy(case['expected'])})
            _, flat_params, examples = _module_signature(ast.Module(body=[flattened], type_ignores=[]),
                                                         flattened.name, flat_tests, None)
            compatible, _ = _module_ranked_concepts(concepts, flat_params, examples)
            reverse = {value: key for key, value in fields.items()}
            class RestoreFields(ast.NodeTransformer):
                def visit_Name(self, node):
                    if node.id in reverse:
                        return ast.copy_location(ast.Attribute(value=ast.Name(id='self', ctx=ast.Load()),
                                                                attr=reverse[node.id], ctx=node.ctx), node)
                    return node
            shadowed = {node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
            shadowed.update(node.id for statement in tree.body if not isinstance(statement, ast.FunctionDef)
                            for node in ast.walk(statement) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store))
            shadowed.update(getattr(tree, '_xaip_imported_helpers', {}))
            shadowed.update(getattr(tree, '_xaip_imported_classes', {}))
            for source, ids in _concept_sources(flattened.name, flat_params, compatible):
                if counter[0] >= limit or synthesis.exhausted:
                    break
                replacement = copy.deepcopy(method)
                replacement.body = _parse_ast(source).body[0].body
                candidate_shadowed = shadowed | {
                    argument.arg for argument in replacement.args.posonlyargs + replacement.args.args
                    + replacement.args.kwonlyargs}
                candidate_shadowed.update(node.id for statement in replacement.body for node in ast.walk(statement)
                                          if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store))
                if any((isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                        and node.func.id in _BUILTINS and node.func.id in candidate_shadowed)
                       or (isinstance(node, ast.Name) and node.id in reverse and not isinstance(node.ctx, ast.Load))
                       for statement in replacement.body for node in ast.walk(statement)):
                    continue
                replacement.body = [RestoreFields().visit(node) for node in replacement.body]
                definition = ast.unparse(ast.fix_missing_locations(replacement)) + '\n'
                combined = _pipeline_replace_body(module_source, name, definition)
                candidate = safe_python_ast(combined.lstrip('\ufeff'), module_resolver=module_resolver)
                synthesis.charge(units=len(combined))
                reserve_candidate()
                counter[0] += 1
                _, failures = _candidate_observations(candidate, name, tests, synthesis)
                if not failures:
                    for mistake in mistakes:
                        mistake['resolved'] = True
                    return {'name': name, 'params': params, 'source': definition, 'module_source': combined,
                            'candidates_tried': counter[0] - start, 'examples_verified': len(tests),
                            'concept_ids': ids, 'mistakes': mistakes, 'candidates_deduplicated': 0, 'cache_hits': 0,
                            'function_repairs': [{'function': name, 'line': method.lineno,
                                'faulty_expr': ast.unparse(ast.Module(body=method.body, type_ignores=[])),
                                'repaired_expr': ast.unparse(ast.Module(body=replacement.body, type_ignores=[])),
                                'kind': 'synthesized_body'}]}
        # Existing method bugs retain minimal one-node byte edits, including
        # UTF-8 column accounting and comments. Constructors are never mutated.
        for mutation in islice(_mutations(method), 256):
            if counter[0] >= limit or synthesis.exhausted:
                break
            source, diff = _pipeline_mutation_source(module_source, method, mutation)
            candidate = safe_python_ast(source.lstrip('\ufeff'), module_resolver=module_resolver)
            synthesis.charge(units=len(source))
            reserve_candidate()
            counter[0] += 1
            _, failures = _candidate_observations(candidate, name, tests, synthesis)
            if not failures:
                diff['function'] = name
                for mistake in mistakes:
                    mistake['resolved'] = True
                return {'name':name, 'params':params, 'source':ast.unparse(locate_function(candidate, name)) + '\n',
                        'module_source':source, 'candidates_tried':counter[0] - start,
                        'examples_verified':len(tests), 'concept_ids':[], 'mistakes':mistakes,
                        'function_repairs':[diff], 'candidates_deduplicated':0, 'cache_hits':0}
        if counter[0] >= limit or synthesis.exhausted:
            raise SynthesisError('no valid pure method repair found', mistakes)
        flattened = spec['flattened_methods'][method.name]
        fields = spec['field_parameters'][method.name]
        flat_name = flattened.name
        helpers = _module_pure_helpers(tree, '', getattr(tree, '_xaip_imported_helpers', {}))
        imports = [node for node in tree.body if isinstance(node, ast.ImportFrom)]
        flat_source = ast.unparse(ast.fix_missing_locations(ast.Module(
            body=[*imports, *helpers, *spec['flattened_methods'].values()], type_ignores=[]))) + '\n'
        init_budget = _Budget(synthesis)
        namespace = _execution_namespace(tree, init_budget)
        flat_tests = []
        for case in tests:
            init_args, init_kwargs = copy.deepcopy((case.get('init_args', []), case.get('init_kwargs', {})))
            owner = init_budget.call(namespace[class_name], *init_args, **init_kwargs)
            flat_tests.append({'args':[copy.deepcopy(owner.attributes[field]) for field in fields]
                                      + copy.deepcopy(case.get('args', [])),
                               'kwargs':copy.deepcopy(case.get('kwargs', {})), 'expected':copy.deepcopy(case['expected'])})
        result = synthesize_module_function(flat_source, flat_name, flat_tests,
                    learned_concepts=concepts, max_candidates=limit-counter[0],
                    module_resolver=module_resolver,
                    _synthesis_budget=synthesis, _candidate_counter=counter)
        replacement = copy.deepcopy(method)
        reverse = {value:key for key, value in fields.items()}
        reverse_methods = {value:key for key, value in spec['method_names'].items()}
        class Restore(ast.NodeTransformer):
            def visit_Call(self, node):
                if isinstance(node.func, ast.Name) and node.func.id in reverse_methods:
                    prefix = node.args[:len(fields)]
                    if (len(prefix) != len(fields) or any(not isinstance(arg, ast.Name) or arg.id != field
                            for arg, field in zip(prefix, fields.values()))):
                        raise SynthesisError('synthesized sibling call changes instance fields', mistakes)
                    node = copy.deepcopy(node)
                    node.func = ast.Attribute(value=ast.Name(id='self', ctx=ast.Load()),
                                              attr=reverse_methods[node.func.id], ctx=ast.Load())
                    node.args = node.args[len(fields):]
                return self.generic_visit(node)

            def visit_Name(self, node):
                if node.id in reverse:
                    return ast.copy_location(ast.Attribute(value=ast.Name(id='self',ctx=ast.Load()),
                                                            attr=reverse[node.id],ctx=ast.Load()), node)
                return node
        flat_definition = _parse_ast(result['source']).body[0]
        replacement.body = [Restore().visit(node) for node in flat_definition.body]
        definition = ast.unparse(ast.fix_missing_locations(replacement)) + '\n'
        combined = _pipeline_replace_body(module_source, name, definition)
        candidate = safe_python_ast(combined.lstrip('\ufeff'), module_resolver=module_resolver)
        if not _matches_tests(candidate, name, tests, synthesis):
            raise SynthesisError('preserved pure method synthesis failed verification', mistakes)
        result.update(name=name, params=params, source=definition, module_source=combined,
                      candidates_tried=counter[0]-start,
                      function_repairs=[{'function':name,'line':method.lineno,
                         'faulty_expr':ast.unparse(ast.Module(body=method.body,type_ignores=[])),
                         'repaired_expr':ast.unparse(ast.Module(body=replacement.body,type_ignores=[])),
                         'kind':'synthesized_body'}])
        return result
    except SynthesisError as error:
        error.diagnostics['candidates_tried'] = counter[0] - start
        raise
    except (RuntimeError, RecursionError) as cause:
        error = SynthesisError('pure method synthesis exceeds shared sandbox bounds', mistakes)
        error.diagnostics['candidates_tried'] = counter[0] - start
        raise error from cause


def pure_method_pattern(source, name, tests, module_resolver=None):
    """Expose a proven method as an explicit-field pure function for learning."""
    if not isinstance(source, str) or not callable_target_name(name) or '.' not in name:
        raise ValueError('method pattern requires checked source and qualified target')
    validate_function_tests(tests)
    tree = safe_python_ast(source.lstrip('\ufeff'), module_resolver=module_resolver)
    method = locate_function(tree, name)
    if method is None or not _matches_tests(tree, name, tests):
        raise ValueError('only verified methods may be distilled')
    spec = _class_components(tree)[name.split('.')[0]]
    flattened = copy.deepcopy(spec['flattened_methods'][method.name])
    flattened.name = method.name
    shadowed = {node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
    shadowed.update(getattr(tree, '_xaip_imported_helpers', {}))
    shadowed.update(getattr(tree, '_xaip_imported_classes', {}))
    _strip_module_annotations(flattened, shadowed)
    fields = spec['field_parameters'][method.name]
    graph = ast.Module(body=[flattened], type_ignores=[])
    if flattened.name not in {node.name for node in _module_pure_helpers(graph, '')}:
        raise ValueError('method pattern is not independently pure')
    budget = _Budget()
    namespace = _execution_namespace(tree, budget)
    examples = []
    for case in tests:
        init_args, init_kwargs = copy.deepcopy((case.get('init_args', []), case.get('init_kwargs', {})))
        owner = budget.call(namespace[spec['class'].name], *init_args, **init_kwargs)
        examples.append({'args':[copy.deepcopy(owner.attributes[field]) for field in fields]
                                 + copy.deepcopy(case.get('args', [])),
                         'kwargs':copy.deepcopy(case.get('kwargs', {})), 'expected':copy.deepcopy(case['expected'])})
    standalone = ast.unparse(ast.fix_missing_locations(graph)) + '\n'
    if not py_function_tests(standalone.encode('utf-8'), flattened.name, examples):
        raise ValueError('explicit field pattern failed independent verification')
    return {'source':standalone, 'function':flattened.name, 'tests':examples}


def _owned_class_method_calls(function, classes):
    """Return public calls on constructor expressions and unique local aliases."""
    assignments, counts = {}, {}
    inputs = {arg.arg for arg in function.args.posonlyargs + function.args.args + function.args.kwonlyargs}
    for statement in function.body:
        for node in ast.walk(statement):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                counts[node.id] = counts.get(node.id, 0) + 1
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                assignments[node.targets[0].id] = node.value
    def owner(expression, seen=frozenset()):
        if (isinstance(expression, ast.Call) and isinstance(expression.func, ast.Name)
                and expression.func.id in classes and expression.func.id not in inputs
                and expression.func.id not in counts):
            return expression.func.id
        if (isinstance(expression, ast.Name) and expression.id not in inputs and expression.id not in seen
                and counts.get(expression.id) == 1 and expression.id in assignments):
            return owner(assignments[expression.id], seen | {expression.id})
        return None
    calls = set()
    for node in ast.walk(function):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            class_name = owner(node.func.value)
            if class_name is not None and node.func.attr in classes[class_name]['methods']:
                calls.add((class_name, node.func.attr))
    return calls


def _pipeline_target_pure(tree, name):
    if '.' in name:
        return locate_function(tree, name) is not None
    return name in {node.name for node in _module_pure_helpers(tree, '', getattr(tree, '_xaip_imported_helpers', {}))}


def _pipeline_concept_sources(tree, name, helper, concepts):
    """Instantiate proven helper shapes without inventing helper test outputs."""
    from xaip.python_tools import _type_priority
    fields = {}
    flattened = helper
    if '.' in name:
        spec = _class_components(tree)[name.split('.')[0]]
        flattened = spec['flattened_methods'][helper.name]
        fields = spec['field_parameters'][helper.name]
    try:
        patterns = extract_ast_concepts(ast.unparse(flattened))
        if len(patterns) != 1:
            return
        signature = infer_concept_type_sig(patterns[0])
    except ValueError:
        # Unsupported canonical signatures retain the existing mutation path.
        return
    params = [argument.arg for argument in flattened.args.posonlyargs + flattened.args.args]
    compatible = [concept for concept in concepts
                  if _type_priority(infer_concept_type_sig(concept), signature) < 2]
    compatible.sort(key=lambda concept: (
        _type_priority(infer_concept_type_sig(concept), signature),
        -concept.get('times_used', concept.get('uses', 0)), concept['id']))
    reverse = {value: key for key, value in fields.items()}
    shadowed = {node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
    shadowed.update(node.id for statement in tree.body if not isinstance(statement, ast.FunctionDef)
                    for node in ast.walk(statement) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store))
    shadowed.update(getattr(tree, '_xaip_imported_helpers', {}))
    shadowed.update(getattr(tree, '_xaip_imported_classes', {}))

    class RestoreFields(ast.NodeTransformer):
        def visit_Name(self, node):
            if node.id in reverse:
                return ast.copy_location(ast.Attribute(value=ast.Name(id='self', ctx=ast.Load()),
                                                        attr=reverse[node.id], ctx=node.ctx), node)
            return node

    for source, ids in _concept_sources(flattened.name, params, compatible):
        replacement = copy.deepcopy(helper)
        replacement.body = _parse_ast(source).body[0].body
        candidate_shadowed = shadowed | {
            argument.arg for argument in replacement.args.posonlyargs + replacement.args.args
            + replacement.args.kwonlyargs}
        candidate_shadowed.update(node.id for statement in replacement.body for node in ast.walk(statement)
                                  if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store))
        if any((isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in _BUILTINS and node.func.id in candidate_shadowed)
               or (isinstance(node, ast.Name) and node.id in reverse and not isinstance(node.ctx, ast.Load))
               for statement in replacement.body for node in ast.walk(statement)):
            continue
        replacement.body = [RestoreFields().visit(node) for node in replacement.body]
        yield ast.unparse(ast.fix_missing_locations(replacement)) + '\n', ids


def synthesize_module_pipeline(module_source, func_name, tests, param_names=None,
                               learned_concepts=None, max_candidates=80,
                               module_resolver=None, helper_tests=None,
                               _synthesis_budget=None, _candidate_counter=None):
    """Counterfactually repair a pure helper and, when needed, its caller.

    Every candidate runs in the ordinary 10,000-step/unit sandbox. Sibling
    changes are returned explicitly; this function never changes the resolver
    or files. The containment action must commit both sources atomically.
    """
    if not isinstance(module_source, str) or not callable_target_name(func_name):
        raise ValueError("pipeline requires source text and a public function name")
    _validate_candidate_count(max_candidates, _synthesis_budget)
    validate_function_tests(tests)
    concepts = validate_python_concepts(learned_concepts)
    tree = safe_python_ast(module_source.lstrip("\ufeff"), module_resolver=module_resolver)
    if '.' in func_name:
        original = locate_function(tree, func_name)
        if original is None:
            raise ValueError('pipeline requires an existing checked method')
        probe = copy.deepcopy(original)
        if probe.args.posonlyargs:
            probe.args.posonlyargs.pop(0)
        else:
            probe.args.args.pop(0)
        _, params, examples = _module_signature(ast.Module(body=[probe], type_ignores=[]), probe.name, tests, param_names)
    else:
        original, params, examples = _module_signature(tree, func_name, tests, param_names)
    external = getattr(tree, "_xaip_imported_helpers", {})
    pure = {node.name for node in _module_pure_helpers(tree, "", external)}
    if '.' not in func_name and original.name not in pure and any(isinstance(node, ast.FunctionDef) and node.name == func_name for node in tree.body):
        raise ValueError("pipeline target must be a proven pure function")
    synthesis = _SynthesisBudget() if _synthesis_budget is None else _synthesis_budget
    counter = [0] if _candidate_counter is None else _candidate_counter
    try:
        _Budget(synthesis).value(tests)
    except (RuntimeError, RecursionError) as exc:
        raise ValueError("pipeline examples exceed resource bounds") from exc
    if helper_tests is not None:
        if not isinstance(helper_tests, dict) or len(helper_tests) > 64:
            raise ValueError("helper_tests must be a bounded function mapping")
        for name, cases in helper_tests.items():
            if not callable_target_name(name):
                raise ValueError("invalid helper contract name")
            validate_function_tests(cases)
        try:
            _Budget(synthesis).value(helper_tests)
        except (RuntimeError, RecursionError) as exc:
            raise ValueError("pipeline helper examples exceed resource bounds") from exc
    from xaip.directory_perception import infer_python_tests
    local_tests = infer_python_tests(module_source)
    if helper_tests:
        local_tests.update(copy.deepcopy(helper_tests))
    if isinstance(module_resolver, dict) and '.' not in func_name:
        from .dataflow_repair import synthesize_intermediate
        measured = synthesize_intermediate(module_source, func_name, tests, tree,
            module_resolver, concepts, synthesis, counter, max_candidates, helper_tests)
        if measured is not None:
            return measured
        if counter[0] >= max_candidates or synthesis.exhausted:
            error = SynthesisError('pipeline synthesis candidate or resource budget exhausted')
            error.diagnostics['candidates_tried'] = counter[0]
            raise error
    imported = {local: (module, name) for module, name, local in getattr(tree, "_xaip_imports", [])}
    called = {node.func.id for node in ast.walk(original)
              if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
    candidates = [(None, helper.name, module_source, helper, local_tests.get(helper.name))
                  for helper in _module_pure_helpers(tree, func_name, external)
                  if helper.name in called or helper.name in local_tests]
    classes = _class_components(tree)
    classes.update(getattr(tree, '_xaip_imported_classes', {}))
    method_calls = _owned_class_method_calls(original, classes)
    for class_name, method_name in sorted(method_calls):
        if class_name not in imported:
            qualified = class_name + '.' + method_name
            if qualified != func_name:
                candidates.append((None, qualified, module_source, classes[class_name]['methods'][method_name],
                                   local_tests.get(qualified)))
    for alias, (module, name) in sorted(imported.items()):
        if alias in getattr(tree, '_xaip_imported_classes', {}):
            # Follow reexports to the file that owns the definition. Updates
            # must name that module, never an alias-only facade.
            sibling = tree._xaip_modules[module]['tree']
            while locate_function(sibling, name + '.' + next(iter(classes[alias]['methods']), 'missing')) is None:
                origin = next(((mod, exported) for mod, exported, local in getattr(sibling, '_xaip_imports', [])
                               if local == name), None)
                if origin is None:
                    break
                module, name = origin
                sibling = tree._xaip_modules[module]['tree']
            resolved = module_resolver.get(module) if isinstance(module_resolver, Mapping) else module_resolver(module)
            sibling_tests = infer_python_tests(resolved)
            for method_name, method in sorted(classes[alias]['methods'].items()):
                qualified = name + '.' + method_name
                cases = sibling_tests.get(qualified) or local_tests.get(alias + '.' + method_name)
                if (alias, method_name) in method_calls or cases:
                    candidates.append((module, qualified, resolved, method, cases))
            continue
        if alias not in called and alias not in local_tests:
            # Stub callers can still use a sibling's documented contracts.
            resolved = module_resolver.get(module) if isinstance(module_resolver, Mapping) else module_resolver(module)
            sibling_tests = infer_python_tests(resolved)
            if name not in sibling_tests:
                continue
        else:
            resolved = module_resolver.get(module) if isinstance(module_resolver, Mapping) else module_resolver(module)
            sibling_tests = infer_python_tests(resolved)
        sibling = safe_python_ast(resolved.lstrip("\ufeff"), module_resolver=module_resolver)
        helper = locate_function(sibling, name)
        visited = set()
        while helper is None:
            if (module, name) in visited or len(visited) >= 64:
                raise ValueError('imported helper ownership exceeds module bounds')
            visited.add((module, name))
            origin = next(((mod, exported) for mod, exported, local in getattr(sibling, '_xaip_imports', [])
                           if local == name), None)
            if origin is None:
                raise ValueError('imported helper has no checked owning definition')
            module, name = origin
            resolved = module_resolver.get(module) if isinstance(module_resolver, Mapping) else module_resolver(module)
            sibling = safe_python_ast(resolved.lstrip('\ufeff'), module_resolver=module_resolver)
            helper = locate_function(sibling, name)
            sibling_tests = infer_python_tests(resolved)
        candidates.append((module, name, resolved, helper, sibling_tests.get(name) or local_tests.get(alias)))
    observations, failures = _candidate_observations(tree, func_name, tests, synthesis)
    mistakes = [_mistake(observations, index, tests[index]) for index in failures[:16]]
    failing_helpers = [(module, name, source, helper, cases) for module, name, source, helper, cases in candidates
                       if cases and not _matches_tests(safe_python_ast(source.lstrip("\ufeff"), module_resolver=module_resolver),
                                                       name, cases, synthesis)]
    if not failures and not failing_helpers:
        return {"name": func_name, "params": params, "source": ast.unparse(original) + "\n",
                "module_source": module_source, "module_updates": {}, "function_repairs": [],
                "candidates_tried": 0, "examples_verified": len(tests), "concept_ids": [], "mistakes": []}
    if failing_helpers:
        candidates = failing_helpers

    def helper_repairs(source, name, helper, cases):
        if concepts:
            helper_tree = safe_python_ast(source.lstrip('\ufeff'), module_resolver=module_resolver)
            # The original caller/helper has already failed above. Compare the
            # preserved module AST so docstrings and source trivia cannot turn
            # an unchanged remembered body into another counted candidate.
            seen = {ast.dump(helper_tree, include_attributes=False)}
            for definition, ids in _pipeline_concept_sources(helper_tree, name, helper, concepts):
                if counter[0] >= max_candidates or synthesis.exhausted:
                    return
                repaired_source = _pipeline_replace_body(source, name, definition)
                repaired_tree = safe_python_ast(repaired_source.lstrip('\ufeff'), module_resolver=module_resolver)
                canonical = ast.dump(repaired_tree, include_attributes=False)
                if canonical in seen:
                    continue
                seen.add(canonical)
                synthesis.charge(units=len(repaired_source))
                reserve_candidate()
                counter[0] += 1
                repair = {'function': name, 'line': helper.lineno,
                          'faulty_expr': ast.unparse(ast.Module(body=helper.body, type_ignores=[])),
                          'repaired_expr': ast.unparse(ast.Module(body=locate_function(repaired_tree, name).body,
                                                               type_ignores=[])),
                          'kind': 'synthesized_body', 'concept_ids': list(ids)}
                yield repaired_source, repair, ids
        for mutation in islice(_mutations(helper), 256):
            if counter[0] >= max_candidates or synthesis.exhausted:
                return
            repaired_source, repair = _pipeline_mutation_source(source, helper, mutation)
            repair['function'] = name
            synthesis.charge(units=len(repaired_source))
            reserve_candidate()
            counter[0] += 1
            yield repaired_source, repair, []
        # A stub or a body outside the one-node mutation family still has an
        # independent contract. Its synthesis shares the caller's search budget.
        if not cases or counter[0] >= max_candidates or synthesis.exhausted:
            return
        try:
            result = synthesize_module_function(source, name, cases,
                learned_concepts=concepts, max_candidates=max_candidates - counter[0],
                module_resolver=module_resolver, _synthesis_budget=synthesis,
                _candidate_counter=counter)
        except SynthesisError:
            return
        repaired_source = _pipeline_synthesized_source(source, name, result)
        synthesis.charge(units=len(repaired_source))
        repair = {"function": name, "line": helper.lineno,
                  "faulty_expr": ast.unparse(ast.Module(body=helper.body, type_ignores=[])),
                  "repaired_expr": ast.unparse(safe_python_ast(result["source"]).body[0]),
                  "kind": "synthesized_body"}
        yield repaired_source, repair, result.get("concept_ids", [])

    try:
        for module, name, source, helper, cases in candidates[:64]:
            # A healthy documented helper cannot be changed to hide its caller's bug.
            if cases and (module, name, source, helper, cases) not in failing_helpers:
                continue
            for repaired_source, repair, helper_concepts in helper_repairs(source, name, helper, cases):
                updates = {} if module is None else {module: repaired_source}
                if isinstance(module_resolver, Mapping):
                    resolver = dict(module_resolver, **updates)
                elif updates:
                    resolver = lambda key: updates[key] if key in updates else module_resolver(key)
                else:
                    resolver = module_resolver
                combined = repaired_source if module is None else module_source
                candidate_tree = safe_python_ast(combined.lstrip("\ufeff"), module_resolver=resolver)
                helper_tree = safe_python_ast(repaired_source.lstrip("\ufeff"), module_resolver=resolver)
                if not _pipeline_target_pure(helper_tree, name):
                    continue
                if cases and not _matches_tests(helper_tree, name, cases, synthesis):
                    continue
                repairs = [dict(repair, module=module)]
                concept_ids = list(helper_concepts)
                if not _matches_tests(candidate_tree, func_name, tests, synthesis):
                    if not cases or counter[0] >= max_candidates:
                        continue
                    try:
                        target_result = synthesize_module_function(combined, func_name, tests, param_names,
                            concepts, max_candidates - counter[0], module_resolver=resolver,
                            _synthesis_budget=synthesis, _candidate_counter=counter)
                    except SynthesisError:
                        continue
                    combined = _pipeline_synthesized_source(combined, func_name, target_result)
                    repairs.append({"function": func_name, "module": None, "line": original.lineno,
                                    "faulty_expr": ast.unparse(ast.Module(body=original.body, type_ignores=[])),
                                    "repaired_expr": ast.unparse(safe_python_ast(target_result["source"]).body[0]),
                                    "kind": "synthesized_body"})
                    concept_ids.extend(target_result.get("concept_ids", []))
                    candidate_tree = safe_python_ast(combined.lstrip("\ufeff"), module_resolver=resolver)
                    if not _matches_tests(candidate_tree, func_name, tests, synthesis):
                        continue
                if not _pipeline_target_pure(candidate_tree, func_name):
                    continue
                for mistake in mistakes:
                    mistake["resolved"] = True
                definition = locate_function(candidate_tree, func_name)
                return {"name": func_name, "params": params, "source": ast.unparse(definition) + "\n",
                        "module_source": combined, "module_updates": updates, "function_repairs": repairs,
                        "candidates_tried": counter[0], "examples_verified": len(tests),
                        "concept_ids": sorted(set(concept_ids)), "mistakes": copy.deepcopy(mistakes),
                        "candidates_deduplicated": 0, "cache_hits": 0}
    except (RuntimeError, RecursionError):
        pass
    error = SynthesisError("no valid two-function pipeline synthesized within budget", mistakes)
    error.diagnostics["candidates_tried"] = counter[0]
    raise error

