"""Inert stdlib capabilities: no module objects, callbacks, imports or I/O.

Regex matching returns booleans rather than Match objects. The accepted regex
language has no groups, alternatives, lookaround or backreferences and at most
one repetition; a conservative work bound is charged before native matching.
"""
import math
import re


MATH_FUNCTIONS = frozenset(('sqrt', 'floor', 'ceil', 'trunc', 'fabs', 'gcd', 'lcm',
    'isqrt', 'factorial', 'comb', 'perm', 'log', 'log2', 'log10', 'exp', 'sin',
    'cos', 'tan', 'asin', 'acos', 'atan', 'atan2', 'hypot', 'degrees', 'radians',
    'isclose', 'isfinite', 'isinf', 'isnan', 'copysign', 'fmod', 'remainder', 'pow'))
REGEX_FUNCTIONS = frozenset(('findall', 'split', 'sub', 'fullmatch', 'match', 'search', 'escape'))
MATH_CONSTANTS = {'pi': math.pi, 'e': math.e, 'tau': math.tau}


class PureNamespace:
    __slots__ = ('name',)

    def __init__(self, name):
        self.name = name


class PureCall:
    __slots__ = ('module', 'name')

    def __init__(self, module, name):
        self.module, self.name = module, name


NAMESPACES = {name: PureNamespace(name) for name in ('math', 're')}
CALLS = {(module, name): PureCall(module, name)
         for module, names in (('math', MATH_FUNCTIONS), ('re', REGEX_FUNCTIONS)) for name in names}


def trusted_value(value):
    return (type(value) is PureNamespace and any(value is item for item in NAMESPACES.values())
            or type(value) is PureCall and CALLS.get((value.module, value.name)) is value)


def pure_attribute(owner, name):
    if type(owner) is not PureNamespace or NAMESPACES.get(owner.name) is not owner:
        raise RuntimeError('unsupported stdlib namespace')
    if owner.name == 'math' and name in MATH_CONSTANTS:
        return MATH_CONSTANTS[name]
    if (owner.name, name) not in CALLS:
        raise RuntimeError('unsupported pure stdlib attribute')
    return CALLS[owner.name, name]


def pure_call(budget, target, args, kwargs):
    if not trusted_value(target):
        raise RuntimeError('untrusted stdlib callable')
    if target.module == 'math':
        if any(type(value) not in (int, float, bool) for value in (*args, *kwargs.values())):
            raise TypeError('pure math requires numeric arguments')
        if target.name == 'lcm':
            from .python_sandbox import MAX_BITS
            if kwargs or any(type(value) not in (int, bool) for value in args):
                raise TypeError('lcm requires positional integers')
            maximum, result = (1 << MAX_BITS) - 1, 1
            for value in args:
                value = abs(value)
                budget.tick(max(1, (result.bit_length() + value.bit_length()) // 32))
                if not result or not value:
                    result = 0
                    continue
                reduced = result // math.gcd(result, value)
                if reduced > maximum // value:
                    raise RuntimeError('pure lcm exceeds integer resource bounds')
                result = reduced * value
            return budget.value(result)
        # Native large-integer routines do not participate in AST ticks. Bound
        # their worst case before invocation, including keyword spellings.
        if target.name in ('factorial', 'comb', 'perm'):
            if any(type(value) is not int or not 0 <= value <= 512 for value in (*args, *kwargs.values())):
                raise RuntimeError('pure combinatorics exceeds resource bounds')
            budget.tick(max(args or tuple(kwargs.values()) or (1,)))
        else:
            budget.tick(max(1, sum(max(1, value.bit_length() // 32) if type(value) is int else 1
                                   for value in (*args, *kwargs.values()))))
        return budget.value(getattr(math, target.name)(*args, **kwargs))
    return _regex_call(budget, target.name, args, kwargs)


def _regex_call(budget, name, args, kwargs):
    if name == 'escape':
        bound = budget.arguments(args, kwargs, ('pattern',), 1, {})
        pattern = bound['pattern']
        if type(pattern) is not str:
            raise TypeError('regex requires text')
        if 2 * len(pattern) > 10000:
            raise RuntimeError('regex escape exceeds memory bounds')
        budget.tick(len(pattern) + 1)
        return budget.value(re.escape(pattern))
    names = ('pattern', 'repl', 'string', 'count', 'flags') if name == 'sub' else (
        ('pattern', 'string', 'maxsplit', 'flags') if name == 'split' else ('pattern', 'string', 'flags'))
    required = 3 if name == 'sub' else 2
    bound = budget.arguments(args, kwargs, names, required, {'flags': 0, 'count': 0, 'maxsplit': 0})
    pattern, text, flags = bound['pattern'], bound['string'], bound['flags']
    if type(pattern) is not str or type(text) is not str or not pattern or len(pattern) > 256:
        raise ValueError('regex requires a nonempty bounded text pattern')
    if type(flags) is not int or flags & ~int(re.ASCII | re.IGNORECASE | re.MULTILINE | re.DOTALL):
        raise ValueError('unsupported regex flags')
    # This is the stdlib parser, never an imported module in the guest runtime.
    parsed = re._parser.parse(pattern, flags)
    constants = re._constants
    atomic = {constants.LITERAL, constants.NOT_LITERAL, constants.ANY, constants.CATEGORY, constants.AT}
    repeated = []
    count = 0
    def visit(sequence, nested=False):
        nonlocal count
        for index, (operation, argument) in enumerate(sequence):
            count += 1
            if operation in atomic:
                continue
            if operation is constants.IN:
                if any(op not in {constants.LITERAL, constants.RANGE, constants.CATEGORY, constants.NEGATE}
                       for op, _ in argument):
                    raise ValueError('unsupported regex character class')
                count += len(argument)
            elif operation in (constants.MAX_REPEAT, constants.MIN_REPEAT):
                low, high, child = argument
                if nested or repeated or len(child) != 1 or low > 10000 or high != constants.MAXREPEAT and high > 10000:
                    raise ValueError('regex repetition exceeds safe language')
                repeated.append(index)
                visit(child, True)
            else:
                raise ValueError('unsupported regex construct')
    visit(parsed)
    work = (len(text) + 1) * max(1, count)
    # A failed suffix after repetition can cause an unanchored engine to scan
    # every suffix. Charge that quadratic upper bound before entering re.
    if repeated and repeated[0] < len(parsed) - 1 and name not in ('fullmatch', 'match'):
        work *= len(text) + 1
    budget.tick(work)
    if name == 'sub':
        replacement, limit = bound['repl'], bound['count']
        if type(replacement) is not str or '\\' in replacement or type(limit) is not int or limit < 0:
            raise ValueError('regex replacement must be literal text with a nonnegative count')
        maximum = len(text) + 1 if limit == 0 else min(limit, len(text) + 1)
        if len(text) + maximum * len(replacement) > 10000:
            raise RuntimeError('regex substitution exceeds memory bounds')
        return budget.value(re.sub(pattern, replacement, text, count=limit, flags=flags))
    if name == 'split':
        limit = bound['maxsplit']
        if type(limit) is not int or limit < 0:
            raise ValueError('regex maxsplit must be a nonnegative integer')
        return budget.value(re.split(pattern, text, maxsplit=limit, flags=flags))
    result = getattr(re, name)(pattern, text, flags=flags)
    return budget.value(result if name == 'findall' else result is not None)
