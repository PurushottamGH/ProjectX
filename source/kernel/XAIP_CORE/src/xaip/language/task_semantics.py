"""Pure, finite interpretation of explicit contracts and observed taught tools.

This module consumes observations. It neither reads owner files nor executes Python.
Unconsumed words are errors, including unsupported clauses after a recognized rule.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import io
import json
import keyword
import math
import re
import tokenize


def normalize_task_opening(text):
    """Consume polite/modal request openings, leaving every requested clause."""
    if not isinstance(text, str): return text
    return re.sub(r'^\s*(?:(?:please\s+)|(?:(?:could|would|can|will)\s+you\s+))+(?:please\s+)?', '', text, flags=re.I)


def is_explicit_repair_request(text):
    """Recognize rule-bearing repair headers independently of symbol names."""
    return isinstance(text, str) and bool(re.match(
        r'^\s*(?:please\s+)?(?:explicitly\s+)?(?:repair\b|fix\b|correct\b|change\b|'
        r'preview\s+(?:a\s+)?(?:fix|repair|correction)\b|'
        r'make\s+[A-Za-z]\w*\s+(?:return|remove|compute|append|include|recognize|count|sum|only)\b|'
        r'in\s+(?:"[^"\n]+\.py"|\'[^\'\n]+\.py\'|[^,\n]+\.py),\s*(?:repair\b|[A-Za-z]\w*\s+must\b)|'
        r'[A-Za-z]\w*\s+must\b|if\s+the\s+project\s+repair\s+working\s+set\b|'
        r'in\s+plan\s+mode,\s*(?:show\s+the\s+bounded\s+changes\b|repair\b|fix\b|correct\b|change\b|preview\b)|'
        r'the\s+[A-Za-z]\w*\s+and\s+[A-Za-z]\w*\s+operators\s+were\s+swapped\b)', normalize_task_opening(text), re.I))


class ToolTypeMismatch(ValueError):
    def __init__(self, producer, produced, consumer, required):
        display = lambda tag: {'str': 'string', 'int': 'integer', 'bool': 'boolean'}.get(tag, tag)
        self.details = {'producer': producer + ':' + display(produced),
                        'consumer': consumer + ':' + display(required)}
        super().__init__('type_rejected: ' + self.details['producer'] + ' cannot feed ' + self.details['consumer'])


def _text(text):
    if not isinstance(text, str) or not 1 <= len(text) <= 4096:
        raise ValueError('request must contain 1..4096 characters')
    return text.strip().rstrip('.').strip()


def _literal(text):
    try:
        tree = ast.parse(text.strip(), mode='eval')
        if sum(1 for _ in ast.walk(tree)) > 512:
            raise ValueError('literal exceeds bounded request size')
        class FiniteNames(ast.NodeTransformer):
            def visit_Name(self, node):
                constants = {'true': True, 'false': False, 'none': None}
                return ast.copy_location(ast.Constant(constants[node.id.lower()]), node) if node.id.lower() in constants else node
        tree = FiniteNames().visit(tree)
        value = ast.literal_eval(tree)
        json.dumps(value, allow_nan=False)
    except (ValueError, SyntaxError, TypeError, RecursionError, OverflowError) as error:
        raise ValueError('use a bounded finite literal input') from error
    return value


def _tokens(text):
    offsets = [0]
    for line in text.splitlines(keepends=True): offsets.append(offsets[-1] + len(line))
    ignored = {tokenize.ENDMARKER, tokenize.NEWLINE, tokenize.NL, tokenize.INDENT, tokenize.DEDENT}
    try:
        return [(item.type, item.string, offsets[item.start[0] - 1] + item.start[1],
                 offsets[item.end[0] - 1] + item.end[1])
                for item in tokenize.generate_tokens(io.StringIO(text).readline)
                if item.type not in ignored and item.string.strip()]
    except (tokenize.TokenError, IndentationError, IndexError) as error:
        raise ValueError('use balanced bounded literal syntax') from error


def _closing_token(tokens, start):
    opening = {'(': ')', '[': ']', '{': '}'}
    stack = []
    for index in range(start, len(tokens)):
        value = tokens[index][1]
        if tokens[index][0] != tokenize.OP: continue
        if value in opening: stack.append(opening[value])
        elif value in (')', ']', '}'):
            if not stack or stack.pop() != value: raise ValueError('use balanced bounded literal syntax')
            if not stack: return index
    raise ValueError('use balanced bounded literal syntax')


def _literal_spans(text):
    tokens = _tokens(text); spans = []; index = 0
    while index < len(tokens):
        kind, value, start, end = tokens[index]
        if kind == tokenize.OP and value in ('[', '{'):
            index = _closing_token(tokens, index); end = tokens[index][3]
        elif kind == tokenize.OP and value in ('-', '+') and index + 1 < len(tokens) and tokens[index + 1][0] == tokenize.NUMBER:
            index += 1; end = tokens[index][3]
        elif kind not in (tokenize.STRING, tokenize.NUMBER) and not (kind == tokenize.NAME and value.lower() in ('true', 'false', 'none')):
            index += 1; continue
        spans.append((start, end, text[start:end])); index += 1
    return spans


def _identifier(value):
    return isinstance(value, str) and re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*', value) and not keyword.iskeyword(value)


def _observed_functions(workspace, sources):
    if not isinstance(sources, dict):
        raise ValueError('bounded observed Python sources are required for an explicit repair')
    if len(sources) > 256 or sum(len(s.encode('utf-8')) for s in sources.values() if isinstance(s, str)) > 16 * 1024 * 1024:
        raise ValueError('Python repair working set exceeds 16 MiB')
    result = []
    for path, source in sources.items():
        if path not in workspace.get('files', {}) or not path.endswith('.py') or not isinstance(source, str):
            continue
        digest = hashlib.sha256(source.encode('utf-8')).hexdigest()
        if digest != workspace['files'][path].get('sha256'):
            raise ValueError('observed Python source hash changed')
        try:
            tree = ast.parse(source.lstrip('\ufeff'))
        except (SyntaxError, ValueError, RecursionError):
            continue
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and _identifier(node.name):
                args = node.args
                params = [arg.arg for arg in args.args]
                if (not args.posonlyargs and not args.vararg and not args.kwarg and not args.kwonlyargs
                        and not args.defaults and not node.decorator_list and 1 <= len(params) <= 3
                        and all(_identifier(p) for p in params)):
                    result.append((path, node.name, params, digest))
    return result


def _rule(description, params):
    value = description.strip(' :,.')
    value = re.sub(r'^(?:so\s+(?:it\s+)?|to\s+|must\s+)+', '', value, flags=re.I)
    value = re.sub(r'^(?:return(?:s)?|compute)\s+', '', value, flags=re.I)
    binary = re.fullmatch(r'([a-z][a-z0-9_]*)\s+(plus|minus|times|\+|\-|\*)\s+([a-z][a-z0-9_]*)', value, re.I)
    if binary and len(params) == 2 and {binary[1], binary[3]} <= set(params):
        return {'op': 'binary', 'operator': {'plus': 'add', '+': 'add', 'minus': 'sub', '-': 'sub', 'times': 'mul', '*': 'mul'}[binary[2].lower()],
                'operands': [binary[1], binary[3]]}
    arithmetic = re.fullmatch(r'(?:the\s+)?(sum|difference|product)\s+of\s+([a-z][a-z0-9_]*)\s+and\s+([a-z][a-z0-9_]*)', value, re.I)
    if arithmetic and len(params) == 2 and {arithmetic[2], arithmetic[3]} <= set(params):
        return {'op': 'binary', 'operator': {'sum': 'add', 'difference': 'sub', 'product': 'mul'}[arithmetic[1].lower()],
                'operands': [arithmetic[2], arithmetic[3]]}
    inclusive = re.fullmatch(r'([a-z][a-z0-9_]*)\s*<=\s*([a-z][a-z0-9_]*)\s*<=\s*([a-z][a-z0-9_]*)', value, re.I)
    if inclusive and len(params) == 3 and set(inclusive.groups()) == set(params):
        return {'op': 'inside', 'value': inclusive[2], 'lower': inclusive[1], 'upper': inclusive[3]}
    clamp = re.fullmatch(r'([a-z][a-z0-9_]*) below the lower bound, ([a-z][a-z0-9_]*) above the upper bound, otherwise ([a-z][a-z0-9_]*)', value, re.I)
    if len(params) == 3 and clamp and set(clamp.groups()) == set(params):
        return {'op': 'clamp', 'value': clamp[3], 'lower': clamp[1], 'upper': clamp[2]}
    append = re.fullmatch(r'append ([a-z][a-z0-9_]*) after ([a-z][a-z0-9_]*)', value, re.I)
    if append and len(params) == 2 and {append[1], append[2]} <= set(params):
        return {'op': 'append', 'text': append[2], 'tail': append[1]}
    if len(params) == 1:
        p = params[0]
        if re.fullmatch(r'remove leading and trailing whitespace, leaving internal whitespace untouched', value, re.I):
            return {'op': 'strip', 'value': p}
        if re.fullmatch(r'only a zero-length string returns true', value, re.I):
            return {'op': 'empty', 'value': p}
        if re.fullmatch(r'the first element, with none for an empty list', value, re.I):
            return {'op': 'first', 'value': p, 'empty': None}
        if re.fullmatch(r'sum every number, using zero for an empty list', value, re.I):
            return {'op': 'sum', 'value': p, 'empty': 0}
        threshold = re.fullmatch(r'count only numbers (strictly greater than|greater than or equal to|less than|less than or equal to) (zero|-?\d+)', value, re.I)
        if threshold:
            return {'op': 'count_compare', 'value': p, 'operator': {'strictly greater than': 'gt', 'greater than or equal to': 'ge', 'less than': 'lt', 'less than or equal to': 'le'}[threshold[1].lower()],
                    'threshold': 0 if threshold[2].lower() == 'zero' else int(threshold[2])}
        divisible = re.fullmatch(r'recognize divisibility by (two|[1-9]\d*), including negative integers', value, re.I)
        if divisible:
            divisor = 2 if divisible[1].lower() == 'two' else int(divisible[1])
            if divisor <= 2**31 - 1: return {'op': 'divisible', 'value': p, 'divisor': divisor}
    if len(params) == 2 and re.fullmatch(r'it returns true only when both boolean arguments are true|true only when both boolean arguments are true', value, re.I):
        return {'op': 'both', 'values': list(params)}
    if params in (['x', 'lo', 'hi'], ['value', 'lower', 'upper']) and re.fullmatch(r'include both endpoints', value, re.I):
        return {'op': 'inside', 'value': params[0], 'lower': params[1], 'upper': params[2]}
    if 1 <= len(value) <= 256:
        try:
            tree = ast.parse(value, mode='eval')
            nodes = list(ast.walk(tree))
            allowed = (ast.Expression, ast.Name, ast.Load, ast.Constant, ast.BinOp,
                       ast.Add, ast.Sub, ast.Mult, ast.UnaryOp, ast.UAdd, ast.USub)
            if (len(nodes) <= 128 and all(type(node) in allowed for node in nodes)
                    and all(node.id in params for node in nodes if isinstance(node, ast.Name))
                    and all(type(node.value) in (int, float) and math.isfinite(node.value)
                            and abs(node.value) <= 2**63 - 1 for node in nodes if isinstance(node, ast.Constant))):
                normalized = ast.unparse(tree.body)
                if len(normalized) <= 256: return {'op': 'expression', 'expression': normalized}
        except (SyntaxError, ValueError, TypeError, RecursionError, OverflowError):
            pass
    raise ValueError('Unsupported explicit repair rule or material clause: ' + description)


def _check_clauses(value):
    tokens = _tokens(value); clauses = []; start = 0; index = 0; separator = None
    while index < len(tokens):
        kind, text, left, right = tokens[index]
        if kind == tokenize.OP and text in ('(', '[', '{'):
            index = _closing_token(tokens, index)
        elif (kind == tokenize.NAME and text.lower() == 'and') or (kind == tokenize.OP and text in (',', ';')):
            clause = value[start:left].strip()
            if clause: clauses.append(clause)
            elif not (text.lower() == 'and' and separator == ','):
                raise ValueError('repair check separator lacks a complete case')
            start = right
            separator = text.lower()
        index += 1
    if value[start:].strip(): clauses.append(value[start:].strip())
    elif separator == 'and': raise ValueError('repair check separator lacks a complete case')
    if not 1 <= len(clauses) <= 16: raise ValueError('repair checks require one to sixteen finite cases')
    return clauses


def _call_checks(value, symbol, params):
    clauses = _check_clauses(value)
    cases = []
    for clause in clauses:
        tokens = _tokens(clause)
        if len(tokens) < 5 or tokens[0][1] != symbol or tokens[1][1] != '(':
            raise ValueError('repair check must name the exact observed function')
        closing = _closing_token(tokens, 1)
        if closing + 1 >= len(tokens) or tokens[closing + 1][1].lower() not in ('=', '==', 'return', 'returns'):
            raise ValueError('repair check requires one literal expected value')
        args = _literal('[' + clause[tokens[1][3]:tokens[closing][2]] + ']')
        if len(args) != len(params): raise ValueError('repair check arity differs from observed function')
        expected = _literal(clause[tokens[closing + 1][3]:])
        cases.append({'args': args, 'expected': expected})
    return cases


def _preview_checks(description, symbol, params):
    """Literal examples constrain a proposal only, never a general repair rule."""
    value = re.sub(r'^(?:with|check|test|verify)\s+', '', description.strip(' .;'), flags=re.I)
    if re.match(re.escape(symbol) + r'\s*\(', value):
        cases = _call_checks(value, symbol, params)
    else:
        cases = []
        for clause in _check_clauses(value):
            tokens = _tokens(clause)
            arrows = [item for item in tokens if item[0] == tokenize.OP and item[1] == '->']
            if len(arrows) != 1: raise ValueError('Each preview example needs one literal input -> output pair.')
            arrow = arrows[0]
            inputs = _literal(clause[:arrow[2]])
            if len(params) == 1: args = [inputs]
            elif isinstance(inputs, (list, tuple)) and len(inputs) == len(params): args = list(inputs)
            else: raise ValueError('Preview example arity differs from the observed function.')
            cases.append({'args': args, 'expected': _literal(clause[arrow[3]:])})
    distinct = {}
    try:
        for case in cases:
            key = json.dumps(case['args'], sort_keys=True, allow_nan=False)
            expected = json.dumps(case['expected'], sort_keys=True, allow_nan=False)
            if key in distinct and distinct[key][0] != expected:
                raise ValueError('Preview examples give conflicting outputs for the same input.')
            distinct.setdefault(key, (expected, case))
    except TypeError as error:
        raise ValueError('Preview examples need finite JSON values with unambiguous keys.') from error
    if len(distinct) < 2: raise ValueError('A checks-only preview needs at least two distinct literal input/output cases.')
    return [value[1] for value in distinct.values()]


def _checks(description, symbol, params, rule):
    if not description:
        return []
    value = re.sub(r'^(?:check|test|verify)\s+', '', description.strip(' .;'), flags=re.I)
    if re.match(re.escape(symbol) + r'\s*\(', value): return _call_checks(value, symbol, params)
    arithmetic = re.fullmatch(r'(-?\d+) (plus|minus|times) (-?\d+) as (-?\d+) and (-?\d+) \2 (-?\d+) as (-?\d+)', value, re.I)
    if arithmetic and rule['op'] == 'binary':
        return [{'args': [int(arithmetic[1]), int(arithmetic[3])], 'expected': int(arithmetic[4])},
                {'args': [int(arithmetic[5]), int(arithmetic[6])], 'expected': int(arithmetic[7])}]
    bounded = re.fullmatch(r'(-?\d+(?:,-?\d+)*) with bounds (-?\d+) and (-?\d+)', value, re.I)
    if bounded and rule['op'] == 'clamp' and [rule['value'], rule['lower'], rule['upper']] == params:
        lo, hi = int(bounded[2]), int(bounded[3])
        return [{'args': [int(v), lo, hi], 'expected': max(lo, min(hi, int(v)))} for v in bounded[1].split(',')]
    assignments = re.fullmatch(re.escape(params[0]) + r'=(-?\d+(?:,-?\d+)*) with ' + re.escape(params[1]) + r'=(-?\d+),' + re.escape(params[2]) + r'=(-?\d+)', value, re.I) if len(params) == 3 else None
    if assignments and rule['op'] == 'inside' and [rule['value'], rule['lower'], rule['upper']] == params:
        lo, hi = int(assignments[2]), int(assignments[3])
        return [{'args': [int(v), lo, hi], 'expected': lo <= int(v) <= hi} for v in assignments[1].split(',')]
    raise ValueError('Unsupported explicit repair check or material clause: ' + description)


def _repair_path(value, workspace):
    name = _literal(value) if value.startswith(('"', "'")) else value
    if not isinstance(name, str) or not name: raise ValueError('Select an exact observed repair exclusion path.')
    name = name.replace('\\', '/')
    available = set(workspace.get('files', {})) | set(workspace.get('directories', []))
    if name in available: return name
    matches = [path for path in available if path.casefold() == name.casefold()
               or path.rsplit('/', 1)[-1].casefold() == name.casefold()]
    if len(matches) != 1: raise ValueError('Select one exact observed path for each repair exclusion.')
    return matches[0]


def _repair_exclusions(request, workspace, excluded_paths, preserved_paths=()):
    """Consume complete read exclusions and distinct writer protections."""
    if not isinstance(excluded_paths, (list, tuple)) or not isinstance(preserved_paths, (list, tuple)):
        raise ValueError('Repair exclusions must be a list or tuple of exact observed paths.')
    excluded = []; preserved = []
    for path in list(excluded_paths) + list(preserved_paths):
        if not isinstance(path, str) or not path: raise ValueError('Select an exact observed repair exclusion path.')
    excluded.extend(_repair_path(json.dumps(path), workspace) for path in excluded_paths)
    preserved.extend(_repair_path(json.dumps(path), workspace) for path in preserved_paths)
    from xaip.instructions import _outside_quotes
    prefix = r'(?:preserve|keep|retain|exclude|excluding|do\s+not\s+(?:modify|change|repair|rename|read|ingest))\s+'
    start = 0; clauses = []
    for separator in re.finditer(r'[.;]\s+|,\s*(?:but\s+)?(?=' + prefix + r')|\s+and\s+(?=' + prefix + r')', request, re.I):
        if _outside_quotes(request, separator.start()):
            clauses.append(request[start:separator.start()]); start = separator.end()
    clauses.append(request[start:])
    remaining = []; protect_other = False; preserve_filename = False
    operand = r'(?:"[^"\n]+"|\'[^\'\n]+\'|[A-Za-z0-9_./\\-]+)'
    for clause in clauses:
        match = re.match(r'^' + prefix, clause.strip(), re.I)
        if match is None:
            remaining.append(clause); continue
        value = clause.strip()[match.end():]
        if re.fullmatch(r'(?:the\s+)?(?:file|filename)', value, re.I) and re.match(r'(?:keep|preserve|retain|do\s+not\s+rename)\b', clause.strip(), re.I):
            preserve_filename = True; continue
        if re.fullmatch(r'(?:the\s+)?other\s+files', value, re.I) and re.match(r'(?:keep|preserve|retain)\b', clause.strip(), re.I):
            protect_other = True; continue
        value = re.sub(r'\s+(?:byte\s+for\s+byte|unchanged|intact)$', '', value, flags=re.I)
        first = re.match(operand, value)
        if first is None: raise ValueError('State complete literal paths for the repair preservation clause.')
        values = [first[0]]; residue = value[first.end():]
        while residue:
            following = re.match(r'(?:\s*,\s*(?:and\s+)?|\s+and\s+)(' + operand + r')', residue, re.I)
            if following is None: raise ValueError('Unsupported material in the repair preservation clause.')
            values.append(following[1]); residue = residue[following.end():]
        target = excluded if re.match(r'(?:exclude|excluding|do\s+not\s+(?:read|ingest))\b', clause.strip(), re.I) else preserved
        target.extend(_repair_path(value, workspace) for value in values)
    return '; '.join(remaining), list(dict.fromkeys(excluded)), list(dict.fromkeys(preserved)), protect_other, preserve_filename


def _repair_parts(description, symbol):
    """Split a complete explicit definition from independent literal checks."""
    from xaip.instructions import _outside_quotes
    description = description.strip(' :;.?')
    description = re.sub(r'^(?:its\s+definition\s+is|using\s+this\s+literal\s+rule\s*:|it\s+must)\s*', '', description, flags=re.I)
    description = re.sub(r'[.;]\s*repair it and (?=(?:check|test|verify)\b)', '; ', description, flags=re.I)
    separator = r'[.;?]\s*(?=(?:check|test|verify|the\s+independent\s+checks\s+are)\b|' + re.escape(symbol) + r'\s*\()|,\s*and\s+(?=independently\s+test\b)'
    match = next((m for m in re.finditer(separator, description, re.I) if _outside_quotes(description, m.start())), None)
    if match is None: return description, ''
    rule = description[:match.start()]
    checks = description[match.end():]
    checks = re.sub(r'^(?:the\s+independent\s+checks\s+are|independently\s+test)\s+', 'Check ', checks, flags=re.I)
    checks = re.sub(r'\s+(?:must\s+pass|are\s+the\s+required\s+checks)$', '', checks, flags=re.I)
    return rule, checks


def _taught_repair_rule(symbol, params, records):
    """Alpha-map one exact verified closed definition; its name is no rule."""
    if not isinstance(records, (list, tuple)): raise ValueError('Observed taught TOOL records are required.')
    from xaip import python_tools
    choices = []
    for record in records:
        content = record.get('content', {}) if isinstance(record, dict) else {}
        if not isinstance(content, dict): raise ValueError('Invalid observed taught repair TOOL record.')
        if content.get('name') != symbol: continue
        if not python_tools.valid_tool_record(record, symbol) or 'type_sig' not in content:
            raise ValueError('Invalid observed taught repair TOOL record.')
        tree = ast.parse(content['source'])
        function = tree.body[0] if len(tree.body) == 1 else None
        if (not isinstance(function, ast.FunctionDef) or function.name != symbol
                or len(params) != 2 or len(content['params']) != 2
                or [argument.arg for argument in function.args.args] != content['params']
                or function.args.posonlyargs or function.args.kwonlyargs or function.args.defaults
                or function.args.vararg or function.args.kwarg or function.decorator_list
                or len(function.body) != 1 or not isinstance(function.body[0], ast.Return)):
            raise ValueError('The exact taught repair definition needs one supported closed binary return.')
        expression = function.body[0].value
        operations = {ast.Add: 'add', ast.Sub: 'sub', ast.Mult: 'mul'}
        if (not isinstance(expression, ast.BinOp) or type(expression.op) not in operations
                or not isinstance(expression.left, ast.Name) or not isinstance(expression.right, ast.Name)
                or expression.left.id not in content['params'] or expression.right.id not in content['params']):
            raise ValueError('The exact taught repair definition has no supported closed binary rule.')
        mapping = dict(zip(content['params'], params))
        rule = {'op': 'binary', 'operator': operations[type(expression.op)],
                'operands': [mapping[expression.left.id], mapping[expression.right.id]]}
        dependency = {'id': record['id'], 'name': symbol, 'version': record['version'],
                      'source_sha256': hashlib.sha256(content['source'].encode('utf-8')).hexdigest(),
                      'type_sig': copy.deepcopy(content['type_sig'])}
        choice = (rule, dependency)
        if choice not in choices: choices.append(choice)
    if len(choices) != 1: raise ValueError('Select one exact supported taught repair behavior; its identity is missing or ambiguous.')
    return choices[0]


def compile_repair(text, workspace, *, sources=None, excluded_paths=(), preserved_paths=(), taught_tools=()):
    """Return a grounded repair action, None outside this domain, or ValueError.

    Bare identifiers carry no behavioral specification. Generic project repair is
    delegated to the legacy facade; explicit rules always require observed source.
    """
    request = normalize_task_opening(_text(text))
    forced_preview = False
    plan = re.match(r'^in\s+plan\s+mode,\s*', request, re.I)
    if plan:
        request = request[plan.end():]
        if not is_explicit_repair_request(request):
            raise ValueError('A repair plan needs explicit bounded function definitions or exact verified taught behavior.')
        forced_preview = True
    from xaip.instructions import _outside_quotes
    global_footer = re.search(r'(?:,?\s+without\s+writing\s+it|[;,]\s*do\s+not\s+change\s+any\s+files)$', request, re.I)
    if global_footer and _outside_quotes(request, global_footer.start()):
        forced_preview = True; request = request[:global_footer.start()]
    from xaip.language.workspace_programs import compile_repair_program
    program = compile_repair_program(request, workspace, sources=sources, excluded_paths=excluded_paths,
                                     preserved_paths=preserved_paths, taught_tools=taught_tools)
    if program is not None:
        program.update(request=text, span=[0, len(text)])
        if forced_preview: program['preview_only'] = True
        return program
    request = re.sub(r'^explicitly\s+(?=(?:repair|fix)\b)', '', request, flags=re.I)
    preview = re.match(r'^preview\s+(?:a\s+)?(?:fix|repair|correction)\s+(?:for\s+)?', request, re.I)
    preview_only = bool(preview) or forced_preview
    if preview: request = 'Repair ' + request[preview.end():]
    from xaip.instructions import _outside_quotes
    footer = re.search(r'(?:,?\s+without\s+writing\s+it|[;,]\s*do\s+not\s+change\s+any\s+files)$', request, re.I)
    if footer and _outside_quotes(request, footer.start()):
        preview_only = True; request = request[:footer.start()]
    if re.fullmatch(r'(?:repair|fix) (?:this|the|a|selected)?\s*(?:project|program|directory|folder)', request, re.I):
        return None
    if not re.search(r'\b(?:repair|fix|correct|make|change|must)\b', request, re.I):
        return None
    request, exclusions, preserved, protect_other, preserve_filename = _repair_exclusions(request, workspace, excluded_paths, preserved_paths)
    functions = [item for item in _observed_functions(workspace, sources)
                 if not any(item[0] == path or item[0].startswith(path.rstrip('/') + '/') for path in exclusions + preserved)]
    selected = []
    for item in functions:
        path, symbol, params, digest = item
        escaped = re.escape(symbol)
        signature = escaped + r'\b(?:\s*\((?P<declared>[^()\n]*)\))?'
        escaped_path = '(?:' + '|'.join(re.escape(token) for token in (path, '"' + path + '"', "'" + path + "'")) + ')'
        prefixes = [r'(?:repair|fix|correct|make|change)\s+(?:the\s+function\s+)?' + signature + r'(?:\s+in\s+' + escaped_path + r'(?=\s|[?:,;.]|$)|(?!\s+in\b))\s*[.?]?\s*',
                    r'(?:repair|fix)\s+' + escaped_path + r'(?:\s+so\s+|\s*(?:explicitly\s*)?[:.;]\s*(?:define\s+)?)' + signature + r'\s+(?:as\s+)?',
                    r'in\s+' + escaped_path + r',\s*(?:repair\s+)?' + signature + r'\s+', escaped + r'\s+must\s+']
        for prefix in prefixes:
            match = re.match(prefix, request, re.I)
            if match:
                declared = match.groupdict().get('declared')
                if declared is not None and [p.strip() for p in declared.split(',')] != params:
                    raise ValueError('Declared repair parameters differ from the exact observed function signature.')
                selected.append((item, request[match.end():])); break
    if not selected:
        raise ValueError('Select one exact Python symbol and its explicit bounded behavior; unsupported request header.')
    if len(selected) != 1:
        raise ValueError('Select the exact path; the observed Python symbol is ambiguous.')
    (path, symbol, params, digest), description = selected[0]
    rule_description, check_description = _repair_parts(description, symbol)
    dependencies = []
    if preview_only and re.match(r'^(?:with\b|(?:[.;]\s*)?(?:check|test|verify)\b)', rule_description, re.I):
        rule = None; checks = _preview_checks(rule_description, symbol, params)
    else:
        if rule_description.strip(' :;,.'):
            rule = _rule(rule_description, params)
        else:
            try:
                rule, dependency = _taught_repair_rule(symbol, params, taught_tools)
            except ValueError:
                from xaip.language.workspace_programs import _verified_rule
                rule, dependency = _verified_rule(symbol, params, taught_tools)
            dependencies.append(dependency)
        checks = _checks(check_description, symbol, params, rule)
    contract = {'path': path, 'symbol': symbol, 'params': params, 'rule': rule,
                'checks': checks, 'source_sha256': digest}
    action = {'kind': 'repair', 'directory': path.rsplit('/', 1)[0] if '/' in path else '',
              'paths': [path], 'contracts': [contract], 'exclusions': exclusions,
              'request': text, 'span': [0, len(text)]}
    if protect_other: preserved.extend(p for p in workspace.get('files', {}) if p != path)
    if preserved: action['preserve_paths'] = list(dict.fromkeys(preserved))
    if preserve_filename: action['preserve_filename'] = True
    if dependencies: action['taught_dependencies'] = dependencies
    if preview_only: action['preview_only'] = True
    return action


_ALIASES = {'inc': ('increment', 'add one'), 'double': ('double',), 'square': ('square', 'squaring'),
            'absolute': ('absolute value', 'absolute'), 'negate': ('negate',), 'trim': ('trim', 'trimming', 'trimmed'),
            'upper': ('uppercase', 'upper'), 'length': ('length',), 'reverse': ('reverse',),
            'map_double': ('double each element', 'double every element', 'double the list'),
            'sum': ('sum', 'total its elements'), 'count': ('count',)}


def _tag(value):
    if type(value) is bool: return 'bool'
    if type(value) is int: return 'int'
    if type(value) is float and math.isfinite(value): return 'float'
    if isinstance(value, str): return 'str'
    if isinstance(value, list): return 'list'
    raise ValueError('use a supported finite scalar, string, or list input')


def _compatible(observed, expected):
    return observed == expected or expected == 'any' or expected == 'number' and observed in ('int', 'float', 'number') or expected == 'container' and observed in ('list', 'dict', 'container')


def _ordered_tools(masked, matches, names):
    prefix = masked[:matches[0].start()]
    tails = [masked[item.end():matches[index + 1].start()] if index + 1 < len(matches)
             else masked[item.end():] for index, item in enumerate(matches)]
    leading = re.match(r'^\s*(before|after)\b', prefix, re.I)
    if re.search(r'\btwice\b', prefix, re.I): raise ValueError('State which TOOL should be repeated.')
    if re.search(r'\b(?:before|after|twice)\b', prefix, re.I) and not leading:
        raise ValueError('State an unambiguous ordered TOOL chain.')
    if leading and (len(names) < 2 or len(re.findall(r'\b(?:before|after)\b', prefix, re.I)) != 1):
        raise ValueError('State which TOOL the relative order refers to.')
    order = list(range(len(names))); swaps = []; relative = set(); repeat = []
    for index, tail in enumerate(tails):
        relations = re.findall(r'\b(before|after)\b', tail, re.I)
        if relations:
            if index + 1 == len(names) or len(relations) != 1 or leading or index - 1 in relative:
                raise ValueError('State an unambiguous ordered TOOL chain.')
            relative.add(index)
            if relations[0].lower() == 'after': swaps.append(index)
        repetitions = list(re.finditer(r'\btwice\b', tail, re.I))
        if len(repetitions) > 1 or repetitions and re.sub(r'\btool\b|\s', '', tail[:repetitions[0].start()], flags=re.I):
            raise ValueError('State which TOOL should be repeated.')
        repeat.append(2 if repetitions else 1)
    for index in swaps: order[index], order[index + 1] = order[index + 1], order[index]
    if leading and leading[1].lower() == 'before': order = order[1:] + order[:1]
    return [names[index] for index in order for _ in range(repeat[index])]


def compile_tool_request(text, records):
    """Compile a unary chain using only supplied observed verified TOOL records."""
    request = _text(text)
    from xaip.language.workspace_programs import compile_tool_program
    program = compile_tool_program(text, records)
    if program is not None: return program
    if re.match(r'^(?:repair|fix|correct|change|move|organize|inspect|ingest|query|show|list|read|find|analyze|analyse)\b', request, re.I):
        return None
    explicit_tool = re.match(r'^(?:use|using|apply)\b', request, re.I) and isinstance(records, (list, tuple)) and any(
        isinstance(record, dict) and isinstance(record.get('content', {}).get('name'), str)
        and re.search(r'\b' + re.escape(record['content']['name']) + r'\b', request, re.I) for record in records)
    if re.search(r'\b(?:files?|csv|rows?|columns?|workspace|directory|folder|claims?|policy|sources?)\b', request, re.I) and not explicit_tool and not re.search(r'\b(?:taught|verified)\s+tools?\b', request, re.I):
        return None
    if re.search(r'\b(?:return|report|take)\s+(?:the\s+)?(?:input|original\s+(?:value|input))\b', request, re.I):
        raise ValueError('Unsupported or ambiguous TOOL output clause; select the resulting value explicitly.')
    if not isinstance(records, (list, tuple)):
        raise ValueError('observed taught TOOL records are required')
    from xaip import python_tools
    table = {}
    for record in records:
        name = record.get('content', {}).get('name') if isinstance(record, dict) else None
        if not python_tools.valid_tool_record(record, name) or 'type_sig' not in record['content']:
            raise ValueError('invalid observed taught TOOL record')
        if name in table:
            raise ValueError('ambiguous observed TOOL identity')
        table[name] = record
    literals = _literal_spans(request)
    masked = request
    for item in reversed(literals):
        masked = masked[:item[0]] + ' ' * (item[1] - item[0]) + masked[item[1]:]
    masked = re.sub(r'\b(?:that\s+(?:count|length)|the\s+count)\b', lambda m: ' ' * len(m[0]), masked, flags=re.I)
    aliases = {}
    for name in set(table) | set(_ALIASES):
        extra = {'trim': ('clean the surrounding whitespace',),
                 'length': ('count its characters including the internal space',)}.get(name, ())
        for alias in set((name,) + _ALIASES.get(name, ()) + extra):
            aliases.setdefault(alias, set()).add(name)
    pattern = r'\b(?:' + '|'.join(re.escape(a) for a in sorted(aliases, key=lambda a: (-len(a), a))) + r')\b' if aliases else r'(?!)'
    matches = list(re.finditer(pattern, masked, re.I))
    if not matches:
        if re.search(r'\btools?\b', masked, re.I) and re.search(r'\bimprov(?:e|ement)\b', masked, re.I):
            raise ValueError('Which input and output rule should define improvement?')
        if re.search(r'\b(?:tools?|increment|double|square|trim|uppercase|negate|absolute)\b', masked, re.I):
            raise ValueError('Provide an exact taught TOOL, input, and output rule.')
        return None
    if len(literals) > 1:
        raise ValueError('Select one exact input for the typed unary TOOL chain.')
    input_value = _literal(literals[0][2]) if literals else None
    names = []
    residue = masked
    for item in reversed(matches):
        residue = residue[:item.start()] + ' ' * (item.end() - item.start()) + residue[item.end():]
    for item in matches:
        choices = aliases[item[0].lower()]
        if len(choices) != 1:
            raise ValueError('ambiguous taught TOOL phrase')
        name = next(iter(choices))
        if name not in table:
            raise ValueError('requested TOOL has not been taught: ' + name)
        names.append(name)
    # Longer list-map phrases take precedence; scalar doubling a list is not inferred.
    if input_value is not None and isinstance(input_value, list) and names[0] == 'double':
        raise ValueError('State whether to double each element using a taught list tool.')
    names = _ordered_tools(masked, matches, names)
    filler = r'\b(?:use|using|feed|the|taught|verified|tools?|then|and|its|result|for|input|take|value|it|what|remains|measure|after|before|word|directly|to|numeric|string|of|list|each|every|element|elements|that|apply|twice|starting|with|in|order|return|report|from|a|an)\b'
    if re.sub(filler + r'|[\s,.;]', '', residue, flags=re.I):
        raise ValueError('Unsupported material clause in taught TOOL request: ' + text)
    if not 1 <= len(names) <= 4:
        raise ValueError('typed TOOL chain exceeds depth four')
    tag = _tag(input_value) if literals else None
    chain = []
    for name in names:
        record = table[name]; content = record['content']; signature = content['type_sig']
        if signature['arity'] != 1:
            raise ValueError('typed unary chain cannot supply a multiargument TOOL')
        if tag is not None and not _compatible(tag, signature['inputs'][0]):
            raise ToolTypeMismatch(chain[-1]['name'] if chain else 'input', tag, name, signature['inputs'][0])
        tag = signature['output']
        chain.append({'id': record['id'], 'name': name, 'version': record['version'],
                      'source_sha256': hashlib.sha256(content['source'].encode()).hexdigest(),
                      'type_sig': copy.deepcopy(signature)})
    if not literals:
        raise ValueError('Select the exact bounded input for this taught TOOL chain.')
    return {'kind': 'tool_chain', 'args': [input_value], 'chain': chain,
            'request': text, 'span': [0, len(text)]}
