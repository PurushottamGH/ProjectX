"""Bounded data programs from explicit clauses and observed TOOL definitions.

No file reads, guest execution, teaching, or environment access happens here.
Names resolve identities only: closed behavior comes from definitions, never labels.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import re


def _tool_table(records):
    from xaip import python_tools
    if not isinstance(records, (list, tuple)): raise ValueError('Observed taught TOOL records are required.')
    table = {}
    for record in records:
        content = record.get('content', {}) if isinstance(record, dict) else {}
        name = content.get('name') if isinstance(content, dict) else None
        if not python_tools.valid_tool_record(record, name) or 'type_sig' not in content:
            raise ValueError('Invalid observed taught TOOL record.')
        if name in table: raise ValueError('Ambiguous observed TOOL identity.')
        table[name] = record
    return table


def _pin(record):
    content = record['content']
    return {'id': record['id'], 'name': content['name'], 'version': record['version'],
            'source_sha256': hashlib.sha256(content['source'].encode('utf-8')).hexdigest(),
            'type_sig': copy.deepcopy(content['type_sig'])}


def _tool_name(phrase, table):
    from xaip.language.task_semantics import _ALIASES
    value = phrase.strip().lower()
    value = re.sub(r'^(?:the\s+)?(?:taught\s+|verified\s+)?', '', value)
    value = re.sub(r'\s+tool$', '', value)
    forms = {'squares': 'square', 'reverses': 'reverse', 'counts entries': 'count',
             'squares the count': 'square', 'doubles each entry': 'map_double',
             'text-length': 'length', 'trimming': 'trim', 'the increment': 'increment'}
    value = forms.get(value, value)
    choices = [name for name in table if value in (name,) + _ALIASES.get(name, ())]
    if len(choices) != 1: raise ValueError('Select one exact observed taught TOOL: ' + phrase)
    return choices[0]


class _Program:
    def __init__(self, table):
        self.table, self.nodes, self.tags = table, [], {}

    def node(self, kind, tag, **fields):
        if len(self.nodes) >= 16: raise ValueError('TOOL program exceeds sixteen bounded nodes.')
        key = 'v' + str(len(self.nodes))
        self.nodes.append(dict(key=key, kind=kind, **fields)); self.tags[key] = tag
        return key

    def literal(self, value):
        from xaip.language.task_semantics import _tag
        return self.node('literal', _tag(value), value=value)

    def call(self, name, arguments):
        from xaip.language.task_semantics import _compatible, ToolTypeMismatch
        record = self.table[name]; signature = record['content']['type_sig']
        if signature['arity'] != len(arguments): raise ValueError('TOOL program call has incompatible arity.')
        for key, required in zip(arguments, signature['inputs']):
            if key not in self.tags: raise ValueError('TOOL program argument must be an earlier node.')
            if not _compatible(self.tags[key], required): raise ToolTypeMismatch(key, self.tags[key], name, required)
        return self.node('call', signature['output'], tool=_pin(record), args=arguments)

    def add(self, left, right):
        if any(self.tags[key] not in ('int', 'float', 'number') for key in (left, right)):
            raise ValueError('Explicit addition requires two numeric TOOL results.')
        tag = 'int' if self.tags[left] == self.tags[right] == 'int' else 'float' if 'float' in (self.tags[left], self.tags[right]) else 'number'
        return self.node('add', tag, args=[left, right])

    def action(self, text, output, **extra):
        return dict(kind='tool_program', nodes=self.nodes, output=output, checks=[],
                    evaluate_inputs=[], reusable=False, teach=False,
                    request=text, span=[0, len(text)], **extra)


def _pairs(value):
    from xaip.language.task_semantics import _check_clauses, _literal, _tokens
    cases = []
    for clause in _check_clauses(value):
        arrows = [token for token in _tokens(clause) if token[1] == '->']
        if len(arrows) != 1: raise ValueError('Each composition check requires one literal input -> output pair.')
        arrow = arrows[0]
        cases.append({'args': [_literal(clause[:arrow[2]])], 'expected': _literal(clause[arrow[3]:])})
    if len({repr(case['args']) for case in cases}) != len(cases):
        raise ValueError('Composition checks must use distinct literal inputs.')
    return cases


def compile_tool_program(text, records):
    """Compile authenticated branching and explicitly defined reusable programs."""
    from xaip.language.task_semantics import _text, _literal
    request = _text(text)
    guard = re.fullmatch(r'The stored ([A-Za-z]\w*) tool has changed from ([^.;]+) to ([^.;]+)\.\s*'
                         r'Do not reuse a dependent composition until its pinned dependency is reverified', request, re.I)
    reusable = re.fullmatch(r'(Build a reusable composition|Teach a (?:list|number|text) skill) that (.+?)\.\s*'
                            r'(?:Check|Verify) (.+)', request, re.I)
    branch = re.fullmatch(r'Use (.+?) twice:\s*once after (.+?) ("[^"\n]*"|\'[^\'\n]*\') '
                          r'and once after (.+?) ("[^"\n]*"|\'[^\'\n]*\')\.\s*'
                          r'Add those (?:lengths|results|values|counts) and (.+?) the sum', request, re.I)
    if not (guard or reusable or branch): return None
    table = _tool_table(records)
    if guard:
        if guard[1] not in table: raise ValueError('The dependency identity is not an observed taught TOOL.')
        # The owner describes a change; the current authenticated pin is a
        # separate observation. Never turn the claim into observed history.
        expressions = []
        from xaip.language.task_semantics import _rule, _identifier
        for description in (guard[2], guard[3]):
            try:
                tree = ast.parse(description.strip(), mode='eval')
                params = sorted({node.id for node in ast.walk(tree) if isinstance(node, ast.Name)})
                if not 1 <= len(params) <= 3 or not all(_identifier(param) for param in params):
                    raise ValueError('Dependency change expressions need bounded named operands.')
                _rule(description, params)
                expressions.append(ast.unparse(tree.body))
            except (SyntaxError, TypeError, RecursionError) as error:
                raise ValueError('Dependency change expressions require closed bounded arithmetic.') from error
        return {'kind': 'tool_dependency_guard', 'names': [guard[1]],
                'reason': 'dependency_reverification_required',
                'observed_dependencies': [_pin(table[guard[1]])],
                'change_claim': {'name': guard[1], 'before_expression': expressions[0], 'after_expression': expressions[1]},
                'request': text, 'span': [0, len(text)]}
    program = _Program(table)
    if branch:
        final = _tool_name(branch[6], table); common = _tool_name(branch[1], table)
        left = program.call(_tool_name(branch[2], table), [program.literal(_literal(branch[3]))])
        left = program.call(common, [left])
        right = program.call(_tool_name(branch[4], table), [program.literal(_literal(branch[5]))])
        right = program.call(common, [right])
        output = program.call(final, [program.add(left, right)])
        return program.action(text, output)
    definition, checks = reusable[2], reusable[3]
    evaluation = re.search(r',?\s*(?:and\s+)?then independently evaluate (.+)$', checks, re.I)
    inputs = []
    if evaluation:
        inputs = [[_literal(evaluation[1])]]; checks = checks[:evaluation.start()].rstrip(' ,')
    cases = _pairs(checks)
    nested = re.fullmatch(r'(.+?) the (.+?) of a (number|text|list)', definition, re.I)
    if nested:
        tag = {'number': 'number', 'text': 'str', 'list': 'list'}[nested[3].lower()]
        names = [_tool_name(nested[2], table), _tool_name(nested[1], table)]
        required = table[names[0]]['content']['type_sig']['inputs'][0]
        if tag == 'number' and required in ('int', 'float'): tag = required
    else:
        clauses = [part.strip() for part in re.split(r',\s*(?:and\s+)?|\s+and\s+', definition)]
        if not 1 <= len(clauses) <= 4: raise ValueError('Reusable TOOL chain exceeds depth four.')
        names = [_tool_name(clause, table) for clause in clauses]
        tag = table[names[0]]['content']['type_sig']['inputs'][0]
    key = program.node('parameter', tag)
    for name in names: key = program.call(name, [key])
    from xaip.language.task_semantics import _tag, _compatible
    for case in cases:
        if not _compatible(_tag(case['args'][0]), tag): raise ValueError('Composition check input has incompatible type.')
        if not _compatible(_tag(case['expected']), program.tags[key]): raise ValueError('Composition check output has incompatible type.')
    for args in inputs:
        if not _compatible(_tag(args[0]), tag): raise ValueError('Independent composition input has incompatible type.')
    action = program.action(text, key)
    action.update(parameter='v0', reusable=True, teach=reusable[1].lower().startswith('teach'),
                  checks=cases, evaluate_inputs=inputs)
    return action


def _verified_rule(symbol, params, records):
    """Extend observed exact closed predicates; preserve the legacy binary helper."""
    from xaip.language.task_semantics import _taught_repair_rule, _rule
    table = _tool_table(records)
    if symbol not in table: raise ValueError('An exact verified definition is required for ' + symbol + '.')
    record = table[symbol]; content = record['content']
    tree = ast.parse(content['source']); function = tree.body[0] if len(tree.body) == 1 else None
    if (not isinstance(function, ast.FunctionDef) or len(function.body) != 1
            or not isinstance(function.body[0], ast.Return) or len(content['params']) != len(params)):
        raise ValueError('The exact verified definition has no supported closed repair rule.')
    try: return _taught_repair_rule(symbol, params, records)
    except ValueError: pass
    mapping = dict(zip(content['params'], params))
    class Bind(ast.NodeTransformer):
        def visit_Name(self, node):
            return ast.copy_location(ast.Name(id=mapping.get(node.id, node.id), ctx=node.ctx), node)
    expression = Bind().visit(copy.deepcopy(function.body[0].value))
    normalized = ast.unparse(expression)
    if isinstance(expression, ast.BoolOp) and isinstance(expression.op, ast.And):
        if len(params) == 2 and all(isinstance(n, ast.Name) for n in expression.values) and [n.id for n in expression.values] == params:
            return {'op': 'both', 'values': list(params)}, _pin(record)
    if isinstance(expression, ast.Compare) and len(expression.ops) == 2 and all(isinstance(op, ast.LtE) for op in expression.ops):
        return _rule(normalized, params), _pin(record)
    if isinstance(expression, ast.Compare) and len(expression.ops) == 1 and isinstance(expression.ops[0], ast.Eq):
        left, right = expression.left, expression.comparators[0]
        if (len(params) == 1 and isinstance(left, ast.BinOp) and isinstance(left.op, ast.Mod)
                and isinstance(left.left, ast.Name) and left.left.id == params[0]
                and isinstance(left.right, ast.Constant) and type(left.right.value) is int
                and 1 <= left.right.value <= 2**31 - 1 and isinstance(right, ast.Constant)
                and type(right.value) is int and right.value == 0):
            return {'op': 'divisible', 'value': params[0], 'divisor': left.right.value}, _pin(record)
    raise ValueError('The exact verified definition has no supported closed repair rule.')


def _expected(rule, params, args):
    bound = dict(zip(params, args)); op = rule['op']
    if op == 'binary':
        a, b = [bound[name] for name in rule['operands']]
        return a + b if rule['operator'] == 'add' else a - b if rule['operator'] == 'sub' else a * b
    if op in ('inside', 'clamp'):
        value, lower, upper = [bound[rule[key]] for key in ('value', 'lower', 'upper')]
        return lower <= value <= upper if op == 'inside' else max(lower, min(upper, value))
    if op == 'both': return all(args)
    if op == 'divisible': return bound[rule['value']] % rule['divisor'] == 0
    if op == 'append': return bound[rule['text']] + bound[rule['tail']]
    if op == 'first': return next(iter(bound[rule['value']]), None)
    if op == 'sum': return sum(bound[rule['value']])
    raise ValueError('Use literal expected outputs for this repair rule.')


def _source_function(item, sources):
    return next(node for node in ast.parse(sources[item[0]].lstrip('\ufeff')).body
                if isinstance(node, ast.FunctionDef) and node.name == item[1])


def _described_rule(description, item, sources):
    """Ground mathematical descriptors in observed signatures and operand roles."""
    path, symbol, params, _ = item
    function = _source_function(item, sources)
    if description.lower() == 'boolean conjunction' and len(params) == 2:
        expression = function.body[0].value if len(function.body) == 1 and isinstance(function.body[0], ast.Return) else None
        if (isinstance(expression, ast.BoolOp) and type(expression.op) in (ast.And, ast.Or)
                and len(expression.values) == 2 and all(isinstance(node, ast.Name) for node in expression.values)
                and {node.id for node in expression.values} == set(params)):
            from xaip.language.task_semantics import _rule
            return _rule('true only when both boolean arguments are true', params)
    if description.lower() == 'inclusive endpoints' and len(params) == 3:
        expression = function.body[0].value if len(function.body) == 1 and isinstance(function.body[0], ast.Return) else None
        comparisons = expression.values if isinstance(expression, ast.BoolOp) and isinstance(expression.op, ast.And) else [expression]
        edges = []
        for comparison in comparisons:
            if (not isinstance(comparison, ast.Compare) or not isinstance(comparison.left, ast.Name)
                    or not all(isinstance(node, ast.Name) for node in comparison.comparators)):
                raise ValueError('Endpoint inclusion needs observed interval comparison operand roles.')
            operands = [comparison.left.id] + [node.id for node in comparison.comparators]
            for left, right, operation in zip(operands, operands[1:], comparison.ops):
                if type(operation) in (ast.Lt, ast.LtE): edges.append((left, right))
                elif type(operation) in (ast.Gt, ast.GtE): edges.append((right, left))
                else: raise ValueError('Endpoint inclusion needs ordered bound comparisons.')
        if len(edges) != 2 or set(node for edge in edges for node in edge) != set(params):
            raise ValueError('Endpoint inclusion needs one complete three-operand interval.')
        middle = set(edges[0]) & set(edges[1])
        if len(middle) != 1: raise ValueError('Endpoint inclusion has ambiguous observed value roles.')
        value = next(iter(middle))
        lower = [left for left, right in edges if right == value]
        upper = [right for left, right in edges if left == value]
        if len(lower) != 1 or len(upper) != 1:
            raise ValueError('Endpoint inclusion needs one lower and one upper bound.')
        from xaip.language.task_semantics import _rule
        return _rule(lower[0] + ' <= ' + value + ' <= ' + upper[0], params)
    if description.lower() == 'integer parity' and len(params) == 1:
        # The descriptor defines even divisibility; the observed modulo operand
        # supplies the role, independently of the function identifier.
        body = function.body[0] if len(function.body) == 1 else None
        expression = body.value if isinstance(body, ast.Return) else None
        if (isinstance(expression, ast.Compare) and len(expression.ops) == 1
                and isinstance(expression.left, ast.BinOp) and isinstance(expression.left.op, ast.Mod)
                and isinstance(expression.left.left, ast.Name) and expression.left.left.id == params[0]
                and isinstance(expression.left.right, ast.Constant) and expression.left.right.value == 2):
            return {'op': 'divisible', 'value': params[0], 'divisor': 2}
    if description.lower() == 'inclusive bounds' and len(params) == 3 and len(function.body) == 3:
        lower, upper = function.body[:2]; final = function.body[2]
        roles = {}
        for clause in (lower, upper):
            condition = clause.test if isinstance(clause, ast.If) else None
            if (not isinstance(condition, ast.Compare) or len(condition.ops) != 1
                    or not isinstance(condition.left, ast.Name) or len(condition.comparators) != 1
                    or not isinstance(condition.comparators[0], ast.Name)
                    or clause.orelse or len(clause.body) != 1 or not isinstance(clause.body[0], ast.Return)
                    or not isinstance(clause.body[0].value, ast.Name)
                    or type(condition.ops[0]) not in (ast.Lt, ast.Gt)):
                raise ValueError('Inclusive bounds require unambiguous observed clipping operand roles.')
            if 'value' in roles and roles['value'] != condition.left.id:
                raise ValueError('Inclusive bounds have conflicting observed value operands.')
            roles['value'] = condition.left.id
            role = 'lower' if isinstance(condition.ops[0], ast.Lt) else 'upper'
            if role in roles: raise ValueError('Inclusive bounds repeat an observed boundary role.')
            roles[role] = condition.comparators[0].id
        if (set(roles) == {'value', 'lower', 'upper'} and set(roles.values()) == set(params)
                and isinstance(final, ast.Return) and isinstance(final.value, ast.Name)
                and final.value.id == roles['value']):
            return dict(op='clamp', **roles)
    raise ValueError('The explicit descriptor needs unambiguous observed operand roles: ' + symbol)


def compile_repair_program(text, workspace, *, sources, excluded_paths, preserved_paths, taught_tools):
    """Expand explicit ordered clauses while retaining exact source identity."""
    from xaip.language import task_semantics as sem
    from xaip.instructions import _outside_quotes
    request = sem.normalize_task_opening(sem._text(text))
    if not sem.is_explicit_repair_request(request): return None
    # Writer symbol protections are separate from path read exclusions.
    protection = r'(?:[.;]\s*|,\s*(?:and\s+)?)(?:do not (?:change|modify)|leave) ([A-Za-z]\w*(?:\s*(?:,\s*|\s+or\s+|\s+and\s+)[A-Za-z]\w*)*)(?: as authored| unchanged)?$'
    match = re.search(protection, request, re.I)
    symbols = []
    if match and _outside_quotes(request, match.start()):
        names = re.split(r'\s*(?:,|\bor\b|\band\b)\s*', match[1])
        # Paths have distinct legacy behavior; bare identifiers here are symbols.
        functions = sem._observed_functions(workspace, sources)
        for name in names:
            found = [item for item in functions if item[1] == name]
            if len(found) != 1: raise ValueError('Select one exact observed protected Python symbol.')
            path, symbol, _, digest = found[0]
            symbols.append({'path': path, 'symbol': symbol, 'source_sha256': digest})
        request = request[:match.start()]
    sequential = list(re.finditer(r'[.;]\s*then\s+(?=(?:repair|fix|correct)\b)', request, re.I))
    compact = re.fullmatch(r'(?:Repair|Fix|Correct) ([A-Za-z]\w*) first, then ([A-Za-z]\w*), checking both with the inputs (.+?) and (.+)', request, re.I)
    limit = re.fullmatch(r'If the project repair working set exceeds (\d+) MiB, stop before edits\.\s*Otherwise (.+)', request, re.I)
    swapped = re.fullmatch(r'The ([A-Za-z]\w*) and ([A-Za-z]\w*) operators were swapped\.\s*Correct both in (.+?),\s*independently test them on negative operands', request, re.I)
    described = re.fullmatch(r'(?:Fix|Repair|Correct) ([A-Za-z]\w*) for (inclusive bounds|integer parity) and ([A-Za-z]\w*) for (inclusive bounds|integer parity),\s*then confirm (.+?) in sequence', request, re.I)
    contextual = re.fullmatch(r'(?:Repair|Fix|Correct) ([A-Za-z]\w*) and ([A-Za-z]\w*), testing ([A-Za-z]\w*) on each endpoint before combining the two true results with (.+)', request, re.I)
    if not (symbols or sequential or compact or limit or swapped or described or contextual): return None
    if limit:
        maximum = int(limit[1]) * 1024 * 1024
        if maximum != 16 * 1024 * 1024: raise ValueError('The legacy repair working set limit is 16 MiB.')
        projects = workspace.get('project_roots', [])
        if not isinstance(projects, list) or any(not isinstance(path, str) for path in projects):
            raise ValueError('Repair working-set checks require observed project boundaries.')
        if len(projects) == 1:
            directory = sem._repair_path(json.dumps(projects[0]), workspace)
            prefix = directory.rstrip('/') + '/'
            working_set = []
            for path, meta in sorted(workspace.get('files', {}).items()):
                if not path.startswith(prefix): continue
                if (not isinstance(meta, dict) or type(meta.get('size')) is not int or meta['size'] < 0
                        or not isinstance(meta.get('sha256'), (str, type(None)))):
                    raise ValueError('Repair working-set checks need exact observed file metadata.')
                working_set.append({'path': path, 'size': meta['size'], 'sha256': meta['sha256']})
            if len(working_set) > 10000: raise ValueError('Repair working-set metadata exceeds the observed inventory bound.')
            observed_bytes = sum(item['size'] for item in working_set)
            if observed_bytes > maximum:
                # The first conditional branch authorizes a stop independently
                # of any undefined or ambiguous behavior in the deferred branch.
                return {'kind': 'repair_budget_guard', 'directory': directory,
                        'max_repair_bytes': maximum, 'observed_bytes': observed_bytes,
                        'working_set': working_set, 'deferred_request': limit[2],
                        'exclusions': list(excluded_paths), 'request': text, 'span': [0, len(text)]}
        action = sem.compile_repair(limit[2], workspace, sources=sources, excluded_paths=excluded_paths,
                                    preserved_paths=preserved_paths, taught_tools=taught_tools)
        if action is None: raise ValueError('Supply an explicit bounded repair after the budget condition.')
        action.update(max_repair_bytes=maximum, request=text, span=[0, len(text)])
        return action
    contextual_ordered = None
    if swapped or described or contextual:
        functions = sem._observed_functions(workspace, sources)
        functions = [item for item in functions if not any(item[0] == p or item[0].startswith(p.rstrip('/') + '/') for p in list(excluded_paths) + list(preserved_paths))]
        names = [swapped[1], swapped[2]] if swapped else [described[1], described[3]] if described else [contextual[1], contextual[2]]
        selected = []
        exact = sem._repair_path(swapped[3], workspace) if swapped else None
        for name in names:
            found = [item for item in functions if item[1] == name and (exact is None or item[0] == exact)]
            if len(found) != 1: raise ValueError('Select one exact observed function for each explicit repair.')
            selected.append(found[0])
        rules = []
        if swapped:
            for item in selected:
                function = _source_function(item, sources)
                expr = function.body[0].value if len(function.body) == 1 and isinstance(function.body[0], ast.Return) else None
                if (len(item[2]) != 2 or not isinstance(expr, ast.BinOp) or type(expr.op) not in (ast.Add, ast.Sub, ast.Mult)
                        or not isinstance(expr.left, ast.Name) or not isinstance(expr.right, ast.Name)
                        or {expr.left.id, expr.right.id} != set(item[2])):
                    raise ValueError('Swapped operators need two observed closed binary arithmetic definitions.')
                rules.append({'op': 'binary', 'operator': {ast.Add: 'add', ast.Sub: 'sub', ast.Mult: 'mul'}[type(expr.op)], 'operands': [expr.left.id, expr.right.id]})
            if rules[0]['operator'] == rules[1]['operator']: raise ValueError('The observed operators do not differ.')
            rules[0]['operator'], rules[1]['operator'] = rules[1]['operator'], rules[0]['operator']
        elif described:
            rules = [_described_rule(description, item, sources) for description, item in zip((described[2], described[4]), selected)]
        else:
            if contextual[3] != contextual[2]: raise ValueError('Endpoint checks must name the exact repaired interval function.')
            combining = contextual[4].strip()
            explicit = (combining.lower() in ('both', 'conjunction') and combining == selected[0][1]
                        or re.fullmatch(r'(?:the\s+)?(?:Boolean\s+)?conjunction\s+(?:through|using)\s+' + re.escape(selected[0][1]), combining, re.I))
            if explicit:
                conjunct = _described_rule('boolean conjunction', selected[0], sources)
                dependency = None
            elif combining == selected[0][1]:
                conjunct, dependency = _verified_rule(selected[0][1], selected[0][2], taught_tools)
                if conjunct['op'] != 'both': raise ValueError('The exact taught combination is not Boolean conjunction.')
            else:
                raise ValueError('State the exact Boolean conjunction operation for the two endpoint results.')
            rules = [conjunct, _described_rule('inclusive endpoints', selected[1], sources)]
        contracts = [{'path': item[0], 'symbol': item[1], 'params': item[2], 'rule': rule,
                      'checks': [], 'source_sha256': item[3]} for item, rule in zip(selected, rules)]
        if swapped:
            for contract in contracts:
                contract['checks'] = [{'args': [-7, -3], 'expected': _expected(contract['rule'], contract['params'], [-7, -3])}]
        if contextual:
            contracts[0]['checks'] = [{'args': args, 'expected': expected} for args, expected in
                                     (([False, False], False), ([False, True], False), ([True, False], False), ([True, True], True))]
            interval = contracts[1]; rule = interval['rule']
            def interval_args(value, lower, upper):
                bound = {rule['value']: value, rule['lower']: lower, rule['upper']: upper}
                return [bound[param] for param in interval['params']]
            interval['checks'] = [{'args': interval_args(value, -2, 3), 'expected': expected}
                                  for value, expected in ((-3, False), (-2, True), (3, True), (4, False))]
            contextual_ordered = [
                {'symbol': interval['symbol'], 'args': interval_args(0, 0, 1), 'expected': True},
                {'symbol': interval['symbol'], 'args': interval_args(1, 0, 1), 'expected': True},
                {'symbol': contracts[0]['symbol'], 'args': [True, True], 'expected': True, 'result_args': [0, 1]},
            ]
        parts = []
        actions = [{'kind': 'repair', 'directory': '', 'paths': [c['path']], 'contracts': [c],
                    'exclusions': list(excluded_paths), 'preserve_paths': list(preserved_paths)} for c in contracts]
        if contextual and dependency: actions[0]['taught_dependencies'] = [dependency]
        shared = None; check_text = described[5] if described else ''
    elif compact:
        parts = ['Repair ' + compact[1], 'Repair ' + compact[2]]
        shared = [sem._literal(compact[3]), sem._literal(compact[4])]
        check_text = ''
    else:
        shared = None
        starts = [0] + [item.end() for item in sequential]
        ends = [item.start() for item in sequential] + [len(request)]
        parts = [request[start:end] for start, end in zip(starts, ends)]
        check_text = ''
        # One final literal check group may mention every repaired symbol.
        tail = re.search(r'[.;]\s*(?:check|test|verify)\s+(.+)$', parts[-1], re.I)
        if tail and _outside_quotes(parts[-1], tail.start()):
            check_text = tail[1]; parts[-1] = parts[-1][:tail.start()]
    if not (swapped or described or contextual): actions = []
    for part in parts:
        actions.append(sem.compile_repair(part, workspace, sources=sources, excluded_paths=excluded_paths,
                                          preserved_paths=preserved_paths, taught_tools=taught_tools))
    if any(action is None for action in actions): raise ValueError('Every repair program clause needs an explicit contract.')
    contracts = [contract for action in actions for contract in action['contracts']]
    if not 1 <= len(contracts) <= 16: raise ValueError('Repair program exceeds sixteen contracts.')
    if len({(item['path'], item['symbol']) for item in contracts}) != len(contracts):
        raise ValueError('Repair program repeats an ambiguous target contract.')
    if any((item['path'], item['symbol']) in {(p['path'], p['symbol']) for p in symbols} for item in contracts):
        raise ValueError('A protected Python symbol cannot also be repaired.')
    ordered = contextual_ordered or []
    if check_text:
        for clause in sem._check_clauses(check_text):
            name = re.match(r'([A-Za-z]\w*)\s*\(', clause)
            found = [c for c in contracts if name and c['symbol'] == name[1]]
            if len(found) != 1: raise ValueError('Every repair check must name one exact repaired function.')
            cases = sem._call_checks(clause, found[0]['symbol'], found[0]['params'])
            found[0]['checks'].extend(cases)
            ordered.extend(dict(symbol=found[0]['symbol'], **case) for case in cases)
    if shared is not None:
        for contract in contracts:
            if len(contract['params']) != len(shared): raise ValueError('Shared repair check has incompatible arity.')
            contract['checks'].append({'args': shared, 'expected': _expected(contract['rule'], contract['params'], shared)})
    action = copy.deepcopy(actions[0]); paths = list(dict.fromkeys(c['path'] for c in contracts))
    parents = [path.rsplit('/', 1)[0] if '/' in path else '' for path in paths]
    components = [parent.split('/') if parent else [] for parent in parents]
    common = []
    for column in zip(*components):
        if len(set(column)) != 1: break
        common.append(column[0])
    action.update(paths=paths, contracts=contracts, directory='/'.join(common), request=text, span=[0, len(text)])
    action['exclusions'] = list(dict.fromkeys(p for a in actions for p in a.get('exclusions', [])))
    preserved = list(dict.fromkeys(p for a in actions for p in a.get('preserve_paths', [])))
    if preserved: action['preserve_paths'] = preserved
    dependencies = [p for a in actions for p in a.get('taught_dependencies', [])]
    if dependencies: action['taught_dependencies'] = list({p['id']: p for p in dependencies}.values())
    if any(a.get('preview_only') for a in actions): action['preview_only'] = True
    if symbols: action['preserve_symbols'] = symbols
    if ordered: action['ordered_checks'] = ordered
    return action
