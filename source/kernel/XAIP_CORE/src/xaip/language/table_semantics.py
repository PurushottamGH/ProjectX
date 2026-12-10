"""Closed relational request grammar over observed table and column identities.

This compiler has no file or execution authority. Every successful parse consumes
the entire request and produces one read-only SELECT for the bounded table facade.
Business measures without an explicit expression or observed column are refused.
"""
from __future__ import annotations

import re
import math


_TABLE = r'(?:"[^"\n]+"|[\w./-]+)'
_WORD = r'[A-Za-z][A-Za-z0-9_]*'
_VALUE = r'(?:"[^"\n]+"|[\w -]+?)'


def _singular(value):
    value = value.casefold()
    if value.endswith('ies'):
        return value[:-3] + 'y'
    return value[:-1] if value.endswith('s') and not value.endswith('ss') else value


def _quote(value):
    if not isinstance(value, str) or re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,63}', value) is None:
        raise ValueError('Select a table with supported, unambiguous column identifiers.')
    return '"' + value + '"'


def _literal(value):
    value = value.strip().strip('"')
    return "'" + value.replace("'", "''") + "'"


class _Catalog:
    def __init__(self, schemas, exclusions=()):
        self.tables = []
        self.exclusions = tuple(exclusions)
        for index, (path, schema) in enumerate(sorted(schemas.items())):
            columns = schema.get('columns', [])
            if not isinstance(path, str) or not isinstance(columns, list):
                continue
            self.tables.append({'path': path, 'stem': path.rsplit('/', 1)[-1].rsplit('.', 1)[0],
                                'alias': 'table' + str(index), 'columns': columns})

    def table(self, name):
        name = re.sub(r'^the\s+', '', name.strip().strip('"'), flags=re.I)
        exact = [t for t in self.tables if t['path'].casefold() == name.casefold()]
        choices = exact or [t for t in self.tables if (
            t['path'].rsplit('/', 1)[-1].casefold() == name.casefold()
            or _singular(t['stem']) == _singular(name))]
        if len(choices) != 1:
            raise ValueError('Select the exact table path for ' + name + '.')
        return choices[0]

    def column(self, table, name):
        choices = [c for c in table['columns'] if c.casefold() == name.casefold()]
        if not choices and name.casefold() == 'id':
            choices = [c for c in table['columns'] if c.casefold() == _singular(table['stem']) + '_id']
        if not choices:
            choices = [c for c in table['columns'] if _singular(c) == _singular(name)]
        if len(choices) != 1:
            raise ValueError('Select the exact ' + name + ' column in ' + table['stem'] + '.')
        return choices[0]

    def field(self, table, name):
        return _quote(table['alias']) + '.' + _quote(self.column(table, name))

    def by_columns(self, columns):
        choices = []
        for table in self.tables:
            try:
                for column in columns:
                    self.column(table, column)
            except ValueError:
                continue
            choices.append(table)
        if len(choices) != 1:
            raise ValueError('Select which table supplies the analytical columns.')
        return choices[0]

    def relation(self, child, parent=None):
        choices = []
        for target in ([parent] if parent is not None else self.tables):
            if target is child:
                continue
            try:
                right = self.column(target, 'id')
                left = self.column(child, _singular(target['stem']) + '_id')
            except ValueError:
                continue
            choices.append((target, left, right))
        if len(choices) != 1:
            raise ValueError('Provide unambiguous source tables and equality join keys.')
        return choices[0]

    def joined(self, left, right, left_key, right_key, *, outer=False):
        return (_quote(left['alias']) + (' LEFT JOIN ' if outer else ' JOIN ') + _quote(right['alias'])
                + ' ON ' + self.field(left, left_key) + ' = ' + self.field(right, right_key))

    def action(self, query, *tables):
        if any(t['path'] == e or t['path'].startswith(e.rstrip('/') + '/')
               for t in tables for e in self.exclusions):
            raise ValueError('An explicitly excluded source is required by this analytical request.')
        return {'kind': 'analyze_tables', 'sources': {t['alias']: t['path'] for t in tables}, 'query': query}


def _row_order(table):
    # Loaded SQLite rows retain source order. Input headers cannot shadow this
    # internal alias: supported CSV column identifiers must begin with a letter.
    return _quote(table['alias']) + '._rowid_'


def _masked_literals(text):
    """Preserve offsets while keeping literal contents out of the grammar."""
    return re.sub(r'"[^"\n]*"', lambda match: ' ' * len(match[0]), text)


def _predicate(text, catalog, table):
    masked = _masked_literals(text)
    # The 'or' in an inclusive comparison belongs to that operator, rather
    # than connecting two independent predicates. Preserve source offsets.
    masked = re.sub(r'\b(?:greater|less) than or equal to\b',
                    lambda match: ' ' * len(match[0]), masked, flags=re.I)
    connectors = list(re.finditer(r'\b(and|or)\b', masked, re.I))
    if len({item[1].casefold() for item in connectors}) > 1:
        raise ValueError('State one unambiguous conjunction or disjunction for these filters.')
    starts = [0] + [item.end() for item in connectors]
    ends = [item.start() for item in connectors] + [len(text)]
    predicates = []
    operators = {'equals': '=', 'equal to': '=', 'not equal to': '!=',
                 'greater than': '>', 'less than': '<', 'at least': '>=',
                 'at most': '<=', 'greater than or equal to': '>=',
                 'less than or equal to': '<='}
    comparison = r'(?:>=|<=|!=|=|>|<|equals|not equal to|equal to|greater than or equal to|less than or equal to|greater than|less than|at least|at most)'
    number = r'[+-]?\d+(?:\.\d+)?'
    for start, end in zip(starts, ends):
        clause = text[start:end].strip()
        match = re.fullmatch(r'(' + _WORD + r')\s+(?:is\s+)?(' + comparison + r')\s+("[^"\n]*"|' + number + r')', clause, re.I)
        sign = re.fullmatch(r'(' + _WORD + r')\s+is\s+(positive|negative|nonnegative)', clause, re.I)
        if match:
            name, operator, literal = match.groups()
            operator = operators.get(operator.casefold(), operator)
            if literal.startswith('"'):
                literal = _literal(literal)
            elif not math.isfinite(float(literal)):
                raise ValueError('Provide a finite numeric filter value.')
            predicates.append(catalog.field(table, name) + ' ' + operator + ' ' + literal)
        elif sign:
            predicates.append(catalog.field(table, sign[1]) + {'positive': ' > 0', 'negative': ' < 0', 'nonnegative': ' >= 0'}[sign[2].casefold()])
        else:
            raise ValueError('State the complete column comparison for every filter clause.')
    operator = (' ' + connectors[0][1].upper() + ' ') if connectors else ''
    return operator.join('(' + value + ')' for value in predicates)


def _compositional_request(text, catalog):
    """Compose explicit projection/aggregate, filters, grouping and order.

    Column and table names are observations, not domain-specific vocabulary.
    Every optional clause is parsed in full; there is no ignored trailing prose.
    """
    header = re.fullmatch(r'(?:From|In)\s+(' + _TABLE + r'),\s*(.+)', text, re.I)
    if header:
        table_name, body = header.groups()
    else:
        header = re.fullmatch(r'((?:Show|List|Report|Give|Count)\s+.+?)\s+from\s+(' + _TABLE + r')(.*)', text, re.I)
        if not header:
            return None
        body = header[1] + header[3]
        table_name = header[2]
    table = catalog.table(table_name)
    markers = list(re.finditer(r'\b(where|grouped by|group by|ordered by|order by|sorted by|sort by|in original row order)\b', _masked_literals(body), re.I))
    operation = body[:markers[0].start()].strip() if markers else body.strip()
    clauses = {}
    for index, marker in enumerate(markers):
        name = marker[1].casefold()
        kind = 'where' if name == 'where' else 'group' if name.startswith('group') else 'original' if name.startswith('in ') else 'order'
        if kind in clauses or (kind == 'original' and 'order' in clauses) or (kind == 'order' and 'original' in clauses):
            raise ValueError('Select one explicit clause for each filter, grouping and ordering role.')
        end = markers[index + 1].start() if index + 1 < len(markers) else len(body)
        clauses[kind] = body[marker.end():end].strip()
    if 'original' in clauses and clauses['original']:
        raise ValueError('Unsupported material after original-row-order clause.')
    aggregate = re.fullmatch(r'(?:Report|Give|Show)\s+(?:the\s+)?(sum|total|average|mean|minimum|maximum|min|max)\s+of\s+(' + _WORD + r')(?:\s+(times|multiplied by)\s+(' + _WORD + r'))?', operation, re.I)
    count = re.fullmatch(r'Count\s+(?:the\s+)?(?:data\s+)?rows', operation, re.I)
    projection = re.fullmatch(r'(?:Show|List)\s+(.+)', operation, re.I)
    grouping = None
    if 'group' in clauses:
        if not re.fullmatch(_WORD, clauses['group']):
            raise ValueError('Select the exact grouping column.')
        grouping = catalog.field(table, clauses['group'])
    result_name = 'value' if aggregate else 'rows'
    if grouping and catalog.column(table, clauses['group']).casefold() == result_name:
        result_name = 'aggregate_value' if aggregate else 'row_count'
    if aggregate:
        function = {'total': 'SUM', 'average': 'AVG', 'mean': 'AVG', 'minimum': 'MIN', 'maximum': 'MAX'}.get(aggregate[1].casefold(), aggregate[1].upper())
        expression = catalog.field(table, aggregate[2])
        if aggregate[4]: expression += ' * ' + catalog.field(table, aggregate[4])
        fields = function + '(' + expression + ') AS ' + _quote(result_name)
    elif count:
        fields = 'COUNT(*) AS ' + _quote(result_name)
    elif projection:
        if grouping:
            raise ValueError('Specify an aggregate for grouped results.')
        value = projection[1].strip()
        names = table['columns'] if value.casefold() == 'all columns' else re.split(r'\s*,\s*|\s+and\s+', value, flags=re.I)
        if not names or any(re.fullmatch(_WORD, name) is None for name in names):
            raise ValueError('Select the complete list of observed output columns.')
        fields = ', '.join(catalog.field(table, name) for name in names)
    else:
        raise ValueError('Specify one complete projection, row count or explicit aggregate.')
    if grouping: fields = grouping + ', ' + fields
    query = 'SELECT ' + fields + ' FROM ' + _quote(table['alias'])
    if 'where' in clauses: query += ' WHERE ' + _predicate(clauses['where'], catalog, table)
    if grouping: query += ' GROUP BY ' + grouping
    if 'order' in clauses:
        order = re.fullmatch(r'(' + _WORD + r')\s+(ascending|descending)', clauses['order'], re.I)
        if not order: raise ValueError('Specify the exact ordering column and ascending or descending direction.')
        if aggregate or count:
            if order[1].casefold() == result_name:
                field = _quote(result_name)
            elif grouping and catalog.field(table, order[1]) == grouping:
                field = grouping
            else:
                raise ValueError('Order grouped output by its grouping column or aggregate result.')
        else:
            field = catalog.field(table, order[1])
        query += ' ORDER BY ' + field + (' ASC' if order[2].casefold() == 'ascending' else ' DESC')
        if grouping: query += ', MIN(' + _row_order(table) + ')'
        elif projection and not aggregate: query += ', ' + _row_order(table)
    elif grouping:
        query += ' ORDER BY MIN(' + _row_order(table) + ')'
    elif projection and not aggregate:
        query += ' ORDER BY ' + _row_order(table)
    elif 'original' in clauses:
        raise ValueError('An aggregate has no original source row order; select a result ordering.')
    return catalog.action(query, table)


def _statements(text):
    """Split complete definition statements without splitting quoted values/decimals."""
    markers = list(re.finditer(r'[.;](?=\s|$)', _masked_literals(text)))
    starts = [0] + [item.end() for item in markers]
    ends = [item.start() for item in markers] + [len(text)]
    return [text[start:end].strip() for start, end in zip(starts, ends) if text[start:end].strip()]


def _measure_definition(description, catalog, table):
    """Ground a supplied aggregate/count definition, never a business label."""
    row_count = re.fullmatch(r'(?:the\s+)?number of (?:data )?rows(?:,? excluding (?:the )?header)?', description, re.I)
    if row_count:
        return 'COUNT(*)', None
    mean = re.fullmatch(r'(?:the\s+)?sum of (?:the\s+)?(' + _WORD + r')(?: column)? divided by (?:the\s+)?number of (?:data )?rows', description, re.I)
    aggregate = re.fullmatch(r'(?:the\s+)?(sum|total|average|mean|minimum|maximum|min|max) of (?:the\s+)?(' + _WORD + r')(?: column)?(?: across all rows)?', description, re.I)
    extreme = re.fullmatch(r'(?:the\s+)?(smallest|largest) (numeric )?value in (?:the\s+)?(' + _WORD + r')(?: column)?', description, re.I)
    if mean:
        column = catalog.column(table, mean[1])
        # The owner supplied data-row count as the denominator. SQLite AVG
        # ignores NULL rows and would silently change that literal definition.
        return '(SUM(' + catalog.field(table, column) + ') * 1.0 / COUNT(*))', column
    elif aggregate:
        operation = {'total': 'SUM', 'average': 'AVG', 'mean': 'AVG', 'minimum': 'MIN', 'maximum': 'MAX'}.get(aggregate[1].casefold(), aggregate[1].upper())
        column = aggregate[2]
    elif extreme:
        operation, column = ('MIN' if extreme[1].casefold() == 'smallest' else 'MAX'), extreme[3]
        if extreme[2]:
            column = catalog.column(table, column)
            field = catalog.field(table, column)
            # Numeric means the facade's integer/real SQLite storage classes.
            # Preserve text (including zero-prefixed identifiers) as nonnumeric;
            # an empty numeric selection yields NULL, never a fabricated zero.
            selected = "CASE WHEN typeof(" + field + ") IN ('integer', 'real') THEN " + field + ' ELSE NULL END'
            return operation + '(' + selected + ')', column
    else:
        raise ValueError('Supply one complete aggregate, row-count or observed-column definition.')
    column = catalog.column(table, column)
    return operation + '(' + catalog.field(table, column) + ')', column


def _natural_request(text, catalog):
    """Bind ordinary table operations to literal supplied definitions.

    Definitions, requested outputs and preservation statements are independent
    complete clauses. A recognized header never grants authority to ignore one.
    """
    header = re.fullmatch(r'(?:Analyze|Analyse)\s+(?:the\s+)?(' + _TABLE + r')(?:\s*[:.;]\s*|\s+and\s+)(.+)', text, re.I)
    if header:
        table_name, body = header.groups()
    else:
        header = re.fullmatch(r'(?:For|In)\s+(' + _TABLE + r'),\s*(.+)', text, re.I)
        if header:
            table_name, body = header.groups()
        else:
            header = re.fullmatch(r'((?:Compute|Calculate|Return|Get)\s+.+?)\s+(?:in|from)\s+(' + _TABLE + r')(.*)', text, re.I)
            if not header:
                return None
            body, table_name = header[1] + header[3], header[2]
    if not re.search(r'\b(?:define|means|meaning|is the sum|group rows)\b', _masked_literals(body), re.I):
        ordinary = re.fullmatch(r'(?:Compute|Calculate|Return|Get)\s+(?:the\s+)?(sum|total|average|mean|minimum|maximum|min|max)\s+(?:of\s+)?(' + _WORD + r')', body, re.I)
        if not ordinary:
            if re.match(r'^(?:Compute|Calculate|Return|Get)\b', body, re.I):
                raise ValueError('State the complete analytical operation without unsupported material.')
            return None
        return _compositional_request('In ' + table_name + ', report the ' + ordinary[1] + ' of ' + ordinary[2], catalog)
    table = catalog.table(table_name)
    definitions = {}
    predicates = {}
    requested = None
    query = None
    for statement in _statements(body):
        if re.fullmatch(r'(?:Keep|Leave|Preserve)\s+(?:the\s+)?source\s+(?:unchanged|untouched)|Do not (?:change|modify) (?:the\s+)?source', statement, re.I):
            continue
        grouped = re.fullmatch(r'group rows by (' + _WORD + r'),?\s+and for each group (sum|total|average|mean|minimum|maximum|min|max) (' + _WORD + r')', statement, re.I)
        if grouped:
            if query is not None or requested is not None:
                raise ValueError('Select one analytical output operation.')
            query = _compositional_request('In ' + table_name + ', report the ' + grouped[2] + ' of ' + grouped[3] + ' grouped by ' + grouped[1], catalog)
            continue
        derived = re.fullmatch(r'For each row,\s*define (' + _WORD + r') as (' + _WORD + r') (plus|minus|times|multiplied by) (' + _WORD + r') and return (' + _WORD + r') for every row in (?:its|their|the) original (?:row )?order', statement, re.I)
        if derived:
            if derived[1].casefold() != derived[5].casefold() or query is not None or requested is not None:
                raise ValueError('Return the exact supplied row definition as the sole output.')
            operator = {'plus': '+', 'minus': '-', 'times': '*', 'multiplied by': '*'}[derived[3].casefold()]
            expression = catalog.field(table, derived[2]) + ' ' + operator + ' ' + catalog.field(table, derived[4])
            query = catalog.action('SELECT ' + expression + ' AS ' + _quote(derived[1]) + ' FROM ' + _quote(table['alias']) + ' ORDER BY ' + _row_order(table), table)
            continue
        predicate = re.fullmatch(r'(?:a|an|the)\s+(' + _WORD + r')\s+row means (.+)', statement, re.I)
        if predicate:
            label = predicate[1].casefold()
            if label in predicates or label in definitions:
                raise ValueError('Define each analytical label exactly once.')
            predicates[label] = _predicate(predicate[2], catalog, table)
            continue
        definition = re.fullmatch(r'(?:Define\s+)?(' + _WORD + r'(?:\s+count)?)\s+(?:as|means|is)\s+(.+)', statement, re.I)
        if definition:
            label = definition[1].casefold()
            if label in definitions or label in predicates:
                raise ValueError('Define each analytical label exactly once.')
            definitions[label] = _measure_definition(definition[2], catalog, table)
            continue
        inline = re.fullmatch(r'(?:Return|Compute|Calculate|Get)\s+(?:the\s+)?(' + _WORD + r')\s+(' + _WORD + r'),\s*meaning\s+(.+)', statement, re.I)
        if inline:
            label = inline[1].casefold()
            if label in definitions or requested is not None or query is not None:
                raise ValueError('Select one unambiguous supplied definition and output.')
            expression, column = _measure_definition(inline[3], catalog, table)
            if catalog.column(table, inline[2]) != column:
                raise ValueError('The requested column and supplied definition select different columns.')
            definitions[label] = (expression, column)
            requested = (label, column)
            continue
        filtered = re.fullmatch(r'Count\s+(?:the\s+)?(' + _WORD + r')\s+rows\s+using only (?:that|the) supplied definition', statement, re.I)
        if filtered:
            if requested is not None or query is not None:
                raise ValueError('Select one analytical output operation.')
            requested = ('predicate:' + filtered[1].casefold(), None)
            continue
        output = re.fullmatch(r'(?:Return|Compute|Calculate|Get)\s+(?:the\s+|that\s+)?(' + _WORD + r'(?:\s+count)?)(?:\s+(' + _WORD + r'))?', statement, re.I)
        if output:
            if requested is not None or query is not None:
                raise ValueError('Select one analytical output operation.')
            requested = (output[1].casefold(), output[2])
            continue
        raise ValueError('Unsupported material in the complete analytical request: ' + statement)
    if query is not None:
        if definitions or predicates:
            raise ValueError('Every supplied definition must belong to the requested output.')
        return query
    if requested is None:
        raise ValueError('State the analytical output to compute from the supplied definition.')
    label, requested_column = requested
    if label.startswith('predicate:'):
        label = label.split(':', 1)[1]
        if set(predicates) != {label} or definitions:
            raise ValueError('Count the exact supplied row predicate without unused definitions.')
        return catalog.action('SELECT COUNT(*) AS rows FROM ' + _quote(table['alias']) + ' WHERE ' + predicates[label], table)
    if set(definitions) != {label} or predicates:
        raise ValueError('Return the exact supplied measure without unused definitions.')
    expression, defined_column = definitions[label]
    if requested_column and catalog.column(table, requested_column) != defined_column:
        raise ValueError('The requested column and supplied definition select different columns.')
    return catalog.action('SELECT ' + expression + ' AS ' + _quote(label.replace(' ', '_')) + ' FROM ' + _quote(table['alias']), table)


def compile_table_request(clause, workspace, options=None):
    """Return one fully grounded action, None for other domains, or clarify.

    Call on the complete request before generic action splitting: join projections,
    explicit formulas and filter/order operations can themselves contain sentences.
    No prefix-only match is permitted to hide a subsequent material instruction.
    """
    if not isinstance(clause, str) or not 1 <= len(clause) <= 4096:
        raise ValueError('Analytical request must contain 1 to 4096 characters.')
    text = re.sub(r'^\s*(?:please\s+)?(?:(?:could|would|can|will)\s+you\s+)?(?:please\s+)?', '', clause.strip(), flags=re.I).rstrip(' .?!')
    def match(pattern):
        return re.fullmatch(pattern, text, re.I)

    options = options or {}
    if (options.get('query') is not None and options.get('sources')
            and match(r'(?:Analyze|Analyse) (?:the |this |these |selected )?tables?(?: using (?:the )?(?:supplied|provided|structured) query)?')):
        return {'kind': 'analyze_tables', 'sources': options['sources'], 'query': options['query']}
    schemas = workspace.get('table_schemas', {})
    if not schemas:
        return None
    catalog = _Catalog(schemas, (options.get('constraints') or {}).get('exclude', []))

    from .workspace_table_queries import compile_workspace_table_request
    workspace_query = compile_workspace_table_request(text, catalog)
    if workspace_query is not None:
        return workspace_query

    natural = _natural_request(text, catalog)
    if natural is not None:
        return natural

    composed = _compositional_request(text, catalog)
    if composed is not None:
        return composed

    m = match(r'(?:How many (?:rows of data|data rows|rows) are in|Count (?:the )?(?:data )?rows (?:in|of)) (' + _TABLE + r')')
    if m:
        table = catalog.table(m[1])
        return catalog.action('SELECT COUNT(*) AS rows FROM ' + _quote(table['alias']), table)

    m = match(r'(?:Show|List|Summarize|Inspect) (?:the )?(?:columns|schema) (?:in|of|for) (' + _TABLE + r')')
    if m:
        table = catalog.table(m[1])
        return {'kind': 'inspect', 'operation': 'table_schema', 'paths': [table['path']], 'request': clause}

    m = match(r'(?:Show|List|Summarize|Inspect) (?:the )?(' + _TABLE + r') (?:columns|schema)')
    if m:
        table = catalog.table(m[1])
        return {'kind': 'inspect', 'operation': 'table_schema', 'paths': [table['path']], 'request': clause}

    m = match(r'(?:Analyze|Analyse) (?:the )?(' + _TABLE + r') (sum|total|average|mean|min|minimum|max|maximum) (?:of )?(' + _WORD + r')')
    if m:
        table = catalog.table(m[1])
        operation = {'total': 'SUM', 'average': 'AVG', 'mean': 'AVG', 'minimum': 'MIN', 'maximum': 'MAX'}.get(m[2].lower(), m[2].upper())
        return catalog.action('SELECT ' + operation + '(' + catalog.field(table, m[3])
                              + ') AS value FROM ' + _quote(table['alias']), table)

    m = match(r'(?:(?:Give|Show|Report|What is) (?:the )?)?(sum|total|average|mean|min|minimum|max|maximum) '
              r'(?:of )?(' + _WORD + r') (?:in|from|of) (' + _TABLE + r')')
    if m:
        table = catalog.table(m[3])
        operation = {'total': 'SUM', 'average': 'AVG', 'mean': 'AVG', 'minimum': 'MIN', 'maximum': 'MAX'}.get(m[1].lower(), m[1].upper())
        return catalog.action('SELECT ' + operation + '(' + catalog.field(table, m[2])
                              + ') AS value FROM ' + _quote(table['alias']), table)

    # Explicit equijoins with projection and a declared unmatched-row policy.
    m = match(r'Join (' + _TABLE + r') to (' + _TABLE + r') on (' + _WORD + r')\s*=\s*(' + _WORD
              + r') and list (' + _TABLE + r') (' + _WORD + r') with (' + _TABLE + r') (' + _WORD
              + r')(?:[.;]\s*Exclude unmatched (' + _TABLE + r'))?')
    if m:
        left, right = catalog.table(m[1]), catalog.table(m[2])
        if catalog.table(m[5]) is not left or catalog.table(m[7]) is not right:
            raise ValueError('Projection tables must be the selected join inputs.')
        if m[9] and catalog.table(m[9]) is not left:
            raise ValueError('Select which unmatched input rows to exclude.')
        join = catalog.joined(left, right, m[3], m[4])
        return catalog.action('SELECT ' + catalog.field(left, m[6]) + ', ' + catalog.field(right, m[8])
                              + ' FROM ' + join + ' ORDER BY ' + _row_order(left), left, right)

    m = match(r'Which (' + _TABLE + r') IDs occur in (' + _TABLE + r') but not (' + _TABLE + r')')
    if m:
        child, parent = catalog.table(m[2]), catalog.table(m[3])
        if catalog.table(m[1]) is not parent:
            raise ValueError('Identify the relation whose IDs should be compared.')
        _, foreign, key = catalog.relation(child, parent)
        return catalog.action('SELECT DISTINCT ' + catalog.field(child, foreign) + ' FROM '
                              + catalog.joined(child, parent, foreign, key, outer=True) + ' WHERE '
                              + catalog.field(parent, key) + ' IS NULL ORDER BY ' + _row_order(child), child, parent)

    m = match(r'Total (' + _TABLE + r') by (' + _WORD + r')')
    if m:
        table = catalog.table(m[1]); grouping = catalog.field(table, m[2])
        return catalog.action('SELECT ' + grouping + ', SUM(' + catalog.field(table, 'total')
                              + ') AS total FROM ' + _quote(table['alias']) + ' GROUP BY ' + grouping
                              + ' ORDER BY MIN(' + _row_order(table) + ')', table)

    m = match(r'For each named (' + _TABLE + r'), count matching (' + _TABLE
              + r'), including zero for a (' + _TABLE + r') with none')
    if m:
        parent, child = catalog.table(m[1]), catalog.table(m[2])
        if catalog.table(m[3]) is not parent:
            raise ValueError('Select the table whose absent matches should count as zero.')
        _, foreign, key = catalog.relation(child, parent)
        name = catalog.field(parent, 'name')
        return catalog.action('SELECT ' + name + ', COUNT(' + catalog.field(child, foreign)
                              + ') AS count FROM ' + catalog.joined(parent, child, key, foreign, outer=True)
                              + ' GROUP BY ' + catalog.field(parent, key) + ', ' + name
                              + ' ORDER BY MIN(' + _row_order(parent) + ')', parent, child)

    m = match(r'Which (' + _VALUE + r')-(' + _WORD + r') (' + _TABLE + r') have (' + _TABLE
              + r')(?:[?.]\s*Use (' + _TABLE + r') IDs to match)?')
    if m:
        parent, child = catalog.table(m[3]), catalog.table(m[4])
        if m[5] and catalog.table(m[5]) is not parent:
            raise ValueError('The specified matching IDs refer to another table.')
        _, foreign, key = catalog.relation(child, parent)
        return catalog.action('SELECT DISTINCT ' + catalog.field(parent, key) + ', ' + catalog.field(parent, 'name')
                              + ' FROM ' + catalog.joined(parent, child, key, foreign) + ' WHERE '
                              + catalog.field(parent, m[2]) + ' = ' + _literal(m[1])
                              + ' ORDER BY ' + _row_order(parent), parent, child)

    m = match(r'Compare (' + _VALUE + r') and (' + _VALUE + r') by the sum of their (' + _TABLE + r') (' + _WORD + r')')
    if m:
        child = catalog.table(m[3]); parent, foreign, key = catalog.relation(child)
        name = catalog.field(parent, 'name'); first, second = _literal(m[1]), _literal(m[2])
        return catalog.action('SELECT ' + name + ', COALESCE(SUM(' + catalog.field(child, m[4])
                              + '), 0) AS total FROM ' + catalog.joined(parent, child, key, foreign, outer=True)
                              + ' WHERE ' + name + ' IN (' + first + ', ' + second + ') GROUP BY '
                              + catalog.field(parent, key) + ', ' + name + ' ORDER BY CASE WHEN '
                              + name + ' = ' + first + ' THEN 0 ELSE 1 END', parent, child)

    m = match(r'List (' + _TABLE + r') names that never appear on an? (' + _TABLE + r')')
    if m:
        parent, child = catalog.table(m[1]), catalog.table(m[2])
        _, foreign, key = catalog.relation(child, parent)
        return catalog.action('SELECT ' + catalog.field(parent, 'name') + ' FROM '
                              + catalog.joined(parent, child, key, foreign, outer=True) + ' WHERE '
                              + catalog.field(child, foreign) + ' IS NULL ORDER BY ' + _row_order(parent), parent, child)

    m = match(r'Define (?:' + _WORD + r'\s+)?value as (' + _WORD + r') (?:times|multiplied by) (' + _WORD
              + r')[.;]\s*What is its total')
    if m:
        table = catalog.by_columns(m.groups())
        return catalog.action('SELECT SUM(' + catalog.field(table, m[1]) + ' * ' + catalog.field(table, m[2])
                              + ') AS total FROM ' + _quote(table['alias']), table)

    m = match(r'(?:For each row,\s*)?multiply (' + _WORD + r') by (' + _WORD
              + r') and (?:give|report) the sum of (?:those|the) products')
    if m:
        table = catalog.by_columns(m.groups())
        product = catalog.field(table, m[1]) + ' * ' + catalog.field(table, m[2])
        action = catalog.action('SELECT SUM(' + product + ') AS total FROM ' + _quote(table['alias']), table)
        action['detail_queries'] = ['SELECT ' + product + ' AS product FROM ' + _quote(table['alias'])
                                    + ' ORDER BY ' + _row_order(table)]
        return action

    m = match(r'Order (?:the )?(' + _TABLE + r') by (?:numeric )?(' + _WORD + r') (ascending|descending)')
    if m:
        table = catalog.table(m[1])
        return catalog.action('SELECT ' + catalog.field(table, 'name') + ' FROM ' + _quote(table['alias'])
                              + ' ORDER BY ' + catalog.field(table, m[2]) + (' DESC' if m[3].lower() == 'descending' else ' ASC')
                              + ', ' + _row_order(table), table)

    m = match(r'How many days separate (' + _VALUE + r') and (' + _VALUE + r') in (' + _TABLE
              + r')[?;.]\s*Subtract their (' + _WORD + r') numbers')
    if m:
        table = catalog.table(m[3]); name, day = catalog.field(table, 'name'), catalog.field(table, m[4])
        first, second = _literal(m[1]), _literal(m[2])
        return catalog.action('SELECT ABS(MAX(CASE WHEN ' + name + ' = ' + second + ' THEN ' + day
                              + ' END) - MAX(CASE WHEN ' + name + ' = ' + first + ' THEN ' + day
                              + ' END)) AS days FROM ' + _quote(table['alias']) + ' WHERE ' + name
                              + ' IN (' + first + ', ' + second + ')', table)

    m = match(r'Using matched (' + _TABLE + r') only, sum (' + _WORD + r') for the (' + _VALUE + r') (' + _WORD + r')')
    if m:
        child = catalog.table(m[1]); parent, foreign, key = catalog.relation(child)
        return catalog.action('SELECT SUM(' + catalog.field(child, m[2]) + ') AS total FROM '
                              + catalog.joined(child, parent, foreign, key) + ' WHERE '
                              + catalog.field(parent, m[4]) + ' = ' + _literal(m[3]), child, parent)

    m = match(r'Match (' + _TABLE + r') and (' + _TABLE + r') by exact (' + _WORD
              + r') and list each (' + _TABLE + r') (' + _WORD + r')')
    if m:
        left, right = catalog.table(m[1]), catalog.table(m[2])
        if catalog.table(m[4]) is not left:
            raise ValueError('Select the table whose matching values should be listed.')
        return catalog.action('SELECT ' + catalog.field(left, m[3]) + ', ' + catalog.field(right, m[5])
                              + ' FROM ' + catalog.joined(left, right, m[3], m[3])
                              + ' ORDER BY ' + _row_order(left), left, right)

    m = match(r'Filter (' + _TABLE + r') to (positive|negative|nonnegative) (' + _WORD
              + r'),? (?:then )?order by (' + _WORD + r') (ascending|descending)')
    if m:
        table = catalog.table(m[1]); op = {'positive': ' > 0', 'negative': ' < 0', 'nonnegative': ' >= 0'}[m[2].lower()]
        fields = ', '.join(catalog.field(table, c) for c in table['columns'])
        return catalog.action('SELECT ' + fields + ' FROM ' + _quote(table['alias']) + ' WHERE '
                              + catalog.field(table, m[3]) + op + ' ORDER BY ' + catalog.field(table, m[4])
                              + (' DESC' if m[5].lower() == 'descending' else ' ASC') + ', ' + _row_order(table), table)

    m = match(r'List each (' + _TABLE + r') with a matched (' + _TABLE + r') name or null when no (' + _TABLE + r') exists')
    if m:
        child, parent = catalog.table(m[1]), catalog.table(m[2])
        if catalog.table(m[3]) is not parent:
            raise ValueError('Select the missing match whose name should be null.')
        _, foreign, key = catalog.relation(child, parent)
        return catalog.action('SELECT ' + catalog.field(child, 'id') + ', ' + catalog.field(parent, 'name')
                              + ' FROM ' + catalog.joined(child, parent, foreign, key, outer=True)
                              + ' ORDER BY ' + _row_order(child), child, parent)

    m = match(r'For each (' + _WORD + r'), count (' + _TABLE + r')(?: rather than (' + _TABLE + r'))?')
    if m:
        table = catalog.table(m[2]); grouping = catalog.field(table, m[1])
        if m[3]:
            excluded = catalog.table(m[3])
            if excluded is table:
                raise ValueError('The included and excluded count sources are the same.')
        return catalog.action('SELECT ' + grouping + ', COUNT(*) AS count FROM ' + _quote(table['alias'])
                              + ' GROUP BY ' + grouping + ' ORDER BY MIN(' + _row_order(table) + ')', table)

    m = match(r'Find the difference between (' + _VALUE + r') (' + _TABLE + r') value and (' + _VALUE + r') (' + _TABLE
              + r') value[;.]\s*value means (' + _WORD + r') times (' + _WORD + r')')
    if m:
        table = catalog.table(m[2])
        if catalog.table(m[4]) is not table:
            raise ValueError('Specify a supported comparison within one selected table.')
        name = catalog.field(table, 'item'); value = catalog.field(table, m[5]) + ' * ' + catalog.field(table, m[6])
        first, second = _literal(m[1]), _literal(m[3])
        return catalog.action('SELECT SUM(CASE WHEN ' + name + ' = ' + first + ' THEN ' + value
                              + ' ELSE 0 END) - SUM(CASE WHEN ' + name + ' = ' + second + ' THEN ' + value
                              + ' ELSE 0 END) AS value FROM ' + _quote(table['alias']) + ' WHERE '
                              + name + ' IN (' + first + ', ' + second + ')', table)

    m = match(r'Show (' + _TABLE + r') greater than ([+-]?\d+(?:\.\d+)?) in their original row order, '
              r'along with matched names; keep unmatched rows as null')
    if m:
        child = catalog.table(m[1]); parent, foreign, key = catalog.relation(child)
        return catalog.action('SELECT ' + catalog.field(child, 'id') + ', ' + catalog.field(parent, 'name')
                              + ' FROM ' + catalog.joined(child, parent, foreign, key, outer=True) + ' WHERE '
                              + catalog.field(child, 'total') + ' > ' + m[2] + ' ORDER BY ' + _row_order(child), child, parent)

    # Analytical language with unresolved material semantics must not fall through
    # into a generic file listing or a remembered-fact answer.
    analytical = re.match(r'^(?:analyze|analyse|join|match|relate|define|filter|order|total|using matched|for each|multiply|count (?:the )?(?:data )?rows)\b', text, re.I)
    mentions_table = any(re.search(r'\b' + re.escape(_singular(t['stem'])) + r's?\b', text, re.I) for t in catalog.tables)
    if analytical or (mentions_table and re.match(r'^(?:which|compare|list|find|show|how many)\b', text, re.I)):
        if re.search(r'\bbest\b', text, re.I):
            raise ValueError('What measure defines best performance?')
        if re.fullmatch(r'relate\s+(?:the\s+)?tables', text, re.I):
            raise ValueError('Which tables, join keys and output should be used?')
        if re.fullmatch(r'analy[sz]e\s+(?:the\s+)?table(?:\s+for me)?', text, re.I):
            raise ValueError('Which table and which calculation or question should be analyzed?')
        raise ValueError('Provide the exact analytical columns, equality keys and complete business definition.')
    return None
