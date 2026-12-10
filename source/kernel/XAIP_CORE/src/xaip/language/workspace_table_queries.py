"""Pure workspace query productions and bounded verified-row derivations.

No file, facade, agent or evaluator access lives here. Query inputs are observed
schemas; derived-row inputs must be verified SELECT results supplied by runtime.
"""
from __future__ import annotations

import copy
import math
import re


_WORD = r'[A-Za-z][A-Za-z0-9_]*'
_TABLE = r'(?:"[^"\n]+"|[\w./-]+)'
_ENTITY = r'(?:"[^"\n]+"|[\w ]+?)'
_NUMBERS = {'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5,
            'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10}

# Owner-authorized authored native curriculum: stock/inventory row value means
# quantity times unit price. These vocabulary aliases are authored here, rather
# than selected from answer data. Exactly one observed quantity and price field
# must fit; generic value, sales and other business labels gain no definition.
_INVENTORY_FIELDS = {'quantity': {'quantity', 'qty', 'units'},
                     'unit_price': {'price', 'unit_price', 'cost', 'unit_cost'}}


def _inventory_definition(table):
    bindings = {}
    for role, vocabulary in _INVENTORY_FIELDS.items():
        choices = [name for name in table['columns'] if name.casefold() in vocabulary]
        if len(choices) != 1:
            raise ValueError('Select unambiguous quantity and unit-price columns for native inventory value.')
        bindings[role] = choices[0]
    return bindings


def compile_workspace_table_request(text, catalog):
    # Imported lazily because the parent grammar supplies this catalog.
    from .table_semantics import _quote, _literal, _row_order, _predicate, _singular

    def match(pattern):
        return re.fullmatch(pattern, text, re.I)

    m = match(r'Use only the first (\d+|' + '|'.join(_NUMBERS) + r') (' + _TABLE
              + r')[.;]\s*Compute their mean (' + _WORD + r') as sum divided by row count, '
              r'then identify (?:(' + _WORD + r') with )?(' + _WORD + r') strictly above that mean')
    if m:
        count = _NUMBERS.get(m[1].casefold(), int(m[1]) if m[1].isdigit() else 0)
        if not 1 <= count <= 1000:
            raise ValueError('Select a bounded prefix of 1 to 1000 data rows.')
        table = catalog.table(m[2])
        column = catalog.column(table, m[3])
        if catalog.column(table, m[5]) != column:
            raise ValueError('The mean and above-mean selection must use the same explicit column.')
        field, order = catalog.field(table, column), _row_order(table)
        selected = order + ' <= ' + str(count)
        query = ('SELECT SUM(CASE WHEN ' + selected + ' THEN ' + field + ' END) * 1.0 / '
                 'COUNT(CASE WHEN ' + selected + ' THEN 1 END) AS mean FROM ' + _quote(table['alias']))
        action = catalog.action(query, table)
        projection = field
        if m[4]:
            if _singular(m[4]) == _singular(table['stem']):
                identity = catalog.column(table, 'id')
            else:
                identity = catalog.column(table, m[4])
            if identity == column: raise ValueError('Select a distinct explicit row identity and measured column.')
            projection = catalog.field(table, identity) + ', ' + field
        action['detail_queries'] = ['SELECT ' + projection + ' FROM ' + _quote(table['alias'])
                                    + ' ORDER BY ' + order + ' LIMIT ' + str(count)]
        action['result_processing'] = [{'kind': 'above_scalar', 'target_result': 0,
            'value_column': column, 'scalar_result': 1, 'scalar_column': 'mean'}]
        return action

    m = match(r'Using the original row order, show (.+?) for rows with (.+?);\s*'
              r'afterward give the count of selected rows(?: (?:in|from) (' + _TABLE + r'))?')
    if m:
        names = re.split(r'\s*,\s*|\s+and\s+', m[1], flags=re.I)
        if not names or any(re.fullmatch(_WORD, name) is None for name in names):
            raise ValueError('Select the exact output columns for the row selection.')
        # Every predicate column is grounded by _predicate. Probe complete
        # candidates, retaining ambiguity if more than one observed table fits.
        candidates = [catalog.table(m[3])] if m[3] else catalog.tables
        choices = []
        for table in candidates:
            try:
                fields = ', '.join(catalog.field(table, name) for name in names)
                predicate = _predicate(m[2], catalog, table)
            except ValueError:
                continue
            choices.append((table, fields, predicate))
        if len(choices) != 1:
            raise ValueError('Select one exact table and complete column comparisons for these rows.')
        table, fields, predicate = choices[0]
        source = ' FROM ' + _quote(table['alias']) + ' WHERE ' + predicate
        action = catalog.action('SELECT COUNT(*) AS rows' + source, table)
        action['detail_queries'] = ['SELECT ' + fields + source + ' ORDER BY ' + _row_order(table)]
        return action

    m = match(r'Compare the (' + _ENTITY + r')-to-(' + _ENTITY + r') gap with the ('
              + _ENTITY + r')-to-(' + _ENTITY + r') gap, using numeric (' + _WORD
              + r'), and say which is longer and by how much(?: (?:in|from) (' + _TABLE + r'))?')
    if m:
        table = catalog.table(m[6]) if m[6] else catalog.by_columns(['name', m[5]])
        name, numeric = catalog.field(table, 'name'), catalog.field(table, m[5])
        fields, counts = [], []
        for index, value in enumerate(m.groups()[:4]):
            condition = name + ' = ' + _literal(value)
            fields.append('MAX(CASE WHEN ' + condition + " AND typeof(" + numeric
                          + ") IN ('integer', 'real') THEN " + numeric + ' END)')
            counts.append('COUNT(CASE WHEN ' + condition + ' THEN 1 END) AS endpoint_' + str(index))
        query = ('SELECT ABS(' + fields[1] + ' - ' + fields[0] + ') AS first_gap, ABS('
                 + fields[3] + ' - ' + fields[2] + ') AS second_gap, ' + ', '.join(counts)
                 + ' FROM ' + _quote(table['alias']))
        action = catalog.action(query, table)
        action['result_processing'] = [{'kind': 'compare_intervals', 'target_result': 0,
            'count_columns': ['endpoint_' + str(index) for index in range(4)],
            'first_label': m[1].strip('"') + '-to-' + m[2].strip('"'),
            'second_label': m[3].strip('"') + '-to-' + m[4].strip('"')}]
        return action

    # An explicit row expression grants arithmetic semantics; its label alone
    # never does. The observed value-column form below also needs no definition.
    highest = match(r'For (' + _TABLE + r'), define (?:' + _WORD + r' )?value as ('
                    + _WORD + r') (times|multiplied by) (' + _WORD + r')[.;]\s*'
                    r'Return the highest-value (' + _WORD + r') and all ties, excluding rows with zero (' + _WORD + r')')
    cumulative = match(r'Calculate (?:total )?value by (' + _TABLE + r') row[.;]\s*'
                       r'value means (' + _WORD + r') (times|multiplied by) (' + _WORD
                       + r')[.;]\s*Exclude zero (' + _WORD + r'), sort the remaining ('
                       + _WORD + r') by value (ascending|descending), and give cumulative value in that order')
    observed_value = match(r'Calculate (?:total )?(' + _WORD + r') by (' + _TABLE
                           + r') row[.;]\s*Exclude zero (' + _WORD + r'), sort the remaining ('
                           + _WORD + r') by \1 (ascending|descending), and give cumulative \1 in that order')
    native_value = match(r'Calculate (?:total )?(?:(stock|inventory) )?value by (' + _TABLE
                         + r') row[.;]\s*Exclude zero (' + _WORD + r'), sort the remaining ('
                         + _WORD + r') by value (ascending|descending), and give cumulative value in that order')
    native_bindings = None
    if native_value and not highest and not cumulative:
        table = catalog.table(native_value[2])
        # An observed value column retains its explicit schema meaning. A
        # curriculum definition is needed only when that column is absent.
        has_value = any(name.casefold() == 'value' for name in table['columns'])
        if not has_value and (native_value[1] or _singular(table['stem']) in ('stock', 'inventory')):
            native_bindings = _inventory_definition(table)
        elif native_value[1] and not has_value:
            raise ValueError('Supply the complete stock/inventory row-value definition.')
    if highest or cumulative or observed_value or native_bindings:
        if highest:
            table = catalog.table(highest[1]); left, right = highest[2], highest[4]
            identity, excluded, operation, direction = highest[5], highest[6], 'highest_ties', None
            value_name = 'value'
        elif cumulative:
            table = catalog.table(cumulative[1]); left, right = cumulative[2], cumulative[4]
            excluded, identity, direction = cumulative[5], cumulative[6], cumulative[7]
            operation, value_name = 'cumulative_sum', 'value'
        elif native_bindings:
            left, right = native_bindings['quantity'], native_bindings['unit_price']
            excluded, identity, direction = native_value[3], native_value[4], native_value[5]
            operation, value_name = 'cumulative_sum', 'value'
        else:
            table = catalog.table(observed_value[2]); left = right = None
            excluded, identity, direction = observed_value[3], observed_value[4], observed_value[5]
            operation, value_name = 'cumulative_sum', catalog.column(table, observed_value[1])
        identifier = catalog.column(table, identity)
        if identifier.casefold() in (value_name.casefold(), 'cumulative'):
            raise ValueError('Select distinct identity, value and cumulative output columns.')
        if left:
            first, second = catalog.field(table, left), catalog.field(table, right)
            expression = ("CASE WHEN typeof(" + first + ") IN ('integer', 'real') AND typeof("
                          + second + ") IN ('integer', 'real') THEN " + first + ' * ' + second + ' END')
        else:
            expression = catalog.field(table, value_name)
        filter_column = catalog.field(table, excluded)
        # Numeric nonzero includes negative quantities. Do not reinterpret it as
        # positive-only stock; that is a different explicit predicate.
        query = ('SELECT ' + catalog.field(table, identifier) + ', ' + expression + ' AS '
                 + _quote(value_name) + ' FROM ' + _quote(table['alias']) + ' WHERE '
                 + '(' + filter_column + ' != 0 OR ' + filter_column + ' IS NULL) ORDER BY ')
        query += (_quote(value_name) + (' DESC' if direction.casefold() == 'descending' else ' ASC') + ', ') if direction else ''
        query += _row_order(table)
        action = catalog.action(query, table)
        action['result_processing'] = [{'kind': operation, 'target_result': 0, 'value_column': value_name}]
        if operation == 'cumulative_sum': action['result_processing'][0]['output_column'] = 'cumulative'
        if native_bindings:
            action['semantic_origin'] = {'kind': 'authored_native_curriculum',
                'definition': 'inventory_row_value = quantity * unit_price', 'bindings': native_bindings}
        return action

    comparison = match(r'For each (' + _TABLE + r'), compare summed matched (' + _TABLE
                       + r')(?: (' + _WORD + r'))? with (' + _TABLE + r') by exact ('
                       + _WORD + r');\s*include (' + _TABLE + r') without (' + _TABLE
                       + r') as total zero and report actual minus (' + _WORD + r')')
    reached = match(r'For (' + _ENTITY + r') (' + _TABLE + r') only, join their (' + _TABLE
                    + r') and (' + _TABLE + r') sums;\s*label a (' + _TABLE
                    + r') (' + _WORD + r') when actual is at least (' + _WORD
                    + r'), with a missing (' + _TABLE + r') sum defined as zero')
    if comparison or reached:
        if comparison:
            parent, child, target = catalog.table(comparison[1]), catalog.table(comparison[2]), catalog.table(comparison[4])
            if catalog.table(comparison[6]) is not parent or catalog.table(comparison[7]) is not child:
                raise ValueError('The declared zero-fill sources differ from the selected relation.')
            measure, equality, target_column = comparison[3] or 'total', comparison[5], comparison[8]
            region, label = None, None
        else:
            parent, child, target = catalog.table(reached[2]), catalog.table(reached[4]), catalog.table(reached[3])
            if catalog.table(reached[5]) is not parent or catalog.table(reached[8]) is not child:
                raise ValueError('The declared threshold sources differ from the selected relation.')
            measure, equality, target_column = 'total', 'name', reached[7]
            region, label = reached[1], reached[6]
        _, foreign, key = catalog.relation(child, parent)
        # Exact name is an explicit shared equality key. For a region-filtered
        # request the target's observed name is the only supported name join.
        name = catalog.field(parent, equality)
        actual = 'COALESCE(SUM(' + catalog.field(child, measure) + '), 0)'
        threshold = 'MAX(' + catalog.field(target, target_column) + ')'
        fields = name + ', ' + actual + ' AS actual, ' + threshold + ' AS ' + _quote(target_column)
        fields += (', CASE WHEN ' + actual + ' >= ' + threshold + ' THEN 1 ELSE 0 END AS ' + _quote(label)) if label else ', ' + actual + ' - ' + threshold + ' AS difference'
        fields += ', COUNT(DISTINCT ' + _row_order(target) + ') AS target_matches'
        fields += (', MIN(CASE WHEN ' + catalog.field(child, foreign) + ' IS NULL OR typeof('
                   + catalog.field(child, measure) + ") IN ('integer', 'real') THEN 1 ELSE 0 END) AS valid_actual")
        source = (catalog.joined(parent, child, key, foreign, outer=True) + ' LEFT JOIN '
                  + _quote(target['alias']) + ' ON ' + name + ' = ' + catalog.field(target, equality))
        query = 'SELECT ' + fields + ' FROM ' + source
        if region is not None:
            query += ' WHERE ' + catalog.field(parent, 'region') + ' = ' + _literal(region)
        query += ' GROUP BY ' + _row_order(parent) + ', ' + name + ' ORDER BY MIN(' + _row_order(parent) + ')'
        action = catalog.action(query, parent, child, target)
        action['result_processing'] = [{'kind': 'require_single_match', 'target_result': 0,
            'count_columns': ['target_matches', 'valid_actual'], 'numeric_columns': ['actual', target_column],
            'boolean_columns': [label] if label else []}]
        return action

    # New analytical headers must not escape into generic listing or memory.
    if re.match(r'^(?:Use only the first|Using the original row order|Compare the .+-to-|Calculate .+ by .+ row)\b', text, re.I):
        raise ValueError('Provide the complete bounded analytical operation and explicit definitions.')
    return None


def _numeric(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError('Every essential analytical value must be finite and numeric.')
    return value


class TableProcessingError(ValueError):
    """Analytical refusal with the row-work successfully charged before failure."""

    def __init__(self, message, *, processing_steps):
        super().__init__(message)
        self.processing_steps = processing_steps


def process_table_results(results, operations, *, max_steps=100000):
    """Return aligned truthful derived records and bounded row-work count.

    Runtime remains responsible for source identity, shared candidate/time/step
    accounting and refusing budget exhaustion. Original inputs remain unchanged.
    No dynamically supplied expressions or callable operations are evaluated.
    A modified row set is never advertised as the original SELECT's result.
    Changed records have a distinct derived schema and retain every original
    source result unchanged with the complete reproducible processing trace.
    """
    steps = 0

    def failure(message):
        return TableProcessingError(message, processing_steps=steps)

    def numeric_value(value):
        try:
            return _numeric(value)
        except ValueError as error:
            raise failure(str(error)) from error

    if type(max_steps) is not int or not 0 <= max_steps <= 1000000:
        raise failure('Invalid analytical row-processing step budget.')
    if not isinstance(results, list) or not 1 <= len(results) <= 24:
        raise failure('Analytical processing requires bounded verified results.')
    if not isinstance(operations, list) or len(operations) > 8:
        raise failure('Analytical processing requires bounded typed operations.')
    if not operations:
        return results, 0
    for result in results:
        if (not isinstance(result, dict) or result.get('verified') is not True
                or not isinstance(result.get('rows'), list) or len(result['rows']) > 10000
                or any(not isinstance(row, dict) or len(row) > 64 for row in result['rows'])):
            raise failure('Analytical processing requires verified bounded SELECT rows.')
    output = copy.deepcopy(results)

    def charge(amount=1):
        nonlocal steps
        if steps + amount > max_steps:
            raise failure('Analytical row-processing step budget exhausted.')
        steps += amount

    def selected(index):
        if type(index) is not int or not 0 <= index < len(output):
            raise failure('Select a valid verified analytical result index.')
        return output[index]

    def column(value):
        if not isinstance(value, str) or re.fullmatch(_WORD, value) is None or len(value) > 64:
            raise failure('Select a bounded analytical processing column.')
        return value

    for operation in operations:
        if not isinstance(operation, dict):
            raise failure('Supply a typed analytical processing operation.')
        kind = operation.get('kind')
        required = {'kind', 'target_result'}
        if kind in ('highest_ties', 'cumulative_sum', 'above_scalar'):
            required |= {'value_column'}
            if kind == 'cumulative_sum': required |= {'output_column'}
            if kind == 'above_scalar': required |= {'scalar_result', 'scalar_column'}
        elif kind == 'compare_intervals':
            required |= {'count_columns', 'first_label', 'second_label'}
        elif kind == 'require_single_match':
            required |= {'count_columns', 'numeric_columns', 'boolean_columns'}
        else:
            raise failure('Unsupported analytical row-processing kind.')
        if set(operation) != required:
            raise failure('Supply every exact slot of the analytical processing operation.')
        result = selected(operation['target_result'])
        rows = result['rows']
        charge()
        if kind in ('highest_ties', 'cumulative_sum', 'above_scalar'):
            value_column = column(operation['value_column'])
            if any(value_column not in row for row in rows):
                raise failure('The selected analytical value column is missing.')
            values = []
            for row in rows:
                charge()
                value = row[value_column]
                if value is None and kind == 'above_scalar':
                    values.append(None)
                else:
                    values.append(numeric_value(value))
            if kind == 'highest_ties':
                maximum = max(values, default=None)
                result['rows'] = [row for row, value in zip(rows, values) if value == maximum]
                charge(len(rows))
            elif kind == 'cumulative_sum':
                output_column = column(operation['output_column'])
                if output_column in result.get('columns', []) or any(output_column in row for row in rows):
                    raise failure('The cumulative output column would replace an existing value.')
                total = 0
                for row, value in zip(rows, values):
                    charge()
                    total = numeric_value(total + value)
                    row[output_column] = total
                result['columns'] = list(result['columns']) + [output_column]
            else:
                scalar_result = selected(operation['scalar_result'])
                scalar_column = column(operation['scalar_column'])
                if len(scalar_result['rows']) != 1 or scalar_column not in scalar_result['rows'][0]:
                    raise failure('The supplied mean must be one verified scalar result.')
                mean = scalar_result['rows'][0][scalar_column]
                if mean is None:
                    if any(value is not None for value in values):
                        raise failure('A numeric mean is required for nonempty analytical values.')
                    result['rows'] = []
                else:
                    mean = numeric_value(mean)
                    result['rows'] = [row for row, value in zip(rows, values) if value is not None and value > mean]
                charge(len(rows))
        else:
            counts = operation['count_columns']
            if not isinstance(counts, list) or not 1 <= len(counts) <= 8:
                raise failure('Supply bounded uniqueness-check columns.')
            counts = [column(value) for value in counts]
            for row in rows:
                charge(len(counts))
                if any(type(row.get(key)) is not int or row[key] != 1 for key in counts):
                    raise failure('Each named analytical endpoint or target must match exactly one row.')
            if kind == 'compare_intervals':
                if len(rows) != 1:
                    raise failure('An interval comparison requires one aggregate result.')
                first, second = numeric_value(rows[0].get('first_gap')), numeric_value(rows[0].get('second_gap'))
                for key in ('first_label', 'second_label'):
                    if not isinstance(operation[key], str) or not 1 <= len(operation[key]) <= 256:
                        raise failure('Supply bounded interval labels.')
                label = operation['first_label'] if first > second else operation['second_label'] if second > first else 'equal'
                result['rows'] = [{'first_gap': first, 'second_gap': second, 'longer': label,
                                   'difference': numeric_value(abs(first - second))}]
                result['columns'] = ['first_gap', 'second_gap', 'longer', 'difference']
                charge(4)
            else:
                numeric, boolean = operation['numeric_columns'], operation['boolean_columns']
                if not isinstance(numeric, list) or len(numeric) > 16 or not isinstance(boolean, list) or len(boolean) > 16:
                    raise failure('Supply bounded typed analytical columns.')
                numeric, boolean = [column(value) for value in numeric], [column(value) for value in boolean]
                for row in rows:
                    charge(len(numeric) + len(boolean) + len(counts))
                    for key in numeric: numeric_value(row.get(key))
                    for key in boolean:
                        if type(row.get(key)) is not int or row[key] not in (0, 1):
                            raise failure('The analytical threshold must produce a boolean result.')
                        row[key] = bool(row[key])
                    for key in counts: row.pop(key)
                result['columns'] = [key for key in result['columns'] if key not in counts]
    changed = {operation['target_result'] for operation in operations}
    for index in changed:
        result = output[index]
        output[index] = {
            'schema': 'projectx-table-derived-result-v1',
            'columns': copy.deepcopy(result['columns']), 'rows': copy.deepcopy(result['rows']),
            'verified': True, 'success': True, 'epistemic_status': 'verified_derived_execution',
            'verification_scope': 'derived_from_verified_queries_on_hashed_tables',
            'source_results': copy.deepcopy(results), 'processing_trace': copy.deepcopy(operations),
            'target_result': index, 'processing_steps': steps,
        }
    return output, steps
