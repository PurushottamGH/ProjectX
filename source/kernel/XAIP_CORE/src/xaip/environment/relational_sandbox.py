"""Resource-bounded read-only SQLite analysis of explicit local table sources.

The database, journal and temporary storage stay in memory. A restricted SELECT
grammar and SQLite's authorizer are independent boundaries. Joins must connect
each new table by column equality and have a bounded conservative cardinality.
"""
from collections import Counter
from collections.abc import Mapping
import copy
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import stat


class RelationalBudgetExceeded(ValueError):
    """An interrupted SELECT retains actual SQLite progress-handler work."""
    def __init__(self, vm_steps):
        super().__init__('SELECT interrupted by the SQLite step bound')
        self.vm_steps = vm_steps


_IDENTIFIER = re.compile(r'[A-Za-z][A-Za-z0-9_]{0,63}\Z')
_NUMBER = re.compile(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?\Z')
_TOKEN = re.compile(r"\s+|--[^\n]*|/\*.*?\*/|'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"|[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|<=|>=|<>|!=|[(),.*=<>+\-/%?;]", re.S)
_FUNCTIONS = {'sum', 'count', 'avg', 'min', 'max', 'abs', 'round', 'coalesce', 'nullif',
              'lower', 'upper', 'length', 'trim', 'ltrim', 'rtrim', 'substr', 'substring', 'typeof'}
_FORBIDDEN = {'ATTACH', 'DETACH', 'PRAGMA', 'VACUUM', 'INSERT', 'UPDATE', 'DELETE', 'REPLACE',
              'CREATE', 'DROP', 'ALTER', 'REINDEX', 'ANALYZE', 'WITH', 'UNION', 'INTERSECT',
              'EXCEPT', 'CROSS', 'NATURAL', 'WINDOW', 'OVER', 'RECURSIVE'}
_CLAUSES = {'WHERE', 'GROUP', 'ORDER', 'HAVING', 'LIMIT', 'OFFSET'}


def _identifier(value):
    if not isinstance(value, str) or _IDENTIFIER.fullmatch(value) is None:
        raise ValueError('table, column and alias names must be bounded ASCII identifiers')
    return value


def _quote(value):
    return '"' + _identifier(value) + '"'


def _validate_columns(columns):
    if not 1 <= len(columns) <= 64 or any(not isinstance(c, str) or not _IDENTIFIER.fullmatch(c) for c in columns):
        raise ValueError('table header/column limit or identifier violation')
    if len({c.casefold() for c in columns}) != len(columns):
        raise ValueError('table columns must be unique')


def _scalar(value):
    if value is None or type(value) is bool:
        return value
    if type(value) is int and -(2**63) <= value <= 2**63 - 1:
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if type(value) is str and len(value) <= 4096:
        return value
    raise ValueError('table/query values must be finite bounded SQLite scalars')


def _csv_scalar(value):
    if value == '':
        return None
    text = value.strip()
    if text.casefold() in ('true', 'false'):
        return text.casefold() == 'true'
    # Preserve zero-prefixed identifiers as text; join bounds still account
    # conservatively for SQLite's numeric-affinity equality rules.
    if re.fullmatch(r'-?(?:0|[1-9]\d*)', text):
        return _scalar(int(text))
    if _NUMBER.fullmatch(text) and any(c in text for c in '.eE'):
        return _scalar(float(text))
    return _scalar(value)


def _pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError('duplicate JSON table key')
        result[key] = value
    return result


def _path(value, root=None):
    if not isinstance(value, (str, Path)) or not str(value) or str(value).casefold().startswith('file:'):
        raise ValueError('table source must be a local file path')
    candidate = Path(value)
    if root is not None and not candidate.is_absolute():
        candidate = Path(root) / candidate
    candidate = candidate.absolute()
    for ancestor in (candidate, *candidate.parents):
        if ancestor.name.casefold() in ('project_x', 'archive'):
            raise PermissionError('protected table source')
        info = ancestor.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 1024):
            raise PermissionError('table source aliases are forbidden')
    resolved = candidate.resolve()
    if root is not None and not resolved.is_relative_to(Path(root).resolve()):
        raise PermissionError('table source is outside the workspace root')
    info = resolved.stat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise PermissionError('table source must be an exclusively named regular file')
    return resolved, info


def _read(path, before, maximum):
    if before.st_size > maximum:
        raise ValueError('table source byte limit exceeded')
    descriptor = os.open(path, os.O_RDONLY | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NOFOLLOW', 0))
    with os.fdopen(descriptor, 'rb') as stream:
        opened = os.fstat(stream.fileno())
        if not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1 or (opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino):
            raise PermissionError('table source changed while opening')
        data = stream.read(maximum + 1)
        after = os.fstat(stream.fileno())
    current = path.lstat()
    signature = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns)
    if len(data) > maximum or signature(before) != signature(after) or signature(after) != signature(current):
        raise ValueError('table source changed or exceeded its byte limit')
    return data


def _tokens(sql):
    if not isinstance(sql, str) or not 1 <= len(sql) <= 16384:
        raise ValueError('SELECT statement exceeds SQL length bounds')
    result, position = [], 0
    for match in _TOKEN.finditer(sql):
        if match.start() != position:
            raise ValueError('unsupported SELECT token')
        position = match.end()
        token = match.group()
        if token.isspace():
            continue
        if token.startswith(('--', '/*')):
            raise ValueError('SQL comments are outside the checked SELECT grammar')
        if token.startswith("'"):
            result.append((token, 'literal'))
        elif token.startswith('"'):
            result.append((token[1:-1].replace('""', '"'), 'identifier'))
        elif re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', token):
            result.append((token, 'word'))
        else:
            result.append((token, 'symbol'))
    if position != len(sql) or len(result) > 2048:
        raise ValueError('unsupported or oversized SELECT statement')
    if result and result[-1] == (';', 'symbol'):
        result.pop()
    words = [text.upper() for text, kind in result if kind == 'word']
    if not result or result[0][0].upper() != 'SELECT' or result[0][1] != 'word' or words.count('SELECT') != 1:
        raise ValueError('only a single nonrecursive SELECT statement is allowed')
    if any(text == ';' and kind == 'symbol' for text, kind in result) or set(words) & _FORBIDDEN:
        raise ValueError('SQL statement is outside the read-only relational grammar')
    return result


def _bound_integer(name, value, ceiling):
    if type(value) is not int or not 1 <= value <= ceiling:
        raise ValueError(f'{name} must be a positive integer at most {ceiling}')
    return value


class RelationalSandbox:
    """Own one strictly in-memory database, with no writable guest SQL surface."""

    def __init__(self, sources, *, root=None, max_steps=100000, max_rows=1000,
                 max_input_rows=10000, max_join_rows=100000, max_bytes=4000000):
        self.max_steps = _bound_integer('max_steps', max_steps, 1000000)
        self.max_rows = _bound_integer('max_rows', max_rows, 10000)
        self.max_input_rows = _bound_integer('max_input_rows', max_input_rows, 50000)
        self.max_join_rows = _bound_integer('max_join_rows', max_join_rows, 1000000)
        self.max_bytes = _bound_integer('max_bytes', max_bytes, 16000000)
        if isinstance(sources, (str, Path)):
            sources = [sources]
        if isinstance(sources, Mapping):
            entries = list(sources.items())
        elif isinstance(sources, (list, tuple)):
            entries = [(Path(p).stem, p) for p in sources if isinstance(p, (str, Path))]
            if len(entries) != len(sources):
                raise ValueError('invalid table source path')
        else:
            raise ValueError('sources must be explicit paths or a table-name/path mapping')
        if not 1 <= len(entries) <= 8:
            raise ValueError('analysis requires 1 to 8 tables')
        self.tables, self._data, self._columns, used_bytes, used_rows = [], {}, {}, 0, 0
        for name, source in entries:
            _identifier(name)
            if name.casefold() in self._data:
                raise ValueError('duplicate table name')
            path, before = _path(source, root)
            data = _read(path, before, self.max_bytes - used_bytes)
            used_bytes += len(data)
            try:
                text = data.decode('utf-8-sig')
            except UnicodeError as exc:
                raise ValueError('table must use UTF-8') from exc
            if path.suffix.casefold() == '.csv':
                try:
                    reader = csv.reader(io.StringIO(text, newline=''), strict=True)
                    columns = next(reader)
                    _validate_columns(columns)
                    rows = []
                    for row in reader:
                        if len(rows) + used_rows >= self.max_input_rows:
                            raise ValueError('input table row limit exceeded')
                        if len(row) != len(columns):
                            raise ValueError('CSV row shape differs from the header')
                        rows.append([_csv_scalar(v) for v in row])
                except StopIteration as exc:
                    raise ValueError('CSV table needs a header') from exc
                except csv.Error as exc:
                    raise ValueError('invalid CSV table: ' + str(exc)) from exc
            elif path.suffix.casefold() == '.json':
                try:
                    objects = json.loads(text, object_pairs_hook=_pairs,
                        parse_constant=lambda value: (_ for _ in ()).throw(ValueError('nonfinite JSON table value')))
                except (ValueError, RecursionError) as exc:
                    raise ValueError('invalid JSON table') from exc
                if not isinstance(objects, list) or not objects or any(type(row) is not dict for row in objects):
                    raise ValueError('JSON table must be a nonempty array of records')
                if len(objects) + used_rows > self.max_input_rows:
                    raise ValueError('input table row limit exceeded')
                names = {}
                for row in objects:
                    for column in row:
                        names.setdefault(column, None)
                        if len(names) > 64:
                            raise ValueError('table header/column limit or identifier violation')
                columns = list(names)
                _validate_columns(columns)
                rows = [[_scalar(row.get(c)) for c in columns] for row in objects]
            else:
                raise ValueError('only workspace CSV and JSON tables are supported')
            used_rows += len(rows)
            self._data[name.casefold()] = rows
            self._columns[name.casefold()] = columns
            self.tables.append({'name': name, 'path': str(path), 'sha256': hashlib.sha256(data).hexdigest(),
                                'rows': len(rows), 'columns': columns, 'bytes': len(data)})
        self._connection = sqlite3.connect(':memory:', isolation_level=None)
        try:
            self._connection.enable_load_extension(False)
            self._connection.execute('PRAGMA temp_store=MEMORY')
            self._connection.execute('PRAGMA journal_mode=MEMORY')
            self._connection.execute('PRAGMA trusted_schema=OFF')
            for constant, value in [('SQLITE_LIMIT_ATTACHED', 0), ('SQLITE_LIMIT_SQL_LENGTH', 16384),
                                    ('SQLITE_LIMIT_LENGTH', self.max_bytes), ('SQLITE_LIMIT_COLUMN', 64),
                                    ('SQLITE_LIMIT_EXPR_DEPTH', 64), ('SQLITE_LIMIT_COMPOUND_SELECT', 1),
                                    ('SQLITE_LIMIT_VARIABLE_NUMBER', 256)]:
                self._connection.setlimit(getattr(sqlite3, constant), value)
            for table in self.tables:
                columns, rows = table['columns'], self._data[table['name'].casefold()]
                types = []
                for i in range(len(columns)):
                    values = [r[i] for r in rows if r[i] is not None]
                    kinds = {type(v) for v in values}
                    types.append('INTEGER' if kinds and kinds <= {int, bool} else 'REAL' if kinds and kinds <= {int, bool, float}
                                 else 'TEXT' if kinds == {str} else 'BLOB')
                definition = ', '.join(_quote(c) + ' ' + t for c, t in zip(columns, types))
                self._connection.execute('CREATE TABLE ' + _quote(table['name']) + '(' + definition + ')')
                self._connection.executemany('INSERT INTO ' + _quote(table['name']) + ' VALUES (' + ','.join('?' for _ in columns) + ')', rows)
            self._connection.set_authorizer(self._authorize)
        except BaseException:
            self._connection.close()
            self._connection = None
            raise

    def _authorize(self, action, first, second, database, trigger):
        if action == sqlite3.SQLITE_SELECT:
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_READ and database in ('main', None) and isinstance(first, str) and first.casefold() in self._data:
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_FUNCTION and isinstance(second or first, str) and (second or first).casefold() in _FUNCTIONS:
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    def close(self):
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    def __enter__(self):
        return self

    def __exit__(self, *error):
        self.close()

    def _column(self, reference):
        if not isinstance(reference, str) or len(reference.split('.')) != 2:
            raise ValueError('structured columns must be table.column references')
        table, column = reference.split('.')
        _identifier(table)
        _identifier(column)
        columns = self._columns.get(table.casefold())
        if columns is None or column.casefold() not in {c.casefold() for c in columns}:
            raise ValueError('unknown relational table or column')
        table = next(t['name'] for t in self.tables if t['name'].casefold() == table.casefold())
        column = next(c for c in columns if c.casefold() == column.casefold())
        return table, column, _quote(table) + '.' + _quote(column)

    def _join_bound(self, tokens):
        starts = [i for i, (v, k) in enumerate(tokens) if k == 'word' and v.upper() == 'FROM']
        if not starts:
            return 1
        if len(starts) != 1:
            raise ValueError('nested relational FROM clauses are forbidden')
        end = next((i for i in range(starts[0] + 1, len(tokens)) if tokens[i][1] == 'word' and tokens[i][0].upper() in _CLAUSES), len(tokens))
        section, aliases, index = tokens[starts[0] + 1:end], {}, 0

        def table():
            nonlocal index
            if index >= len(section) or section[index][1] not in ('word', 'identifier'):
                raise ValueError('FROM/JOIN needs a loaded table')
            name = section[index][0].casefold()
            if name not in self._data:
                raise ValueError('SELECT reads an unloaded table')
            index += 1
            alias = name
            if index < len(section) and section[index][0].upper() == 'AS':
                index += 1
                if index >= len(section) or section[index][1] not in ('word', 'identifier'):
                    raise ValueError('invalid table alias')
                alias = section[index][0].casefold()
                index += 1
            elif index < len(section) and section[index][1] in ('word', 'identifier') and section[index][0].upper() not in ('JOIN', 'INNER', 'LEFT', 'ON'):
                alias = section[index][0].casefold()
                index += 1
            if alias in aliases:
                raise ValueError('duplicate table alias')
            return name, alias

        name, alias = table()
        aliases[alias], bound = name, len(self._data[name])
        while index < len(section):
            outer = False
            if section[index][0].upper() in ('INNER', 'LEFT'):
                outer = section[index][0].upper() == 'LEFT'
                index += 1
                if index < len(section) and section[index][0].upper() == 'OUTER':
                    index += 1
            if index >= len(section) or section[index][0].upper() != 'JOIN':
                raise ValueError('comma or unconnected cross join is forbidden')
            index += 1
            new_name, new_alias = table()
            if index >= len(section) or section[index][0].upper() != 'ON':
                raise ValueError('JOIN requires a connecting equality predicate')
            index += 1
            finish = next((i for i in range(index, len(section)) if section[i][1] == 'word' and section[i][0].upper() in ('JOIN', 'INNER', 'LEFT')), len(section))
            on = [t for t in section[index:finish] if t[0] not in ('(', ')')]
            clauses, part = [], []
            for token in on:
                if token[1] == 'word' and token[0].upper() == 'AND':
                    clauses.append(part)
                    part = []
                else:
                    part.append(token)
            clauses.append(part)
            join_columns = []
            for condition in clauses:
                if (len(condition) != 7 or [condition[i][0] for i in (1, 3, 5)] != ['.', '=', '.']
                        or any(condition[i][1] not in ('word', 'identifier') for i in (0, 2, 4, 6))):
                    raise ValueError('JOIN accepts only column equalities joined by AND')
                a, c, b, d = (condition[i][0].casefold() for i in (0, 2, 4, 6))
                if a == new_alias and b in aliases:
                    join_columns.append((c, b, d))
                elif b == new_alias and a in aliases:
                    join_columns.append((d, a, c))
                else:
                    raise ValueError('JOIN predicate must connect the new table to a previous table')
            if not join_columns:
                raise ValueError('unconnected JOIN')
            for new_column, old_alias, old_column in join_columns:
                self._column(new_name + '.' + new_column)
                self._column(aliases[old_alias] + '.' + old_column)
            new_column = join_columns[0][0]
            position = next(i for i, c in enumerate(self._columns[new_name]) if c.casefold() == new_column)
            def affinity(value):
                # Numeric affinity can round distinct large decimal strings to
                # the same SQLite REAL. Coarsen every numeric key to binary64;
                # merging extra integer buckets only overestimates the bound.
                if type(value) in (int, float, bool):
                    return float(value)
                if isinstance(value, str) and _NUMBER.fullmatch(value.strip()):
                    try:
                        return float(value)
                    except (ValueError, OverflowError):
                        pass
                return value
            frequencies = Counter(affinity(r[position]) for r in self._data[new_name] if r[position] is not None)
            multiplicity = max(frequencies.values(), default=0)
            bound *= max(1, multiplicity) if outer else multiplicity
            if bound > self.max_join_rows:
                raise ValueError('conservative join cardinality exceeds the join row bound')
            aliases[new_alias] = new_name
            if len(aliases) > 8:
                raise ValueError('joined table limit exceeded')
            index = finish
        return bound

    def execute(self, sql, params=()):
        self.last_execution_steps = 0
        if self._connection is None:
            raise RuntimeError('relational sandbox is closed')
        if not isinstance(params, (tuple, list)) or len(params) > 256:
            raise ValueError('query parameters must be a bounded scalar sequence')
        params = tuple(_scalar(p) for p in params)
        tokens = _tokens(sql)
        join_bound = self._join_bound(tokens)
        steps, interval = [0], 1
        def progress():
            steps[0] += interval
            return int(steps[0] >= self.max_steps)
        self._connection.set_progress_handler(progress, interval)
        try:
            cursor = self._connection.execute(sql, params)
            columns = [c[0] for c in cursor.description or []]
            if not columns or len({c.casefold() for c in columns}) != len(columns):
                raise ValueError('SELECT output columns must be distinct')
            rows, output_bytes = [], 0
            for row in cursor:
                if len(rows) >= self.max_rows:
                    raise ValueError('SELECT result row limit exceeded')
                item = {c: _scalar(v) for c, v in zip(columns, row)}
                output_bytes += len(json.dumps(item, ensure_ascii=True))
                if output_bytes > self.max_bytes:
                    raise ValueError('SELECT result byte bound exceeded')
                rows.append(item)
            return {'sql': sql, 'params': list(params), 'columns': columns, 'rows': rows,
                    'tables': copy.deepcopy(self.tables), 'verified': True, 'success': True,
                    'epistemic_status': 'verified_execution', 'verification_scope': 'this_query_on_hashed_tables',
                    'limits': {'max_steps': self.max_steps, 'max_rows': self.max_rows,
                               'max_join_rows': self.max_join_rows, 'max_input_rows': self.max_input_rows,
                               'max_bytes': self.max_bytes},
                    'execution': {'vm_steps_upper_sample': steps[0] + interval - 1,
                                  'join_rows_upper_bound': join_bound, 'rows_returned': len(rows),
                                  'database': ':memory:', 'temporary_storage': 'memory'}}
        except sqlite3.Error as exc:
            if steps[0] >= self.max_steps:
                raise RelationalBudgetExceeded(steps[0]) from exc
            raise ValueError('SELECT rejected or interrupted by the SQLite step/authorization bounds: ' + str(exc)) from exc
        finally:
            self.last_execution_steps = steps[0]
            self._connection.set_progress_handler(None, 0)

    def compile(self, specification):
        """Compile typed join/filter/aggregate slots to one parameterized SELECT."""
        if not isinstance(specification, dict) or set(specification) - {'joins', 'group_by', 'aggregates', 'where', 'order_by', 'select', 'limit'}:
            raise ValueError('invalid structured analytical query')
        joins, groups, aggregates = specification.get('joins', []), specification.get('group_by', []), specification.get('aggregates', {})
        where, orders, selections = specification.get('where', []), specification.get('order_by', []), specification.get('select', [])
        if (not isinstance(joins, list) or len(joins) > 7 or not isinstance(groups, list) or len(groups) > 16
                or not isinstance(aggregates, dict) or len(aggregates) > 16 or not isinstance(where, list) or len(where) > 16
                or not isinstance(orders, list) or len(orders) > 16 or not isinstance(selections, list) or len(selections) > 32):
            raise ValueError('structured relational query slot limit exceeded')
        referenced, selected, aliases, params = set(), [], set(), []
        def column(ref):
            table, name, rendered = self._column(ref)
            referenced.add(table)
            return name, rendered
        for ref in groups + selections:
            name, rendered = column(ref)
            if name in aliases:
                raise ValueError('duplicate structured result alias')
            aliases.add(name)
            selected.append(rendered + ' AS ' + _quote(name))
        for alias, aggregate in aggregates.items():
            _identifier(alias)
            if alias in aliases or not isinstance(aggregate, dict) or set(aggregate) != {'op', 'column'}:
                raise ValueError('invalid aggregate slot or duplicate alias')
            operation, ref = aggregate['op'], aggregate['column']
            if not isinstance(operation, str) or operation.casefold() not in ('sum', 'count', 'avg', 'min', 'max'):
                raise ValueError('unsupported aggregate operation')
            if ref == '*' and operation.casefold() == 'count':
                rendered = '*'
            else:
                _, rendered = column(ref)
                if operation.casefold() in ('sum', 'avg'):
                    t, c, _ = self._column(ref)
                    index = self._columns[t.casefold()].index(c)
                    if any(r[index] is not None and type(r[index]) not in (int, float, bool) for r in self._data[t.casefold()]):
                        raise ValueError('numeric aggregate requires a numeric table column')
            selected.append(operation.upper() + '(' + rendered + ') AS ' + _quote(alias))
            aliases.add(alias)
        predicates = []
        for condition in where:
            if not isinstance(condition, list) or len(condition) != 3:
                raise ValueError('WHERE slot must contain column, operator, value')
            ref, op, value = condition
            _, rendered = column(ref)
            if not isinstance(op, str) or op.upper() not in ('=', '!=', '<>', '>', '>=', '<', '<=', 'IN', 'NOT IN', 'IS', 'IS NOT'):
                raise ValueError('unsupported WHERE operator')
            op = op.upper()
            if op in ('IN', 'NOT IN'):
                if not isinstance(value, list) or not 1 <= len(value) <= 64:
                    raise ValueError('IN slot needs 1 to 64 scalar values')
                params.extend(_scalar(v) for v in value)
                predicates.append(rendered + ' ' + op + ' (' + ','.join('?' for _ in value) + ')')
            else:
                params.append(_scalar(value))
                predicates.append(rendered + ' ' + op + ' ?')
        edges = []
        for pair in joins:
            if not isinstance(pair, list) or len(pair) != 2:
                raise ValueError('JOIN slot must contain two column references')
            ta, _, ra = self._column(pair[0])
            tb, _, rb = self._column(pair[1])
            if ta == tb:
                raise ValueError('structured self joins require an explicit SELECT')
            referenced.update((ta, tb))
            edges.append((ta, tb, ra, rb))
        if not selected or aggregates and selections and any(ref not in groups for ref in selections):
            raise ValueError('SELECT needs columns/aggregates and grouped nonaggregate columns')
        base = edges[0][0] if edges else next(iter(sorted(referenced)), self.tables[0]['name'])
        connected, rendered_joins = {base}, []
        pending = list(edges)
        while pending:
            edge = next((e for e in pending if (e[0] in connected) != (e[1] in connected)), None)
            if edge is None:
                raise ValueError('structured join graph must be connected and acyclic')
            pending.remove(edge)
            other = edge[1] if edge[0] in connected else edge[0]
            rendered_joins.append('JOIN ' + _quote(other) + ' ON ' + edge[2] + ' = ' + edge[3])
            connected.add(other)
        if not referenced <= connected:
            raise ValueError('structured query has an unconnected table')
        sql = 'SELECT ' + ', '.join(selected) + ' FROM ' + _quote(base)
        if rendered_joins:
            sql += ' ' + ' '.join(rendered_joins)
        if predicates:
            sql += ' WHERE ' + ' AND '.join(predicates)
        if groups:
            sql += ' GROUP BY ' + ', '.join(self._column(ref)[2] for ref in groups)
        if orders:
            rendered = []
            for value in orders:
                if not isinstance(value, str):
                    raise ValueError('ORDER BY slots must be column or result alias strings')
                desc = value.startswith('-')
                value = value[1:] if desc else value
                rendered.append((_quote(value) if value in aliases else self._column(value)[2]) + (' DESC' if desc else ''))
            sql += ' ORDER BY ' + ', '.join(rendered)
        if 'limit' in specification:
            limit = _bound_integer('SELECT limit', specification['limit'], self.max_rows)
            sql += ' LIMIT ?'
            params.append(limit)
        return sql, params
