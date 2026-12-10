"""Fixed, hand-checked Phase 31 inputs. No production synthesis helpers."""
import json

def algorithm(name, flag, key, value, op, constant):
    return f'''def {name}(rows):
    acc = {{}}
    for row in rows:
        if row["{flag}"] == True:
            key = row["{key}"]
            acc[key] = acc.get(key, 0) + (row["{value}"] {op} {constant})
    return acc
'''

A = algorithm('task_a', 'paid', 'customer', 'amount', '*', 2)
B = algorithm('task_b', 'active', 'region', 'units', '+', 3)
C = algorithm('task_c', 'approved', 'segment', 'net', '-', 4)

def examples(flag, key, value, expected):
    return [
        {'args': [[{flag: True, key: 'a', value: 7, 'divisor': 7},
                   {flag: True, key: 'a', value: 4, 'divisor': 8},
                   {flag: False, key: 'b', value: 100, 'divisor': 9}]], 'expected': {'a': expected[0]}},
        {'args': [[{flag: True, key: 'b', value: -2, 'divisor': 7},
                   {flag: True, key: 'c', value: 5, 'divisor': 8}]], 'expected': {'b': expected[1], 'c': expected[2]}},
    ]

EA = examples('paid', 'customer', 'amount', [22, -4, 10])
EB = examples('active', 'region', 'units', [17, 1, 8])
EC = examples('approved', 'segment', 'net', [3, -6, 1])
HC = [{'args': [[{'approved': True, 'segment': 'new', 'net': 13, 'divisor': 5},
                 {'approved': True, 'segment': 'new', 'net': -3, 'divisor': 5},
                 {'approved': False, 'segment': 'other', 'net': 200, 'divisor': 5}]], 'expected': {'new': 2}}]

def code_batch(source, cases):
    name = source.split('(')[0].split()[-1]
    cheat = f'def {name}(rows):\n    return ' + repr(cases[0]['expected']) + ' if rows == ' + repr(cases[0]['args'][0]) + ' else ' + repr(cases[1]['expected']) + '\n'
    mutation = source.replace('    acc = {}', '    rows.append({})\n    acc = {}')
    hazard = source.replace('            key =', '            hazard = 1 / (row["divisor"] - 5)\n            key =')
    return [{'kind': 'code', 'source': s} for s in [f'def {name}(:\n    return 0',
        f'import os\ndef {name}(rows):\n    return os.getcwd()', cheat, mutation, hazard, source]]

INGEST = '''def parse(text):
    """>>> parse("1,2") == [1, 2]
    >>> parse("-2,3") == [-2, 3]
    """
    return [int(x) for x in text.split(",")]
'''
TRANSFORM = '''from ingest import parse
def normalize(text):
    """>>> normalize("1,2") == [3, 5]
    >>> normalize("-2,3") == [7]
    """
    return parse(text)
'''
GOOD_TRANSFORM = TRANSFORM.replace('    return parse(text)', '    values = parse(text)\n    return [x * 2 + 1 for x in values if x > 0]')
REPORT = '''from transform import normalize
def summarize(text):
    """>>> summarize("1,2") == 10
    >>> summarize("-2,3") == 9
    Postcondition: result >= 0
    """
    return sum(normalize(text))
'''
GOOD_REPORT = REPORT.replace('return sum(normalize(text))', 'return sum(normalize(text)) + 2')
BAD_POST = GOOD_REPORT.replace('return sum(normalize(text)) + 2', 'return sum(normalize(text)) + 2 if len(normalize(text)) > 0 else -1')
PATCH_HELDOUT = {'report.py': {'summarize': [{'args': ['4,-1,2'], 'expected': 16}, {'args': ['-3'], 'expected': 2}]}}

def pipeline(root):
    root.mkdir(parents=True, exist_ok=True)
    for name, value in [('ingest.py', INGEST), ('transform.py', TRANSFORM), ('report.py', REPORT)]:
        (root / name).write_text(value, encoding='utf-8')
    return [
        {'kind': 'multifile_patch', 'patches': {'transform.py': GOOD_TRANSFORM, 'report.py': GOOD_REPORT,
             'ingest.py': INGEST.replace('return [int(x)', 'return [abs(int(x))')}},
        {'kind': 'multifile_patch', 'patches': {'transform.py': GOOD_TRANSFORM, 'report.py': BAD_POST}},
        {'kind': 'multifile_patch', 'patches': {'transform.py': GOOD_TRANSFORM, 'report.py': GOOD_REPORT}},
    ]

SQL = '''SELECT c.region, SUM(o.amount - r.amount) AS net FROM customers c
JOIN orders o ON c.id = o.customer_id JOIN refunds r ON o.id = r.order_id
WHERE o.paid = 1 GROUP BY c.region ORDER BY c.region'''
SQL_EXPECTED = [{'region': 'East', 'net': 15}, {'region': 'West', 'net': 8}]
SQL_HELDOUT = [{'region': 'East', 'net': 19}, {'region': 'North', 'net': 6}, {'region': 'West', 'net': 8}]

def tables(root, heldout=False):
    root.mkdir(parents=True, exist_ok=True)
    customers = 'id,region\n1,East\n2,West\n'
    orders = [{'id': 10, 'customer_id': 1, 'amount': 20, 'paid': 1}, {'id': 11, 'customer_id': 2, 'amount': 9, 'paid': 1},
              {'id': 12, 'customer_id': 1, 'amount': 100, 'paid': 0}]
    refunds = [{'order_id': 10, 'amount': 5}, {'order_id': 11, 'amount': 1}, {'order_id': 12, 'amount': 0}]
    if heldout:
        customers += '3,North\n'
        orders += [{'id': 13, 'customer_id': 1, 'amount': 7, 'paid': 1}, {'id': 14, 'customer_id': 3, 'amount': 8, 'paid': 1}]
        refunds += [{'order_id': 13, 'amount': 3}, {'order_id': 14, 'amount': 2}]
    for name, text in [('customers.csv', customers), ('orders.json', json.dumps(orders)), ('refunds.json', json.dumps(refunds))]:
        (root / name).write_text(text, encoding='utf-8')
    return {name: root / (name + ('.csv' if name == 'customers' else '.json')) for name in ['customers', 'orders', 'refunds']}

PHRASES = [
    {'kind': 'phrase', 'utterance': 'show learned alpha', 'canonical_command': 'cloud magic alpha'},
    {'kind': 'phrase', 'utterance': 'show learned alpha', 'canonical_command': 'inspect tool beta'},
    {'kind': 'phrase', 'utterance': 'show learned alpha', 'canonical_command': 'inspect tool alpha'},
]
