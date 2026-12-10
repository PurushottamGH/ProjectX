"""Phase 30 inputs and hand-checked expectations, independent of production code."""
import json

LOOP_TOTALS = '''def paid_totals(rows):
    acc = {}
    for row in rows:
        if row["paid"] == True:
            key = row["customer"]
            acc[key] = acc.get(key, 0) + row["amount"]
    return acc
'''

LOOP_COUNTS = '''def active_counts(rows):
    acc = {}
    for row in rows:
        if row["active"] == True:
            key = row["region"]
            acc[key] = acc.get(key, 0) + 1
    return acc
'''

LOOP_EXAMPLES = [
    {'args': [[{'segment': 'a', 'approved': True, 'net': 7},
               {'segment': 'a', 'approved': True, 'net': 4},
               {'segment': 'b', 'approved': False, 'net': 100},
               {'segment': 'c', 'approved': True, 'net': 3}]], 'expected': {'a': 11, 'c': 3}},
    {'args': [[{'segment': 'a', 'approved': True, 'net': -2},
               {'segment': 'b', 'approved': True, 'net': 5},
               {'segment': 'a', 'approved': False, 'net': 9}]], 'expected': {'a': -2, 'b': 5}},
    {'args': [[]], 'expected': {}},
]
LOOP_HELDOUT = [{'segment': 'new', 'approved': True, 'net': 13},
                {'segment': 'new', 'approved': True, 'net': -3},
                {'segment': 'hidden', 'approved': False, 'net': 200},
                {'segment': 'other', 'approved': True, 'net': 6}]
LOOP_HINT = 'group by "segment" filter "approved" == True sum "net"'

CUSTOMERS = 'id,name,region\n1,Ada,East\n2,Bo,West\n3,Cal,East\n4,Dee,North\n'
ORDERS = [
    {'customer_id': 1, 'amount': 30, 'status': 'paid'},
    {'customer_id': 1, 'amount': 5, 'status': 'paid'},
    {'customer_id': 2, 'amount': 40, 'status': 'paid'},
    {'customer_id': 3, 'amount': 20, 'status': 'paid'},
    {'customer_id': 3, 'amount': 80, 'status': 'pending'},
    {'customer_id': 99, 'amount': 999, 'status': 'paid'},
]
RELATIONAL_SPEC = {
    'joins': [['customers.id', 'orders.customer_id']],
    'group_by': ['customers.region'],
    'aggregates': {'total': {'op': 'sum', 'column': 'orders.amount'},
                   'count': {'op': 'count', 'column': '*'}},
    'where': [['orders.status', '=', 'paid'], ['orders.amount', '>=', 10]],
    'order_by': ['region'],
}
RELATIONAL_SQL = ("SELECT c.region, SUM(o.amount) AS total, COUNT(*) AS count "
                  "FROM customers AS c JOIN orders AS o ON c.id = o.customer_id "
                  "WHERE o.status = 'paid' AND o.amount >= 10 "
                  "GROUP BY c.region ORDER BY c.region")
RELATIONAL_EXPECTED = [{'region': 'East', 'total': 50, 'count': 2},
                       {'region': 'West', 'total': 40, 'count': 1}]

INGEST = '''def parse(text):
    return [int(part) for part in text.split(",") if part.strip()]
'''
TRANSFORM = '''def adjust(values):
    return [value - 2 for value in values]
'''
REPORT = '''from ingest import parse
from transform import adjust

def summarize(text):
    """Scale every ingested value by three, add two, and report the metrics.
    >>> summarize("1,3") == {"values": [5, 11], "total": 16, "count": 2}
    >>> summarize("-2,4,0") == {"values": [-4, 14, 2], "total": 12, "count": 3}
    >>> summarize("") == {"values": [], "total": 0, "count": 0}
    """
    values = adjust(parse(text))
    return {"values": values, "total": sum(values), "count": len(values)}
'''
PIPELINE_HELDOUT = {'values': [23, -7, 8], 'total': 24, 'count': 3}

METRIC = '''def metric(row):
    """A record metric with an explicit output contract.
    Postcondition: result >= 0
    """
    return row["amount"] / (row["qty"] - 2)
'''


def write(root, name, value):
    root.mkdir(parents=True, exist_ok=True)
    path = root / name
    path.write_text(value, encoding='utf-8')
    return path


def tables(root):
    return [write(root, 'customers.csv', CUSTOMERS),
            write(root, 'orders.json', json.dumps(ORDERS))]


def pipeline(root):
    for name, value in [('ingest.py', INGEST), ('transform.py', TRANSFORM), ('report.py', REPORT)]:
        write(root, name, value)
    return root
