"""Revision 2 schema regressions on public, hand-checked examples."""
import ast

import pytest

from xaip import XAIP
from xaip.environment import python_sandbox as ps
from xaip.environment.learning_synthesis import HardBudget
from xaip.environment.schema_learning import anti_unify, instantiate, schema_sources


def _record(schema):
    schema = dict(schema)
    bindings = schema.pop('bindings')
    schema['support'] = [{'bindings': row} for row in bindings]
    return {'id': 'SCHEMA|public-development', 'content': schema}


@pytest.mark.parametrize(('operator', 'at_boundary'), [
    ('<', 'high'), ('<=', 'low'), ('>', 'high'),
    ('>=', 'low'), ('==', 'low'), ('!=', 'high'),
])
def test_bucket_operator_threshold_and_label_slots_execute_boundaries(operator, at_boundary):
    first = "'cold' if p0 < 5 else 'mild' if p0 <= 12 else 'hot'"
    second = "'small' if p0 > 7 else 'medium' if p0 >= 19 else 'large'"
    schema = anti_unify(first, second)
    assert schema is not None, 'a shared bucket structure must survive seven typed slots'
    assert schema['compression_gain'] > 0
    for row, original in zip(schema['bindings'], (first, second)):
        assert ast.dump(ast.parse(instantiate(schema, row))) == ast.dump(ast.parse(original))

    operators = {'<': 'Lt', '<=': 'LtE', '>': 'Gt', '>=': 'GtE', '==': 'Eq', '!=': 'NotEq'}
    replacements = {'Lt': operators[operator], 'LtE': 'GtE', '5': '-2', '12': '4',
                    "'cold'": "'low'", "'mild'": "'middle'", "'hot'": "'high'"}
    values = [replacements[value] for value in schema['bindings'][0]]
    expression = instantiate(schema, values)
    source = f'def f(p0):\n    return {expression}\n'
    assert ps.py_call_function(source.encode(), 'f', [-2]) == at_boundary
    assert not any(isinstance(n, ast.Name) and n.id.startswith('slot_')
                   for n in ast.walk(ast.parse(source)))
    threshold = next(i for i, value in enumerate(schema['bindings'][0]) if value == '5')
    values[threshold] = "'wrong type'"
    with pytest.raises(ValueError):
        instantiate(schema, values)


def test_signed_numeric_thresholds_remain_typed():
    schema = anti_unify("'cold' if p0 < -3 else 'mild' if p0 <= -1 else 'hot'",
                        "'small' if p0 > 7 else 'medium' if p0 >= 19 else 'large'")
    assert schema is not None
    numeric = [hole for hole, value in zip(schema['holes'], schema['bindings'][0]) if value in ('-3', '-1')]
    assert len(numeric) == 2
    assert all(hole['type'] == 'int' for hole in numeric)


def test_return_only_statement_buckets_normalize_and_transfer():
    first = """def bucket(x):
    if x < 5:
        return 'cold'
    elif x <= 12:
        return 'mild'
    else:
        return 'hot'
"""
    second = """def classify(y):
    if y > 7:
        return 'small'
    if y >= 19:
        return 'medium'
    return 'large'
"""
    schema = anti_unify(first, second)
    assert schema is not None
    source = f"def f(p0):\n    return {instantiate(schema, schema['bindings'][0])}\n"
    assert [ps.py_call_function(source.encode(), 'f', [x]) for x in (4, 5, 12, 13)] == ['cold', 'mild', 'mild', 'hot']


def test_string_pipeline_method_and_replacement_hints_prioritize_observed_method():
    schema = anti_unify("p0.strip().lower().replace('-', '_')", "p0.strip().upper().replace('-', '~')")
    assert schema is not None
    sources = schema_sources('clean', ['text'], [{'args': [' a '], 'expected': 'a'}],
                             [_record(schema)], "strip, lower, replace '-' with '#'", HardBudget())
    source, _ = next(sources)
    assert ps.py_call_function(source.encode(), 'clean', [' X-Y ']) == 'x#y'


def test_bucket_hinted_thresholds_and_labels_keep_their_branch_positions():
    schema = anti_unify("'cold' if p0 < 5 else 'mild' if p0 <= 12 else 'hot'",
                        "'small' if p0 > 7 else 'medium' if p0 >= 19 else 'large'")
    sources = schema_sources('bucket', ['x'], [{'args': [0], 'expected': 'temperate'}],
                             [_record(schema)], "'freezing' below -2, 'temperate' through 4, otherwise 'scorching'", HardBudget())
    source, _ = next(sources)
    assert [ps.py_call_function(source.encode(), 'bucket', [x]) for x in (-3, 0, 5)] == ['freezing', 'temperate', 'scorching']


@pytest.mark.parametrize(('first', 'second', 'text', 'expected'), [
    ('p0.strip().lower()', 'p0.strip().upper()', ' AbC ', 'abc'),
    ("p0.strip().lower().replace('-', '_')", "p0.strip().upper().replace(':', '.')", ' A-B ', 'a_b'),
])
def test_two_and_three_step_pipeline_bindings_reconstruct_cleanly(first, second, text, expected):
    schema = anti_unify(first, second)
    assert schema is not None
    expression = instantiate(schema, schema['bindings'][0])
    source = f'def clean(p0):\n    return {expression}\n'
    assert ps.py_call_function(source.encode(), 'clean', [text]) == expected
    assert ast.dump(ast.parse(expression)) == ast.dump(ast.parse(first))


def test_published_bucket_schema_is_valid_and_retrievable():
    agent = XAIP(27, config={'structural_learning': True})
    agent.observe_code("def f(x):\n    return 'cold' if x < 5 else 'mild' if x <= 12 else 'hot'\n")
    agent.observe_code("def g(x):\n    return 'small' if x > 7 else 'medium' if x >= 19 else 'large'\n")
    schemas = agent.learned_schemas()
    assert schemas, 'conditional supports must publish a retrievable schema'
    matching = [record for record in schemas if len(record['content']['holes']) == 7]
    assert matching
    expression = instantiate(matching[0]['content'], matching[0]['content']['support'][0]['bindings'])
    source = f'def f(p0):\n    return {expression}\n'
    assert ps.py_call_function(source.encode(), 'f', [6]) in ('mild', 'large')
