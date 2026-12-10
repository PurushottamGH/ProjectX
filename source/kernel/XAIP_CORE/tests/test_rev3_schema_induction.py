"""Revision 3 structural regressions from public and hand-checked programs."""
import ast
import copy
import itertools
import json
from pathlib import Path

import pytest

from xaip import XAIP
from xaip.environment import python_sandbox as ps
from xaip.environment.learning_synthesis import HardBudget
from xaip.environment.schema_learning import (
    anti_unify, instantiate, known_schemas, schema_sources, valid_schema_record,
)
from xaip.learning.search_prior import GrammarPrior


def _learn(first, second):
    agent = XAIP(27, config={'structural_learning': True})
    for expression in (first, second):
        agent.observe_code(f'def f(x):\n    return {expression}\n')
    return agent


def _record(schema):
    schema = copy.deepcopy(schema)
    schema['support'] = [{'bindings': values} for values in schema.pop('bindings')]
    return {'id': 'SCHEMA|public-development', 'content': schema}


@pytest.mark.parametrize(('first', 'second'), [
    ("'cold' if p0 < 5 else 'warm'", "'small' if p0 >= 8 else 'large'"),
    ("def f(x):\n    if x < 5:\n        return 'cold'\n    return 'warm'\n",
     "def g(x):\n    if x >= 8:\n        return 'small'\n    else:\n        return 'large'\n"),
])
def test_short_conditional_with_operator_threshold_and_labels_reconstructs(first, second):
    schema = anti_unify(first, second)
    assert schema is not None, 'short relational skeleton must amortize reusable slot symbols'
    assert schema['compression_gain'] > 0
    for row, expected in zip(schema['bindings'], (['cold', 'warm'], ['large', 'small'])):
        source = f"def f(p0):\n    return {instantiate(schema, row)}\n"
        assert [ps.py_call_function(source.encode(), 'f', [x]) for x in (1, 10)] == expected
    assert {hole['kind'] for hole in schema['holes']} == {'expression', 'operator'}
    assert anti_unify('p0 + 5', 'p0 + 8') is None


@pytest.mark.parametrize('longer', [
    "x.strip().upper().replace('-', '_')",
    "x.strip().lower().replace('-', '_')",
])
def test_different_chain_depths_induce_reusable_prefix_with_parent_paths(longer):
    agent = _learn('x.strip().lower()', longer)
    records = known_schemas(agent)
    assert records, 'a longer observed receiver chain must support its shorter reusable prefix'
    prefixes = [record for record in records if any(item.get('path') for item in record['content']['support'])]
    assert prefixes, 'subtree support must retain a non-root path'
    for record in prefixes:
        assert valid_schema_record(record)
        for support in record['content']['support']:
            assert support['id'] in record['provenance']
            parent = ast.parse(support['parent_template'], mode='eval').body
            for part in support['path']:
                parent = parent[part] if type(part) is int else getattr(parent, part)
            assert ast.unparse(parent) == support['template']
            assert instantiate(record['content'], support['bindings']) == support['template']
    reusable = next(record for record in prefixes if '.strip().' in record['content']['template'])
    sources = list(itertools.islice(schema_sources('clean', ['text'], [], [reusable], '', HardBudget()), 20))
    assert any(ps.py_call_function(source.encode(), 'clean', [' AbC ']) == 'ABC' for source, _ in sources)


@pytest.mark.parametrize('damage', ['path', 'parent', 'parent_suffix', 'negative_index', 'non_list_path'])
def test_forged_subtree_support_is_rejected(damage):
    agent = _learn('x.strip().lower()', "x.strip().upper().replace('-', '_')")
    records = [record for record in known_schemas(agent)
               if any(item.get('path') for item in record['content']['support'])]
    assert records, 'regression requires an induced subtree, not fabricated test-only metadata'
    record = copy.deepcopy(records[0])
    support = next(item for item in record['content']['support'] if item['path'])
    if damage == 'path':
        support['path'] = ['func', 'value', 'func', 'value']
    elif damage == 'parent':
        support['parent_template'] = support['parent_template'].replace('upper', 'lower')
    elif damage == 'parent_suffix':
        support['parent_template'] = support['parent_template'].replace("'_'", "'!'")
    elif damage == 'negative_index':
        support['path'] = ['args', -1]
    else:
        support['path'] = 'func.value'
    assert not valid_schema_record(record)


def test_subtree_schema_is_unavailable_after_actual_parent_revocation():
    agent = _learn('x.strip().lower()', "x.strip().upper().replace('-', '_')")
    records = known_schemas(agent)
    assert records
    parent_id = records[0]['content']['support'][0]['id']
    agent.mem.invalidate('LEARNING', 'semantic', parent_id, reason='revoked', evidence=['public-test'])
    assert not known_schemas(agent)


def test_public_twelve_training_programs_induce_valid_schemas_for_every_family():
    public = json.loads((Path(__file__).resolve().parents[1] / 'tests' / 'fixtures' / 'public_benchmark.json').read_text())
    agent = XAIP(27, config={'structural_learning': True})
    by_family = {}
    for task in public['training']:
        learned = agent.observe_code(task['source'])
        by_family.setdefault(task['family'], set()).update(learned['concepts_learned'])
    records = known_schemas(agent)
    assert set(by_family) == {'polynomial', 'normalize', 'parse_aggregate', 'inner_structure', 'conditional', 'regex_math'}
    for family, parents in by_family.items():
        assert any(parents <= set(record['provenance']) and valid_schema_record(record) for record in records), family


def test_prior_scores_all_literal_fillers_before_option_cap_and_keeps_exploration():
    record = _record(anti_unify("p0.strip().replace('-', '_')", "p0.strip().replace('-', '/')"))
    record['content']['support'] = [{'bindings': [repr(f'value{i}')]} for i in range(40)]
    context = {'inputs': ['str'], 'output': 'str', 'keywords': ['normalize']}
    prior = GrammarPrior()
    for _ in range(30):
        prior.observe("def f(x):\n    return x.strip().replace('-', 'value39')\n", context)
    sources = list(itertools.islice(schema_sources('f', ['x'], [], [record], '', HardBudget(),
                                                prior=prior, context=context), 8))
    outputs = [ps.py_call_function(source.encode(), 'f', [' - ']) for source, _ in sources]
    assert outputs[0] == 'value39', 'a learned filler beyond the old 24-item cap must reach the first candidate'
    assert 'value0' in outputs, 'original-order exploration must survive slot ranking'
    cold = list(itertools.islice(schema_sources('f', ['x'], [], [record], '', HardBudget()), 3))
    assert [ps.py_call_function(source.encode(), 'f', [' - ']) for source, _ in cold] == ['value0', 'value1', 'value2']


@pytest.mark.parametrize('bad_method', ['replace', 'isdigit'])
def test_instantiation_rejects_wrong_arity_and_nonstring_chain_receivers(bad_method):
    schema = anti_unify('p0.lower().strip()', 'p0.upper().strip()')
    assert schema is not None
    with pytest.raises(ValueError):
        instantiate(schema, [bad_method])


def test_numeric_hints_keep_modulus_and_threshold_in_distinct_slots():
    schema = anti_unify("'red' if p0 % 7 == 3 else 'blue'", "'hot' if p0 % 5 >= 2 else 'cold'")
    assert schema is not None
    source, _ = next(schema_sources('f', ['x'], [], [_record(schema)],
                                   "'yes' when x modulo 11 >= 4 otherwise 'no'", HardBudget()))
    tree = ast.parse(source).body[0].body[0].value
    assert tree.test.left.right.value == 11
    assert tree.test.comparators[0].value == 4


def test_explicit_slot_intent_precedes_prior_for_other_literals_and_operators():
    schema = anti_unify("'red' if p0 % 7 == 3 else 'blue'", "'hot' if p0 % 5 >= 2 else 'cold'")
    context = {'inputs': ['int'], 'output': 'str', 'keywords': ['bucket']}
    prior = GrammarPrior()
    for _ in range(30):
        prior.observe("def f(x):\n    return 'red' if x % 7 == 3 else 'blue'\n", context)
    source, _ = next(schema_sources('f', ['x'], [], [_record(schema)],
                                   "'yes' when x modulo 11 >= 4 otherwise 'no'", HardBudget(),
                                   prior=prior, context=context))
    assert [ps.py_call_function(source.encode(), 'f', [x]) for x in (3, 4, 13)] == ['no', 'yes', 'no']


def test_math_method_fillers_respect_receiver_module_and_call_arity():
    schema = anti_unify('math.isqrt(int(p0)) + p0', 'math.floor(int(p0)) + p0')
    sources = list(schema_sources('f', ['x'], [], [_record(schema)], '', HardBudget()))
    assert sources
    for source, _ in sources:
        value = ps.py_call_function(source.encode(), 'f', [4])
        assert isinstance(value, (int, float))


def test_numeric_expression_holes_offer_composed_transformations_not_only_literals():
    schema = anti_unify("sum(int(c0.strip()) for c0 in p0.split(',') if c0.strip())",
                        "max(int(c0.strip()) * 2 for c0 in p0.split(';') if c0.strip())")
    assert schema is not None
    sources = schema_sources('f', ['x'], [], [_record(schema)], "numeric aggregate min split '|'", HardBudget())
    produced = list(itertools.islice(sources, 128))
    assert any('abs(int(c0.strip()))' in source and 'min(' in source for source, _ in produced)
    matching = [source for source, _ in produced if 'abs(int(c0.strip()))' in source and 'min(' in source]
    assert any(ps.py_call_function(source.encode(), 'f', [' -6| | -3 ']) == 3 for source in matching)


def test_string_expression_holes_compose_three_compatible_hinted_methods():
    schema = anti_unify('len(p0.lower()) + len(p0.lower())', "len('fixed') + len('fixed')")
    assert schema is not None
    sources = list(schema_sources('f', ['x'], [], [_record(schema)],
                                  "strip lower replace '-' with '+'", HardBudget()))
    matching = [source for source, _ in sources if ".strip().lower().replace('-', '+')" in source]
    assert matching, 'typed string fragments must compose beyond an observed single method'
    assert ps.py_call_function(matching[0].encode(), 'f', [' A-B ']) == 6


def test_product_explores_unknown_fragments_before_relaxing_explicit_slot_intent():
    schema = anti_unify("sum(int(c0.strip()) for c0 in p0.split(',') if c0.strip())",
                        "max(int(c0.strip()) * 2 for c0 in p0.split(';') if c0.strip())")
    sources = list(itertools.islice(schema_sources('f', ['x'], [], [_record(schema)],
                                                  "aggregate min separator '|'", HardBudget()), 8))
    obeying = [source for source, _ in sources if "min(" in source and ".split('|')" in source]
    assert len(obeying) >= 6, 'most frontier slots should explore unknowns within explicit intent'
    assert len({source for source, _ in sources}) == 8
    assert len(obeying) < 8, 'bounded product exploration must still relax hinted choices'
