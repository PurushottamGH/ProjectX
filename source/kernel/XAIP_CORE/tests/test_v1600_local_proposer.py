"""Offline hypotheses must earn promotion through the existing strict airlock."""
import ast
import copy
import itertools
import json
from pathlib import Path

import pytest


def test_default_local_proposer_is_deterministic_and_airlock_verified():
    from xaip import XAIP
    from xaip.cognition.local_proposer import default_local_proposer
    request = {'kind':'code','tool_name':'default_curve','param_names':['x'],
               'examples':[{'args':[x],'expected':5*x*x-3*x+8} for x in (0,1,2,3)]}
    first = default_local_proposer(request)
    assert first == default_local_proposer(request)
    assert 0 < len(first) <= 24
    result = XAIP(32).propose_batch(first,max_candidates=12)
    assert result['accepted'] == 1

from xaip import XAIP


def provider(limit=24):
    from xaip.cognition.local_proposer import LocalSystem1Proposer
    return LocalSystem1Proposer(max_proposals=limit)


@pytest.mark.parametrize('degree,coefficients', [(1, [4, -3]), (2, [2, 3, -4]), (3, [-2, 1, 3, 7])])
def test_polynomial_hypotheses_generalize_through_airlock(degree, coefficients):
    polynomial = lambda x: sum(c * x ** (degree - i) for i, c in enumerate(coefficients))
    cases = [{'args': [x], 'expected': polynomial(x)} for x in [-2, -1, 0, 1, 3]]
    a = XAIP(32)
    result = a.invent_tool('polynomial', cases, ['x'], max_candidates=12, use_local_proposer=True,
                           input_domain=[[-7], [8]])
    assert result['status'] == 'accepted' and result['system1_batch']['accepted'] >= 1
    assert a.execute_tool('polynomial', [9])['result'] == polynomial(9)
    assert a.k.store.keys('semantic', 'CONCEPT|')


@pytest.mark.parametrize('inputs,expected,heldout,want', [
    (['  ALPHA-BETA ', ' X-Y '], ['alpha_beta', 'x_y'], ' ZETA-THETA ', 'zeta_theta'),
    (['a|b|c', 'x|y'], [['a', 'b', 'c'], ['x', 'y']], 'm|n', ['m', 'n']),
    (['  hello world ', ' TEST case '], ['Hello World', 'Test Case'], ' third EXAMPLE ', 'Third Example'),
])
def test_string_method_and_delimiter_proposals(inputs, expected, heldout, want):
    a = XAIP(32)
    result = a.invent_tool('normalize', [{'args': [x], 'expected': y} for x, y in zip(inputs, expected)],
                          ['text'], max_candidates=12, use_local_proposer=True)
    assert result['status'] == 'accepted'
    assert a.execute_tool('normalize', [heldout])['result'] == want


def test_owned_dictionary_accumulator_with_filter_and_affine_values():
    a = XAIP(32)
    cases = [
        {'args': [[{'active': True, 'region': 'a', 'units': 4}, {'active': True, 'region': 'a', 'units': 7},
                   {'active': False, 'region': 'b', 'units': 100}]], 'expected': {'a': 17}},
        {'args': [[{'active': True, 'region': 'b', 'units': -2}, {'active': True, 'region': 'c', 'units': 5}]],
         'expected': {'b': 1, 'c': 8}},
    ]
    result = a.invent_tool('by_region', cases, ['rows'], max_candidates=12, use_local_proposer=True)
    assert result['status'] == 'accepted'
    rows = [{'active': True, 'region': 'new', 'units': 10}, {'active': True, 'region': 'new', 'units': -1}]
    before = copy.deepcopy(rows)
    assert a.execute_tool('by_region', [rows])['result'] == {'new': 15}
    assert rows == before


def test_provider_is_deterministic_caller_owned_and_bounded():
    request = {'kind': 'code', 'tool_name': 'f', 'param_names': ['x'],
               'examples': [{'args': [x], 'expected': x * x + 3} for x in [-2, -1, 0, 1, 2]]}
    before = copy.deepcopy(request)
    p = provider(2)
    first = p(request)
    assert first and len(first) <= 2 and first == p(request) and request == before
    assert all(candidate['kind'] == 'code' for candidate in first)
    first[0]['source'] = 'corrupted'
    assert p(request)[0]['source'] != 'corrupted'
    source = Path(__file__).resolve().parents[1] / 'src/xaip/cognition/local_proposer.py'
    tree = ast.parse(source.read_text())
    assert not any(isinstance(node, ast.ImportFrom) and (node.module or '').startswith('xaip.environment')
                   for node in ast.walk(tree))


@pytest.mark.parametrize('limit', [0, 25, True, 1.5, None])
def test_local_provider_limit_validation(limit):
    with pytest.raises((ValueError, TypeError)):
        provider(limit)


@pytest.mark.parametrize('operation', ['invent', 'repair', 'autopilot', 'doctor', 'sovereign', 'cycle', 'tables'])
@pytest.mark.parametrize('value', [None, 1, 'true'])
def test_local_selection_requires_boolean_before_work(operation, value, tmp_path):
    a = XAIP(32)
    with pytest.raises((ValueError, TypeError), match='Boolean|bool'):
        if operation == 'invent':
            a.invent_tool('f', [{'args': [1], 'expected': 2}], ['x'], use_local_proposer=value)
        elif operation == 'repair':
            a.auto_repair_directory(tmp_path, 'f', use_local_proposer=value)
        elif operation == 'autopilot':
            a.autopilot(tmp_path, 'f', use_local_proposer=value)
        elif operation == 'doctor':
            a.doctor([tmp_path], 'f', use_local_proposer=value)
        elif operation == 'sovereign':
            a.run_sovereign_cycle([tmp_path], 'f', use_local_proposer=value)
        elif operation == 'tables':
            a.analyze_tables({}, [], use_local_proposer=value)
        else:
            a.run_brain_cycle(tmp_path, use_local_proposer=value)


def test_custom_proposer_keeps_precedence_and_strict_rejection():
    a = XAIP(32)
    calls = []
    def custom(request):
        calls.append(request)
        return [{'kind': 'code', 'source': 'def f(x):\n    return open(x)\n'},
                {'kind': 'code', 'source': 'def f(x):\n    return x * 3\n'}]
    result = a.invent_tool('f', [{'args': [2], 'expected': 6}, {'args': [4], 'expected': 12}], ['x'],
                          use_local_proposer=True, proposer=custom, max_candidates=12)
    assert len(calls) == 1 and result['system1_batch']['rejected'] == 1
    assert a.execute_tool('f', [7])['result'] == 21


def project(root):
    root.mkdir(parents=True, exist_ok=True)
    (root / 'helper.py').write_text('def grow(x):\n    """>>> grow(0) == 3\n    >>> grow(1) == 6\n    >>> grow(2) == 11\n    """\n    return x\n')
    (root / 'main.py').write_text('from helper import grow\ndef total(x):\n    """>>> total(0) == 5\n    >>> total(1) == 8\n    >>> total(2) == 13\n    """\n    return grow(x)\n')


@pytest.mark.parametrize('operation', ['repair', 'autopilot', 'doctor', 'sovereign'])
def test_multifile_doctests_and_sibling_signatures(operation, tmp_path):
    project(tmp_path)
    a = XAIP(32)
    if operation == 'repair':
        result = a.auto_repair_directory(tmp_path, 'project', max_candidates=12, use_local_proposer=True)
    elif operation == 'autopilot':
        result = a.autopilot(tmp_path, 'project', max_candidates=12, max_exercises=0,
                             report_path=None, use_local_proposer=True)
    elif operation == 'doctor':
        result = a.doctor([tmp_path], 'project', max_candidates=12, max_exercises=0,
                          report_path=None, use_local_proposer=True)
    else:
        result = a.run_sovereign_cycle([tmp_path], 'project', max_candidates=12, max_exercises=0,
                                       report_path=None, use_local_proposer=True)
    assert result['success']
    from xaip.python_tools import py_call_function
    resolver = {p.stem: p.read_text() for p in tmp_path.glob('*.py')}
    assert py_call_function(resolver['main'].encode(), 'total', [7], module_resolver=resolver) == 68
    assert 'from helper import grow' in resolver['main']


def tables(root):
    root.mkdir(parents=True, exist_ok=True)
    (root / 'customers.csv').write_text('id,region\n1,East\n2,West\n')
    (root / 'orders.json').write_text(json.dumps([
        {'id': 10, 'customer_id': 1, 'amount': 20, 'paid': 1},
        {'id': 11, 'customer_id': 2, 'amount': 9, 'paid': 1},
        {'id': 12, 'customer_id': 1, 'amount': 100, 'paid': 0}]))
    (root / 'refunds.json').write_text(json.dumps([
        {'order_id': 10, 'amount': 5}, {'order_id': 11, 'amount': 1}, {'order_id': 12, 'amount': 0}]))
    return {name: root / (name + ('.csv' if name == 'customers' else '.json'))
            for name in ['customers', 'orders', 'refunds']}


def test_three_table_join_summary_passes_heldout_airlock(tmp_path):
    sources = tables(tmp_path / 'train')
    heldout = tables(tmp_path / 'heldout')
    rows = json.loads(heldout['orders'].read_text())
    rows.append({'id': 13, 'customer_id': 1, 'amount': 8, 'paid': 1})
    heldout['orders'].write_text(json.dumps(rows))
    refunds = json.loads(heldout['refunds'].read_text()) + [{'order_id': 13, 'amount': 2}]
    heldout['refunds'].write_text(json.dumps(refunds))
    a = XAIP(32)
    result = a.analyze_tables(sources, [{'region': 'East', 'net': 15}, {'region': 'West', 'net': 8}],
                             use_local_proposer=True, max_candidates=12,
                             heldout_tables=[{'sources': heldout, 'expected': [{'region': 'East', 'net': 21},
                                                                            {'region': 'West', 'net': 8}]}])
    assert result['rows'] == [{'region': 'East', 'net': 15}, {'region': 'West', 'net': 8}]
    assert 'JOIN' in result['sql'] and 'GROUP BY' in result['sql']
    winner = next(r for r in result['system1_batch']['results'] if r['status'] == 'accepted')
    assert winner['heldout_verified'] == 1


def test_decimal_csv_group_sum_uses_finite_relational_scalars(tmp_path):
    path = tmp_path / 'charges.csv'
    path.write_text('region,amount\nEast,4.25\nWest,2.5\nEast,5.5\n')
    a = XAIP(32)
    result = a.analyze_tables({'charges': path}, [{'region': 'East', 'total': 9.75},
                                                {'region': 'West', 'total': 2.5}],
                             use_local_proposer=True, max_candidates=1)
    assert result['rows'] == [{'region': 'East', 'total': 9.75}, {'region': 'West', 'total': 2.5}]
    assert result['system1_batch']['candidates_tried'] == 1


def test_csv_group_by_summary_and_brain_project_use_airlock(tmp_path):
    a = XAIP(32)
    root = tmp_path / 'brain'
    a.init_brain_workspace(root, auth_key='test-key')
    project(root / 'inbox/projects/p')
    (root / 'inbox/tables/sales.csv').write_text('region,units\nEast,4\nWest,5\nEast,2\n')
    result = a.run_brain_cycle(root, max_exercises=0, max_candidates=12,
                              use_local_proposer=True, auth_key='test-key')
    assert result['success'] and result['projects'][0]['success']
    assert any('GROUP BY' in r['result']['sql'] for r in result['proposals']['results']
               if r['status'] == 'accepted' and r['kind'] == 'relational_sql')
    assert a.run_brain_cycle(root, max_exercises=0, use_local_proposer=True,
                             auth_key='test-key')['proposals']['accepted'] == 0


def test_unknown_and_overlarge_input_abstain():
    assert provider()({'kind': 'unknown'}) == []
    assert provider()({'kind': 'code', 'tool_name': 'f', 'param_names': ['x'],
                       'examples': [{'args': ['x' * 100001], 'expected': 'x'}]}) == []


# These cover every sign/zero pattern in sparse and dense polynomials, including
# negative leading terms and cancellation. Uneven samples require divided
# differences rather than assuming the examples lie on a consecutive grid.
SIGNED_POLYNOMIALS = (
    list(itertools.product([-9, -2, 1, 7], [-5, 0, 6])) +
    list(itertools.product([-4, 1, 5], [-3, 0, 8], [-7, 0, 2, 11])) +
    list(itertools.product([-2, 1], [-3, 0, 5], [-4, 0, 7], [-9, 0, 2, 13]))
)


@pytest.mark.parametrize('coefficients', SIGNED_POLYNOMIALS,
                         ids=lambda values: 'degree' + str(len(values) - 1) + '_' + '_'.join(map(str, values)))
def test_polynomial_signed_coefficient_grid(coefficients):
    degree = len(coefficients) - 1
    expected = lambda x: sum(c * x ** (degree - i) for i, c in enumerate(coefficients))
    cases = [{'args': [x], 'expected': expected(x)} for x in [-5, -2, 0, 3, 6]]
    proposals = provider(1)({'kind': 'code', 'tool_name': 'curve', 'param_names': ['x'], 'examples': cases})
    assert len(proposals) == 1
    a = XAIP(32)
    result = a.verify_proposal(proposals[0], max_candidates=1,
                              heldout_examples=[{'args': [x], 'expected': expected(x)} for x in [-11, 1, 12]])
    assert result['status'] == 'accepted' and result['heldout_verified'] == 3
    assert a.execute_tool('curve', [-7])['result'] == expected(-7)
