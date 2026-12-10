"""Pre-freeze public development contracts; no Revision 3 private tasks."""
import ast
import json
from pathlib import Path

import pytest

from xaip import XAIP
from xaip.environment import python_sandbox as ps


FULL = {'controlled_synthesis': True, 'structural_learning': True,
        'search_priors': True, 'active_inquiry': True}


@pytest.fixture(scope='module')
def material():
    return json.loads((Path(__file__).resolve().parents[1] / 'tests' / 'fixtures' /
                       'public_benchmark.json').read_text(encoding='utf-8'))


def trained(material):
    agent = XAIP(27, config=FULL)
    for item in material['training']:
        agent.observe_code(item['source'], label=item['family'])
        response = agent.invent_tool(item['name'], item['examples'], candidate_source=item['source'],
                                     max_candidates=128, max_steps=100000, intent_hint=item['intent'])
        assert response['examples_verified'] == len(item['examples'])
    return agent


@pytest.mark.parametrize('family', ['normalize', 'conditional', 'inner_structure'])
def test_full_solves_public_unseen_development_with_shared_budgets(material, family):
    agent = trained(material)
    item = next(task for task in material['development'] if task['family'] == family)
    answers = {json.dumps(case['args']): case['expected'] for case in item['hidden_tests']}
    queries = []
    def oracle(args):
        assert args in item['domain']
        queries.append(args)
        return answers[json.dumps(args)]
    response = agent.invent_tool(item['name'], item['examples'], input_domain=item['domain'],
                                 intent_hint=item['intent'], max_candidates=128, max_steps=100000,
                                 oracle=oracle)
    for case in item['hidden_tests']:
        assert ps.values_equal(ps.py_call_function(response['source'].encode(), item['name'], case['args']),
                               case['expected']), response
    assert response['candidate_evaluations'] <= 128
    assert response['ast_steps'] <= 100000
    assert len(queries) <= 4
    if family == 'normalize':
        tree = ast.parse(response['source'])
        assert not any(isinstance(node, (ast.If, ast.IfExp)) for node in ast.walk(tree))


def test_no_small_example_string_lookup_even_without_an_oracle(material):
    agent = trained(material)
    item = next(task for task in material['development'] if task['family'] == 'normalize')
    response = agent.invent_tool(item['name'], item['examples'], input_domain=item['domain'],
                                 intent_hint=item['intent'], max_candidates=128, max_steps=100000)
    tree = ast.parse(response['source'])
    assert not any(isinstance(node, (ast.If, ast.IfExp)) for node in ast.walk(tree))
    assert ps.py_call_function(response['source'].encode(), item['name'], ['bB  ']) == 'bb  '
