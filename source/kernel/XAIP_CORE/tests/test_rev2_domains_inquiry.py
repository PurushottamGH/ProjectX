"""Revision 2 default training domains and structural disagreement contracts."""
import copy
import json
from pathlib import Path

import pytest

from xaip import XAIP
from xaip.environment import python_sandbox as ps


FULL = {'controlled_synthesis': True, 'structural_learning': True,
        'search_priors': True, 'active_inquiry': True}


def test_derived_domain_is_bounded_typed_and_does_not_modify_examples():
    from xaip.environment.learning_synthesis import derive_input_domain
    examples = [{'args': [2, ' A-b ', [1, 2]], 'expected': 3},
                {'args': [5, 'C d', [3]], 'expected': 4}]
    before = copy.deepcopy(examples)
    domain = derive_input_domain(examples, 3)
    assert examples == before
    assert 1 <= len(domain) <= 64
    assert examples[0]['args'] in domain
    assert any(row[0] == 1 for row in domain)
    assert any(row[1] == 'A-b' for row in domain)
    assert any(row[2] == [] for row in domain)
    assert all(type(row[0]) is int and isinstance(row[1], str)
               and isinstance(row[2], list) and len(row) == 3 for row in domain)
    assert len({json.dumps(row, sort_keys=True) for row in domain}) == len(domain)


@pytest.mark.parametrize('examples,source', [
    ([{'kwargs': {'x': 2}, 'expected': 3}], 'def f(x):\n    return x+1\n'),
    ([{'args': [2], 'kwargs': {'y': 3}, 'expected': 5}], 'def f(x,y):\n    return x+y\n'),
])
def test_default_domains_bind_positional_and_keyword_examples(examples, source):
    result = XAIP(27, config=FULL).invent_tool('f', examples, candidate_source=source)
    assert result['examples_verified'] == 1
    assert result['verification_scope'] == 'finite_examples'


def test_derived_domain_retains_distinct_observed_numeric_types():
    from xaip.environment.learning_synthesis import derive_input_domain
    domain = derive_input_domain([{'args': [x], 'expected': x} for x in (True, 1, 1.0)], 1)
    assert {type(row[0]) for row in domain} == {bool, int, float}


def test_inquiry_keyword_observation_uses_candidate_parameter_order():
    agent = XAIP(27)
    programs = ['def f(z,a):\n    return z\n', 'def f(z,a):\n    return a-1\n']
    result = agent.inquire_programs(programs, 'f',
                [{'kwargs': {'z': 2, 'a': 3}, 'expected': 2}], [[3, 2]])
    assert result['status'] == 'ambiguous'
    assert result['inquiry']['args'] == [3, 2]
    assert result['inquiry']['predictions'] == [3, 1]


def test_step_interruption_marks_unprobed_domain_and_retains_completed_disagreement():
    from xaip.environment.learning_synthesis import HardBudget, inquire_programs
    programs = ['def f(x):\n    return x\n',
                'def f(x):\n    return x*x if x<10 else sum(range(x))\n']
    result = inquire_programs(programs, 'f', [{'args': [0], 'expected': 0}],
                               [[2], [1000]], budget=HardBudget(160))
    assert result['budget_exhausted'] is True
    assert result['domain_search_complete'] is False
    assert result['unprobed_domain_inputs'] == 1
    assert result['inquiry']['args'] == [2]
    assert result['inquiry']['predictions'] == [2, 4]
    assert result['queries'] == []


def test_full_public_training_without_explicit_domain_records_prior_counts():
    material = json.loads((Path(__file__).parents[1] / 'tests' / 'fixtures' /
                           'public_benchmark.json').read_text())['training']
    agent = XAIP(2026110107, config=FULL)
    completed, rejected = 0, []
    for task in material:
        agent.observe_code(task['source'], label=task['family'])
        try:
            result = agent.invent_tool(task['name'], task['examples'],
                                       candidate_source=task['source'],
                                       intent_hint=task['intent'])
        except ValueError as error:
            rejected.append(str(error))
            continue
        completed += 1
        for case in task['examples']:
            assert ps.py_call_function(result['source'].encode(), task['name'],
                                       case['args']) == case['expected']
    assert completed == len(material) > 0
    assert rejected == []
    record = agent.k.store.get('semantic', 'GRAMMAR_PRIOR|success')
    assert record and record['content']['counts']['*']
    assert record['content']['counts']['*'].get('method:strip', 0) > 0
    assert record['content']['counts']['*'].get('operator:Mod', 0) > 0


def test_omitted_domain_keeps_authoritative_candidate_preconditions():
    agent = XAIP(27, config=FULL)
    result = agent.invent_tool('reciprocal', [{'args': [39], 'expected': .5}],
                               candidate_source='def reciprocal(x):\n    return 1/(x-37)\n')
    assert result['verification_scope'] == 'finite_examples'
    assert agent.execute_tool('reciprocal', [37])['executed'] is False
    assert agent.k.store.get('semantic', 'GRAMMAR_PRIOR|success')


def test_explicit_invalid_domain_still_rejected():
    agent = XAIP(27, config=FULL)
    with pytest.raises(ValueError, match='input_domain'):
        agent.invent_tool('f', [{'args': [1], 'expected': 2}],
                          candidate_source='def f(x):\n    return x+1\n', input_domain=[])


def test_inquiry_uses_affordable_distinguishing_input_before_prediction_budget_runs_out():
    from xaip.environment.learning_synthesis import HardBudget, inquire_programs
    programs = ['def f(x):\n    return x\n', 'def f(x):\n    return x*x\n']
    result = inquire_programs(programs, 'f', [{'args': [0], 'expected': 0}],
                               [[i] for i in range(2, 62)], oracle=lambda args: args[0]**2,
                               budget=HardBudget(evaluation_limit=10))
    assert result['queries'] == [{'args': [2], 'expected': 4}]
    assert result['survivors'] == [programs[1]]
    assert result['candidate_evaluations'] <= 10
    assert result['frontier_complete'] is False


def test_active_inquiry_distinguishes_partial_normalization_from_schema():
    agent = XAIP(27, config=FULL)
    for i, source in enumerate(("x.strip().lower().replace('-', '_')",
                                "x.strip().upper().replace('-', '~')")):
        agent.observe_code(f'def normalize{i}(x):\n    return {source}\n', label='normalize text')
    examples = [{'args': [' a '], 'expected': 'a'}, {'args': [' b '], 'expected': 'b'}]
    asked = []
    def oracle(args):
        asked.append(copy.deepcopy(args))
        return args[0].strip().lower().replace('-', '#')
    result = agent.invent_tool('normalize_new', examples, max_candidates=128,
                               intent_hint="normalize strip lower replace '-' '#'",
                               input_domain=[[' a '], [' b '], [' X-Y ']], oracle=oracle)
    assert asked == [[' X-Y ']]
    assert result['examples_needed'] == 3
    assert result['schema_ids']
    assert ps.py_call_function(result['source'].encode(), 'normalize_new', [' Z-Q ']) == 'z#q'
    assert result['candidate_evaluations'] <= 128


def test_passive_inquiry_reports_partial_normalization_disagreement():
    agent = XAIP(27, config={'controlled_synthesis': True, 'structural_learning': True,
                              'active_inquiry': True})
    for i, source in enumerate(("x.strip().lower().replace('-', '_')",
                                "x.strip().upper().replace('-', '~')")):
        agent.observe_code(f'def normalize{i}(x):\n    return {source}\n', label='normalize text')
    result = agent.invent_tool('normalize_new',
                [{'args': [' a '], 'expected': 'a'}, {'args': [' b '], 'expected': 'b'}],
                max_candidates=128, intent_hint="normalize strip lower replace '-' '#'",
                input_domain=[[' X-Y ']])
    assert result['status'] == 'ambiguous'
    assert result['ambiguity']['inquiry']['args'] == [' X-Y ']
    assert result['schema_ids']
