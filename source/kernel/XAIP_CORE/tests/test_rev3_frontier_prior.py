"""Hand-checked public development regressions for frontier and slot learning."""
import ast
import copy

import pytest

from xaip.environment import python_sandbox as ps
from xaip.environment.learning_synthesis import HardBudget, _evaluate, inquire_programs, synthesize
from xaip.environment.schema_learning import anti_unify, schema_sources
from xaip.learning.search_prior import GrammarPrior


TEXT_CONTEXT = {'inputs': ['str'], 'output': 'str', 'keywords': ['normalize']}


def test_literal_and_fragment_counts_distinguish_successful_fillers():
    prior = GrammarPrior()
    prior.observe("def f(x):\n    return x.lower().replace('-', '_')\n", TEXT_CONTEXT)
    row = prior.counts['*']
    assert any(key.startswith('literal:str:') for key in row)
    assert any(key.startswith('fragment:') for key in row)
    assert prior.score("x.replace('-', '_')", TEXT_CONTEXT) > prior.score("x.replace(':', '/')", TEXT_CONTEXT)
    assert len(row) <= 512


def test_filler_learning_scores_before_cap_and_preserves_exploration():
    prior = GrammarPrior()
    for method, repetitions in [('upper', 12), ('casefold', 10), ('rstrip', 8),
                                ('lstrip', 6), ('strip', 4)]:
        for _ in range(repetitions):
            prior.observe('x.' + method + '()', TEXT_CONTEXT)
    values = ['lower', 'strip', 'lstrip', 'rstrip', 'casefold', 'upper']
    before = copy.deepcopy(values)
    assert hasattr(prior, 'order_fillers'), 'slot ranking must happen before schema product truncation'
    ordered = prior.order_fillers(values, 'method', TEXT_CONTEXT, budget=HardBudget())
    assert ordered[0] == 'upper'
    assert ordered[3] == 'lower'
    assert set(ordered) == set(values)
    assert values == before
    assert ordered == prior.order_fillers(values, 'method', TEXT_CONTEXT)
    assert GrammarPrior().order_fillers(values, 'method', TEXT_CONTEXT) == values


def _schema_record(first, second):
    schema = anti_unify(first, second)
    assert schema is not None
    bindings = schema.pop('bindings')
    schema['support'] = [{'bindings': row, 'template': template}
                         for row, template in zip(bindings, (first, second))]
    schema['keywords'] = ['normalize']
    return {'id': 'SCHEMA|public-slot-development', 'content': schema}


def test_full_slot_learning_reduces_unseen_public_development_combination():
    # The short successful fragment was taught; its combination with strip was not.
    record = _schema_record("p0.strip().upper().replace(':', '/')",
                            "p0.strip().lower().replace('-', '~')")
    examples = [{'args': [' A:B '], 'expected': 'a~b'},
                {'args': [' C:D '], 'expected': 'c~d'}]
    prior = GrammarPrior()
    for _ in range(12):
        prior.observe("def f(x):\n    return x.lower().replace(':', '~')\n", TEXT_CONTEXT)
    def attempts(guidance):
        budget = HardBudget(evaluation_limit=128)
        for source, _ in schema_sources('clean', ['text'], examples, [record],
                                        'normalize text', budget, prior=guidance, context=TEXT_CONTEXT):
            _, failures = _evaluate(source, 'clean', examples, budget)
            if not failures:
                assert ps.py_call_function(source.encode(), 'clean', [' E:F ']) == 'e~f'
                return budget.candidate_evaluations
        raise AssertionError('public development combination was not explored')
    guided, unguided = attempts(prior), attempts(None)
    assert guided < unguided
    assert guided <= 8


def _concept(expression, index):
    return {'id': 'CONCEPT|public-frontier-' + str(index), 'arity': 1,
            'template': ast.unparse(ast.parse(expression, mode='eval').body)}


def test_active_frontier_retains_three_domain_distinct_predictions_after_equivalent_fits():
    # Twenty wrappers agree everywhere and must not crowd out later square/abs structures.
    concepts = [_concept('p0' + ' + 0' * i, i) for i in range(1, 21)]
    concepts += [_concept('p0 * p0', 21), _concept('abs(p0)', 22)]
    result = synthesize('f', [{'args': [0], 'expected': 0}], ['x'], 128,
                        None, concepts, [], None, '', 100000, [[-2], [3]], None, True)
    inquiry = result['ambiguity']['inquiry']
    assert inquiry is not None
    assert len(set(inquiry['predictions'])) >= 3
    assert result['candidate_evaluations'] <= 128
    assert result['ast_steps'] <= 100000
    assert result['domain_distinct_hypotheses'] >= 3


def test_synthesis_preserves_structural_schema_fit_for_domain_discovery():
    record = _schema_record("p0.strip().lower().replace('-', '_')",
                            "p0.strip().upper().replace('-', '~')")
    result = synthesize('clean', [{'args': [' a '], 'expected': 'a'},
                                  {'args': [' b '], 'expected': 'b'}], ['x'], 128,
                        None, [], [record], None, "normalize replace '-' '#'", 100000,
                        [[' X-Y ']], None, True)
    assert result['schema_ids']
    assert len(set(result['ambiguity']['inquiry']['predictions'])) >= 3
    assert result['inquiry_candidate_evaluations'] > 0
    assert result['candidate_evaluations'] <= 128


def test_incomplete_prediction_scan_reports_budget_without_false_confidence():
    programs = ['def f(x):\n    return x\n', 'def f(x):\n    return x*x\n',
                'def f(x):\n    return abs(x)\n']
    result = inquire_programs(programs, 'f', [{'args': [0], 'expected': 0}],
                               [[-2], [3], [4]], budget=HardBudget(evaluation_limit=7))
    assert result['candidate_evaluations'] <= 7
    assert result['domain_search_complete'] is False
    assert result['unprobed_domain_inputs'] == 2
    assert result['inquiry']['predictions'] == [-2, 4, 2]
    assert result['budget_exhausted'] is True
    assert result['queries'] == []


def test_unsolved_search_marks_consumed_execution_ceiling():
    with pytest.raises(ps.SynthesisError) as failure:
        synthesize('f', [{'args': [2], 'expected': 999}], ['x'], 1,
                   None, [], [], None, '', 1000, [[3]], None, True)
    assert failure.value.diagnostics['candidate_evaluations'] == 1
    assert failure.value.diagnostics['budget_exhausted'] is True


def test_generator_subchain_does_not_consume_whole_json_tool_executions():
    record = _schema_record("(int(c0.strip()) for c0 in p0.split(','))",
                            "(float(c0.strip()) for c0 in p0.split(';'))")
    concepts = [_concept('p0', 0), _concept('int(p0.strip())', 1)]
    result = synthesize('f', [{'args': [' 3 '], 'expected': 3},
                              {'args': [' 4 '], 'expected': 4}], ['x'], 2,
                        None, concepts, [record], None, 'parse number', 10000,
                        None, None, False)
    assert result['candidate_evaluations'] <= 2
    assert ps.py_call_function(result['source'].encode(), 'f', [' 4 ']) == 4
