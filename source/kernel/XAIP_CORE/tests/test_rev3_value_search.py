"""General anti-memorization and composition regressions, independent of heldout seeds."""
import ast

import pytest

from xaip.environment import python_sandbox as ps
from xaip.environment.learning_synthesis import HardBudget
from xaip.environment.value_search import ValueSearch


def observe(search, expression, values):
    search.observe(search.source(expression), [],
                   tuple(('value', ps._observation_key(value)) for value in values))


@pytest.mark.parametrize('labels', [('alpha', 'beta'), (11, 23), (-4, 8)])
def test_controlled_abduction_rejects_single_example_constant_leaves(labels):
    search = ValueSearch('f', ['x'], [{'args': [' A '], 'expected': labels[0]},
                                    {'args': [' B '], 'expected': labels[1]}], [], HardBudget())
    # Pin the controlled policy separately so the v11 direct low-level API
    # retains its documented compatibility behavior.
    search.min_constant_support = 2
    observe(search, 'x == " A "', [True, False])
    observe(search, repr(labels[0]), [labels[0], labels[0]])
    observe(search, repr(labels[1]), [labels[1], labels[1]])
    assert search._abduce() is None


def test_repeated_identical_arguments_do_not_support_a_constant_branch_twice():
    cases = [{'args': [1], 'expected': 'yes'}, {'args': [1], 'expected': 'yes'},
             {'args': [2], 'expected': 'no'}, {'args': [2], 'expected': 'no'}]
    search = ValueSearch('f', ['x'], cases, [], HardBudget())
    search.min_constant_support = 2
    observe(search, 'x < 2', [True, True, False, False])
    observe(search, "'yes'", ['yes'] * 4)
    observe(search, "'no'", ['no'] * 4)
    assert search._abduce() is None


def test_constant_buckets_with_two_distinct_examples_each_still_generalize():
    cases = [{'args': [x], 'expected': label} for x, label in
             [(1, 'low'), (2, 'low'), (7, 'high'), (8, 'high')]]
    search = ValueSearch('f', ['x'], cases, [], HardBudget())
    search.min_constant_support = 2
    observe(search, 'x < 5', [True, True, False, False])
    observe(search, "'low'", ['low'] * 4)
    observe(search, "'high'", ['high'] * 4)
    source, _ = search._abduce()
    assert ps.py_call_function(source.encode(), 'f', [0]) == 'low'
    assert ps.py_call_function(source.encode(), 'f', [9]) == 'high'


def test_nonconstant_single_example_branches_are_available():
    cases = [{'args': [-2], 'expected': 2}, {'args': [3], 'expected': 3}]
    search = ValueSearch('f', ['x'], cases, [], HardBudget())
    search.min_constant_support = 2
    observe(search, 'x < 0', [True, False])
    observe(search, '-x', [2, -3])
    observe(search, 'x', [-2, 3])
    source, _ = search._abduce()
    assert ps.py_call_function(source.encode(), 'f', [-7]) == 7
    assert ps.py_call_function(source.encode(), 'f', [8]) == 8


def test_active_composition_keeps_distinct_same_example_string_structures():
    cases = [{'args': [' A'], 'expected': 'a'}, {'args': [' B'], 'expected': 'b'}]
    search = ValueSearch('f', ['x'], cases, [], HardBudget())
    search.active_inquiry = True
    observe(search, 'x.strip()', ['A', 'B'])
    observe(search, 'x.lstrip()', ['A', 'B'])
    stream = search.candidates()
    sources = [source for source, _ in stream]
    assert any(ps.py_call_function(source.encode(), 'f', [' C ']) == 'c ' for source in sources)


def test_hinted_three_step_string_pipeline_is_available_without_lookup():
    search = ValueSearch('f', ['x'], [{'args': [' A_B '], 'expected': 'a:b '},
                                    {'args': [' C_D '], 'expected': 'c:d '}], [], HardBudget())
    search.intent_hint = "normalize text lstrip lower replace '_' with ':'"
    search.min_constant_support = 2
    observe(search, 'x', [' A_B ', ' C_D '])
    sources = [source for source, _ in search.candidates()]
    matching = [source for source in sources if 'lstrip' in source and 'lower' in source and 'replace' in source]
    assert matching
    assert any(ps.py_call_function(source.encode(), 'f', [' E_F  ']) == 'e:f  ' for source in matching)
