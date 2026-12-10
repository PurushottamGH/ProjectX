"""Revision 2: mutation descriptors stay valid across AST operator families."""
import ast
import copy
from itertools import islice

import pytest

from xaip.environment import python_sandbox as PS


def _function(expression):
    return ast.parse(f"def choose(x, y):\n    return {expression}\n").body[0]


def _mutation(function, replacement):
    return next(item for item in PS._mutations(function) if item[3] == replacement)


def _call(function, args):
    source = ast.unparse(ast.fix_missing_locations(function)) + "\n"
    return PS.py_call_function(source.encode(), "choose", args)


@pytest.mark.parametrize("expression,replacement,args,expected", [
    ("x if not x else y", "toggle_not", [3, 2], 3),
    ("x + y if x else y", ast.Sub, [3, 2], 1),
    ("x if x < y else y", ast.Gt, [3, 2], 3),
], ids=["UnaryOp", "BinOp", "Compare"])
def test_single_family_mutation_preserves_executable_semantics(expression, replacement, args, expected):
    original = _function(expression)
    before = ast.dump(original, include_attributes=False)
    candidate = copy.deepcopy(original)
    PS._mutate(candidate, _mutation(original, replacement))
    assert _call(candidate, args) == expected
    assert ast.dump(original, include_attributes=False) == before


@pytest.mark.parametrize("expression,replacement,args,expected", [
    ("x + 1 if not x else y", 2, [3, 2], 5),
    ("x + y if x else y", ast.Sub, [0, 2], -2),
    ("x if x < y else y + 1", 2, [2, 3], 5),
], ids=["UnaryOp", "BinOp", "Compare"])
def test_combined_independent_family_mutations_both_take_effect(expression, replacement, args, expected):
    original = _function(expression)
    candidate = copy.deepcopy(original)
    PS._mutate(candidate, _mutation(original, "toggle_not"))
    PS._mutate(candidate, _mutation(original, replacement))
    assert _call(candidate, args) == expected


@pytest.mark.parametrize("expression,replacement,expected", [
    ("x if not (x + 1) else y", ast.Sub, 0),
    ("x if x + 1 else y", ast.Sub, 7),
    ("x if x < y else y", ast.Gt, 7),
], ids=["UnaryOp-removal", "BinOp-wrapping", "Compare-wrapping"])
def test_combined_stale_family_descriptor_is_rejected_without_changing_first_mutation(
        expression, replacement, expected):
    original = _function(expression)
    candidate = copy.deepcopy(original)
    first = _mutation(original, "toggle_not")
    second = _mutation(original, replacement)
    PS._mutate(candidate, first)
    after_first = ast.dump(candidate, include_attributes=False)
    assert PS._mutate(candidate, second) is False
    assert ast.dump(candidate, include_attributes=False) == after_first
    assert _call(candidate, [0, 7]) == expected


@pytest.mark.parametrize("expression,field,index,replacement", [
    ("-x", "op", None, ast.Add),
    ("x + y", "op", None, ast.Not),
    ("x < y", "ops", 0, ast.Sub),
], ids=["UnaryOp", "BinOp", "Compare"])
def test_operator_descriptor_cannot_cross_ast_families(expression, field, index, replacement):
    candidate = _function(expression)
    before = ast.dump(candidate, include_attributes=False)
    descriptor = ((("body", 0), ("value", None)), field, index, replacement)
    assert PS._mutate(candidate, descriptor) is False
    assert ast.dump(candidate, include_attributes=False) == before


def test_combined_comparison_indices_remain_independently_mutable():
    function = ast.parse("def choose(x, y, z):\n    return x < y < z\n").body[0]
    descriptors = [item for item in PS._mutations(function) if item[3] is ast.Gt]
    candidate = copy.deepcopy(function)
    for descriptor in descriptors:
        PS._mutate(candidate, descriptor)
    source = ast.unparse(candidate).encode()
    assert PS.py_call_function(source, "choose", [3, 2, 1]) is True
    assert PS.py_call_function(source, "choose", [1, 2, 3]) is False


def test_numeric_unary_operator_uses_singular_op_in_single_and_combined_edits():
    original = _function('-x + 1')
    unary = ((("body", 0), ("value", None), ("left", None)), "op", None, ast.UAdd)
    candidate = copy.deepcopy(original)
    assert PS._mutate(candidate, unary) is True
    assert _call(candidate, [3, 0]) == 4
    assert PS._mutate(candidate, _mutation(original, 2)) is True
    assert _call(candidate, [3, 0]) == 5
    assert _call(original, [3, 0]) == -2


@pytest.mark.parametrize("expression", [
    "x if not (x + 1) else y",
    "x if x + 1 else y",
    "x if x < y else y",
], ids=["UnaryOp", "BinOp", "Compare"])
def test_tool_sources_combined_mutations_do_not_crash_or_emit_invalid_ast(expression):
    source = f"def choose(x, y):\n    return {expression}\n"
    examples = [{"args": [2, 3], "expected": 2}]
    candidates = list(islice(PS._tool_sources("choose", ["x", "y"], examples, source), 64))
    assert len(candidates) >= 7
    for candidate, _ in candidates:
        compile(ast.parse(candidate), "<rev2-mutation>", "exec")
