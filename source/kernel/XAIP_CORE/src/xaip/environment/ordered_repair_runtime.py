"""Verify declared ordered checks against inert staged repair sources only."""
from __future__ import annotations

import ast
import copy
import hashlib
import math
import time

from xaip.kernel.kernel import _check_json
from . import python_sandbox as ps
from .learning_synthesis import HardBudget
from .search_budget import current_budget


def _finite(value, runtime):
    try:
        runtime.value(value)
        _check_json(value)
    except (RuntimeError, TypeError, ValueError, RecursionError) as error:
        if runtime.synthesis.exhausted: raise
        raise ValueError('Ordered repair checks require bounded finite JSON values.') from error


def _sources(patches, contracts, runtime):
    from xaip import computer_tools
    if (not isinstance(patches, dict) or not 1 <= len(patches) <= 256
            or any(not isinstance(path, str) or not isinstance(source, str) for path, source in patches.items())
            or sum(len(source.encode('utf-8')) for source in patches.values()) > 16 * 1024 * 1024
            or not isinstance(contracts, list) or not 1 <= len(contracts) <= 16):
        raise ValueError('Ordered repair verification requires bounded full staged sources and contracts.')
    computer_tools._repair_contracts(contracts, budget=runtime.synthesis)
    trees, functions, hashes = {}, {}, {}
    for contract in contracts:
        runtime.tick()
        path = contract['path']
        if path not in patches: raise ValueError('Every ordered repair contract requires its full staged source.')
        if path not in trees:
            source = patches[path]
            runtime.synthesis.charge(units=len(source))
            tree = ps.safe_python_ast(source.lstrip('\ufeff'))
            runtime.tick(sum(1 for _ in ast.walk(tree)))
            if (not tree.body or any(not isinstance(node, ast.FunctionDef) or node.decorator_list
                    or node.returns is not None or node.args.defaults or node.args.kw_defaults
                    or any(argument.annotation is not None for argument in node.args.posonlyargs + node.args.args + node.args.kwonlyargs)
                    for node in tree.body)):
                raise ValueError('Ordered staged source must contain inert fixed function definitions only.')
            table = {node.name: node for node in tree.body}
            if len(table) != len(tree.body): raise ValueError('Ordered staged source repeats a function identity.')
            trees[path], functions[path] = tree, table
            hashes[path] = hashlib.sha256(source.encode('utf-8')).hexdigest()
        actual = functions[path].get(contract['symbol'])
        expected = ast.parse(computer_tools._contract_definition(contract)).body[0]
        if actual is None or ast.dump(actual, include_attributes=False) != ast.dump(expected, include_attributes=False):
            raise ValueError('The staged symbol/signature does not match its closed verified repair contract.')
    return trees, hashes


def _ordered(contracts, ordered_checks, runtime):
    if not isinstance(ordered_checks, list) or not 1 <= len(ordered_checks) <= 16:
        raise ValueError('Ordered repair verification requires one to sixteen declared checks.')
    _finite(ordered_checks, runtime)
    selected = []
    Boolean = {'both', 'inside', 'divisible', 'empty'}
    for index, case in enumerate(ordered_checks):
        runtime.tick()
        if (not isinstance(case, dict) or not {'symbol', 'args', 'expected'} <= case.keys()
                or case.keys() - {'symbol', 'args', 'expected', 'result_args'}
                or not isinstance(case['symbol'], str) or not isinstance(case['args'], list)):
            raise ValueError('Invalid ordered repair check fields.')
        found = [contract for contract in contracts if contract['symbol'] == case['symbol']]
        if len(found) != 1: raise ValueError('An ordered check must name one exact contracted staged symbol.')
        contract = found[0]
        if len(case['args']) != len(contract['params']): raise ValueError('Ordered repair check arity mismatch.')
        if 'result_args' in case:
            references = case['result_args']
            if (not isinstance(references, list) or len(references) != len(contract['params'])
                    or any(type(ref) is not int or not 0 <= ref < index for ref in references)):
                raise ValueError('Ordered result arguments must reference exact earlier check indices.')
            if (contract['rule']['op'] != 'both' or any(selected[ref]['rule']['op'] not in Boolean for ref in references)):
                raise ValueError('Ordered Boolean conjunction requires actual earlier Boolean result types.')
        if contract['rule']['op'] in Boolean:
            if type(case['expected']) is not bool: raise ValueError('Ordered Boolean checks require exact Boolean expected values.')
            if contract['rule']['op'] == 'both' and any(type(value) is not bool for value in case['args']):
                raise ValueError('Ordered conjunction arguments must be exact Boolean values.')
        selected.append(contract)
    return selected


def verify_ordered_repair_checks(patches, contracts, ordered_checks, *, max_steps=100000, timeout_seconds=1.5):
    """Use actual prior guest results, sharing all validation and execution cost."""
    if (type(max_steps) is not int or not 0 <= max_steps <= 100000
            or type(timeout_seconds) not in (int, float) or not math.isfinite(timeout_seconds)
            or not 0 <= timeout_seconds <= 1.5):
        raise ValueError('Ordered repair checks require 0..100000 steps and 0..1.5 seconds.')
    exhaustion = 'steps' if max_steps == 0 else 'time' if timeout_seconds == 0 else None
    result = {'status': 'budget_exhausted' if exhaustion else 'verification_failed', 'verified': False,
              'ordered_check_results': [], 'exhaustion': exhaustion,
              'resources': {'guest_steps': 0, 'candidates': 0, 'elapsed_seconds': 0.0}}
    if exhaustion: return result
    budget = HardBudget(max_steps, timeout_seconds=timeout_seconds)
    try:
        runtime = ps._Budget(budget)
        trees, hashes = _sources(patches, contracts, runtime)
        selected = _ordered(contracts, ordered_checks, runtime)
        ordered_checks = copy.deepcopy(ordered_checks)
        namespaces = {path: ps._execution_namespace(tree, runtime) for path, tree in trees.items()}
        for case, contract in zip(ordered_checks, selected):
            runtime.tick()
            args = copy.deepcopy(case['args'])
            if 'result_args' in case:
                args = [result['ordered_check_results'][ref]['result'] for ref in case['result_args']]
                if any(type(value) is not bool for value in args):
                    raise ValueError('Earlier ordered guest results did not supply Boolean conjunction arguments.')
            actual = ps.call_python_case(namespaces[contract['path']], runtime, contract['symbol'], {'args': args})
            _finite(actual, runtime)
            passed = ps.values_equal(actual, case['expected'])
            observation = {'path': contract['path'], 'symbol': contract['symbol'], 'args': args,
                           'result': actual, 'expected': case['expected'], 'passed': passed,
                           'source_sha256': hashes[contract['path']]}
            if 'result_args' in case: observation['result_args'] = list(case['result_args'])
            result['ordered_check_results'].append(observation)
            if not passed:
                result['error'] = 'An actual ordered guest check failed its supplied expectation.'
                return result
        budget.charge()
        result.update(status='verified', verified=True)
    except RuntimeError as error:
        active = current_budget()
        if active is not None and active.exhausted:
            budget.exhausted, budget.exhaustion = True, active.exhaustion
        result.update(status='budget_exhausted' if budget.exhausted else 'verification_failed',
                      verified=False, error=str(error), exhaustion=budget.exhaustion)
    finally:
        result['resources'] = {'guest_steps': budget.steps, 'candidates': 0,
                               'elapsed_seconds': time.perf_counter() - budget.started}
    _check_json(result)
    return result
