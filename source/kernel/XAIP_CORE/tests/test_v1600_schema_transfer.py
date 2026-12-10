"""Cycle 2 source identity retention and bounded affine transfer regressions."""
import copy
import itertools

import pytest
from xaip import XAIP
from xaip.python_tools import valid_schema_record, instantiate, HardBudget, py_call_function
from xaip.environment.schema_learning import schema_sources

ALPHA = 'def alpha_fee(x):\n    return x * x * 3 + x * 2 - 1\n'
BETA = 'def beta_fee(x):\n    return x * x * 3 + x * 1 - 1\n'


def observed():
    a = XAIP(32, config={'structural_learning': True})
    a.observe_code(ALPHA)
    a.observe_code(BETA)
    return a


def test_every_schema_retrievable_after_dreaming_and_duplicate_tool_support():
    a = observed()
    a.wake_sleep_cycle({'max_exercises': 2})
    source = 'def duplicate_sleep(x):\n    return x * x * 3 + x * 2\n'
    a.invent_tool('duplicate_sleep', [{'args': [i], 'expected': i*i*3+i*2} for i in (0,1,2,3)],
                  ['x'], candidate_source=source, active_inquiry=False)
    a.wake_sleep_cycle({'max_exercises': 2})
    records = [a.k.store.get('semantic', k) for k in a.k.store.keys('semantic', 'SCHEMA|')]
    valid = {r['id'] for r in records if valid_schema_record(r)}
    assert valid
    assert {r['id'] for r in a.learned_schemas()} == valid


def test_affine_tail_hypotheses_induced_without_reference():
    records = observed().learned_schemas()
    generalized = [r for r in records if r['content'].get('generalization') == 'affine_tail']
    assert len(generalized) >= 2
    assert any(r['content']['template'] == 'p0 * p0 * 3 + slot_0' for r in generalized)
    assert any(r['content']['template'] == 'p0 * p0 * 3 + p0 * slot_0 + slot_1' for r in generalized)
    assert all(valid_schema_record(r) for r in generalized)


@pytest.mark.parametrize('constant', range(-5, 11))
def test_affine_tail_emits_small_signed_constant(constant):
    records = observed().learned_schemas()
    tail = [r for r in records if r['content'].get('generalization') == 'affine_tail'
            and len(r['content']['holes']) == 1]
    assert tail
    cases = [{'args': [i], 'expected': i*i*3+constant} for i in (0,1,2,3)]
    candidates = list(itertools.islice(schema_sources('f', ['x'], cases, tail, '', HardBudget()),24))
    assert any(py_call_function(s.encode(),'f',[4]) == 48+constant for s,_ in candidates)


def test_only_alpha_beta_autonomously_repair_regional_fee_within_24(tmp_path):
    a = observed()
    module = tmp_path/'calc.py'
    module.write_text('def regional_fee(x):\n    """\n    >>> regional_fee(0)\n    3\n    >>> regional_fee(1)\n    6\n    >>> regional_fee(2)\n    15\n    >>> regional_fee(3)\n    30\n    """\n    return x * x * 3 + x * 2 - 1\n')
    result = a.auto_repair_directory(tmp_path, 'regional_fee_transfer', max_candidates=24,
                                     rollback_on_failure=True)
    assert result['success'], result
    for x in (-7,-1,0,4,12):
        assert py_call_function(module.read_bytes(),'regional_fee',[x]) == x*x*3+3


def test_affine_schema_forged_support_fails_validation():
    record = next(r for r in observed().learned_schemas() if r['content'].get('generalization'))
    forged = copy.deepcopy(record)
    forged['content']['support'][0]['bindings'][0] = '999'
    assert not valid_schema_record(forged)


def test_schema_support_and_migration_reject_mismatched_tool_identity():
    from xaip.python_tools import normalize_schema_support
    a = observed()
    a.invent_tool('alpha_fee', [{'args':[x], 'expected':x*x*3+x*2-1} for x in (0,1,2,3)],
                  ['x'], candidate_source=ALPHA, active_inquiry=False)
    record = next(r for r in a.learned_schemas() if r['content'].get('generalization'))
    content = copy.deepcopy(record['content'])
    support = next(s for s in content['support'] if s['parent_template']=='p0 * p0 * 3 + p0 * 2 - 1')
    support['id'] = 'TOOL|alpha_fee'
    a.mem.update('LEARNING','semantic',record['id'],content,reason='legacy_alias_fixture',evidence=['TOOL|alpha_fee'])
    forged = copy.deepcopy(a.k.store.get('procedural','TOOL|alpha_fee'))
    forged['id'] = 'TOOL|forged_identity'
    a.k.store.write('LEARNING','procedural','TOOL|alpha_fee',forged,'adversarial_identity_fixture',['fixture'])
    assert record['id'] not in {r['id'] for r in a.learned_schemas()}
    normalize_schema_support(a)
    stored = a.k.store.get('semantic',record['id'])
    assert any(s['id']=='TOOL|alpha_fee' for s in stored['content']['support'])


def test_maximum_alias_migration_retains_canonical_support_provenance():
    from xaip.environment.schema_learning import compression_gain
    from xaip.python_tools import normalize_schema_support
    a = observed()
    a.invent_tool('alpha_fee', [{'args':[x], 'expected':x*x*3+x*2-1} for x in (0,1,2,3)],
                  ['x'], candidate_source=ALPHA, active_inquiry=False)
    template = next(r for r in a.learned_schemas() if r['content'].get('generalization'))
    supports = template['content']['support'][:2]
    tool = a.k.store.get('procedural','TOOL|alpha_fee')
    legacy = copy.deepcopy(template)
    legacy['content']['support'] = []
    for i in range(64):
        name = 'migration_alias_' + str(i)
        alias = copy.deepcopy(tool)
        alias['id'] = 'TOOL|' + name
        alias['content']['name'] = name
        alias['content']['source'] = (ALPHA if i%2==0 else BETA).replace(
            'alpha_fee' if i%2==0 else 'beta_fee',name)
        alias['content']['examples'] = [{'args':[x], 'expected':x*x*3+x*(2 if i%2==0 else 1)-1}
                                        for x in (0,1,2,3)]
        a.k.store.write('LEARNING','procedural',alias['id'],alias,'legacy_alias_fixture',['fixture'])
        support = copy.deepcopy(supports[i%2])
        support['id'] = alias['id']
        legacy['content']['support'].append(support)
    legacy['provenance'] = [s['id'] for s in legacy['content']['support']]
    legacy['n_evidence'] = 64
    legacy['content']['compression_gain'] = compression_gain(legacy['content'])
    a.k.store.write('LEARNING','semantic',legacy['id'],legacy,'legacy_support_fixture',['fixture'])
    assert valid_schema_record(legacy)
    assert legacy['id'] in {r['id'] for r in a.learned_schemas()}
    normalize_schema_support(a)
    migrated = a.k.store.get('semantic',legacy['id'])
    assert valid_schema_record(migrated)
    assert {s['id'] for s in migrated['content']['support']} <= set(migrated['provenance'])
    assert legacy['id'] in {r['id'] for r in a.learned_schemas()}
