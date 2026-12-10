"""Measured wake/sleep retention and bounded workspace transactions."""
import copy
from collections import UserDict
from pathlib import Path

import pytest

from xaip import XAIP
from xaip.cognition.wake_sleep import wake_sleep_cycle
from xaip.environment.containment import ContainmentZone
from xaip.python_tools import py_call_function, valid_tool_record


def state(agent):
    return copy.deepcopy((agent.k.state_hash(), agent.k.config, agent.k.store.data,
                          agent._state, agent._ep, agent.k.audit.n))


def project(path, broken=True):
    path.mkdir()
    (path / 'utility.py').write_text('def add_one(x):\n'
        '    """>>> add_one(1) == 2\n    >>> add_one(4) == 5\n    """\n'
        + ('    return x - 1\n' if broken else '    return x + 1\n'))
    return path


def retained_agent():
    agent = XAIP(1300)
    agent.invent_tool('triple', [{'args': [1], 'expected': 3},
        {'args': [-2], 'expected': -6}], ['x'],
        candidate_source='def triple(x):\n    return x * 3\n')
    return agent


@pytest.mark.parametrize('spec', [False, True, 0, 1, [], (), 'workspace', b'workspace'])
def test_non_mapping_spec_rejected_without_mutation(spec):
    agent = XAIP(1300)
    before = state(agent)
    with pytest.raises(TypeError):
        wake_sleep_cycle(agent, spec)
    assert state(agent) == before


@pytest.mark.parametrize('field,value', [
    ('max_exercises', True), ('max_exercises', '2'), ('max_exercises', 2.0),
    ('max_exercises', -1), ('max_exercises', 5),
    ('step_limit', False), ('step_limit', 0), ('step_limit', 101),
    ('step_limit', 2.0), ('max_candidates', True), ('max_candidates', 0),
    ('max_candidates', 513), ('max_candidates', '24'), ('compact', 0),
    ('compact', 'yes'), ('repair', 1), ('repair', None), ('ingest', 0),
    ('ingest', []), ('unknown', 1), ('task_name', ''), ('task_name', 'bad|name'),
    ('task_name', 2), ('projects', []), ('projects', 'directory'),
    ('projects', [1]), ('projects', [{}]), ('projects', [{'workspace': '', 'unknown': 1}]),
    ('workspace', ''), ('workspace', False),
])
def test_invalid_fields_rejected_before_learning(field, value):
    agent = XAIP(1300)
    before = state(agent)
    with pytest.raises((ValueError, TypeError)):
        wake_sleep_cycle(agent, {field: value})
    assert state(agent) == before


def test_empty_maintenance_measures_zero_retention_and_restores_config():
    agent = XAIP(1300)
    config = copy.deepcopy(agent.k.config)
    receipt = wake_sleep_cycle(agent, {'max_exercises': 0})
    assert receipt['status'] == 'completed'
    assert receipt['retention']['verified'] is True
    assert receipt['retention']['total'] == receipt['retention']['passed'] == 0
    assert agent.k.config == config
    assert agent.k.store.get('working', 'WAKE_SLEEP|latest')['status'] == 'completed'


def test_user_mapping_and_no_compaction_are_supported():
    agent = XAIP(1300)
    receipt = wake_sleep_cycle(agent, UserDict(max_exercises=0, compact=False))
    assert receipt['status'] == 'completed'
    assert receipt['compacted'] is None
    assert agent.k.store.get('working', 'COMPACTION|latest') is None


def test_saved_tool_examples_replayed_without_changing_record():
    agent = retained_agent()
    before = copy.deepcopy(agent.k.store.get('procedural', 'TOOL|triple'))
    receipt = wake_sleep_cycle(agent, {'max_exercises': 0})
    assert receipt['retention']['verified'] is True
    assert receipt['retention']['total'] == receipt['retention']['passed'] == 2
    assert receipt['retention']['tool_ids'] == ['TOOL|triple']
    assert agent.k.store.get('procedural', 'TOOL|triple') == before


def test_wake_repairs_and_ingests_nested_ops_atomically(tmp_path):
    root = project(tmp_path / 'service')
    ops = root / 'ops'
    ops.mkdir()
    (ops / 'handbook.md').write_text('Retry limit: 4\n'
        '```python\ndef normalize(text):\n'
        '    return text.strip().lower().replace("-", "_")\n```\n'
        '```python\ndef reciprocal(x):\n'
        '    """>>> reciprocal(38) == 1.0\n    >>> reciprocal(39) == 0.5\n    """\n'
        '    return 1 / (x - 37)\n```\n')
    (ops / 'migration.html').write_text('<html><body><p>Retry limit: 5</p>'
        '<pre><code class="language-python">\ndef normalize_v2(text):\n'
        '    return text.strip().upper().replace(":", "/")\n</code></pre></body></html>')
    agent = retained_agent()
    before = copy.deepcopy(agent.k.store.get('procedural', 'TOOL|triple'))
    receipt = wake_sleep_cycle(agent, {'workspace': root, 'max_exercises': 0})
    assert py_call_function((root / 'utility.py').read_bytes(), 'add_one', [7]) == 8
    assert receipt['tasks'][0]['success'] is True
    assert agent.query_knowledge('Retry', limit=10)['matches']
    assert agent.k.store.get('procedural', 'TOOL|triple') == before
    assert receipt['retention']['passed'] == receipt['retention']['total'] == 2


@pytest.mark.parametrize('name', ['PROJECT_X', 'ARCHIVE', 'controlled_learning_new', 'PHASE27_evidence', 'PHASE28'])
def test_protected_root_is_rejected_without_scan(tmp_path, name):
    root = tmp_path / name
    root.mkdir()
    (root / 'private.md').write_text('Secret: 5')
    agent = XAIP(1300)
    before = state(agent)
    with pytest.raises(PermissionError):
        wake_sleep_cycle(agent, {'workspace': root, 'max_exercises': 0})
    assert state(agent) == before


@pytest.mark.parametrize('kind', ['same', 'nested', 'both', 'too_many'])
def test_project_roots_must_be_bounded_and_nonoverlapping(tmp_path, kind):
    root = tmp_path / 'root'
    root.mkdir()
    nested = root / 'nested'
    nested.mkdir()
    spec = {'projects': [root, root] if kind == 'same' else [root, nested]}
    if kind == 'both':
        spec = {'workspace': root, 'projects': [nested]}
    elif kind == 'too_many':
        spec = {'projects': [root] * 9}
    agent = XAIP(1300)
    before = state(agent)
    with pytest.raises(ValueError):
        wake_sleep_cycle(agent, spec)
    assert state(agent) == before


@pytest.mark.parametrize('kind', ['file_size', 'file_count', 'depth', 'protected_child'])
def test_preflight_inventory_limits_and_protected_descendants(tmp_path, monkeypatch, kind):
    root = tmp_path / 'bounded'
    root.mkdir()
    if kind == 'file_size':
        (root / 'large.md').write_bytes(b'x' * 1_000_001)
    elif kind == 'file_count':
        representative = root / 'representative.txt'
        representative.write_text('x')
        original_iterdir = type(root).iterdir

        def bounded_metadata_entries(directory):
            # Exercise 257 inventory entries with one real file so this test
            # respects the repository's physical file cap during pytest.
            if directory == root:
                return iter([representative] * 257)
            return original_iterdir(directory)

        monkeypatch.setattr(type(root), 'iterdir', bounded_metadata_entries)
    elif kind == 'depth':
        directory = root
        for index in range(17):
            directory /= 'child'
            directory.mkdir()
    else:
        (root / 'controlled_learning_private').mkdir()
    agent = XAIP(1300)
    before = state(agent)
    expected_error = 'workspace inventory exceeds file/byte bounds' if kind == 'file_count' else None
    with pytest.raises((ValueError, PermissionError), match=expected_error):
        wake_sleep_cycle(agent, {'workspace': root, 'max_exercises': 0})
    assert state(agent) == before
    if kind == 'file_count':
        assert list(original_iterdir(root)) == [representative]
        assert representative.read_bytes() == b'x'


@pytest.mark.parametrize('phase', ['ingest', 'self_train', 'consolidate', 'compact_memory'])
def test_phase_failure_restores_repaired_disk_records_config_and_cache(tmp_path, monkeypatch, phase):
    root = project(tmp_path / 'service')
    original = (root / 'utility.py').read_bytes()
    agent = retained_agent()
    zone = ContainmentZone.from_directory(root)
    agent.bind_zone_tools(zone)
    cached_tools = copy.deepcopy(zone._registered_tools)
    before = state(agent)
    original_operation = getattr(agent, 'ingest_knowledge' if phase == 'ingest' else phase)
    def fail(*args, **kwargs):
        if phase != 'self_train':
            original_operation(*args, **kwargs)
        (root / 'new.txt').write_text('must disappear')
        zone.sync_python_tools({})
        agent.k.config['active_inquiry'] = True
        raise RuntimeError('injected phase failure')
    monkeypatch.setattr(agent, 'ingest_knowledge' if phase == 'ingest' else phase, fail)
    with pytest.raises(RuntimeError, match='injected phase failure'):
        wake_sleep_cycle(agent, {'workspace': root, 'max_exercises': 1})
    assert (root / 'utility.py').read_bytes() == original
    assert not (root / 'new.txt').exists()
    assert state(agent) == before
    assert zone._registered_tools == cached_tools


def test_receipt_write_failure_restores_completed_workspace(tmp_path, monkeypatch):
    root = project(tmp_path / 'service')
    original = (root / 'utility.py').read_bytes()
    agent = retained_agent()
    before = state(agent)
    write = agent.k.store.write
    def fail(owner, partition, key, *args, **kwargs):
        result = write(owner, partition, key, *args, **kwargs)
        if key == 'WAKE_SLEEP|latest':
            raise RuntimeError('receipt write failed')
        return result
    monkeypatch.setattr(agent.k.store, 'write', fail)
    with pytest.raises(RuntimeError, match='receipt write failed'):
        wake_sleep_cycle(agent, {'workspace': root, 'max_exercises': 0})
    assert (root / 'utility.py').read_bytes() == original
    assert state(agent) == before


def test_successful_prior_tool_use_during_wake_remains_retained(monkeypatch):
    agent = retained_agent()
    consolidate = agent.consolidate
    def credit_use():
        assert py_call_function(b'def triple(x):\n    return x * 3\n', 'triple', [9]) == 27
        agent.record_tool_outcome('triple', True)
        return consolidate()
    monkeypatch.setattr(agent, 'consolidate', credit_use)
    receipt = wake_sleep_cycle(agent, {'max_exercises': 0})
    assert receipt['retention']['passed'] == 2
    assert agent.k.store.get('procedural', 'TOOL|triple')['content']['succ'] == 2


def test_second_project_failure_restores_first_project(tmp_path):
    first = project(tmp_path / 'first')
    second = tmp_path / 'second'
    second.mkdir()
    (second / 'impossible.py').write_text('def f(x):\n    """>>> f(1) == 2\n'
        '    >>> f(1) == 3\n    """\n    return 0\n')
    before_disk = (first / 'utility.py').read_bytes()
    agent = XAIP(1300)
    before = state(agent)
    with pytest.raises(RuntimeError, match='wake task'):
        wake_sleep_cycle(agent, {'projects': [first, second], 'max_exercises': 0})
    assert (first / 'utility.py').read_bytes() == before_disk
    assert state(agent) == before


def test_sleep_detects_missing_previous_skill_and_rolls_back(monkeypatch):
    agent = retained_agent()
    before = state(agent)
    original = agent.consolidate
    def forget():
        result = original()
        agent.mem.invalidate('LEARNING', 'procedural', 'TOOL|triple', reason='injected forgetting', evidence=['test'])
        return result
    monkeypatch.setattr(agent, 'consolidate', forget)
    with pytest.raises(RuntimeError, match='retention'):
        wake_sleep_cycle(agent, {'max_exercises': 0})
    assert state(agent) == before


def test_schema_guided_dreams_populate_prior_and_preconditions():
    agent = XAIP(1300)
    agent.observe_code('def alpha(x):\n    return abs(x * 2 + 3)\n'
                       'def beta(x):\n    return abs(x * 5 + 7)\n')
    receipt = wake_sleep_cycle(agent, {'max_exercises': 2})
    assert receipt['schemas']
    assert receipt['dreamed']['schema_guided']
    counts = agent.k.store.get('semantic', 'GRAMMAR_PRIOR|success')['content']['counts']['*']
    assert any(key.startswith('schema:SCHEMA|') for key in counts)
    for key in receipt['dreamed']['tools_invented']:
        record = agent.k.store.get('procedural', key)
        assert valid_tool_record(record, record['content']['name'])
        assert 'preconditions' in record['content']


def test_prior_phrase_and_schema_retention_are_measured():
    agent = retained_agent()
    agent.teach_phrase('current objective please', 'what is your objective')
    agent.k.config['structural_learning'] = True
    agent.k.config['search_priors'] = True
    agent.observe_code('def alpha(x):\n    return abs(x * 2 + 3)\n'
                       'def beta(x):\n    return abs(x * 5 + 7)\n')
    phrases = copy.deepcopy({key: agent.k.store.get('semantic', key)
                             for key in agent.k.store.keys('semantic', 'PHRASE|')})
    receipt = wake_sleep_cycle(agent, {'max_exercises': 1})
    assert receipt['retention']['schema_ids']
    assert receipt['retention']['phrase_ids'] == sorted(phrases)
    assert receipt['retention']['prior_counts_preserved'] is True
    assert all(agent.k.store.get('semantic', key) == value for key, value in phrases.items())

