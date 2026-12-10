"""Bounded workspace maintenance with transactional, measured skill retention.

Projects must be exclusively caller-owned, as with ContainmentZone. Retention
covers finite saved tool examples and schema, phrase and grammar identities.
"""
from __future__ import annotations

import ast
from collections.abc import Mapping, Sequence
import copy
from pathlib import Path
import stat

from xaip.instructions import capture_agent, restore_agent
from xaip.kernel.kernel import canon, sha


def _integer(spec, name, default, low, high):
    value = spec.get(name, default)
    if type(value) is not int:
        raise TypeError(name + ' must be int')
    if not low <= value <= high:
        raise ValueError(name + ' exceeds wake/sleep bounds')
    return value


def _checked(value, directory):
    from xaip.cli import _checked_path
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError('workspace must be a nonempty path')
    for part in Path(value).absolute().parts:
        if part.casefold().startswith(('controlled_learning', 'phase27', 'phase28')):
            raise PermissionError('historical evidence is protected')
    return _checked_path(value, writing=True, directory=directory, must_exist=True)


def _inventory(root):
    """Bound counts and bytes before containment's complete snapshot read."""
    from xaip.cognition.knowledge import SUFFIXES
    entries = files = total = 0
    supported = []
    pending = [(root, 0)]
    while pending:
        directory, depth = pending.pop()
        if depth > 16:
            raise ValueError('workspace inventory exceeds depth bound')
        children = []
        for child in directory.iterdir():
            entries += 1
            if entries > 2048:
                raise ValueError('workspace inventory exceeds entry bound')
            info = child.lstat()
            is_directory = stat.S_ISDIR(info.st_mode)
            checked = _checked(child, is_directory)
            if not checked.is_relative_to(root):
                raise PermissionError('workspace entry escapes its root')
            children.append((checked, is_directory, info.st_size))
        for child, is_directory, size in sorted(children, key=lambda row: str(row[0]).casefold(), reverse=True):
            if is_directory:
                pending.append((child, depth + 1))
            else:
                files += 1
                total += size
                if files > 256 or size > 1_000_000 or total > 4_000_000:
                    raise ValueError('workspace inventory exceeds file/byte bounds')
                if child.suffix.lower() in SUFFIXES:
                    supported.append(child)
    return sorted(supported)


def _specification(work_spec):
    if work_spec is None:
        work_spec = {}
    if not isinstance(work_spec, Mapping):
        raise TypeError("work_spec must be a mapping")
    spec = copy.deepcopy(dict(work_spec))
    allowed = {'workspace', 'projects', 'task_name', 'goals', 'max_exercises',
               'max_candidates', 'step_limit', 'compact', 'repair', 'ingest', 'companion'}
    if spec.keys() - allowed:
        raise ValueError('unknown wake/sleep work_spec field')
    for name in ('compact', 'repair', 'ingest'):
        if type(spec.get(name, True)) is not bool:
            raise TypeError(name + ' must be bool')
        spec.setdefault(name, True)
    if 'companion' in spec and type(spec['companion']) is not bool:
        raise TypeError('companion must be bool')
    spec['max_exercises'] = _integer(spec, 'max_exercises', 2, 0, 4)
    spec['max_candidates'] = _integer(spec, 'max_candidates', 24, 1, 512)
    spec['step_limit'] = _integer(spec, 'step_limit', 20, 1, 100)
    if 'workspace' in spec and 'projects' in spec:
        raise ValueError('provide workspace or projects')
    if 'workspace' in spec:
        projects = [{'workspace': spec['workspace']}]
    else:
        projects = spec.get('projects', [])
        if 'projects' in spec and (not isinstance(projects, Sequence)
                or isinstance(projects, (str, bytes)) or not 1 <= len(projects) <= 8):
            raise ValueError('projects must contain one to eight projects')
    task = spec.get('task_name', 'wake_sleep')
    if not isinstance(task, str) or not task.strip() or len(task) > 256 or any(c in task for c in '|+\r\n'):
        raise ValueError('task_name must be a bounded public name')
    if 'goals' in spec and spec['goals'] is not None and not isinstance(spec['goals'], dict):
        raise TypeError('goals must be a mapping or None')
    prepared = []
    for index, original in enumerate(projects):
        item = dict(original) if isinstance(original, Mapping) else {'workspace': original}
        if item.keys() - {'workspace', 'task_name', 'goals'} or 'workspace' not in item:
            raise ValueError('invalid project specification')
        item_task = item.get('task_name', task + '_' + str(index))
        if (not isinstance(item_task, str) or not item_task.strip() or len(item_task) > 256
                or any(c in item_task for c in '|+\r\n')):
            raise ValueError('invalid project task_name')
        root = _checked(item['workspace'], True)
        for previous in prepared:
            other = previous['root']
            if root == other or root.is_relative_to(other) or other.is_relative_to(root):
                raise ValueError('project roots must be nonoverlapping')
        goals = item.get('goals', spec.get('goals'))
        if goals is not None and not isinstance(goals, dict):
            raise TypeError('project goals must be a mapping or None')
        prepared.append({'root': root, 'task_name': item_task, 'goals': goals,
                         'sources': _inventory(root)})
    return spec, prepared


def _retained(agent):
    from xaip.python_tools import valid_tool_record
    from xaip.python_tools import valid_schema_record
    from xaip.learning.search_prior import load_prior
    tools, schemas, phrases = {}, {}, {}
    for key in agent.k.store.keys('procedural', 'TOOL|'):
        record = agent.k.store.get('procedural', key)
        name = key.removeprefix('TOOL|')
        if valid_tool_record(record, name) and record['id'] == key and record['reliability'] >= .5:
            tools[key] = copy.deepcopy(record)
    if len(tools) > 256:
        raise ValueError('retention exceeds 256 verified tools')
    for key in agent.k.store.keys('semantic', 'SCHEMA|'):
        record = agent.k.store.get('semantic', key)
        if valid_schema_record(record) and record['id'] == key and agent.mem.valid(record):
            schemas[key] = copy.deepcopy(record)
    for key in agent.k.store.keys('semantic', 'PHRASE|'):
        record = agent.k.store.get('semantic', key)
        if (isinstance(record, dict) and record.get('id') == key
                and record.get('type') == 'phrase_template' and agent.mem.valid(record)):
            from xaip.language.phrases import _valid_content
            if not _valid_content(record.get('content')):
                raise ValueError('invalid existing phrase retention record')
            phrases[key] = copy.deepcopy(record)
    if len(schemas) > 256 or len(phrases) > 256:
        raise ValueError('retention identity inventory exceeds bounds')
    return {'tools': tools, 'schemas': schemas, 'phrases': phrases,
            'prior': copy.deepcopy(load_prior(agent).counts)}


def _tool_preserved(agent, record, saved):
    """Accept exact identity or attributable successful outcome-counter updates."""
    if record == saved:
        return True
    old, new = saved['content'], record['content']
    delta = new['n'] - old['n']
    if not 1 <= delta <= 64 or new['succ'] - old['succ'] != delta:
        return False
    if {k: v for k, v in old.items() if k not in {'n', 'succ'}} != {
            k: v for k, v in new.items() if k not in {'n', 'succ'}}:
        return False
    changing = {'content', 'version', 'timestamp', 'provenance', 'n_evidence', 'reliability'}
    if {k: v for k, v in saved.items() if k not in changing} != {
            k: v for k, v in record.items() if k not in changing}:
        return False
    if (record['version'] != saved['version'] + delta
            or record['n_evidence'] != saved['n_evidence'] + delta
            or record['reliability'] != (new['succ'] + 1) / (new['n'] + 2)):
        return False
    evidence = [key for key in record['provenance'] if key not in saved['provenance']]
    if len(evidence) != delta:
        return False
    for key in evidence:
        proof = agent.k.store.get('episodic', key)
        if (not isinstance(proof, dict) or proof.get('id') != key
                or proof.get('type') != 'tool_outcome' or proof.get('source') != 'tool_execution'
                or proof.get('content') != {'tool': new['name'], 'success': True}
                or not agent.mem.valid(proof)):
            return False
    return True


def _replay(agent, retained):
    from xaip.python_tools import py_call_function, values_equal, valid_tool_record
    from xaip.python_tools import valid_schema_record, schema_core
    from xaip.learning.search_prior import load_prior
    passed = 0
    for key, saved in retained['tools'].items():
        record = agent.k.store.get('procedural', key)
        if not valid_tool_record(record, saved['content']['name']) or not _tool_preserved(agent, record, saved):
            raise RuntimeError('wake/sleep retention changed verified tool ' + key)
        content = record['content']
        for example in saved['content']['examples']:
            try:
                actual = py_call_function(content['source'].encode('utf-8'), content['name'],
                                          copy.deepcopy(example.get('args', [])),
                                          copy.deepcopy(example.get('kwargs', {})))
            except (ValueError, TypeError, RuntimeError, OverflowError, RecursionError) as error:
                raise RuntimeError('wake/sleep retention example crashed for ' + key) from error
            if not values_equal(actual, example['expected']):
                raise RuntimeError('wake/sleep retention example failed for ' + key)
            passed += 1
    for key, saved in retained['schemas'].items():
        record = agent.k.store.get('semantic', key)
        if (not valid_schema_record(record) or not agent.mem.valid(record)
                or schema_core(record['content']) != schema_core(saved['content'])
                or any(support not in record['content']['support'] for support in saved['content']['support'])
                or record['content']['uses'] < saved['content']['uses']):
            raise RuntimeError('wake/sleep retention changed schema ' + key)
    for key, saved in retained['phrases'].items():
        if agent.k.store.get('semantic', key) != saved:
            raise RuntimeError('wake/sleep retention changed phrase ' + key)
    counts = load_prior(agent).counts
    if any(counts.get(context, {}).get(token, 0) < count
           for context, row in retained['prior'].items() for token, count in row.items()):
        raise RuntimeError('wake/sleep retention lost grammar prior counts')
    return {'verified': True, 'total': passed, 'passed': passed,
            'tool_ids': sorted(retained['tools']), 'schema_ids': sorted(retained['schemas']),
            'phrase_ids': sorted(retained['phrases']), 'prior_counts_preserved': True,
            'scope': 'finite saved examples and retained record identities'}


def _dream(agent, limit):
    """Practice schema reconstructions and guarded/composed curriculum exercises."""
    from xaip.python_tools import known_schemas, instantiate
    from xaip.curriculum import _inputs, _cases
    from xaip.python_tools import concept_preconditions, extract_ast_concepts, verify_python_tool
    from xaip.learning.search_prior import record_success
    receipt = {'exercises_attempted': 0, 'exercises_solved': 0,
               'tools_invented': [], 'schema_guided': [], 'evidence': []}
    for schema in known_schemas(agent)[:8]:
        if receipt['exercises_attempted'] >= limit:
            break
        content = schema['content']
        if content['arity'] not in (1, 2):
            continue
        expression = instantiate(content, content['support'][0]['bindings'])
        name = 'sleep_' + sha(canon([schema['id'], expression]))[:12]
        if agent.k.store.get('procedural', 'TOOL|' + name) is not None:
            continue
        params = ['p' + str(i) for i in range(content['arity'])]
        source = 'def ' + name + '(' + ', '.join(params) + '):\n    return ' + expression + '\n'
        training_inputs, heldout_inputs = _inputs(content['arity'], ast.parse(expression, mode='eval').body)
        training, heldout = _cases(source, name, training_inputs), _cases(source, name, heldout_inputs)
        if len(training) < 3 or len(heldout) < 3:
            continue
        receipt['exercises_attempted'] += 1
        verify_python_tool(name, source, training + heldout, params)
        result = agent.invent_tool(name, training + heldout, params, max_candidates=1,
                                   candidate_source=source, active_inquiry=False)
        key = result.get('tool_id')
        if not key or agent.k.store.get('procedural', key) is None:
            continue
        record_success(agent, source, training + heldout, params, 'schema practice', [schema['id']])
        receipt['schema_guided'].append({'schema_id': schema['id'], 'tool_id': key,
                                       'training_verified': len(training), 'heldout_verified': len(heldout)})
        receipt['tools_invented'].append(key)
        receipt['exercises_solved'] += 1
    remaining = limit - receipt['exercises_attempted']
    if remaining:
        curriculum = agent.self_train(remaining)
        receipt['curriculum'] = curriculum
        for field in ('exercises_attempted', 'exercises_solved'):
            receipt[field] += curriculum[field]
        receipt['tools_invented'].extend(curriculum['tools_invented'])
        receipt['evidence'].extend(curriculum.get('evidence', []))
        schemas = known_schemas(agent)[:8]
        for key in curriculum['tools_invented']:
            record = agent.k.store.get('procedural', key)
            if record is None:
                raise RuntimeError('self training did not retain its verified tool')
            content = copy.deepcopy(record['content'])
            verify_python_tool(content['name'], content['source'], content['examples'], content['params'])
            concepts = extract_ast_concepts(content['source'])
            content.update(preconditions=concept_preconditions(concepts[0]) if len(concepts) == 1 else [],
                           epistemic_status='verified_execution', verification_scope='finite_examples')
            agent.mem.update('LEARNING', 'procedural', key, content,
                             reason='sleep_exercise_domain_verified', evidence=[key])
            relevant = [schema['id'] for schema in schemas
                        if any(support['id'] in record['provenance'] for support in schema['content']['support'])]
            record_success(agent, content['source'], content['examples'], content['params'], 'sleep practice', relevant)
    receipt['evidence'] = sorted(set(receipt['evidence'] + receipt['tools_invented']))
    return receipt


def wake_sleep_cycle(agent, work_spec=None):
    """Execute bounded projects, consolidate, and prove retained finite skills.

    Accept workspace or projects (up to eight disjoint paths or {workspace,
    task_name?, goals?} mappings); max_exercises 0..4 (default 2), max_candidates
    1..512 (24), step_limit 1..100 (20), and Boolean compact/repair/ingest (True).
    Empty and document-only roots support maintenance without a repair task.
    """
    spec, projects = _specification(work_spec)
    if agent._ep is not None or agent._state in ('stepped', 'acted'):
        raise RuntimeError('wake/sleep cannot take over an episode or pending action')
    agent.k.store.verify_integrity()
    from xaip.directory_perception import ContainmentZone
    zones = []
    for project in projects:
        zone = ContainmentZone(project['root'], {
            'predicates': {'document': {'check': 'file_exists', 'path': 'receipt.md'}},
            'actions': {'snapshot': [{'op': 'raise'}]}}, seed=agent.k.seed)
        zones.append((zone, zone.snapshot_zone()))
    snapshot = capture_agent(agent)
    configuration = copy.deepcopy(agent.k.config)
    try:
        retained = _retained(agent)
        before = _replay(agent, retained)
        previous_workflow = agent.enable_workflow_learning()
        tasks, ingested = [], []
        for project in projects:
            root = project['root']
            if spec['ingest'] and project['sources']:
                ingested.append(agent.ingest_knowledge([root], campaign_name='wake_sleep'))
            repairable = project['goals'] is not None or any(path.suffix.lower() in {'.py', '.csv', '.json'}
                                                            for path in project['sources'])
            if not repairable:
                repairable = any(Path(name).suffix.lower() == '.csv' for zone, saved in zones
                                 if zone.root_dir == root for name in saved['files'])
            if spec['repair'] and repairable:
                result = agent.auto_repair_directory(root, project['task_name'], goals=project['goals'],
                    step_limit=spec['step_limit'], max_candidates=spec['max_candidates'], rollback_on_failure=True)
                tasks.append(result)
                if result.get('success') is not True:
                    raise RuntimeError('wake task failed: ' + project['task_name'])
                sources = _inventory(root)
                if spec['ingest'] and sources:
                    ingested.append(agent.ingest_knowledge([root], campaign_name='wake_sleep'))
        from xaip.python_tools import induce_schemas, known_schemas
        ids = (agent.k.store.keys('semantic', 'CONCEPT|')[:64]
               + agent.k.store.keys('procedural', 'TOOL|')[:64])
        induce_schemas(agent, ids)
        dreamed = _dream(agent, spec['max_exercises'])
        consolidated = agent.consolidate()
        compacted = agent.compact_memory() if spec['compact'] else None
        retention = _replay(agent, retained)
        retention['before_passed'] = before['passed']
        agent.restore_workflow_learning(previous_workflow)
        agent.k.config.clear()
        agent.k.config.update(configuration)
        receipt = {'schema': 'xaip-wake-sleep-v1', 'status': 'completed', 'tasks': tasks,
                   'ingested': ingested, 'dreamed': dreamed, 'consolidated': consolidated,
                   'compacted': compacted, 'schemas': [r['id'] for r in known_schemas(agent)],
                   'retention': retention, 'state_hash': agent.k.state_hash()}
        # Opt-in companion brains share this bounded sleep pass; generic legacy
        # callers retain their original receipt and do not acquire personal data.
        personal = agent.k.store.get('working', 'COMPANION|state')
        if spec.get('companion', bool(personal)):
            from xaip.cognition.companion import companion_consolidate
            receipt['companion'] = companion_consolidate(agent, {'max_seconds': 30})
            receipt['state_hash'] = agent.k.state_hash()
        agent.k.store.write('WORKSPACE', 'working', 'WAKE_SLEEP|latest', receipt,
                            'wake_sleep_completed', ['wake_sleep:latest'])
        return copy.deepcopy(receipt)
    except BaseException:
        failures = []
        try:
            for zone, saved in reversed(zones):
                try:
                    zone.restore_zone(saved)
                    if zone.snapshot_zone()['zone_sha256'] != saved['zone_sha256']:
                        raise RuntimeError('wake/sleep workspace rollback digest mismatch')
                except BaseException as exc:
                    failures.append(exc)
        finally:
            restore_agent(agent, snapshot)
        if failures:
            raise RuntimeError('wake/sleep rollback could not restore every workspace') from failures[0]
        raise
