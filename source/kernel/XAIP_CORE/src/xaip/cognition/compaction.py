"""Audited memory hygiene without deletion, execution, or historical file reads."""
from __future__ import annotations

import copy
import math

from xaip.kernel.kernel import canon, sha
from xaip.python_tools import valid_concept_record, valid_tool_record, verify_python_tool


_compaction_ref_fields = ('concept_ids', 'tool_ids', 'rskill_ids', 'skill_ids')
_compaction_errors = (ValueError, TypeError, KeyError, AttributeError, OverflowError,
                      RuntimeError, RecursionError)
_compaction_schema = 'xaip-memory-compaction-v1'


def compaction_threshold(value):
    """Reject booleans and nonfinite/out-of-range values without coercion."""
    if type(value) not in (int, float):
        raise TypeError('min_reliability must be a finite number')
    if not 0 <= value <= 1 or not math.isfinite(value):
        raise ValueError('min_reliability must be between zero and one')
    return value


def compaction_live(record):
    """Malformed live values still require hygiene; retirement is explicit."""
    relations = record.get('relations') if isinstance(record, dict) else None
    return not isinstance(relations, dict) or not ({'invalidated', 'superseded_by'} & relations.keys())


def compaction_valid_tool(key, record):
    try:
        content = record['content']
        name = content['name']
        return (key == record['id'] and key == 'TOOL|' + name
                and valid_tool_record(record, name)
                and bool(verify_python_tool(name, content['source'], content['examples'], content['params'])))
    except _compaction_errors:
        return False


def compaction_valid_rskill(agent, key, record):
    """Respect empirical consolidated priors rather than inventing a new ratio."""
    from xaip.action.controller import _valid_evidence_record
    from xaip.language.interface import _valid_envelope, _valid_schema
    try:
        return (_valid_evidence_record(agent, record, 'relational_skill', 'procedural', key)
                and _valid_envelope(record, 'relational_skill') and _valid_schema(record)
                and key == 'R_SKILL|' + sha(canon(record['content']['desired']))
                and all(type(record['content'][name]) is int and record['content'][name] <= 2**63 - 1
                        for name in ('succ', 'n')))
    except _compaction_errors:
        return False


def compaction_valid_concept(key, record):
    try:
        return (valid_concept_record(record) and record['id'] == key
                and record['reliability'] >= 0.5)
    except _compaction_errors:
        return False


def compaction_valid_book(agent, namespace, key, record, backing):
    """Check typed playbook evidence and references without following aliases."""
    from xaip.language.interface import _valid_envelope
    try:
        if namespace == 'procedural':
            if record['id'] != key or not _valid_envelope(record, 'playbook'):
                return False
            content = record['content']
            if content.get('domain') == 'pure_python_workspace_repair':
                from xaip.cognition.memory_search import _playbook
                excluded = set(agent.k.store.keys('semantic', 'CONCEPT|')
                               + agent.k.store.keys('procedural', 'TOOL|')) - backing
                return _playbook(agent, content, excluded)
        else:
            from xaip.cognition.memory_search import _playbook
            content = record
            excluded = set(agent.k.store.keys('semantic', 'CONCEPT|')
                           + agent.k.store.keys('procedural', 'TOOL|')) - backing
            return _playbook(agent, content, excluded)
        refs = []
        for field in _compaction_ref_fields:
            if field not in content:
                continue
            values = content[field]
            if not isinstance(values, list) or any(not isinstance(value, str) for value in values):
                return False
            if values != sorted(set(values)):
                return False
            refs.extend(values)
        return bool(refs) and all(value in backing for value in refs)
    except _compaction_errors:
        return False


def compaction_scan(agent, threshold):
    invalid_tools, invalid_rskills, backing = [], [], set()
    tools, skills, concepts = [], [], []
    for prefix, validate, invalid, active in (
            ('TOOL|', lambda key, record: compaction_valid_tool(key, record), invalid_tools, tools),
            ('R_SKILL|', lambda key, record: compaction_valid_rskill(agent, key, record), invalid_rskills, skills)):
        for key in agent.k.store.keys('procedural', prefix):
            record = agent.k.store.get('procedural', key)
            if not compaction_live(record):
                continue
            if not validate(key, record) or record['reliability'] < threshold:
                invalid.append(key)
            else:
                backing.add(key)
                if record['reliability'] >= 0.5:
                    active.append(key)
    for key in agent.k.store.keys('semantic', 'CONCEPT|'):
        record = agent.k.store.get('semantic', key)
        if compaction_valid_concept(key, record):
            backing.add(key)
            concepts.append(key)
    books, active_books = [], []
    for namespace in ('procedural', 'working'):
        for key in agent.k.store.keys(namespace, 'PLAYBOOK|'):
            record = agent.k.store.get(namespace, key)
            if not compaction_live(record):
                continue
            content = record.get('content') if namespace == 'procedural' and isinstance(record, dict) else record
            if not isinstance(content, dict):
                books.append((namespace, key, None))
                continue
            pruned = copy.deepcopy(content)
            for field in _compaction_ref_fields:
                if field in pruned:
                    values = pruned[field]
                    pruned[field] = sorted({value for value in values if isinstance(value, str) and value in backing}) \
                        if isinstance(values, list) else []
            probe = dict(record, content=pruned) if namespace == 'procedural' else pruned
            if not compaction_valid_book(agent, namespace, key, probe, backing):
                books.append((namespace, key, None))
            elif content != pruned:
                books.append((namespace, key, pruned))
                active_books.append(key)
            else:
                active_books.append(key)
    return {'invalidated_tools': invalid_tools, 'invalidated_rskills': invalid_rskills,
            'updated_playbooks': sorted({key for _, key, _ in books}), 'books': books,
            'active_ids': {'tools': tools, 'rskills': skills, 'concepts': concepts,
                           'playbooks': sorted(set(active_books))}}


def compaction_invalidate(agent, namespace, key, evidence):
    """Retain even malformed history; only the invalidation marker is authoritative."""
    old = agent.k.store.get(namespace, key)
    if namespace == 'working':
        record = copy.deepcopy(old) if isinstance(old, dict) else {'retained_value': copy.deepcopy(old)}
        record['relations'] = dict(record.get('relations')) if isinstance(record.get('relations'), dict) else {}
        record['relations']['invalidated'] = {'reason': 'memory_compaction', 'tick': agent.k.clock}
        agent.k.store.write('WORKSPACE', namespace, key, record, 'invalidate:memory_compaction', evidence)
        return
    # Memory.invalidate requires a complete writable envelope. A corrupted
    # envelope must remain retained, and cannot be allowed to abort hygiene.
    record = copy.deepcopy(old) if isinstance(old, dict) else {'retained_value': copy.deepcopy(old)}
    relations = dict(record.get('relations')) if isinstance(record.get('relations'), dict) else {}
    relations['invalidated'] = {'reason': 'memory_compaction', 'tick': agent.k.clock}
    record['relations'] = relations
    record['confidence'] = 0.0
    record['timestamp'] = agent.k.clock
    version = record.get('version')
    record['version'] = version + 1 if type(version) is int and 0 < version < 2**63 - 1 else 1
    agent.k.store.write('LEARNING', namespace, key, record, 'invalidate:memory_compaction', evidence,
                        {'op': 'invalidate'})


def compaction_zones(agent):
    return [zone for reference in getattr(agent, '_compaction_zones', ())
            if (zone := reference()) is not None]


def compaction_sync_caches(agent, active_ids):
    tools = {agent.k.store.get('procedural', key)['content']['name']:
             agent.k.store.get('procedural', key)['content']['source'] for key in active_ids['tools']}
    concepts = [agent.k.store.get('semantic', key) for key in active_ids['concepts']]
    for zone in compaction_zones(agent):
        zone.sync_python_tools(tools)
        bind = getattr(zone, 'bind_concepts', None)
        if callable(bind):
            bind(concepts)


def compact_memory(agent, min_reliability=0.5):
    """Invalidate failed evidence, prune playbooks, and refresh bound zone caches."""
    agent.k.store.verify_integrity()
    threshold = compaction_threshold(min_reliability)
    if agent._ep is not None or agent._state in ('stepped', 'acted'):
        raise RuntimeError('memory compaction cannot take over an episode or pending action')
    scan = compaction_scan(agent, threshold)
    enabled = agent.k.config['learning_enabled']
    receipt = {'schema': _compaction_schema, 'min_reliability': threshold,
               'learning_enabled': enabled, 'tick': agent.k.clock,
               'invalidated_tools': scan['invalidated_tools'] if enabled else [],
               'invalidated_rskills': scan['invalidated_rskills'] if enabled else [],
               'updated_playbooks': scan['updated_playbooks'] if enabled else [],
               'would_invalidate_tools': [] if enabled else scan['invalidated_tools'],
               'would_invalidate_rskills': [] if enabled else scan['invalidated_rskills'],
               'would_update_playbooks': [] if enabled else scan['updated_playbooks'],
               'active_counts': {kind: len(ids) for kind, ids in scan['active_ids'].items()}}
    if not enabled:
        return copy.deepcopy(dict(receipt, state_hash=agent.k.state_hash()))
    from xaip.instructions import capture_agent, restore_agent
    prior = capture_agent(agent)
    try:
        changed = []
        evidence = sorted(set(scan['invalidated_tools'] + scan['invalidated_rskills'] + scan['updated_playbooks'])) \
            or ['memory_compaction:scan']
        for key in scan['invalidated_tools'] + scan['invalidated_rskills']:
            compaction_invalidate(agent, 'procedural', key, [key])
            changed.append(('procedural', key))
        for namespace, key, content in scan['books']:
            if content is None:
                compaction_invalidate(agent, namespace, key, [key] + evidence[:8])
            elif namespace == 'procedural':
                agent.mem.update('LEARNING', namespace, key, content,
                                 reason='memory_compaction_playbook_pruned', evidence=[key] + evidence[:8])
            else:
                agent.k.store.write('WORKSPACE', namespace, key, content,
                                    'memory_compaction_playbook_pruned', [key] + evidence[:8])
            changed.append((namespace, key))
        compaction_sync_caches(agent, scan['active_ids'])
        receipt['evidence'] = evidence
        receipt['record_hashes'] = {namespace + '/' + key: sha(canon(agent.k.store.get(namespace, key)))
                                    for namespace, key in changed}
        receipt['sha256'] = sha(canon(receipt))
        agent.k.store.write('WORKSPACE', 'working', 'COMPACTION|latest', receipt,
                            'memory_compacted', evidence)
    except Exception:
        restore_agent(agent, prior)
        raise
    return copy.deepcopy(dict(receipt, state_hash=agent.k.state_hash()))


def compaction_valid_receipt(agent, receipt):
    """Authenticate shape, digest, retained changes and current active counts."""
    try:
        fields = {'schema', 'min_reliability', 'learning_enabled', 'tick', 'invalidated_tools',
                  'invalidated_rskills', 'updated_playbooks', 'would_invalidate_tools',
                  'would_invalidate_rskills', 'would_update_playbooks', 'active_counts',
                  'evidence', 'record_hashes', 'sha256'}
        if (not isinstance(receipt, dict) or set(receipt) != fields
                or receipt != agent.k.store.get('working', 'COMPACTION|latest')
                or receipt['schema'] != _compaction_schema or receipt['learning_enabled'] is not True
                or type(receipt['tick']) is not int or not 0 <= receipt['tick'] <= agent.k.clock
                or receipt['sha256'] != sha(canon({key: value for key, value in receipt.items() if key != 'sha256'}))):
            return False
        compaction_threshold(receipt['min_reliability'])
        for field in ('invalidated_tools', 'invalidated_rskills', 'updated_playbooks', 'evidence',
                      'would_invalidate_tools', 'would_invalidate_rskills', 'would_update_playbooks'):
            values = receipt[field]
            if (not isinstance(values, list) or any(not isinstance(value, str) or not value for value in values)
                    or values != sorted(set(values))):
                return False
        if any(receipt[field] for field in ('would_invalidate_tools', 'would_invalidate_rskills', 'would_update_playbooks')):
            return False
        changed = receipt['invalidated_tools'] + receipt['invalidated_rskills'] + receipt['updated_playbooks']
        if receipt['evidence'] != (sorted(set(changed)) or ['memory_compaction:scan']):
            return False
        hashes = receipt['record_hashes']
        if not isinstance(hashes, dict) or len(hashes) < len(set(changed)):
            return False
        seen = set()
        for location, fingerprint in hashes.items():
            namespace, key = location.split('/', 1)
            if namespace not in ('procedural', 'working') or key not in changed:
                return False
            record = agent.k.store.get(namespace, key)
            if fingerprint != sha(canon(record)):
                return False
            seen.add(key)
            if key in receipt['invalidated_tools'] + receipt['invalidated_rskills']:
                invalidation = record['relations']['invalidated']
                if invalidation != {'reason': 'memory_compaction', 'tick': receipt['tick']}:
                    return False
        if seen != set(changed):
            return False
        scan = compaction_scan(agent, receipt['min_reliability'])
        counts = receipt['active_counts']
        return (isinstance(counts, dict) and set(counts) == {'tools', 'rskills', 'concepts', 'playbooks'}
                and all(type(value) is int and value >= 0 for value in counts.values())
                and counts == {kind: len(ids) for kind, ids in scan['active_ids'].items()})
    except _compaction_errors:
        return False
