"""Deterministic, evidence-bound search over reusable audited experience."""
from __future__ import annotations

import ast
import copy
import math
import re

from xaip.kernel.kernel import _check_json, canon, sha
from xaip.python_tools import (valid_concept_record, valid_tool_record, valid_mistake_record,
                              infer_tool_type_sig, validate_function_tests, verify_python_tool)


_KINDS = {'CONCEPT': ('semantic', 'code_concept'), 'TOOL': ('procedural', 'python_tool'),
          'RELATION': ('semantic', 'relational_result'),
          'MISTAKE': ('semantic', 'mistake_lesson'), 'R_SKILL': ('procedural', 'relational_skill'),
          'PLAYBOOK': ('working', 'playbook')}
_ALIASES = {rtype: kind for kind, (_, rtype) in _KINDS.items()}
_OPERATORS = {ast.Add: '+', ast.Sub: '-', ast.Mult: '*', ast.Div: '/', ast.FloorDiv: '//',
              ast.Mod: '%', ast.Pow: '**', ast.Eq: '==', ast.NotEq: '!=', ast.Lt: '<',
              ast.Gt: '>', ast.LtE: '<=', ast.GtE: '>=', ast.And: 'and', ast.Or: 'or',
              ast.Not: 'not', ast.USub: '-', ast.UAdd: '+'}
_TOKEN = re.compile(r'[a-z0-9_]+|->|//|\*\*|==|!=|<=|>=|[+*/%<>-]')


def _kind(value):
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError('kind must be a memory kind string or None')
    normalized = value.strip().removesuffix('|')
    result = _ALIASES.get(normalized.lower(), normalized.upper())
    if result not in _KINDS:
        raise ValueError('kind must be CONCEPT, TOOL, MISTAKE, R_SKILL or PLAYBOOK')
    return result


def _envelope(record, key):
    if (not isinstance(record, dict) or record.get('id') != key
            or not isinstance(record.get('content'), dict)
            or not isinstance(record.get('relations'), dict)
            or {'invalidated', 'superseded_by'} & record['relations'].keys()
            or not isinstance(record.get('source'), str) or not record['source']
            or not isinstance(record.get('provenance'), list) or not record['provenance']
            or any(not isinstance(item, str) or not item for item in record['provenance'])
            or any(type(record.get(name)) is not int or not lower <= record[name] <= 2**63 - 1
                   for name, lower in [('timestamp', 0), ('version', 1), ('n_evidence', 1)])
            or record['n_evidence'] < len(record['provenance'])):
        return False
    return all(type(record.get(name)) in (int, float) and math.isfinite(record[name])
               and 0 <= record[name] <= 1 for name in ('reliability', 'confidence'))


def _ordered_strings(values):
    return (isinstance(values, list) and all(isinstance(item, str) and item for item in values)
            and values == sorted(set(values)))


def _tool(key, record):
    """Bind the tool identity and replay its recorded examples in the sandbox."""
    if not _envelope(record, key):
        return False
    content = record['content']
    name = content.get('name')
    if not isinstance(name, str) or key != 'TOOL|' + name or not valid_tool_record(record, name):
        return False
    return bool(verify_python_tool(name, content['source'], content['examples'], content['params']))


def _distillation(agent, receipt, task_name):
    """Check retained empirical proofs without opening a historical workspace."""
    fields = {'schema', 'task', 'root', 'concept_ids', 'concept_ids_used', 'tool_ids_used', 'functions', 'evidence'}
    if (not isinstance(receipt, dict) or set(receipt) != fields
            or receipt['schema'] != 'xaip-workspace-distillation-v1'
            or receipt['task'] != task_name or re.fullmatch(r'[a-z0-9_-]+', task_name) is None
            or not isinstance(receipt['root'], str) or not receipt['root']
            or any(not _ordered_strings(receipt[field]) for field in
                   ('concept_ids', 'concept_ids_used', 'tool_ids_used', 'evidence'))
            or not receipt['concept_ids'] or not isinstance(receipt['functions'], list)
            or not receipt['functions']):
        return False
    task = agent.k.store.get('working', 'TASK|' + task_name)
    if (not isinstance(task, dict) or task.get('task') != task_name or task.get('success') is not True
            or not isinstance(task.get('after_sha256'), str)
            or re.fullmatch(r'[a-f0-9]{64}', task['after_sha256']) is None
            or type(task.get('epoch_floor')) is not int or task['epoch_floor'] < 1):
        return False
    bound = False
    for key in agent.k.store.keys('working', 'zone_epoch|'):
        epoch = agent.k.store.get('working', key)
        if not isinstance(epoch, dict) or epoch.get('root') != receipt['root']:
            continue
        payload = {name: epoch.get(name) for name in ('zone_id', 'root', 'snapshot_seq', 'min_valid_seq')}
        if (type(payload['min_valid_seq']) is int and payload['min_valid_seq'] >= task['epoch_floor']
                and key == 'zone_epoch|' + sha(canon([payload['zone_id'], payload['root']]))
                and epoch.get('sha256') == sha(canon(payload))):
            bound = True
            break
    if not bound:
        return False
    from xaip.cognition.diagnosis import _diagnosis_path, _target_name
    for proof in receipt['functions']:
        if (not isinstance(proof, dict) or set(proof) != {'path', 'function', 'tests', 'source_sha256', 'concept_ids'}
                or not _diagnosis_path(proof['path']) or not proof['path'].endswith('.py')
                or not _target_name(proof['function']) or not _ordered_strings(proof['concept_ids'])
                or not proof['concept_ids'] or not isinstance(proof['source_sha256'], str)
                or re.fullmatch(r'[a-f0-9]{64}', proof['source_sha256']) is None):
            return False
        validate_function_tests(proof['tests'])
    if receipt['concept_ids'] != sorted({key for proof in receipt['functions'] for key in proof['concept_ids']}):
        return False
    expected = {name: receipt[name] for name in ('task', 'functions', 'concept_ids_used', 'tool_ids_used')}
    evidence = ['working/TASK|' + task_name, 'zone_snapshot:' + task['after_sha256']]
    for key in receipt['evidence']:
        event = agent.k.store.get('episodic', key)
        if (isinstance(event, dict) and _envelope(event, key)
                and event.get('type') == 'workspace_distillation' and event.get('source') == 'workspace_distill'
                and event['content'] == expected
                and set(evidence + receipt['concept_ids_used'] + receipt['tool_ids_used']) <= set(event['provenance'])
                and receipt['evidence'] == sorted(set(evidence + [key] + receipt['concept_ids_used'] + receipt['tool_ids_used']))):
            return True
    return False


def _playbook(agent, record, excluded=()):
    fields = {'domain', 'tasks', 'concept_ids', 'tool_ids', 'evidence'}
    if (not isinstance(record, dict) or set(record) != fields
            or record['domain'] != 'pure_python_workspace_repair'):
        return False
    for name in fields - {'domain'}:
        values = record[name]
        if (not isinstance(values, list) or any(not isinstance(item, str) or not item for item in values)
                or values != sorted(set(values))):
            return False
    if not record['tasks'] or not (record['concept_ids'] or record['tool_ids']) or record['evidence'] != [
            'working/DISTILLATION|' + task for task in record['tasks']]:
        return False
    receipts = []
    for task in record['tasks']:
        receipt = agent.k.store.get('working', 'DISTILLATION|' + task)
        if not _distillation(agent, receipt, task):
            return False
        receipts.append(receipt)
    from xaip.cognition.compaction import compaction_valid_concept, compaction_valid_tool
    concept_ids = sorted({key for item in receipts for key in item['concept_ids']
                          if key not in excluded and compaction_valid_concept(key, agent.k.store.get('semantic', key))})
    tool_ids = sorted({key for item in receipts for key in item['tool_ids_used']
                       if key not in excluded and compaction_valid_tool(key, agent.k.store.get('procedural', key))
                       and agent.k.store.get('procedural', key)['reliability'] >= 0.5})
    if record['concept_ids'] != concept_ids or record['tool_ids'] != tool_ids:
        return False
    if any(not valid_concept_record(agent.k.store.get('semantic', key)) for key in record['concept_ids']):
        return False
    return all(_tool(key, agent.k.store.get('procedural', key)) for key in record['tool_ids'])


def _valid(agent, kind, key, record):
    try:
        _check_json(record)
        if kind == 'PLAYBOOK':
            if isinstance(record, dict) and record.get('type') == 'playbook':
                if not _envelope(record, key):
                    return False
                content = record['content']
                if content.get('domain') == 'pure_python_workspace_repair':
                    return _playbook(agent, content)
                from xaip.cognition.compaction import compaction_scan, compaction_valid_book
                scan = compaction_scan(agent, 0)
                backing = set().union(*(set(ids) for kind, ids in scan['active_ids'].items() if kind != 'playbooks'))
                return compaction_valid_book(agent, 'procedural', key, record, backing)
            return _playbook(agent, record)
        if not _envelope(record, key):
            return False
        if kind == 'CONCEPT':
            return valid_concept_record(record)
        if kind == 'TOOL':
            return _tool(key, record)
        if kind == 'MISTAKE':
            return valid_mistake_record(record)
        if kind == 'RELATION':
            from xaip.cognition.relational_analysis import valid_relational_record
            return valid_relational_record(record, key)
        from xaip.language.interface import _valid_schema
        return (record.get('type') == 'relational_skill' and _valid_schema(record)
                and key == 'R_SKILL|' + sha(canon(record['content']['desired'])))
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError):
        return False


def _search_text(kind, key, record):
    content = record if kind == 'PLAYBOOK' and record.get('type') != 'playbook' else record['content']
    text = canon(content) + ' ' + key + ' ' + kind
    if kind != 'PLAYBOOK':
        text += ' ' + record['source'] + ' ' + record['type']
    signature = content.get('type_sig') if kind in ('CONCEPT', 'TOOL') else None
    if kind == 'CONCEPT' and signature is None:
        from xaip.python_tools import infer_concept_type_sig
        signature = infer_concept_type_sig(content)
    elif kind == 'TOOL' and signature is None:
        signature = infer_tool_type_sig(content['examples'], content['params'])
    signatures = set()
    if isinstance(signature, dict):
        inputs, output = signature['inputs'], signature['output']
        for numeric in (False, True):
            normalize = lambda tag: 'number' if numeric and tag in ('int', 'float', 'number') else tag
            tags, out = [normalize(tag) for tag in inputs], normalize(output)
            signatures.add(','.join(tags) + '->' + out)
            signatures.update(tag + '->' + out for tag in tags)
            if tags and len(set(tags)) == 1:
                signatures.add(tags[0] + '->' + out)
        text += ' ' + ' '.join(sorted(signatures))
    source = content.get('source', '') if kind == 'TOOL' else ''
    if kind == 'CONCEPT':
        template = content['template']
        source = template if content.get('kind') == 'imperative_loop' else 'def pattern():\n    return ' + template
    if source:
        try:
            tree = ast.parse(source)
            text += ' ' + ' '.join(type(node).__name__ + ' ' + _OPERATORS.get(type(node), '')
                                   for node in ast.walk(tree))
        except (SyntaxError, ValueError, RecursionError):
            pass
    return content, text.casefold(), signatures


def search_memory(agent, query: str, kind=None, limit: int = 10) -> dict:
    """Search validated records without logging reads, ticks, or memory writes."""
    agent.k.store.verify_integrity()
    if not isinstance(query, str):
        raise TypeError('query must be text')
    if not query.strip() or len(query) > 4096:
        raise ValueError('query must contain between 1 and 4096 characters')
    if type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError('limit must be an integer between 1 and 100')
    selected = _kind(kind)
    from xaip.cognition.knowledge_identity import enabled, identity_view, decorate_match
    view = identity_view(agent) if enabled(agent) else None
    normalized = ' '.join(query.casefold().split())
    tokens = set(_TOKEN.findall(normalized))
    ranked = []
    for category, (namespace, _) in _KINDS.items():
        if selected is not None and selected != category:
            continue
        locations = [(namespace, key) for key in agent.k.store.keys(namespace, category + '|')]
        if category == 'PLAYBOOK':
            locations.extend(('procedural', key) for key in agent.k.store.keys('procedural', 'PLAYBOOK|'))
        seen_playbooks = set()
        for namespace, key in locations:
            if view is not None and key in view['aliases']:
                continue
            record = agent.k.store.get(namespace, key)
            if not _valid(agent, category, key, record):
                continue
            if category == 'PLAYBOOK':
                if key in seen_playbooks:
                    continue
                seen_playbooks.add(key)
            content, corpus, signatures = _search_text(category, key, record)
            corpus_tokens = set(_TOKEN.findall(corpus))
            matched = tokens & corpus_tokens
            score = 2 * len(matched)
            if normalized in corpus:
                score += 6
            if normalized in signatures:
                score += 10
            if normalized == str(content.get('origin', record.get('source', ''))).casefold():
                score += 8
            if score == 0:
                continue
            used = content.get('times_used', content.get('uses', content.get('n', 0)))
            if type(used) is not int or not 0 <= used <= 2**63 - 1:
                continue
            reliability = record.get('reliability', 1.0)
            match = {'id': key, 'kind': category, 'namespace': namespace, 'score': score,
                     'times_used': used, 'reliability': reliability,
                     'content': copy.deepcopy(content), 'matched_tokens': sorted(matched)}
            if view is not None:
                decorate_match(match, view)
            ranked.append(((-score, -used, -reliability, key), match))
    ranked.sort(key=lambda item: item[0])
    matches = [item[1] for item in ranked[:limit]]
    return {'query': query, 'count': len(matches), 'matches': matches,
            'evidence': [item['namespace'] + '/' + item['id'] for item in matches],
            'state_hash': agent.k.state_hash()}
