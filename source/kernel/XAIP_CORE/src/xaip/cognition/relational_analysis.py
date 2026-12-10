"""Atomic relational execution and authenticated, source-grounded query memory."""
import copy
import json
from pathlib import Path
import re

from xaip.kernel.kernel import _check_json, canon, sha
from xaip.cognition.keywords import keyword_tokens
from xaip.python_tools import (RelationalSandbox, relational_source_path as _path,
                              relational_select_tokens as _tokens, relational_scalar as _scalar)


def _expected_rows(value, max_rows):
    if not isinstance(value, list) or len(value) > max_rows:
        raise ValueError('query examples must be a bounded list of expected row dictionaries')
    _check_json(value)
    for row in value:
        if type(row) is not dict or len(row) > 64 or any(not isinstance(k, str) or len(k) > 4096 for k in row):
            raise ValueError('invalid expected relational row shape')
        for scalar in row.values():
            _scalar(scalar)
    return value


def _content(result, question):
    value = copy.deepcopy(result)
    value.update(schema='xaip-relational-result-v1', question=question,
                 keywords=keyword_tokens(question + ' ' + result['sql'] + ' ' + ' '.join(result['columns'])))
    return value


def valid_relational_record(record, expected_key=None):
    from xaip.python_tools import _valid_learning_envelope, valid_keywords
    try:
        if not _valid_learning_envelope(record, 'relational_result', 'RELATION|'):
            return False
        key, c = record['id'], record['content']
        fields = {'schema', 'question', 'keywords', 'sql', 'params', 'columns', 'rows', 'tables', 'verified', 'success',
                  'epistemic_status', 'verification_scope', 'limits', 'execution', 'synthesized', 'candidates_tried'}
        if (set(c) != fields or c['schema'] != 'xaip-relational-result-v1' or c['verified'] is not True or c['success'] is not True
                or c['epistemic_status'] != 'verified_execution' or c['verification_scope'] != 'this_query_on_hashed_tables'
                or not isinstance(c['question'], str) or len(c['question']) > 4096 or not valid_keywords(c['keywords'])
                or type(c['synthesized']) is not bool or type(c['candidates_tried']) is not int or not 1 <= c['candidates_tried'] <= 24
                or not isinstance(c['params'], list) or len(c['params']) > 256
                or not isinstance(c['columns'], list) or not 1 <= len(c['columns']) <= 64
                or not all(isinstance(v, str) and 1 <= len(v) <= 4096 for v in c['columns'])
                or len({v.casefold() for v in c['columns']}) != len(c['columns'])
                or not isinstance(c['tables'], list) or not 1 <= len(c['tables']) <= 8
                or not isinstance(c['limits'], dict) or set(c['limits']) != {'max_steps', 'max_rows', 'max_join_rows', 'max_input_rows', 'max_bytes'}
                or any(type(v) is not int or not 1 <= v <= {
                    'max_steps': 1000000, 'max_rows': 10000, 'max_join_rows': 1000000,
                    'max_input_rows': 50000, 'max_bytes': 16000000}[k] for k, v in c['limits'].items())
                or not isinstance(c['execution'], dict) or set(c['execution']) != {'vm_steps_upper_sample', 'join_rows_upper_bound', 'rows_returned', 'database', 'temporary_storage'}
                or c['execution']['database'] != ':memory:' or c['execution']['temporary_storage'] != 'memory'
                or type(c['execution']['rows_returned']) is not int or c['execution']['rows_returned'] != len(c['rows'])
                or type(c['execution']['vm_steps_upper_sample']) is not int
                or not 0 <= c['execution']['vm_steps_upper_sample'] < c['limits']['max_steps']
                or type(c['execution']['join_rows_upper_bound']) is not int or not 0 <= c['execution']['join_rows_upper_bound'] <= c['limits']['max_join_rows']):
            return False
        _tokens(c['sql'])
        _expected_rows(c['rows'], c['limits']['max_rows'])
        if any(set(row) != set(c['columns']) for row in c['rows']):
            return False
        for value in c['params']:
            _scalar(value)
        evidence, names, paths, input_rows, input_bytes = [], set(), set(), 0, 0
        for table in c['tables']:
            if (not isinstance(table, dict) or set(table) != {'name', 'path', 'sha256', 'rows', 'columns', 'bytes'}
                    or not isinstance(table['name'], str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,63}', table['name'])
                    or not isinstance(table['path'], str) or not Path(table['path']).is_absolute()
                    or not isinstance(table['sha256'], str) or not re.fullmatch(r'[0-9a-f]{64}', table['sha256'])
                    or type(table['rows']) is not int or not 0 <= table['rows'] <= c['limits']['max_input_rows']
                    or type(table['bytes']) is not int or not 0 <= table['bytes'] <= c['limits']['max_bytes']
                    or not isinstance(table['columns'], list) or not 1 <= len(table['columns']) <= 64
                    or not all(isinstance(v, str) and re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,63}', v) for v in table['columns'])
                    or len({v.casefold() for v in table['columns']}) != len(table['columns'])
                    or table['name'].casefold() in names or table['path'].casefold() in paths):
                return False
            names.add(table['name'].casefold())
            paths.add(table['path'].casefold())
            input_rows += table['rows']
            input_bytes += table['bytes']
            evidence.append('file:' + table['path'] + '#sha256:' + table['sha256'])
        if input_rows > c['limits']['max_input_rows'] or input_bytes > c['limits']['max_bytes']:
            return False
        _check_json(c)
        return (key == 'RELATION|' + sha(canon(c))[:16] and (expected_key is None or expected_key == key)
                and set(evidence) <= set(record['provenance']))
    except (KeyError, ValueError, TypeError, AttributeError, RecursionError):
        return False


def analyze_tables(agent, sources, query_or_examples, *, question=None, root=None,
                   max_candidates=24, max_steps=100000, max_rows=1000,
                   max_input_rows=10000, max_join_rows=100000, max_bytes=4000000):
    from xaip.instructions import capture_agent, restore_agent
    from xaip.python_tools import values_equal
    if agent._ep is not None or agent._state in ('stepped', 'acted'):
        raise RuntimeError('relational analysis cannot take over an episode or pending action')
    agent.k.store.verify_integrity()
    if type(max_candidates) is not int or not 1 <= max_candidates <= 24:
        raise ValueError('relational candidate budget must be between 1 and 24')
    if question is not None and (not isinstance(question, str) or not question.strip() or len(question) > 4096):
        raise ValueError('analytical question must contain 1 to 4096 characters')
    state = capture_agent(agent)
    try:
        with RelationalSandbox(sources, root=root, max_steps=max_steps, max_rows=max_rows,
                max_input_rows=max_input_rows, max_join_rows=max_join_rows, max_bytes=max_bytes) as engine:
            if isinstance(query_or_examples, str):
                result = engine.execute(query_or_examples)
                synthesized, tried = False, 1
            elif isinstance(query_or_examples, dict) and 'candidates' in query_or_examples:
                if set(query_or_examples) != {'candidates', 'expected'}:
                    raise ValueError('query examples require only candidates and expected rows')
                candidates = query_or_examples['candidates']
                if not isinstance(candidates, list) or not 1 <= len(candidates) <= max_candidates or any(not isinstance(c, str) for c in candidates):
                    raise ValueError('query example candidate limit exceeded')
                expected = _expected_rows(query_or_examples['expected'], max_rows)
                result = None
                for tried, sql in enumerate(candidates, 1):
                    # Invalid SQL and resource exhaustion are never hidden by a
                    # later fit. Every proposed query must cross the same boundary.
                    actual = engine.execute(sql)
                    if values_equal(actual['rows'], expected):
                        result = actual
                        break
                if result is None:
                    raise ValueError('no relational SELECT matched the supplied examples within budget')
                synthesized = True
            else:
                sql, params = engine.compile(query_or_examples)
                result = engine.execute(sql, params)
                synthesized, tried = True, 1
        result.update(synthesized=synthesized, candidates_tried=tried)
        content = _content(result, question or result['sql'])
        key = 'RELATION|' + sha(canon(content))[:16]
        evidence = ['file:' + t['path'] + '#sha256:' + t['sha256'] for t in result['tables']]
        previous = agent.k.store.get('semantic', key)
        if previous is not None and not valid_relational_record(previous, key):
            raise ValueError('invalid existing relational execution record')
        if agent.k.config['learning_enabled'] and previous is None:
            agent.mem.store('LEARNING', 'semantic', 'relational_result', content, source='sqlite_memory_execution',
                            provenance=evidence, reason='relational_query_verified', key=key)
            record = dict(agent.k.store.get('semantic', key), kind='relational_result')
            agent.k.store.write('LEARNING', 'semantic', key, record, 'relational_kind_bound', evidence)
            if not valid_relational_record(record, key):
                raise RuntimeError('invalid relational verification receipt')
        return copy.deepcopy(dict(content, relation_id=key, state_hash=agent.k.state_hash()))
    except BaseException:
        restore_agent(agent, state)
        raise


def workflow_requests(requests, root):
    """Preflight explicit analyses against their owning containment root."""
    if requests is None:
        return []
    if isinstance(requests, dict):
        requests = [requests]
    if not isinstance(requests, list) or len(requests) > 8:
        raise ValueError('table_analysis must contain at most eight analytical requests')
    prepared = []
    for request in requests:
        if not isinstance(request, dict) or not {'sources', 'query'} <= request.keys() or set(request) - {'sources', 'query', 'question'}:
            raise ValueError('analysis requests need sources and query, with an optional question')
        sources = request['sources']
        sources = [sources] if isinstance(sources, (str, Path)) else sources
        values = list(sources.values()) if isinstance(sources, dict) else sources
        if not isinstance(values, (list, tuple)) or not 1 <= len(values) <= 8:
            raise ValueError('invalid workflow table sources')
        for value in values:
            _path(value, root)
        prepared.append(dict(request, root=str(root)))
    return prepared


def run_workflow_analysis(agent, requests):
    return [agent.analyze_tables(r['sources'], r['query'], question=r.get('question'), root=r['root']) for r in requests]


def valid_analysis_receipts(agent, results):
    if not isinstance(results, list) or len(results) > 8:
        return False
    for result in results:
        if not isinstance(result, dict) or not isinstance(result.get('relation_id'), str):
            return False
        record = agent.k.store.get('semantic', result['relation_id'])
        if not valid_relational_record(record, result['relation_id']):
            return False
        if {k: v for k, v in result.items() if k not in ('relation_id', 'state_hash')} != record['content']:
            return False
    return True


def valid_analysis_result(result):
    """Validate a direct execution result's complete content-derived identity."""
    try:
        if not isinstance(result, dict) or set(result) - {'relation_id', 'state_hash'} != {
                'schema', 'question', 'keywords', 'sql', 'params', 'columns', 'rows', 'tables', 'verified', 'success',
                'epistemic_status', 'verification_scope', 'limits', 'execution', 'synthesized', 'candidates_tried'}:
            return False
        c = {k: v for k, v in result.items() if k not in ('relation_id', 'state_hash')}
        provenance = ['file:' + t['path'] + '#sha256:' + t['sha256'] for t in c['tables']]
        record = {'id': result['relation_id'], 'type': 'relational_result', 'kind': 'relational_result',
                  'content': c, 'relations': {}, 'source': 'sqlite_memory_execution', 'provenance': provenance,
                  'version': 1, 'timestamp': 0, 'n_evidence': len(provenance), 'confidence': 1.0, 'reliability': 1.0}
        return valid_relational_record(record, result['relation_id'])
    except (ValueError, TypeError, KeyError):
        return False
