"""Verified observations and compact evidence shared by high-level workflows."""
from __future__ import annotations

import ast
import copy
import json


def observe_workspace(agent, zone, label):
    """Mine checked pure functions independently of sibling import bindings."""
    from pathlib import Path
    from xaip.python_tools import extract_ast_concepts
    from xaip.directory_perception import checked_python_source, infer_python_tests
    from xaip.python_tools import py_function_tests
    files, _ = zone._scan()
    resolver = zone.module_resolver()
    for name, data in sorted(files.items()):
        if Path(name).suffix != '.py':
            continue
        try:
            source = data.decode('utf-8-sig')
            tree = checked_python_source(source, module_resolver=resolver)
        except (ValueError, UnicodeError, RecursionError):
            continue
        documented = infer_python_tests(source)
        failed = {name for name, cases in documented.items()
                  if not py_function_tests(data, name, cases, module_resolver=resolver)}
        if failed:
            tree.body = [node for node in tree.body
                         if not isinstance(node, ast.FunctionDef) or node.name not in failed]
            source = ast.unparse(tree)
        if any(isinstance(node, ast.ImportFrom) for node in tree.body):
            source = '\n'.join(ast.unparse(node) for node in tree.body if isinstance(node, ast.FunctionDef))
        if not source or not any(isinstance(node, (ast.FunctionDef, ast.ClassDef)) for node in tree.body):
            continue
        try:
            extract_ast_concepts(source)
            fragments = [source]
        except ValueError:
            fragments = []
            for function in tree.body:
                if not isinstance(function, ast.FunctionDef):
                    continue
                fragment = ast.unparse(function)
                try:
                    extract_ast_concepts(fragment)
                except ValueError:
                    continue
                fragments.append(fragment)
        for fragment in fragments:
            agent.observe_code(fragment, label=label + ':' + name)


def _valid_identity_metadata(value):
    import re
    fields = {'canonical_id', 'source_identities', 'provenance'}
    if not fields <= value.keys():
        return False
    if (not isinstance(value['canonical_id'], str) or re.fullmatch(r'CLAIM\|[0-9a-f]{64}', value['canonical_id']) is None
            or not _valid_proof_list(value['provenance']) or not isinstance(value['source_identities'], list)
            or not 1 <= len(value['source_identities']) <= 8):
        return False
    for source in value['source_identities']:
        if (not isinstance(source, dict) or set(source) != {'source_id', 'brain_id', 'relative_path', 'source_path',
                'source_sha256', 'verified_location'} or type(source['verified_location']) is not bool
                or source['relative_path'] is not None and not isinstance(source['relative_path'], str)
                or any(not isinstance(source[key], str) for key in ('source_id', 'brain_id', 'source_path', 'source_sha256'))
                or re.fullmatch(r'SOURCE\|[0-9a-f]{64}', source['source_id']) is None
                or re.fullmatch(r'[0-9a-f]{32}', source['brain_id']) is None
                or re.fullmatch(r'[0-9a-f]{64}', source['source_sha256']) is None):
            return False
    return True


def _valid_proof_list(proofs):
    import re
    if not isinstance(proofs, list) or not 1 <= len(proofs) <= 4096:
        return False
    return all(isinstance(proof, dict) and set(proof) == {'id', 'file', 'source_sha256', 'source_id', 'record_sha256'}
               and all(isinstance(item, str) for item in proof.values())
               and re.fullmatch(r'(FACT|RELATION)\|[0-9a-f]{16}', proof['id'])
               and re.fullmatch(r'SOURCE\|[0-9a-f]{64}', proof['source_id'])
               and all(re.fullmatch(r'[0-9a-f]{64}', proof[key]) for key in ('source_sha256', 'record_sha256')) for proof in proofs)


def _valid_claim(claim, evidence, authoritative=False):
    import re
    fields = {'id', 'field', 'value', 'file', 'epistemic_status'}
    metadata = {'canonical_id', 'source_sha256', 'claim_sha256', 'provenance'}
    extra = {'resolution_id'} if authoritative else set()
    if (not isinstance(claim, dict) or set(claim) not in (fields, fields | metadata | extra)
            or not all(isinstance(claim[key], str) for key in ('id', 'field', 'file'))
            or claim['epistemic_status'] != ('authoritative_claim' if authoritative else 'source_claim')
            or 'semantic/' + claim['id'] not in evidence):
        return False
    if metadata <= claim.keys():
        if (not _valid_proof_list(claim['provenance'])
                or not isinstance(claim['canonical_id'], str) or re.fullmatch(r'CLAIM\|[0-9a-f]{64}', claim['canonical_id']) is None
                or any(not isinstance(claim[key], str) or re.fullmatch(r'[0-9a-f]{64}', claim[key]) is None
                       for key in ('source_sha256', 'claim_sha256'))
                or any('semantic/' + proof['id'] not in evidence for proof in claim['provenance'])):
            return False
    if authoritative:
        return ('resolution_id' in claim and isinstance(claim['resolution_id'], str)
                and 'working/' + claim['resolution_id'] in evidence)
    return True


def _valid_claim_scope(scope, value):
    import re
    from xaip.kernel.kernel import canon
    from xaip.cognition.knowledge_identity import normal_subject
    if not isinstance(scope, list) or not 1 <= len(scope) <= 4096:
        return False
    fields = {'subject', 'field', 'value', 'claim_sha256', 'epistemic_status'}
    for item in scope:
        if (not isinstance(item, dict) or set(item) not in (fields, fields | {'resolution_id'})
                or not isinstance(item['subject'], str) or not item['subject'] or item['subject'] != normal_subject(item['subject'])
                or not isinstance(item['field'], str) or not item['field']
                or not isinstance(item['claim_sha256'], str) or re.fullmatch(r'[0-9a-f]{64}', item['claim_sha256']) is None
                or item['epistemic_status'] not in ('source_claim', 'authoritative_claim')):
            return False
        if item['epistemic_status'] == 'source_claim':
            if 'resolution_id' in item:
                return False
        elif (set(item) != fields | {'resolution_id'} or not isinstance(item['resolution_id'], str)
                or not any(claim['claim_sha256'] == item['claim_sha256'] and claim['field'] == item['field']
                           and canon(claim['value']) == canon(item['value']) and claim['resolution_id'] == item['resolution_id']
                           for claim in value.get('authoritative_claims', []))
                or not any(resolution['resolution_id'] == item['resolution_id'] and resolution['subject'] == item['subject']
                           and resolution['status'] == 'resolved' for resolution in value.get('resolutions', []))):
            return False
    return True


def _valid_paragraph_scope(match, packet):
    """Derive a finite paragraph's scope from its sentence and canonical source."""
    from xaip.cognition.knowledge_identity import _fact_fields
    from xaip.kernel.kernel import canon, sha
    content = match['content']
    if content.get('kind') != 'paragraph' or content.get('data') is not None or 'canonical_id' not in match:
        return False
    fields = _fact_fields(content)
    if not fields or match['text'] != content['text']: return False
    expected = []
    for subject, field, observed in fields:
        digest = sha(canon([subject, str(field), observed, match['canonical_id']]))
        item = {'subject': subject, 'field': str(field), 'value': copy.deepcopy(observed),
                'claim_sha256': digest, 'epistemic_status': 'source_claim'}
        winner = next((claim for claim in packet.get('authoritative_claims', [])
                       if claim['id'] == match['id'] and claim.get('canonical_id') == match['canonical_id']
                       and claim.get('claim_sha256') == digest and claim['field'] == str(field)
                       and canon(claim['value']) == canon(observed)), None)
        if winner:
            item.update(epistemic_status='authoritative_claim', resolution_id=winner['resolution_id'])
        elif any(claim.get('claim_sha256') == digest for claim in packet.get('superseded_claims', [])):
            return False
        expected.append(item)
    return canon(match.get('claim_scope')) == canon(expected)


def valid_evidence(value):
    from xaip.kernel.kernel import _check_json
    from xaip.cognition.epistemics import result_status
    import math
    import re
    try:
        _check_json(value)
        fields = {'status', 'epistemic_status', 'contested', 'contradictions', 'preconditions', 'evidence', 'matches', 'record_sha256'}
        extension = {'authoritative_claims', 'superseded_claims', 'resolutions'}
        if (not isinstance(value, dict) or set(value) not in (fields, fields | {'postconditions'},
                fields | extension, fields | extension | {'postconditions'},
                fields | extension | {'identity_snapshot'}, fields | extension | {'postconditions', 'identity_snapshot'})
                or not all(isinstance(value[key], list) and len(value[key]) <= 4096 for key in
                    ('contested', 'contradictions', 'preconditions', 'evidence', 'matches'))
                or value['contested'] != value['contradictions']
                or not all(isinstance(key, str) and re.fullmatch(r'(semantic|procedural|working)/[^/]+', key)
                           for key in value['evidence'])
                or value['evidence'] != sorted(set(value['evidence']))
                or not isinstance(value['record_sha256'], dict)
                or set(value['record_sha256']) != set(value['evidence'])
                or not all(isinstance(digest, str) and re.fullmatch(r'[0-9a-f]{64}', digest)
                           for digest in value['record_sha256'].values())):
            return False
        for match in value['matches']:
            match_fields = {'id', 'namespace', 'kind', 'content', 'text', 'score', 'reliability', 'epistemic_status', 'matched_tokens'}
            metadata = {'canonical_id', 'source_identities', 'provenance'}
            if (not isinstance(match, dict) or set(match) not in (match_fields, match_fields | metadata,
                    match_fields | metadata | {'claim_scope'})
                    or match['namespace'] not in ('semantic', 'procedural', 'working')
                    or match['kind'] not in ('FACT', 'CONCEPT', 'TOOL', 'PLAYBOOK', 'RELATION')
                    or not isinstance(match['id'], str) or not match['id'].startswith(match['kind'] + '|')
                    or match['namespace'] + '/' + match['id'] not in value['evidence']
                    or not isinstance(match['content'], dict) or not isinstance(match['text'], str)
                    or match['epistemic_status'] not in ('source_claim', 'verified_execution', 'authoritative_claim', 'mixed_evidence')
                    or not isinstance(match['matched_tokens'], list)
                    or not all(isinstance(item, str) for item in match['matched_tokens'])
                    or any(type(match[key]) not in (float, int) or not math.isfinite(match[key])
                           for key in ('score', 'reliability')) or not 0 < match['reliability'] <= 1):
                return False
            if metadata <= match.keys() and (not extension <= value.keys() or not _valid_identity_metadata(match)
                    or any('semantic/' + proof['id'] not in value['evidence'] for proof in match['provenance'])):
                return False
            if 'claim_scope' in match and (match['kind'] != 'FACT' or not (
                    isinstance(match['content'].get('data'), dict) or _valid_paragraph_scope(match, value))
                    or not _valid_claim_scope(match['claim_scope'], value)
                    or match['epistemic_status'] != result_status(match['claim_scope'], [])):
                return False
            if match['kind'] == 'FACT' and metadata <= match.keys() and match['content'].get('kind') == 'paragraph':
                from xaip.cognition.knowledge_identity import _fact_fields
                if _fact_fields(match['content']) and not _valid_paragraph_scope(match, value): return False
        for conflict in value['contradictions']:
            if (not isinstance(conflict, dict) or set(conflict) != {'subject', 'claims'}
                    or not isinstance(conflict['subject'], str) or not isinstance(conflict['claims'], list)
                    or not 2 <= len(conflict['claims']) <= 4096):
                return False
            for claim in conflict['claims']:
                if not _valid_claim(claim, value['evidence']):
                    return False
        if extension <= value.keys():
            from xaip.cognition.knowledge_identity import INDEX_KEY
            if ('working/' + INDEX_KEY not in value['evidence']
                    or not all(isinstance(value[key], list) and len(value[key]) <= 4096 for key in extension)
                    or not all(_valid_claim(claim, value['evidence'], True) for claim in value['authoritative_claims'])
                    or not all(_valid_claim(claim, value['evidence']) for claim in value['superseded_claims'])):
                return False
            for resolution in value['resolutions']:
                if (not isinstance(resolution, dict) or set(resolution) != {'resolution_id', 'subject', 'status', 'value', 'reason', 'time'}
                        or not all(isinstance(resolution[key], str) for key in ('resolution_id', 'subject', 'reason', 'time'))
                        or resolution['status'] not in ('resolved', 'reopened')
                        or 'working/' + resolution['resolution_id'] not in value['evidence']):
                    return False
            if 'identity_snapshot' in value:
                from xaip.kernel.kernel import canon, sha
                snapshot = value['identity_snapshot']
                if (not isinstance(snapshot, dict) or snapshot.get('schema') != 'projectx-knowledge-identity-v18'
                        or sha(canon(snapshot)) != value['record_sha256']['working/' + INDEX_KEY]):
                    return False
        for condition in value['preconditions']:
            if (not isinstance(condition, dict) or not {'predicate', 'when', 'reason'} <= condition.keys()
                    or set(condition) - {'predicate', 'when', 'reason', 'container', 'index'}
                    or not isinstance(condition['predicate'], str) or not isinstance(condition['reason'], str)
                    or not isinstance(condition['when'], list)
                    or not all(isinstance(item, str) for item in condition['when'])):
                return False
        if 'postconditions' in value:
            from xaip.python_tools import validate_postconditions
            if not isinstance(value['postconditions'], list) or len(value['postconditions']) > 4096:
                return False
            for condition in value['postconditions']:
                validate_postconditions([condition], 16)
        return (value['status'] == ('ok' if value['matches'] else 'unknown')
                and value['epistemic_status'] == result_status(value['matches'], value['contradictions']))
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
        return False


def valid_references(agent, value, retained=None):
    """Bind each reported claim, domain and match to its unchanged live record."""
    from xaip.kernel.kernel import canon, sha
    from xaip.cognition.knowledge import valid_fact_record
    from xaip.cognition.memory_search import _valid
    from xaip.cognition.epistemics import contradictions, result_status
    from xaip.python_tools import concept_preconditions
    from xaip.cognition.keywords import keyword_tokens
    if not valid_evidence(value):
        return False
    extended = 'authoritative_claims' in value
    from xaip.cognition.knowledge_identity import (INDEX_KEY, RESOLUTION_PREFIX, _index, valid_resolution,
        identity_view, deduplicate_documents, resolution_state, decorate_match, project_fact, _fact_fields)
    historical = retained is not None
    if 'identity_snapshot' in value:
        effective = {location: agent.k.store.get(*location.split('/', 1)) for location in value['evidence']} if retained is None else dict(retained)
        effective['working/' + INDEX_KEY] = value['identity_snapshot']
        retained = effective
    records, conditions, posts, documents = {}, [], [], []
    for location, digest in value['record_sha256'].items():
        namespace, key = location.split('/', 1)
        record = agent.k.store.get(namespace, key) if retained is None else retained.get(location)
        kind = key.split('|', 1)[0]
        if extended and namespace == 'working' and (key == INDEX_KEY or key.startswith(RESOLUTION_PREFIX)):
            if record is None or sha(canon(record)) != digest:
                return False
            try:
                if key == INDEX_KEY:
                    if _index(agent, retained) != record:
                        return False
                elif not valid_resolution(record, key):
                    return False
            except (ValueError, TypeError, KeyError):
                return False
            continue
        if (record is None or sha(canon(record)) != digest
                or retained is None and not (valid_fact_record(record, key) if kind == 'FACT' else _valid(agent, kind, key, record))):
            return False
        content = record.get('content', record)
        records[location] = content
        for condition in content.get('preconditions', concept_preconditions(content) if kind == 'CONCEPT' else []):
            if condition not in conditions:
                conditions.append(condition)
        for condition in content.get('postconditions', []):
            if condition not in posts:
                posts.append(condition)
        if kind == 'FACT':
            tokens = set(keyword_tokens(content['text'])) | set(content['keywords'])
            documents.append((key, namespace, kind, content, content['text'], record['reliability'], tokens))
    view, resolution = None, None
    if extended:
        try:
            view = identity_view(agent, retained=retained)
            documents = deduplicate_documents(documents, view)
            resolution = resolution_state(agent, documents, view, retained=retained, check_sources=not historical)
        except (ValueError, TypeError, KeyError):
            return False
        expected_authoritative = [choice['winner'] for choice in resolution[1].values()]
        expected_superseded = [claim for choice in resolution[1].values() for claim in choice['superseded']]
        if (value['authoritative_claims'] != expected_authoritative or value['superseded_claims'] != expected_superseded
                or value['resolutions'] != resolution[2]):
            return False
    for match in value['matches']:
        location = match['namespace'] + '/' + match['id']
        content = records[location]
        record = agent.k.store.get(match['namespace'], match['id']) if retained is None else retained[location]
        expected_text = (content['text'] if match['kind'] == 'FACT' else content['template']
                         if match['kind'] == 'CONCEPT' else content['source']
                         if match['kind'] == 'TOOL' else content['question'] + '\n' + json.dumps(content['rows'], sort_keys=True, ensure_ascii=True)
                         if match['kind'] == 'RELATION' else canon(content)[:10000])
        expected_status = content.get('epistemic_status', 'verified_execution' if match['kind'] == 'TOOL' else 'source_claim')
        paragraph = content.get('kind') == 'paragraph' and content.get('data') is None and bool(_fact_fields(content))
        if extended and match['kind'] == 'FACT' and (isinstance(content.get('data'), dict) or paragraph):
            projection = project_fact(match['id'], content, resolution[0], resolution[1], set(resolution[0]))
            if projection is None:
                return False
            expected_text, expected_scope = projection
            expected_status = result_status(expected_scope, [])
            if paragraph and 'claim_scope' not in match: return False
            if 'claim_scope' in match and match['claim_scope'] != expected_scope:
                return False
        if (match['content'] != content or match['text'] != expected_text
                or match['epistemic_status'] != expected_status
                or match['reliability'] != record.get('reliability', 1.0)):
            return False
        if extended:
            expected = decorate_match({'id': match['id']}, view)
            for field in ('canonical_id', 'source_identities', 'provenance'):
                if match.get(field) != expected.get(field):
                    return False
    requested = set().union(*(entry[-1] for entry in documents)) if documents else set()
    return (contradictions(documents, requested, identity=view, resolution=resolution) == value['contradictions']
            and sorted(map(canon, conditions)) == sorted(map(canon, value['preconditions']))
            and sorted(map(canon, posts)) == sorted(map(canon, value.get('postconditions', []))))


def observe_verified_source(agent, source, label='observed_code'):
    """Learn grammar frequencies only from executions that actually succeeded."""
    if not (agent.k.config['learning_enabled'] and agent.k.config['structural_learning']
            and agent.k.config['search_priors']):
        return []
    from xaip.python_tools import safe_python_ast, py_call_function, py_function_tests
    from xaip.directory_perception import infer_python_tests
    from xaip.cognition.knowledge import _probe_inputs
    from xaip.learning.search_prior import record_success
    tree = safe_python_ast(source)
    documented = infer_python_tests(source)
    learned = []
    for function in tree.body:
        if not isinstance(function, ast.FunctionDef):
            continue
        params = [argument.arg for argument in function.args.posonlyargs + function.args.args]
        if function.args.vararg or function.args.kwarg or function.args.kwonlyargs or function.args.defaults:
            continue
        cases = documented.get(function.name, [])
        if cases and not py_function_tests(source.encode(), function.name, cases):
            continue
        if not cases:
            cases = []
            for arguments in _probe_inputs(function):
                try:
                    value = py_call_function(source.encode(), function.name, arguments)
                except (ValueError, TypeError, RuntimeError, OverflowError):
                    continue
                cases.append({'args': copy.deepcopy(arguments), 'expected': value})
                if len(cases) >= 2:
                    break
        if cases:
            record_success(agent, ast.unparse(function) + '\n', cases, params, label)
            learned.append(function.name)
    return learned


def evidence(agent):
    """Include all validated domains even if a relevance-ranked query omits them."""
    from xaip.python_tools import known_concepts, known_tools, concept_preconditions
    result = agent.query_knowledge('*', limit=50)
    conditions, posts, ids = [], [], list(result['evidence'])
    for record in known_concepts(agent) + known_tools(agent):
        content = record['content']
        values = content.get('preconditions')
        if values is None and record['id'].startswith('CONCEPT|'):
            values = concept_preconditions(content)
        for condition in values or []:
            if condition not in conditions:
                conditions.append(copy.deepcopy(condition))
        for condition in content.get('postconditions', []):
            if condition not in posts:
                posts.append(copy.deepcopy(condition))
        if values or content.get('postconditions'):
            namespace = 'semantic' if record['id'].startswith('CONCEPT|') else 'procedural'
            ids.append(namespace + '/' + record['id'])
    from xaip.kernel.kernel import canon, sha
    ids.extend('semantic/' + claim['id'] for conflict in result['contradictions'] for claim in conflict['claims'])
    extended = 'authoritative_claims' in result
    if extended:
        from xaip.cognition.knowledge_identity import INDEX_KEY
        ids.append('working/' + INDEX_KEY)
        ids.extend('working/' + item['resolution_id'] for item in result['resolutions'])
        claims = result['authoritative_claims'] + result['superseded_claims'] + [
            claim for conflict in result['contradictions'] for claim in conflict['claims']]
        for item in result['matches'] + claims:
            ids.extend('semantic/' + proof['id'] for proof in item.get('provenance', []))
    hashes = {location: sha(canon(agent.k.store.get(*location.split('/', 1)))) for location in sorted(set(ids))}
    value = {'status': result['status'], 'epistemic_status': result['epistemic_status'],
            'contested': result['contradictions'], 'contradictions': result['contradictions'],
            'preconditions': conditions, 'postconditions': posts, 'evidence': sorted(set(ids)), 'matches': result['matches'],
            'record_sha256': hashes}
    if extended:
        value.update({field: copy.deepcopy(result[field]) for field in ('authoritative_claims', 'superseded_claims', 'resolutions')})
        if agent.k.store.get('working', INDEX_KEY) is None:
            from xaip.cognition.knowledge_identity import identity_view
            value['identity_snapshot'] = identity_view(agent)
            hashes['working/' + INDEX_KEY] = sha(canon(value['identity_snapshot']))
    return value
