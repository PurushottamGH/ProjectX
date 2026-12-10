"""Authenticated, versioned active source identities and owner decision overlays.

The caller authenticates the brain. Original records and signed receipts are never
rewritten; the permissioned working store contains only indexes and decisions.
"""
from __future__ import annotations

from collections import defaultdict
import copy
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import re
import stat
import uuid

from xaip.kernel.kernel import _check_json, canon, sha

INDEX_KEY = 'KNOWLEDGE_IDENTITY|v18'
RESOLUTION_PREFIX = 'KNOWLEDGE_RESOLUTION|'
INDEX_SCHEMA = 'projectx-knowledge-identity-v18'
RESOLUTION_SCHEMA = 'projectx-knowledge-resolution-v1'


def normal_subject(value):
    text = re.sub(r'\s+', ' ', str(value)).strip().casefold()
    return re.sub(r'\s*([=/])\s*', r'\1', text)


def _get(agent, namespace, key, retained=None):
    return agent.k.store.get(namespace, key) if retained is None else retained.get(namespace + '/' + key)


def _valid_source_identity(value, brain_id=None):
    fields = {'source_id', 'brain_id', 'relative_path', 'source_path', 'source_sha256', 'verified_location'}
    if (not isinstance(value, dict) or set(value) != fields or type(value['verified_location']) is not bool
            or any(not isinstance(value[name], str) or not value[name] for name in
                   ('source_id', 'brain_id', 'source_path', 'source_sha256'))
            or re.fullmatch(r'[0-9a-f]{32}', value['brain_id']) is None
            or re.fullmatch(r'[0-9a-f]{64}', value['source_sha256']) is None
            or brain_id is not None and value['brain_id'] != brain_id
            or not Path(value['source_path']).is_absolute()):
        return False
    relative = value['relative_path']
    if relative is not None and (not isinstance(relative, str) or not relative or len(relative) > 4096
            or Path(relative).is_absolute() or Path(relative).drive or '..' in Path(relative).parts):
        return False
    if value['verified_location'] != (relative is not None):
        return False
    location = relative.casefold() if relative is not None else 'unbound:' + str(Path(value['source_path']).absolute()).replace('\\', '/').casefold()
    return value['source_id'] == 'SOURCE|' + sha(canon([value['brain_id'], location, value['source_sha256']]))


def _index(agent, retained=None):
    value = _get(agent, 'working', INDEX_KEY, retained)
    if value is None:
        return None
    _check_json(value)
    fields = {'schema', 'from_version', 'version', 'brain_id', 'brain_root', 'entries', 'claims',
              'aliases', 'active_claim_ids', 'migrations'}
    if (not isinstance(value, dict) or set(value) != fields or value.get('schema') != INDEX_SCHEMA
            or value.get('version') != 18 or value.get('from_version') != 17
            or not isinstance(value.get('brain_id'), str)
            or re.fullmatch(r'[0-9a-f]{32}', value['brain_id']) is None
            or not isinstance(value.get('entries'), dict) or not isinstance(value.get('aliases'), dict)
            or not isinstance(value.get('claims'), dict) or not isinstance(value.get('brain_root'), str)
            or not Path(value['brain_root']).is_absolute() or len(value['entries']) > 4096
            or not isinstance(value['migrations'], list) or not value['migrations']):
        raise ValueError('invalid knowledge identity index')
    for key, entry in value['entries'].items():
        if (re.fullmatch(r'(FACT|RELATION)\|[0-9a-f]{16}', key) is None or not isinstance(entry, dict)
                or set(entry) != {'canonical_id', 'record_sha256', 'source_identities'}
                or not isinstance(entry['canonical_id'], str) or re.fullmatch(r'CLAIM\|[0-9a-f]{64}', entry['canonical_id']) is None
                or not isinstance(entry['record_sha256'], str) or re.fullmatch(r'[0-9a-f]{64}', entry['record_sha256']) is None
                or not isinstance(entry['source_identities'], list) or not 1 <= len(entry['source_identities']) <= 8
                or not all(_valid_source_identity(source, value['brain_id']) for source in entry['source_identities'])):
            raise ValueError('invalid source identity mapping')
    expected_aliases, original_ids = {}, []
    for canonical_id, claim in value['claims'].items():
        if (not isinstance(claim, dict) or set(claim) != {'id', 'kind', 'original_ids', 'source_identities', 'provenance'}
                or claim['id'] not in value['entries'] or value['entries'][claim['id']]['canonical_id'] != canonical_id
                or claim['kind'] != claim['id'].split('|', 1)[0]
                or not isinstance(claim['original_ids'], list) or not claim['original_ids']
                or claim['original_ids'] != sorted(set(claim['original_ids'])) or claim['id'] not in claim['original_ids']
                or any(key not in value['entries'] or value['entries'][key]['canonical_id'] != canonical_id for key in claim['original_ids'])
                or claim['source_identities'] != value['entries'][claim['id']]['source_identities']):
            raise ValueError('invalid canonical knowledge identity')
        proofs = [{'id': key, 'file': source['source_path'], 'source_sha256': source['source_sha256'],
                   'source_id': source['source_id'], 'record_sha256': value['entries'][key]['record_sha256']}
                  for key in claim['original_ids'] for source in value['entries'][key]['source_identities']]
        if claim['provenance'] != proofs:
            raise ValueError('invalid knowledge identity provenance')
        original_ids.extend(claim['original_ids'])
        expected_aliases.update({key: claim['id'] for key in claim['original_ids'] if key != claim['id']})
    if (sorted(original_ids) != sorted(value['entries']) or value['aliases'] != expected_aliases
            or value['active_claim_ids'] != sorted(claim['id'] for claim in value['claims'].values())):
        raise ValueError('inconsistent active knowledge identity aliases')
    return value


def enabled(agent):
    return bool(getattr(agent, '_projectx_context', None)) or agent.k.store.get('working', INDEX_KEY) is not None


def _context(agent, index=None, brain_root=None):
    context = getattr(agent, '_projectx_context', None) or {}
    if not isinstance(context, dict) or type(context.get('read_only', False)) is not bool:
        raise ValueError('invalid ProjectX knowledge context')
    supplied = context.get('brain_id')
    if supplied is not None and (not isinstance(supplied, str) or re.fullmatch(r'[0-9a-f]{32}', supplied) is None):
        raise ValueError('invalid brain identity')
    if index is not None and supplied is not None and supplied != index['brain_id']:
        raise ValueError('brain identity conflicts with authenticated index')
    root = brain_root if brain_root is not None else context.get('brain_root', index.get('brain_root') if index else None)
    if not isinstance(root, (str, Path)) or not str(root).strip():
        raise ValueError('knowledge identity requires a brain root')
    return Path(root).absolute(), context.get('read_only', False), index['brain_id'] if index else supplied


def _source_hash(path, maximum, cache):
    """Bounded chunked read through the existing path airlock, with race checks."""
    from xaip.cli import _checked_path
    token = (str(path).casefold(), maximum)
    if token in cache:
        return cache[token]
    try:
        if path.name.casefold() == '.brain-key' or path.suffix.lower() not in ('.txt', '.md', '.html', '.json', '.csv'):
            raise ValueError('unsupported knowledge source')
        checked = _checked_path(path, must_exist=True)
        before = checked.stat()
        signature = lambda item: (item.st_dev, item.st_ino, item.st_size, item.st_mtime_ns)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 or before.st_size > maximum:
            raise ValueError('source identity byte or file bound exceeded')
        digest, count = hashlib.sha256(), 0
        flags = os.O_RDONLY | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NOFOLLOW', 0)
        with os.fdopen(os.open(checked, flags), 'rb') as stream:
            opened = os.fstat(stream.fileno())
            if signature(opened) != signature(before) or not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1:
                raise PermissionError('source identity changed while opening')
            while chunk := stream.read(min(65536, maximum + 1 - count)):
                count += len(chunk)
                if count > maximum:
                    raise ValueError('source identity byte bound exceeded')
                digest.update(chunk)
            after = os.fstat(stream.fileno())
        _checked_path(checked, must_exist=True)
        if signature(after) != signature(before) or signature(checked.stat()) != signature(before):
            raise PermissionError('source identity changed while reading')
        result = digest.hexdigest()
    except (OSError, ValueError, PermissionError):
        result = None
    cache[token] = result
    return result


def _relative(path, root):
    try:
        return Path(path).absolute().relative_to(root).as_posix()
    except ValueError:
        return None


def _source_identity(brain_id, root, path, digest, maximum, cache, previous=None, *, verify_relocation=True):
    relative = _relative(path, root)
    verified = relative is not None
    # A prior authenticated mapping remains an identity when a source goes stale.
    # Freshness is checked separately and reopens its owner decision.
    if previous is not None and previous.get('source_sha256') == digest and previous.get('source_path') == path:
        relative = previous.get('relative_path')
        verified = previous.get('verified_location', False)
    if relative is None and verify_relocation:
        parts = Path(path).parts
        positions = [i for i, part in enumerate(parts) if part.casefold() == 'projectx_brain']
        if len(positions) == 1 and positions[0] + 1 < len(parts):
            proposed = Path(*parts[positions[0] + 1:]).as_posix()
            if _source_hash(root / proposed, maximum, cache) == digest:
                relative, verified = proposed, True
    location = relative.casefold() if relative is not None else 'unbound:' + str(Path(path).absolute()).replace('\\', '/').casefold()
    return {'source_id': 'SOURCE|' + sha(canon([brain_id, location, digest])),
            'brain_id': brain_id, 'relative_path': relative, 'source_path': path,
            'source_sha256': digest, 'verified_location': verified}


def _payload(content, kind):
    result = copy.deepcopy(content)
    if kind == 'FACT':
        result.pop('file')
        result.pop('source_sha256')
    else:
        for table in result['tables']:
            table.pop('path')
    return result


def identity_view(agent, brain_root=None, *, retained=None, persistent_id=False, verify_relocation=True):
    """Compute an active view without persisting or editing record envelopes."""
    from xaip.cognition.knowledge import valid_fact_record
    from xaip.cognition.relational_analysis import valid_relational_record
    if type(verify_relocation) is not bool: raise ValueError('verify_relocation must be Boolean')
    old = _index(agent, retained)
    root, read_only, brain_id = _context(agent, old, brain_root)
    brain_id = brain_id or (uuid.uuid4().hex if persistent_id and not read_only else sha('projectx-snapshot|' + agent.k.full_hash())[:32])
    if retained is None:
        locations = [('semantic', key) for kind in ('FACT', 'RELATION') for key in agent.k.store.keys('semantic', kind + '|')]
    else:
        locations = [('semantic', key.split('/', 1)[1]) for key in retained
                     if key.startswith(('semantic/FACT|', 'semantic/RELATION|'))]
    if len(locations) > 4096:
        raise ValueError('knowledge identity corpus exceeds bounds')
    entries, groups, cache, originals = {}, defaultdict(list), {}, {}
    for namespace, key in sorted(locations):
        record = _get(agent, namespace, key, retained)
        kind = key.split('|', 1)[0]
        if not (valid_fact_record(record, key) if kind == 'FACT' else valid_relational_record(record, key)):
            continue
        content, record_hash = record['content'], sha(canon(record))
        previous = old['entries'].get(key) if old else None
        previous_sources = previous.get('source_identities', []) if previous and previous.get('record_sha256') == record_hash else []
        sources = [(content['file'], content['source_sha256'])] if kind == 'FACT' else [(t['path'], t['sha256']) for t in content['tables']]
        identities = []
        for path, digest in sources:
            former = next((item for item in previous_sources if item.get('source_path') == path), None)
            identities.append(_source_identity(brain_id, root, path, digest, 1_000_000 if kind == 'FACT' else 16_000_000, cache, former,
                                               verify_relocation=verify_relocation))
        canonical_id = 'CLAIM|' + sha(canon([brain_id, kind, [item['source_id'] for item in identities], _payload(content, kind)]))
        entries[key] = {'canonical_id': canonical_id, 'record_sha256': record_hash, 'source_identities': identities}
        groups[canonical_id].append(key)
        originals[key] = record
    aliases, claims = {}, {}
    for canonical_id, keys in sorted(groups.items()):
        # Prefer a record whose original path is under the current brain. Every
        # other byte-equivalent envelope remains available through provenance.
        keys.sort(key=lambda key: (not all(_relative(item['source_path'], root) is not None
                                          for item in entries[key]['source_identities']), key))
        active = keys[0]
        aliases.update({key: active for key in keys[1:]})
        provenance = [{'id': key, 'file': source['source_path'], 'source_sha256': source['source_sha256'],
                       'source_id': source['source_id'], 'record_sha256': entries[key]['record_sha256']}
                      for key in sorted(keys) for source in entries[key]['source_identities']]
        claims[canonical_id] = {'id': active, 'kind': active.split('|', 1)[0], 'original_ids': sorted(keys),
                                'source_identities': entries[active]['source_identities'], 'provenance': provenance}
    return {'schema': INDEX_SCHEMA, 'from_version': 17, 'version': 18, 'brain_id': brain_id,
            'brain_root': str(root), 'entries': entries, 'claims': claims, 'aliases': aliases,
            'active_claim_ids': sorted(claim['id'] for claim in claims.values()),
            'migrations': copy.deepcopy(old['migrations']) if old else [{'from_version': 17, 'to_version': 18, 'tick': agent.k.meta['tick']} ]}


def migrate_knowledge(agent, brain_root, *, read_only=False):
    """Index authenticated v17 records; reads and repeated migrations are inert."""
    if type(read_only) is not bool:
        raise ValueError('read_only must be Boolean')
    agent.k.store.verify_integrity()
    old = _index(agent)
    _, context_read_only, _ = _context(agent, old, brain_root)
    preview = read_only or context_read_only
    view = identity_view(agent, brain_root, persistent_id=not preview)
    changed = old != view
    if changed and not preview:
        evidence = ['semantic/' + key for key in view['active_claim_ids']] or ['authenticated_brain_identity:' + view['brain_id']]
        agent.k.store.write('WORKSPACE', 'working', INDEX_KEY, view, 'knowledge_identity_v17_to_v18', evidence[:64])
    return copy.deepcopy({name: view[name] for name in ('schema', 'from_version', 'version', 'brain_id',
                         'active_claim_ids', 'aliases', 'migrations')} | {'canonical_claim_ids': sorted(view['claims']),
                         'status': 'read_only' if preview else 'migrated' if changed else 'current'})


def deduplicate_documents(documents, view):
    return [entry for entry in documents if entry[0] not in view['aliases']]


def decorate_match(match, view):
    entry = view['entries'].get(match['id'])
    if entry:
        claim = view['claims'][entry['canonical_id']]
        match.update(canonical_id=entry['canonical_id'], source_identities=copy.deepcopy(claim['source_identities']),
                     provenance=copy.deepcopy(claim['provenance']))
    return match


def _fact_fields(content):
    data = content.get('data')
    if not isinstance(data, dict):
        if content.get('kind') != 'paragraph': return []
        # Interpret complete, finite declarative forms without rewriting the
        # signed sentence. Negation, conditions and modal clauses do not match.
        text = content.get('text', '')
        subject = r'[A-Za-z][A-Za-z0-9_-]*(?: [A-Za-z0-9_-]+){0,12}'
        scalar = r'(?:-?\d+(?:\.\d+)?|[A-Za-z][A-Za-z0-9_-]*)'
        copula = re.fullmatch(r'(?:The |the )?(' + subject + r') (?:is|equals) (' + scalar + r')\.', text)
        meeting = re.fullmatch(r'(?:The |the )?(' + subject + r') meets (Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\.', text)
        owner = re.fullmatch(r'([A-Z][A-Za-z_-]*(?: [A-Z][A-Za-z_-]*){0,4}) owns (?:the )?(' + subject + r')\.', text)
        # A source-local event paragraph may supply a date and its own agenda.
        # Keep the signed paragraph intact; these are finite claim projections.
        clauses = re.split(r'(?<=\.)\s+', text)
        event_entries = []; event = None
        if 1 <= len(clauses) <= 8:
            for clause in clauses:
                dated = re.fullmatch(r'(?:The |the )?(' + subject
                    + r') (?:is scheduled for|is on|occurs on|takes place on|happens on|begins on|starts on|is held on) (\d{4}-\d{2}-\d{2})\.', clause)
                if dated:
                    name, date = dated.groups()
                    if re.search(r'\b(?:not|if|unless|may|might|could|would|should|and|or)\b', name, re.I): continue
                    try: datetime.strptime(date, '%Y-%m-%d')
                    except ValueError: continue
                    event = name
                    event_entries.append((normal_subject(name + ' date'), 'date', date))
                    continue
                detail = re.fullmatch(r'(?:Its|its|The|the) (agenda|topic) is ([A-Za-z][A-Za-z0-9 _,-]{0,127})\.', clause)
                coordinator = re.fullmatch(r'([A-Z][A-Za-z_-]*(?: [A-Z][A-Za-z_-]*){0,4}) coordinates (?:the )?(' + subject + r')\.', clause)
                if detail and event:
                    field, value = detail.groups()
                    if not re.search(r'\b(?:not|if|unless|may|might|could|would|should|and|or)\b', value, re.I):
                        event_entries.append((normal_subject(event + ' ' + field), field, value))
                elif coordinator and event and (normal_subject(coordinator[2]) == normal_subject(event)
                        or normal_subject(coordinator[2]) == normal_subject(event.split()[-1])):
                    event_entries.append((normal_subject(event + ' coordinator'), 'coordinator', coordinator[1]))
                else:
                    # An unrelated sentence cannot establish a pronoun anchor.
                    event = None
        if event_entries: return event_entries
        if copula:
            entries = [(copula[1], copula[2])]
        elif meeting:
            entries = [(meeting[1] + ' day', meeting[2])]
        elif owner:
            entries = [(owner[2] + ' owner', owner[1])]
        else: return []
        if any(re.search(r'\b(?:not|if|unless|when|may|might|could|would|should|and|or)\b', str(field) + ' ' + str(value), re.I) for field, value in entries):
            return []
        return [(normal_subject(field), field, value) for field, value in entries]
    entries, row = list(data.items()), None
    if content['kind'] == 'table' and len(entries) >= 2:
        identity = content.get('row_identity', {'field': entries[0][0], 'value': entries[0][1]})
        row = normal_subject(identity['field']) + '=' + normal_subject(identity['value'])
        entries = [(field, value) for field, value in entries if field != identity['field']]
    return [((row + '/' if row else '') + normal_subject(field), field, value) for field, value in entries]


def _policy_subject(subject, context):
    def piece(value):
        return normal_subject(value).replace('%', '%25').replace('/', '%2f').replace('=', '%3d')
    return 'context=' + piece(context) + '/' + piece(subject)


def _policy_parts(subject):
    from urllib.parse import unquote
    if not subject.startswith('context=') or '/' not in subject:
        return None
    context, field = subject[len('context='):].split('/', 1)
    return unquote(context), unquote(field)


def policy_blocks(documents):
    """Interpret only consecutive complete labels from one authenticated source.

    Returned projections refer to original FACT ids. No source reads, new memory
    records, cross-source joins or rewritten signed envelopes are involved.
    """
    sources = defaultdict(lambda: defaultdict(list))
    for entry in documents:
        key, namespace, kind, content, text, reliability, tokens = entry
        data = content.get('data')
        if kind != 'FACT' or content.get('kind') != 'key_value' or not isinstance(data, dict) or len(data) != 1:
            continue
        field, value = next(iter(data.items()))
        label = str(field).strip().casefold()
        if label not in ('subject', 'context', 'value') or not isinstance(value, str) or not value.strip():
            continue
        sources[(content['file'], content['source_sha256'])][content['line']].append((label, value, entry))
    blocks, consumed = {}, set()
    for source, locations in sources.items():
        segments, segment, previous = [], [], None
        for line, entries in sorted(locations.items()):
            if previous is not None and line != previous + 1:
                segments.append(segment); segment = []
            segment.append((line, entries)); previous = line
        if segment: segments.append(segment)
        for segment in segments:
            if len(segment) % 3:
                continue
            chunks = [segment[i:i + 3] for i in range(0, len(segment), 3)]
            if any(len({(label, value) for label, value, entry in entries}) != 1 for line, entries in segment):
                continue
            if any({entries[0][0] for line, entries in chunk} != {'subject', 'context', 'value'} for chunk in chunks):
                continue
            for chunk in chunks:
                labelled = {entries[0][0]: entries[0][1] for line, entries in chunk}
                ids = [entry[0] for line, entries in chunk for label, value, entry in entries]
                anchor = min(entry[0] for line, entries in chunk for label, value, entry in entries if label == 'value')
                blocks[anchor] = dict(labelled, ids=sorted(set(ids)), file=source[0], source_sha256=source[1],
                                      lines=[line for line, entries in chunk],
                                      scope=_policy_subject(labelled['subject'], labelled['context']))
                consumed.update(ids)
    return blocks, consumed


def interpreted_fields(documents):
    blocks, consumed = policy_blocks(documents)
    fields = {}
    for key, namespace, kind, content, text, reliability, tokens in documents:
        if kind != 'FACT': continue
        if key in blocks:
            block = blocks[key]; fields[key] = [(block['scope'], block['subject'], block['value'])]
        elif key in consumed: fields[key] = []
        else: fields[key] = _fact_fields(content)
    return fields, blocks, consumed


def policy_text(block):
    return 'Subject: ' + block['subject'] + '; Context: ' + block['context'] + '; Value: ' + block['value']


def ground_subject(groups, subject):
    """Ground a natural field/context phrase only to one observed claim scope."""
    exact = normal_subject(subject)
    if exact in groups: return exact
    words = set(re.findall(r'\w+', exact))
    matches = []
    for name in groups:
        parts = _policy_parts(name)
        observed = ' '.join(parts) if parts else name
        if words and words <= set(re.findall(r'\w+', observed)):
            matches.append(name)
    if len(matches) != 1: raise ValueError('Select the exact observed subject and context; the requested field is ambiguous or missing.')
    return matches[0]


def _render_value(value):
    import json
    return value if isinstance(value, str) else json.dumps(value, sort_keys=True, ensure_ascii=True)


def _field_tokens(field, value):
    from xaip.cognition.keywords import keyword_tokens
    return set(keyword_tokens(str(field) + ' ' + _render_value(value)))


def _row_tokens(content):
    if content['kind'] != 'table' or len(content['data']) < 2:
        return set()
    entries = list(content['data'].items())
    row = content.get('row_identity', {'field': entries[0][0], 'value': entries[0][1]})
    return _field_tokens(row['field'], row['value'])


def fact_source_tokens(content):
    """Keep source-name keywords without assigning every field its siblings' words."""
    fields = set().union(*(_field_tokens(field, value) for subject, field, value in _fact_fields(content)))
    return set(content['keywords']) - fields - _row_tokens(content)


def requested_subjects(documents, requested=None):
    """Select field/value inquiries, treating a row identifier only as context."""
    result = set()
    fields, blocks, consumed = interpreted_fields(documents)
    from xaip.cognition.keywords import keyword_tokens
    context_tokens = {block['scope']: set(keyword_tokens(block['context'])) for block in blocks.values()}
    complete_contexts = {scope: tokens for scope, tokens in context_tokens.items()
                         if requested is not None and tokens and tokens <= requested}
    if complete_contexts:
        # A complete observed context outranks shared fragments. Keep equally
        # specific matches visible; a partial phrase never selects a winner.
        selected_contexts = {scope for scope, tokens in complete_contexts.items()
                             if not any(tokens < other for other in complete_contexts.values())}
    else:
        selected_contexts = {scope for scope, tokens in context_tokens.items()
                             if requested is not None and requested & tokens}
    field_query = requested is not None and any(requested & _field_tokens(field, value)
        for key, namespace, kind, content, text, reliability, tokens in documents
        if kind == 'FACT'
        for subject, field, value in fields.get(key, []))
    for key, namespace, kind, content, text, reliability, tokens in documents:
        if kind != 'FACT':
            continue
        row_tokens = _row_tokens(content)
        context_only = requested is not None and bool(requested & row_tokens) and not requested - row_tokens
        source_match = requested is not None and not field_query and bool(requested & fact_source_tokens(content))
        for subject, field, value in fields.get(key, []):
            if key in blocks:
                block = blocks[key]
                if selected_contexts and subject not in selected_contexts: continue
                policy_tokens = _field_tokens(field, value) | set(keyword_tokens(block['context']))
                if requested is None or source_match or requested & policy_tokens: result.add(subject)
                continue
            if requested is None or context_only or source_match or requested & _field_tokens(field, value):
                result.add(subject)
    return result


def project_fact(key, content, groups, active, subjects):
    """Render visible fields while leaving their original FACT envelope intact."""
    scope = []
    is_value_label = (content.get('kind') == 'key_value' and len(content['data']) == 1
                      and next(iter(content['data'])).strip().casefold() == 'value')
    policy_claims = [(subject, claim['field'], claim['value']) for subject, claims in groups.items()
                     for claim, tokens in claims if claim['id'] == key and _policy_parts(subject)] if is_value_label else []
    for subject, field, value in policy_claims or _fact_fields(content):
        if subject not in subjects:
            continue
        claim = next((claim for claim, tokens in groups.get(subject, [])
                      if claim['id'] == key and claim['field'] == str(field) and canon(claim['value']) == canon(value)), None)
        if claim is None:
            continue
        choice = active.get(subject)
        if choice and any(claim['claim_sha256'] == loser['claim_sha256'] for loser in choice['superseded']):
            continue
        item = {'subject': subject, 'field': str(field), 'value': copy.deepcopy(value),
                'claim_sha256': claim['claim_sha256'], 'epistemic_status': 'source_claim'}
        if choice and claim['claim_sha256'] == choice['winner']['claim_sha256']:
            item.update(epistemic_status='authoritative_claim', resolution_id=choice['winner']['resolution_id'])
        scope.append(item)
    if not scope:
        return None
    if content['kind'] == 'paragraph':
        return content['text'], scope
    parts = []
    if policy_claims:
        context, field = _policy_parts(policy_claims[0][0])
        return 'Subject: ' + str(policy_claims[0][1]) + '; Context: ' + context + '; Value: ' + _render_value(policy_claims[0][2]), scope
    if content['kind'] == 'table' and len(content['data']) >= 2:
        entries = list(content['data'].items())
        identity = content.get('row_identity', {'field': entries[0][0], 'value': entries[0][1]})
        parts.append(str(identity['field']) + ': ' + _render_value(identity['value']))
    parts.extend(item['field'] + ': ' + _render_value(item['value']) for item in scope)
    return ' '.join('; '.join(parts).split())[:10000], scope


def claim_groups(documents, view=None):
    groups = defaultdict(list)
    fields, blocks, consumed = interpreted_fields(documents)
    for key, namespace, kind, content, text, reliability, tokens in documents:
        if kind != 'FACT':
            continue
        metadata = view['entries'][key] if view is not None else None
        for subject, field, value in fields.get(key, []):
            claim = {'id': key, 'field': str(field), 'value': copy.deepcopy(value), 'file': content['file'],
                     'epistemic_status': 'source_claim'}
            if metadata is not None:
                claim.update(canonical_id=metadata['canonical_id'],
                     source_sha256=content['source_sha256'],
                     claim_sha256=sha(canon([subject, str(field), value, metadata['canonical_id']])),
                     provenance=copy.deepcopy(view['claims'][metadata['canonical_id']]['provenance']))
            if key in blocks:
                block = blocks[key]
                from xaip.cognition.keywords import keyword_tokens
                tokens = set(tokens) | set(keyword_tokens(policy_text(block)))
                if metadata is not None:
                    proofs = [proof for original in block['ids'] for proof in view['claims'][view['entries'][original]['canonical_id']]['provenance']]
                    claim['provenance'] = list({canon(proof): copy.deepcopy(proof) for proof in proofs}.values())
            groups[subject].append((claim, tokens))
    return groups


def _decisions(agent, retained=None):
    keys = agent.k.store.keys('working', RESOLUTION_PREFIX) if retained is None else [
        location.split('/', 1)[1] for location in retained if location.startswith('working/' + RESOLUTION_PREFIX)]
    latest = {}
    for key in keys:
        value = _get(agent, 'working', key, retained)
        if not valid_resolution(value, key):
            raise ValueError('invalid knowledge resolution overlay')
        former = latest.get(value['subject'])
        if former is None or value['sequence'] > former['sequence']:
            latest[value['subject']] = value
    return latest


def valid_resolution(value, key=None):
    try:
        fields = {'schema', 'id', 'brain_id', 'subject', 'winning_value', 'canonical_id', 'claim_sha256',
                  'source_sha256', 'claim_hashes', 'source_identities', 'source_observations',
                  'authority', 'reason', 'time', 'tick', 'sequence'}
        if (not isinstance(value, dict) or set(value) != fields or value['schema'] != RESOLUTION_SCHEMA
                or any(not isinstance(value[name], str) or not value[name] for name in
                       ('id', 'brain_id', 'subject', 'canonical_id', 'claim_sha256', 'source_sha256', 'time'))
                or type(value['sequence']) is not int or value['sequence'] < 1
                or type(value['tick']) is not int or value['tick'] < 0
                or not isinstance(value['reason'], str) or len(value['reason']) > 4096
                or not isinstance(value['claim_hashes'], dict) or not value['claim_hashes']
                or not isinstance(value['source_identities'], list) or not value['source_identities']
                or re.fullmatch(r'[0-9a-f]{32}', value['brain_id']) is None
                or re.fullmatch(r'CLAIM\|[0-9a-f]{64}', value['canonical_id']) is None
                or any(re.fullmatch(r'[0-9a-f]{64}', value[name]) is None for name in ('claim_sha256', 'source_sha256'))
                or value['subject'] != normal_subject(value['subject'])
                or value['claim_sha256'] not in value['claim_hashes']
                or any(not isinstance(digest, str) or re.fullmatch(r'[0-9a-f]{64}', digest) is None
                       or not isinstance(source, str) or re.fullmatch(r'[0-9a-f]{64}', source) is None
                       for digest, source in value['claim_hashes'].items())
                or not all(_valid_source_identity(source, value['brain_id']) for source in value['source_identities'])
                or not isinstance(value['source_observations'], dict)
                or set(value['source_observations']) != {source['source_id'] for source in value['source_identities']}
                or any(observed is not None and (not isinstance(observed, str) or re.fullmatch(r'[0-9a-f]{64}', observed) is None)
                       for observed in value['source_observations'].values())
                or value['authority'] is not None and (not isinstance(value['authority'], str) or not value['authority'])):
            return False
        _check_json(value)
        payload = {name: item for name, item in value.items() if name != 'id'}
        return value['id'] == RESOLUTION_PREFIX + sha(canon(payload)) and (key is None or key == value['id'])
    except (ValueError, TypeError, KeyError, RecursionError):
        return False


def resolution_state(agent, documents, view, *, retained=None, check_sources=True):
    groups, active, summaries, cache = claim_groups(documents, view), {}, [], {}
    for subject, decision in sorted(_decisions(agent, retained).items()):
        if decision['brain_id'] != view['brain_id']:
            raise ValueError('resolution brain identity mismatch')
        claims = [claim for claim, tokens in groups.get(subject, [])]
        current = {claim['claim_sha256']: claim for claim in claims}
        winner = next((claim for claim in claims if claim['claim_sha256'] == decision['claim_sha256']
                       and canon(claim['value']) == canon(decision['winning_value'])
                       and claim['canonical_id'] == decision['canonical_id']
                       and claim['source_sha256'] == decision['source_sha256']), None)
        stale = winner is None or not set(decision['claim_hashes']) <= set(current)
        stale = stale or any(digest in current and current[digest]['source_sha256'] != source_hash
                             for digest, source_hash in decision['claim_hashes'].items())
        expected_sources = {source['source_id'] for digest, claim in current.items() if digest in decision['claim_hashes']
                            for source in view['claims'][claim['canonical_id']]['source_identities']}
        stale = stale or expected_sources != {source['source_id'] for source in decision['source_identities']}
        stale = stale or any(canon(claim['value']) != canon(decision['winning_value'])
                             for digest, claim in current.items() if digest not in decision['claim_hashes'])
        if check_sources:
            for source in decision['source_identities']:
                path = Path(view['brain_root']) / source['relative_path'] if source['relative_path'] is not None else Path(source['source_path'])
                if _source_hash(path, 1_000_000, cache) != decision['source_observations'][source['source_id']]:
                    stale = True
        summary = {'resolution_id': decision['id'], 'subject': subject, 'status': 'reopened' if stale else 'resolved',
                   'value': copy.deepcopy(decision['winning_value']), 'reason': decision['reason'], 'time': decision['time']}
        summaries.append(summary)
        if not stale:
            winner = copy.deepcopy(winner)
            winner['epistemic_status'] = 'authoritative_claim'
            winner['resolution_id'] = decision['id']
            active[subject] = {'winner': winner, 'superseded': [copy.deepcopy(claim) for claim in claims
                                if canon(claim['value']) != canon(decision['winning_value'])]}
    return groups, active, summaries


def resolve_contradiction(agent, subject, winning_value, authority=None, reason='', *, preview_only=False):
    """Retain an explicit owner selection, pinned to actual claim/source hashes."""
    agent.k.store.verify_integrity()
    old = _index(agent)
    root, read_only, _ = _context(agent, old)
    if type(preview_only) is not bool: raise ValueError('preview_only must be Boolean')
    if read_only and not preview_only:
        raise PermissionError('read-only brain cannot resolve contradictions')
    if old is None:
        raise ValueError('authenticated knowledge migration is required before resolution')
    if not isinstance(subject, str) or not subject.strip() or len(subject) > 4096:
        raise ValueError('subject must be bounded text including row context')
    if authority is not None and (not isinstance(authority, str) or not authority.strip() or len(authority) > 4096):
        raise ValueError('authority must name a source or canonical identity')
    if not isinstance(reason, str) or len(reason) > 4096:
        raise ValueError('reason must be bounded text')
    _check_json(winning_value)
    from xaip.cognition.knowledge import knowledge_documents
    view = identity_view(agent)
    documents = deduplicate_documents(knowledge_documents(agent), view)
    normalized = normal_subject(subject)
    claims = [claim for claim, tokens in claim_groups(documents, view).get(normalized, [])]
    if len({canon(claim['value']) for claim in claims}) < 2:
        raise ValueError('subject has no grounded contradiction; include its exact row context')
    candidates = [claim for claim in claims if canon(claim['value']) == canon(winning_value)]
    if authority is not None:
        matching = [claim for claim in claims if authority in (claim['canonical_id'], claim['id'])
                    or any(authority.casefold() in (Path(proof['file']).name.casefold(), proof['file'].casefold(), proof['source_id'].casefold())
                           for proof in claim['provenance'])]
        identities = {proof['source_id'] for claim in matching for proof in claim['provenance']}
        if not authority.startswith(('CLAIM|', 'FACT|', 'SOURCE|')) and len(identities) > 1:
            raise ValueError('authority filename is ambiguous; choose canonical identity')
        candidates = [claim for claim in candidates if claim in matching]
    if not candidates:
        raise ValueError('winning value or authority does not match grounded source evidence')
    if len(candidates) > 1 and authority is None:
        raise ValueError('winning value has ambiguous sources; choose authority')
    winner = sorted(candidates, key=lambda claim: (claim['canonical_id'], claim['claim_sha256']))[0]
    latest = _decisions(agent).get(normalized)
    source_identities = []
    for claim in claims:
        for source in view['claims'][claim['canonical_id']]['source_identities']:
            if source not in source_identities:
                source_identities.append(copy.deepcopy(source))
    cache, observations = {}, {}
    for source in source_identities:
        path = root / source['relative_path'] if source['relative_path'] is not None else Path(source['source_path'])
        observations[source['source_id']] = _source_hash(path, 1_000_000, cache)
    for source in view['claims'][winner['canonical_id']]['source_identities']:
        if observations.get(source['source_id']) != source['source_sha256']:
            raise ValueError('source evidence is stale; ingest verified current bytes before resolution')
    payload = {'schema': RESOLUTION_SCHEMA, 'brain_id': view['brain_id'], 'subject': normalized,
               'winning_value': copy.deepcopy(winning_value), 'canonical_id': winner['canonical_id'],
               'claim_sha256': winner['claim_sha256'], 'source_sha256': winner['source_sha256'],
               'claim_hashes': {claim['claim_sha256']: claim['source_sha256'] for claim in claims},
               'source_identities': source_identities, 'source_observations': observations,
               'authority': authority, 'reason': reason,
               'time': datetime.now(timezone.utc).isoformat(), 'tick': agent.k.meta['tick'],
               'sequence': latest['sequence'] + 1 if latest else 1}
    key = RESOLUTION_PREFIX + sha(canon(payload))
    decision = dict(payload, id=key)
    evidence = ['working/' + INDEX_KEY] + sorted({'semantic/' + proof['id'] for claim in claims for proof in claim['provenance']})
    if preview_only:
        return dict(payload, schema='projectx-knowledge-resolution-preview-v1', success=True, status='previewed',
                    persisted=False, epistemic_status='proposed_authority', evidence=evidence)
    agent.k.store.write('WORKSPACE', 'working', key, decision, 'owner_contradiction_resolution', evidence[:64])
    return {'schema': RESOLUTION_SCHEMA, 'success': True, 'status': 'resolved', 'subject': normalized,
            'resolution_id': key, 'winning_value': copy.deepcopy(winning_value), 'authority': authority,
            'canonical_id': winner['canonical_id'], 'epistemic_status': 'authoritative_claim',
            'reason': reason, 'time': payload['time'], 'evidence': evidence}
