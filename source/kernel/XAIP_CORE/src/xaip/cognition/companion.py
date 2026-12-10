"""Authenticated personal meaning around ProjectX's existing verified task loop.

Personal statements and learned language are evidence, never action authority.
All environment work remains beneath the approved task/mission facades.
"""
from __future__ import annotations

import copy
import contextvars
from contextlib import contextmanager
from dataclasses import fields, is_dataclass
import hashlib
import hmac
import json
import re
import threading
import time

from xaip.instructions import capture_agent, restore_agent
from xaip.kernel.kernel import canon, normalize_auth_key


SCHEMA = 'projectx-companion-v1'
STATE_KEY = 'COMPANION|state'
_COMPANION_LOCK = threading.RLock()
_DIALOGUE_PUBLICATION = contextvars.ContextVar('projectx_companion_dialogue_publication', default=None)
_PROVENANCE = {'owner_statement', 'owner_correction', 'document_claim',
               'verified_observation', 'inference'}


@contextmanager
def _dialogue_publication_turn(agent, mode, max_memory_bytes=None):
    """Combine delegated final dialogue with this turn's signed publication.

    File receipts, request preparation and recovery checkpoints publish normally.
    An escaping exception still publishes any completed native dialogue before
    it reaches the caller, including interrupts after native execution returns.
    """
    context = getattr(agent, '_projectx_context', None)
    scope = ({'agent': agent, 'native_depth': 0, 'dirty': False}
             if mode == 'execute' and context and context.get('read_only') is False else None)
    token = _DIALOGUE_PUBLICATION.set(scope)
    def publish_remaining():
        if scope is not None and scope['dirty']:
            from xaip.cognition.brain_workspace import persist_projectx
            persist_projectx(agent, max_memory_bytes=max_memory_bytes)
            scope['dirty'] = False
    try:
        yield
    except BaseException:
        publish_remaining()
        raise
    else:
        publish_remaining()
    finally:
        _DIALOGUE_PUBLICATION.reset(token)


@contextmanager
def _dialogue_publication_native(agent):
    scope = _DIALOGUE_PUBLICATION.get()
    active = scope is not None and scope['agent'] is agent
    if active: scope['native_depth'] += 1
    try:
        yield
    finally:
        if active: scope['native_depth'] -= 1


def _defer_native_dialogue_publish(agent):
    scope = _DIALOGUE_PUBLICATION.get()
    if scope is None or scope['agent'] is not agent or scope['native_depth'] <= 0:
        return False
    scope['dirty'] = True
    return True


def _native_dialogue_published(agent):
    scope = _DIALOGUE_PUBLICATION.get()
    if scope is not None and scope['agent'] is agent:
        scope['dirty'] = False
_KINDS = {'entity', 'relationship', 'event', 'goal', 'commitment', 'fact', 'preference'}
_TASK_OPTIONS = {'limits', 'max_bytes', 'max_files', 'max_recovery_bytes', 'max_memory_bytes',
                 'constraints', 'repair_python', 'remove_junk', 'deduplicate', 'goals',
                 'max_candidates', 'max_steps', 'timeout_seconds', 'sources', 'query',
                 'tx_id', 'progress_callback', 'score_hook', 'auth_key'}
_OWN_OPTIONS = {'request_id', 'lesson', 'statement', 'source', 'goal_id', 'style'}


def _context(agent, *, writable=False, auth_key=None):
    from xaip.cognition.autopilot import _watch_context
    context, _ = _watch_context(agent, writable=writable)
    if auth_key is not None and not hmac.compare_digest(normalize_auth_key(auth_key), context['_auth_key']):
        raise PermissionError('authentication does not match the bound brain')
    return context


def _sign(agent, record):
    context = getattr(agent, '_projectx_context', None) or {}
    if not context.get('_auth_key'): raise PermissionError('an authenticated brain is required')
    return hmac.new(context['_auth_key'], canon(record).encode(), hashlib.sha256).hexdigest()


def _seal(agent, record):
    body = copy.deepcopy(record); body.pop('hmac_sha256', None)
    return dict(body, hmac_sha256=_sign(agent, body))


def _authenticated(agent, record, schema):
    if not isinstance(record, dict) or record.get('schema') != schema:
        raise ValueError('invalid companion record schema')
    body = {k: v for k, v in record.items() if k != 'hmac_sha256'}
    if (record.get('brain_id') != _context(agent)['brain_id']
            or not hmac.compare_digest(str(record.get('hmac_sha256', '')), _sign(agent, body))):
        raise PermissionError('companion record authentication changed')
    return copy.deepcopy(body)


def _empty(agent):
    return {'schema': SCHEMA, 'brain_id': _context(agent)['brain_id'], 'sequence': 0,
            'entities': {}, 'facts': [], 'conversations': {}, 'lessons': [],
            'workflows': [], 'style': {'warmth': True, 'wit': True}, 'migration': None}


def _state(agent):
    record = agent.k.store.get('working', STATE_KEY)
    if record is None: return _empty(agent)
    state = _authenticated(agent, record, SCHEMA)
    required = {'schema', 'brain_id', 'sequence', 'entities', 'facts', 'conversations',
                'lessons', 'workflows', 'style', 'migration'}
    if (set(state) != required or type(state['sequence']) is not int or state['sequence'] < 0
            or not isinstance(state['entities'], dict) or len(state['entities']) > 128
            or not isinstance(state['conversations'], dict) or len(state['conversations']) > 16
            or any(not isinstance(state[name], list) or len(state[name]) > cap
                   for name, cap in (('facts', 256), ('lessons', 128), ('workflows', 64)))
            or len(canon(state).encode()) > 512 * 1024):
        raise ValueError('companion memory exceeds its bounded contract')
    for fact in state['facts']:
        if (not isinstance(fact, dict) or fact.get('provenance') not in _PROVENANCE
                or fact.get('kind') not in _KINDS or not isinstance(fact.get('evidence'), list)
                or not fact['evidence'] or fact.get('status') not in ('current', 'contested', 'superseded', 'completed')):
            raise ValueError('invalid companion evidence-linked fact')
    _reconcile_goal_undo(agent, state)
    return state


def _reconcile_goal_undo(agent, state):
    """A reversed verified task reopens its promise, retaining both receipts."""
    changed = False
    for goal in state['facts']:
        if goal.get('kind') not in ('goal', 'commitment') or goal.get('status') != 'completed': continue
        task_id = goal.get('completion_task_id'); mission_id = goal.get('completion_mission_id')
        undo_refs = []
        for key in agent.k.store.keys('working', 'TASK_UNDO|'):
            undo = agent.k.store.get('working', key)
            commit = agent.k.store.get('working', 'TASK_COMMIT|' + key.split('|', 1)[1]) or {}
            if task_id and commit.get('task_id') == task_id and undo.get('status') == 'undone': undo_refs.append(key)
        if mission_id:
            mission = agent.k.store.get('working', 'MISSION|' + mission_id) or {}
            if mission.get('status') == 'undone': undo_refs.append('MISSION|' + mission_id)
        if not undo_refs: continue
        goal['status'] = 'current'
        goal['undo_evidence'] = undo_refs
        goal['evidence'] = list(dict.fromkeys(goal['evidence'] + undo_refs))
        for conversation in state['conversations'].values():
            if any(t.get('task_id') == task_id for t in conversation.get('turns', [])):
                conversation['current_goal'] = goal['id']
        changed = True
    return changed


def reconcile_companion_goals(agent, *, persist=False):
    record = agent.k.store.get('working', STATE_KEY)
    if record is None: return False
    state = _authenticated(agent, record, SCHEMA)
    if not _reconcile_goal_undo(agent, state): return False
    _write(agent, state, 'companion_commitment_reopened_after_undo',
           [ref for fact in state['facts'] for ref in fact.get('undo_evidence', [])], persist=persist)
    return True


def _write(agent, state, reason, evidence, *, persist=True, max_memory_bytes=None):
    _context(agent, writable=True)
    if len(canon(state).encode()) > 512 * 1024: raise ValueError('companion memory exceeds 512 KiB')
    agent.k.store.write('WORKSPACE', 'working', STATE_KEY, _seal(agent, state), reason, evidence or ['companion:owner_turn'])
    if persist:
        from xaip.cognition.brain_workspace import persist_projectx
        persist_projectx(agent, max_memory_bytes=max_memory_bytes)
        _native_dialogue_published(agent)


def migrate_companion(agent):
    """Add the opt-in schema in a recoverable signed checkpoint; never preview."""
    with _COMPANION_LOCK:
        _context(agent, writable=True)
        if agent.k.store.get('working', STATE_KEY) is not None:
            _state(agent)
            return {'status': 'current', 'success': True, 'schema': SCHEMA}
        before = capture_agent(agent)
        try:
            prior = {'schema': 'projectx-companion-prior-v1', 'brain_id': _context(agent)['brain_id'],
                     'state_hash': agent.k.state_hash(), 'previous': None,
                     'conversations': {key: agent.k.store.get('working', key)
                                       for key in agent.k.store.keys('working', 'CONVERSATION|')}}
            agent.k.store.write('WORKSPACE', 'working', 'COMPANION|prior-v1', _seal(agent, prior),
                                'companion_recoverable_migration', ['companion:migration-v1'])
            state = _empty(agent)
            state['migration'] = {'prior_key': 'COMPANION|prior-v1', 'prior_state_hash': prior['state_hash']}
            _write(agent, state, 'companion_migrated', ['COMPANION|prior-v1'])
        except BaseException:
            restore_agent(agent, before)
            raise
        return {'status': 'migrated', 'success': True, 'schema': SCHEMA,
                'prior_key': 'COMPANION|prior-v1', 'state_hash': agent.k.state_hash()}


def _text(value, label, limit=512):
    if (not isinstance(value, str) or not value.strip() or len(value) > limit
            or any(ord(c) < 32 and c not in '\t\n' for c in value)):
        raise ValueError(label + ' must be bounded nonempty text')
    return value.strip()


def classify_companion_turn(text, *, lesson=None, statement=None):
    """Classify bounded speech acts without reading or changing agent state."""
    text = _text(text, 'request', 4096)
    from xaip.instructions import _outside_quotes
    question_start = r'(?:what|when|who|which|where|why|how|is|are|was|were|did|do|does|have|has|can|could|will|would)\b'
    inspection_intro = r'(?:after|following)\s+your\s+(?:folder\s+)?inspection,\s*'
    inspection_question_start = r'(?:what|when|who|which|where|why|how|is|are|was|were|did|do|does|have|has)\b'
    cuts = []; clause_start = 0
    # A dot inside a path or a selector is not a conversational boundary.
    boundary = r';|[?!](?:\s+|$)|\.(?=\s+(?:[A-Z]|' + question_start + r'))|,\s*(?=' + question_start + r')|,?\s+and\s+(?=' + question_start + r')'
    for match in re.finditer(boundary, text, re.I):
        if not _outside_quotes(text, match.start()): continue
        introduction = re.match(r'\s*' + inspection_intro, text[clause_start:], re.I)
        # Keep each historical introduction or temporal action condition whole.
        if introduction and match.start() < clause_start + introduction.end(): continue
        cuts.append((match.start(), match.end(), text[match.start()] == '?'))
        clause_start = match.end()
    clauses = []; start = 0
    for end, following, question_mark in cuts:
        if text[start:end].strip(): clauses.append(text[start:end].strip() + ('?' if question_mark else ''))
        start = following
    if text[start:].strip(): clauses.append(text[start:].strip())
    if len(clauses) > 16: raise ValueError('companion supports at most 16 conversational clauses')
    acts = []
    for clause in clauses:
        from xaip.language.task_semantics import normalize_task_opening
        opening = re.sub(r'^(?:after|following)\s+my\s+correction,\s*', '', clause, flags=re.I)
        inspection_prefix = re.match(inspection_intro, opening, re.I)
        historical_inspection = bool(inspection_prefix and re.match(
            inspection_question_start, opening[inspection_prefix.end():], re.I))
        if historical_inspection: opening = opening[inspection_prefix.end():]
        undo_capability = bool(re.match(r'^(?:can|could)\s+(?:you|I|we)\s+undo\b', opening, re.I))
        view = opening if undo_capability else normalize_task_opening(opening)
        view = re.sub(r'^(?:tell me|explain)\s+(?=' + question_start + r')', '', view, flags=re.I)
        action_opening = bool(re.match(r'^(?:copy|move|list|show|inspect|read|ingest|repair|organize|write|undo)\b', view, re.I))
        question_mark = any(_outside_quotes(clause, match.start()) for match in re.finditer(r'\?', clause))
        inquiry = bool(re.match(r'^(?:' + question_start + r'|tell me about\b|show (?:personal )?memory\b|discuss\b)', view, re.I)) or question_mark and not action_opening
        if re.match(r'^(?:whenever|every time|when new)\b', view, re.I):
            act, kind = 'standing_rule', 'ACTION_OR_LIFECYCLE_COMMAND'
        elif re.match(r'^(?:(?:do not|don\x27t|never)\s+(?:read|ingest|inspect|analyze|move|copy|write|delete)|keep\b|preserve\b|exclude\b)', view, re.I):
            act, kind = 'constraint', 'ACTION_OR_LIFECYCLE_COMMAND'
        elif inspection_prefix and not historical_inspection:
            act, kind = 'task_request', 'ACTION_OR_LIFECYCLE_COMMAND'
        elif inquiry:
            act = 'explanation_request' if re.match(r'^(?:why|how)\b', view, re.I) else 'question'
            document_authority = (re.search(r'\b(?:document|memo|source|instructions?)\b', view, re.I)
                                  and re.search(r'\b(?:authoriz\w*|authority|permission)\b', view, re.I))
            historical_action = (re.search(r'\b(?:copy|copied|move|moved)\b', view, re.I)
                                 and re.search(r'\b(?:did|was|were|original|preserv\w*|where)\b', view, re.I)
                                 and not re.search(r'\b(?:promis\w*|commit\w*|want|need)\b', view, re.I))
            action_reference = bool(re.search(r'\b(?:where (?:did|is|was) (?:it|its copy)|(?:was|is) its (?:source|original) preserved|(?:is|was) its original (?:still )?(?:present|here|available))\b', view, re.I))
            if document_authority:
                kind = 'QUESTION_DOCUMENT_OR_FRESHNESS'
            elif re.search(r'\breport(?:ed)?\b', view, re.I) and re.search(r'\b(?:date|agenda|topic|source|fact)\b', view, re.I):
                kind = 'QUESTION_DOCUMENT_OR_FRESHNESS'
            elif not historical_inspection and re.fullmatch(r"(?:when is|when's)\s+.+?\s+(?:scheduled|due)\??|when will\s+.+?\s+(?:happen|occur)\??", view, re.I):
                # An event's name may contain inspection or observation nouns.
                kind = 'QUESTION_MEMORY_OR_COMMITMENT'
            elif (historical_action or action_reference or historical_inspection
                    or re.search(r'\b(?:undo|task|verified|verify|executed|experiment|transaction|original file|owner edit|tests?|test[- ]run|suite|inspected|inspect|inspection|observe|observed|observation)\b', view, re.I)
                    or re.search(r'\breport\b', view, re.I) and re.search(r'\b(?:did|happened|completed|generated|wrote)\b', view, re.I)):
                kind = 'QUESTION_TASK_OR_UNDO_STATE'
            elif re.search(r'\b(?:document|source|agenda|fresh|current|claim|establish)\w*\b', view, re.I):
                kind = 'QUESTION_DOCUMENT_OR_FRESHNESS'
            else: kind = 'QUESTION_MEMORY_OR_COMMITMENT'
        elif lesson is not None and len(clauses) == 1 or re.match(r'^(?:teach\b|(?:correction\s*:\s*|actually,?\s*)?(?:when I say|by)\b)', view, re.I):
            act, kind = 'teaching', 'TEACHING_CONSTRUCTION'
        elif re.fullmatch(r'(?:hi|hello|hey|good (?:morning|evening)|thanks|thank you)[.! ]*', view, re.I):
            act, kind = 'greeting', 'ACTION_OR_LIFECYCLE_COMMAND'
        elif re.fullmatch(r'companion\s+(?:start|status|pause|resume|stop)[.! ]*', view, re.I):
            act, kind = 'lifecycle_command', 'ACTION_OR_LIFECYCLE_COMMAND'
        else:
            parsed = statement if statement is not None and len(clauses) == 1 else _parse_statement(view)
            if parsed is not None:
                act = ('correction' if parsed.get('provenance') == 'owner_correction' else
                       'commitment' if parsed.get('kind') in ('goal', 'commitment') else
                       'preference' if parsed.get('kind') == 'preference' else 'assertion')
                kind = 'MEMORY_ASSERTION_OR_COMMITMENT'
            elif _parse_lesson(view) is not None:
                act, kind = 'teaching', 'TEACHING_CONSTRUCTION'
            else: act, kind = 'task_request', 'ACTION_OR_LIFECYCLE_COMMAND'
        acts.append({'act': act, 'type': kind, 'text': clause, 'interpreted_text': view})
    return {'schema': 'projectx-companion-turn-v1', 'acts': acts,
            'is_question': any(a['type'].startswith('QUESTION_') for a in acts),
            'is_compound': len(acts) > 1}


def _conversation(state, conversation_id):
    conversation_id = 'companion' if conversation_id is None else conversation_id
    if (not isinstance(conversation_id, str)
            or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}', conversation_id)):
        raise ValueError('conversation_id must contain 1..128 simple identifier characters')
    saved = state['conversations'].get(conversation_id)
    if saved is None:
        if len(state['conversations']) >= 16: raise ValueError('companion supports at most 16 conversations')
        saved = {'turns': [], 'entities': [], 'pending_question': None, 'current_goal': None}
        state['conversations'][conversation_id] = saved
    if (not isinstance(saved, dict) or not isinstance(saved.get('turns'), list)
            or len(saved['turns']) > 32 or not isinstance(saved.get('entities'), list)
            or len(saved['entities']) > 8):
        raise ValueError('invalid bounded companion conversation')
    return conversation_id, saved


def _entity(state, name):
    name = _text(name, 'subject', 128)
    key = hashlib.sha256(name.casefold().encode()).hexdigest()[:24]
    if key not in state['entities']:
        if len(state['entities']) >= 128: raise ValueError('personal entity capacity reached')
        state['entities'][key] = {'id': key, 'name': name, 'aliases': []}
    return key


def _references(state, conversation, text):
    words = re.findall(r"\b(?:he|she|him|her|his|their|its|they|them|it|that project|that person)\b", text, re.I)
    if not words: return text, None
    entities = [state['entities'][key]['name'] for key in conversation['entities'] if key in state['entities']]
    if len(entities) != 1:
        return text, 'Which person or project do you mean? Name one so I can keep the evidence straight.'
    return re.sub(r'\b(?:he|she|him|her|his|their|its|they|them|it|that project|that person)\b',
                  lambda match: entities[0] + "'s" if match[0].casefold() in ('his', 'their', 'its')
                  or match[0].casefold() == 'her' and re.match(r'\s+(?:deadline|due date|name|role|status|priority)\b', text[match.end():], re.I)
                  else entities[0], text, flags=re.I), None


def _evidence_record(agent, ref):
    """Resolve a public namespace/key reference without crossing namespaces."""
    if '/' in ref:
        namespace, key = ref.split('/', 1)
        if namespace not in ('episodic', 'claims', 'working', 'semantic') or not key:
            return None, None
        return agent.k.store.get(namespace, key), namespace
    for namespace in ('episodic', 'claims', 'working', 'semantic'):
        record = agent.k.store.get(namespace, ref)
        if record is not None: return record, namespace
    return None, None


def _known_evidence(agent, state, refs, provenance):
    if not isinstance(refs, list) or not 1 <= len(refs) <= 16 or any(not isinstance(r, str) for r in refs):
        raise ValueError('non-owner claims require 1..16 retained evidence references')
    known = {f['id']: f for f in state['facts']}
    for ref in refs:
        if ref in known and provenance == 'inference': continue
        record, namespace = _evidence_record(agent, ref)
        if record is None: raise ValueError('evidence reference is not retained in the authenticated brain')
        if provenance == 'verified_observation':
            if namespace != 'episodic' or record.get('outcome') != 'verified' or not record.get('evidence'):
                raise ValueError('verified observations require a verified task episode')
        elif provenance == 'document_claim':
            if (namespace not in ('claims', 'semantic') or not record.get('provenance')
                    or namespace == 'semantic' and (record.get('type') != 'knowledge_fact' or not agent.mem.valid(record))):
                raise ValueError('document claims require an ingested claim with provenance')
        elif provenance != 'inference': raise ValueError('unsupported evidence authority')
    return list(dict.fromkeys(refs))


def _statement(agent, state, supplied, text, sequence):
    if not isinstance(supplied, dict) or set(supplied) - {'subject', 'predicate', 'value', 'kind', 'provenance', 'source', 'evidence', 'corrects'}:
        raise ValueError('invalid personal statement fields')
    subject = _text(supplied.get('subject'), 'subject', 128)
    predicate = _text(supplied.get('predicate'), 'predicate', 128)
    value = _text(supplied.get('value'), 'value', 1024)
    kind = supplied.get('kind', 'fact'); provenance = supplied.get('provenance', 'owner_statement')
    if kind not in _KINDS or provenance not in _PROVENANCE: raise ValueError('unknown personal statement type or provenance')
    source = _text(supplied.get('source', text), 'source', 4096)
    evidence = (['owner_turn:' + str(sequence)] if provenance in ('owner_statement', 'owner_correction')
                else _known_evidence(agent, state, supplied.get('evidence'), provenance))
    if provenance == 'verified_observation':
        records = [_evidence_record(agent, ref)[0] for ref in evidence]
        if (subject != 'ProjectX' or predicate != 'verified task'
                or not any((record.get('intent') or {}).get('request') == value for record in records)):
            raise ValueError('verified observation content must match its retained task request')
    elif provenance == 'document_claim':
        from xaip.cognition.knowledge_identity import normal_subject
        matching = False; matching_record = None
        for ref in evidence:
            record, _ = _evidence_record(agent, ref)
            content = record.get('content') or {}
            if supplied.get('source') is not None and isinstance(content.get('file'), str):
                if source.replace('\\', '/').casefold() != content['file'].replace('\\', '/').casefold():
                    continue
            for field_subject, field, encoded in _document_fields(content):
                # Prose punctuation is not part of a scalar field's value;
                # its original signed text and source bytes remain retained.
                scalar = str(json.loads(encoded))
                if (content.get('kind') in ('key_value', 'paragraph')
                        and content.get('text', '').rstrip().endswith('.') and scalar.endswith('.')):
                    scalar = scalar[:-1]
                relation = (normal_subject(field_subject) == normal_subject(subject)
                            and normal_subject(field) == normal_subject(predicate))
                combined = normal_subject(subject + ' ' + predicate)
                relation = relation or (normal_subject(field_subject) == combined
                                        and normal_subject(field) == combined)
                if relation and scalar == value:
                    matching = True; matching_record = record
                    break
            if matching: break
        if not matching:
            raise ValueError('document claim content must match retained source fields')
    subject_id = _entity(state, subject)
    verified_event = kind == 'event' and provenance == 'verified_observation'
    if verified_event:
        retained = next((fact for fact in state['facts'] if fact['kind'] == 'event'
            and fact['provenance'] == provenance and fact['source'] == source
            and fact['subject_id'] == subject_id and fact['predicate'] == predicate
            and fact['value'] == value and fact['evidence'] == evidence), None)
        if retained is not None: return retained
    if len(state['facts']) >= 256: raise ValueError('personal history capacity reached; original evidence is retained')
    identity = [sequence, subject_id, predicate, value, provenance]
    if verified_event: identity += [source, evidence]
    fact_id = 'PERSONAL|' + hashlib.sha256(canon(identity).encode()).hexdigest()[:24]
    fact = {'id': fact_id, 'subject_id': subject_id, 'subject': subject, 'predicate': predicate,
            'value': value, 'kind': kind, 'provenance': provenance, 'source': source,
            'evidence': evidence, 'sequence': sequence, 'status': 'current',
            'contradicts': [], 'supersedes': [], 'superseded_by': None}
    if provenance == 'document_claim':
        record = matching_record
        content = (record or {}).get('content') or {}
        if content.get('file') and content.get('source_sha256'):
            fact.update(source_path=content['file'], source_hash=content['source_sha256'], fact_id=record['id'])
    corrects = supplied.get('corrects')
    if corrects is not None and (provenance != 'owner_correction' or not any(f['id'] == corrects for f in state['facts'])):
        raise ValueError('correction must name a retained personal record')
    for old in state['facts']:
        same = old['subject_id'] == subject_id and old['predicate'].casefold() == predicate.casefold()
        if verified_event and old['kind'] == 'event' and old['provenance'] == 'verified_observation': continue
        if not same or old['status'] in ('superseded', 'completed') or old['value'].casefold() == value.casefold(): continue
        if (kind in ('goal', 'commitment') and old['kind'] == kind
                and provenance in ('owner_statement', 'owner_correction')
                and old['provenance'] in ('owner_statement', 'owner_correction')
                and (corrects is None or old['id'] != corrects)):
            continue
        fact['contradicts'].append(old['id'])
        if provenance == 'owner_correction' and old['provenance'] in ('owner_statement', 'owner_correction') and (corrects is None or old['id'] == corrects):
            old['status'] = 'superseded'; old['superseded_by'] = fact_id
            fact['supersedes'].append(old['id'])
        else:
            old['status'] = 'contested'; fact['status'] = 'contested'
    state['facts'].append(fact)
    return fact


def _parse_statement(text):
    original = text.strip(); corrected = bool(re.match(r'^(?:actually\b|correction\s*:|correct memory\s*:|no,)', original, re.I))
    text = re.sub(r'^(?:actually\s*[, :]*|correction\s*:|correct memory\s*:|no,\s*)', '', original, flags=re.I)
    explicit = bool(re.match(r'^remember\b', text, re.I))
    text = re.sub(r'^remember(?:\s+that)?\s*[: ,]*', '', text, flags=re.I).strip().rstrip('.!')
    result = None
    match = re.fullmatch(r'I\s+prefer\s+(.+)', text, re.I)
    if match: result = {'subject': 'owner', 'predicate': 'preference', 'value': match[1], 'kind': 'preference'}
    match = re.fullmatch(r'(?:my name is|call me)\s+(.+)', text, re.I)
    if match: result = {'subject': 'owner', 'predicate': 'name', 'value': match[1], 'kind': 'entity'}
    match = re.fullmatch(r"(.+?)(?:'s|’s)\s+(deadline|due date|name|role|status|priority)\s+is\s+(.+)", text, re.I)
    if match: result = {'subject': match[1], 'predicate': match[2].casefold(), 'value': match[3], 'kind': 'event' if match[2].casefold() in ('deadline', 'due date') else 'fact'}
    match = re.fullmatch(r'(.+?)\s+is\s+(?:due|scheduled)\s+(?:on\s+|by\s+)?(.+)', text, re.I)
    if match: result = {'subject': match[1], 'predicate': 'deadline', 'value': match[2], 'kind': 'event'}
    match = re.fullmatch(r'(.+?)\s+is my\s+(.+)', text, re.I)
    if match: result = {'subject': match[1], 'predicate': 'relationship to owner', 'value': match[2], 'kind': 'relationship'}
    match = re.fullmatch(r'(.+?)\s+(works with|reports to|manages|depends on)\s+(.+)', text, re.I)
    if match: result = {'subject': match[1], 'predicate': match[2].casefold(), 'value': match[3], 'kind': 'relationship'}
    match = re.fullmatch(r'I\s+(?:promised|committed)\s+(?:to\s+)?(.+)', text, re.I)
    if match: result = {'subject': 'owner', 'predicate': 'commitment', 'value': match[1], 'kind': 'commitment'}
    match = re.fullmatch(r'I\s+(?:owe|need to)\s+(.+)', text, re.I)
    if match: result = {'subject': 'owner', 'predicate': 'commitment', 'value': match[1], 'kind': 'commitment'}
    match = re.fullmatch(r'(?:I want to|my goal is to|remind me to)\s+(.+)', text, re.I)
    if match: result = {'subject': 'owner', 'predicate': 'goal', 'value': match[1], 'kind': 'goal'}
    if result is None and (explicit or corrected):
        match = re.fullmatch(r'(.+?)\s+is\s+(.+)', text, re.I)
        result = ({'subject': match[1], 'predicate': 'description', 'value': match[2], 'kind': 'fact'}
                  if match else {'subject': 'owner', 'predicate': 'statement', 'value': text, 'kind': 'fact'})
    if result: result.update(provenance='owner_correction' if corrected else 'owner_statement', source=original)
    return result


def _parse_lesson(text):
    from xaip.language.phrases import parse_teaching
    match = re.fullmatch(r'\s*teach meaning\s*:\s*(.+?)\s*=>\s*(selector|destination|constraint)\s*:\s*(.+?)\s*', text, re.I)
    if match: return {'example': match[1], 'kind': match[2].casefold(), 'canonical': match[3]}
    try: taught = parse_teaching(text)
    except ValueError:
        if re.match(r'^teach\b', text, re.I): raise
        taught = None
    if taught: return {'example': taught[0], 'kind': 'construction', 'canonical': taught[1]}
    match = re.fullmatch(r'(?:correction\s*:\s*|actually,?\s*)?(?:when I say\s+|by\s+)?["\']?([\w -]+?)["\']?\s+(?:I mean|means|refers to)\s+(.+)', text.rstrip('.'), re.I)
    if not match: return None
    value = match[2].strip(); kind = None
    if re.search(r'\.[A-Za-z0-9]+|\b(?:text|markdown|csv|python|json) files\b', value, re.I): kind = 'selector'
    destination = re.fullmatch(r'(?:the\s+)?(?:folder\s+|directory\s+)?["\']([^"\']+)["\'](?:\s+folder)?', value, re.I)
    if destination: kind, value = 'destination', json.dumps(destination[1])
    return {'example': match[1].strip(), 'kind': kind, 'canonical': value} if kind else None


def _lesson_shape(lesson):
    from xaip.language.phrases import _meaning_content, _compile, _template
    if not isinstance(lesson, dict) or set(lesson) - {'kind', 'example', 'canonical', 'source'}:
        raise ValueError('lesson requires kind, example and canonical')
    example = _text(lesson.get('example'), 'lesson example', 4096)
    canonical = _text(lesson.get('canonical'), 'lesson canonical', 4096)
    kind = lesson.get('kind')
    if kind in ('selector', 'destination', 'constraint'):
        if kind == 'destination' and canonical[0] not in ('"', "'"): canonical = json.dumps(canonical)
        shape = _meaning_content(example, kind, canonical)
    elif kind == 'construction':
        if not canonical.casefold().startswith('projectx '): canonical = 'projectx ' + canonical
        compiled = _compile(canonical)
        ep, cp, slots = _template(example, canonical, compiled)
        shape = {'example_parts': ep, 'canonical_parts': cp, 'slots': slots}
    else: raise ValueError('unknown typed lesson kind')
    return kind, example, canonical, shape


def _teach(agent, state, lesson, source):
    from xaip.language.phrases import teach_phrase
    kind, example, canonical, shape = _lesson_shape(lesson)
    if source not in ('owner_correction', 'owner_statement', 'authored_curriculum'):
        raise ValueError('lessons require explicit owner teaching or authored curriculum')
    if len(state['lessons']) >= 128 and not any(l['kind'] == kind and l['example'] == example and l['canonical'] == canonical for l in state['lessons']):
        raise ValueError('companion lesson capacity reached')
    result = teach_phrase(agent, example, canonical if kind == 'construction' else kind + ': ' + canonical)
    lesson_id = result['phrase_id']
    if agent.k.config['learning_enabled'] and source == 'owner_correction':
        for old in state['lessons']:
            if (old['id'] != lesson_id and old['kind'] == kind and old['example'].casefold() == example.casefold()
                    and not old.get('superseded_by')):
                retained = agent.k.store.get('semantic', old['id'])
                if retained and agent.mem.valid(retained):
                    relations = dict(retained['relations'], superseded_by=lesson_id)
                    agent.mem.update('LEARNING', 'semantic', old['id'], retained['content'],
                                     reason='companion_owner_meaning_correction', evidence=[lesson_id], relations=relations)
                old['promoted'] = False; old['superseded_by'] = lesson_id
    if agent.k.config['learning_enabled'] and not any(l['id'] == lesson_id for l in state['lessons']):
        if len(state['lessons']) >= 128: raise ValueError('companion lesson capacity reached')
        state['lessons'].append({'id': lesson_id, 'kind': kind, 'example': example,
                                 'canonical': canonical, 'source': source, 'shape': shape,
                                 'promoted': False, 'checks': None, 'rank_stats': {'successes': 0, 'failures': 0}})
    return dict(result, success=True, verified_success=False, evidence_refs=[lesson_id] if result.get('stored') else [],
                response=('Got it. I\u2019ll use that meaning and check its transfer during sleep.'
                          if result.get('stored') else 'I understood the correction; learning is disabled, so I have not retained it.'))


def _owner_obligation_terms(text):
    """Bind finite owner need questions to their requested action and object."""
    view = text.strip().rstrip('?.!').casefold()
    if re.search(
        r'\b(?:according to\s+(?:(?:the|a|an|selected|retained|source)\s+){0,3}'
        r'(?:documents?|sources?|memos?|files?|claims?)'
        r'|(?:documents?|sources?|memos?|files?|claims?)\s+(?:says?|states?|claims?|reports?|requires?|instructs?)'
        r'|(?:do|does)\s+(?:(?:the|a|an|selected|retained|source)\s+){0,3}'
        r'(?:documents?|sources?|memos?|files?|claims?)\s+(?:say|state|claim|report|require|instruct))\b', view): return None
    match = re.search(
        r'\b(?:(?:do|does)\s+(?:i|(?:the\s+)?owner)\s+(?:needs?|have|has)\s+to'
        r'|(?:i|(?:the\s+)?owner)\s+(?:needs?|have|has)\s+to'
        r'|(?:am\s+i|is\s+(?:the\s+)?owner)\s+(?:required|obliged|supposed)\s+to'
        r'|must\s+(?:i|(?:the\s+)?owner))\s+(.+)', view)
    if match:
        requested = view[:match.start()] + ' ' + match[1]
    else:
        nominal = re.fullmatch(
            r"(?:what is|what are|what's|when is|when's|which)\s+(?:the\s+)?(?:current\s+)?"
            r"(?:my|(?:the\s+)?owner(?:'s|’s))\s+(.+)", view)
        if nominal is None or not re.search(r'\brenewals?\b', nominal[1]): return None
        requested = nominal[1]
    fillers = {'what', 'which', 'when', 'where', 'why', 'how', 'do', 'does', 'did',
               'is', 'are', 'the', 'a', 'an', 'i', 'my', 'owner', 'to', 'and', 'on',
               'at', 'by', 'in', 'for', 'of', 'date', 'dates', 'day', 'days', 'due',
               'deadline', 'deadlines', 'current', 'now', 'history', 'earlier',
               'previous', 'superseded', 'corrections'}
    def singular(word):
        if word in ('renewal', 'renewals'): return 'renew'
        if len(word) > 4 and word.endswith('ies'): return word[:-3] + 'y'
        return word[:-1] if len(word) > 3 and word.endswith('s') and not word.endswith('ss') else word
    return {singular(word) for word in re.findall(r'\b[a-z]+\b', requested) if word not in fillers}


def _owner_debt_counterpart(text):
    """Recognize finite owner debt questions without borrowing document claims."""
    view = text.strip().rstrip('?.!')
    if re.search(r'\b(?:documents?|sources?|memos?|files?|claims?|according to)\b', view, re.I): return None
    owner = r"(?:my|(?:the\s+)?owner(?:'s|’s))"
    nominal = re.fullmatch(
        r"(?:what is|what's|which is|how much is)\s+(?:(?:the|exact|current|retained)\s+){0,3}"
        r'(?:amount\s+(?:of|for)\s+)?' + owner
        + r'\s+debt(?:\s+amount)?(?:\s+(?:to|with)\s+(.+))?', view, re.I)
    direct = re.fullmatch(r'(?:how much|what amount|what)\s+do\s+(?:I|(?:the\s+)?owner)\s+owe(?:\s+(.+))?', view, re.I)
    match = nominal or direct
    if match is None: return None
    return (match[1] or '').strip()


def _owner_debt_records(state, counterpart):
    selected = []
    for fact in state['facts']:
        if (fact['subject'] != 'owner' or fact['kind'] != 'commitment'
                or fact['provenance'] not in ('owner_statement', 'owner_correction')): continue
        debt = re.fullmatch(r'(.+?)\s+(\d+(?:\.\d+)?\s+(?:rupees?|INR|dollars?|USD|euros?|EUR|pounds?|GBP))', fact['value'], re.I)
        if debt is None: continue
        source = re.sub(r'^(?:actually\s*[, :]*|correction\s*:|correct memory\s*:|no,\s*|remember(?:\s+that)?\s*[: ,]*)', '', fact['source'], flags=re.I)
        if not re.match(r'^I\s+owe\s+', source, re.I): continue
        if not counterpart or debt[1].casefold() == counterpart.casefold(): selected.append(fact)
    return selected


def _owner_temporal_record(fact):
    """Owner event receipts and exact ISO-date facts retain their original kind."""
    if fact.get('subject') != 'owner' or fact.get('provenance') not in ('owner_statement', 'owner_correction'):
        return False
    if fact.get('kind') == 'event': return True
    if fact.get('kind') != 'fact' or not isinstance(fact.get('value'), str): return False
    if re.fullmatch(r'\d{4}-\d{2}-\d{2}', fact['value']) is None: return False
    from datetime import date
    try: date.fromisoformat(fact['value'])
    except ValueError: return False
    return True


def _query(state, text):
    text = text.strip().rstrip('?.!')
    text = re.sub(r'^(?:after|following)\s+my\s+correction,\s*(?=(?:what|when|who|which)\b)', '', text, flags=re.I)
    # Keywords inside imperative paths and payloads do not turn a task into a
    # memory question. Establish the inquiry role before selecting relations.
    if not re.match(r'^(?:what|when|who|which|where|why|how|is|are|was|were|did|do|does|have|has|can|could|will|would|tell me about|show (?:personal )?memory|discuss)\b', text, re.I):
        return None
    counterpart = _owner_debt_counterpart(text)
    if counterpart is not None:
        return _owner_debt_records(state, counterpart), counterpart or 'owner', {'commitment'}
    obligation_terms = _owner_obligation_terms(text)
    if obligation_terms is not None:
        history = bool(re.search(r'\b(?:history|earlier|previous|superseded|corrections)\b', text, re.I))
        selected = []
        for fact in state['facts']:
            if (fact['subject'] != 'owner' or fact['kind'] not in ('goal', 'commitment')
                    or fact['provenance'] not in ('owner_statement', 'owner_correction')
                    or not history and fact['status'] in ('completed', 'superseded')): continue
            words = set()
            for word in re.findall(r'\b[a-z]+\b', fact['value'].casefold()):
                words.add(word)
                if len(word) > 4 and word.endswith('ies'): words.add(word[:-3] + 'y')
                elif len(word) > 3 and word.endswith('s') and not word.endswith('ss'): words.add(word[:-1])
            if obligation_terms <= words: selected.append(fact)
        if not history and re.search(r'\b(?:current|date|when|now)\b', text, re.I):
            prior_ids = {ref for fact in selected for ref in fact.get('supersedes', [])}
            selected += [fact for fact in state['facts'] if fact['id'] in prior_ids
                         and fact['status'] == 'superseded' and fact['subject'] == 'owner'
                         and fact['provenance'] in ('owner_statement', 'owner_correction')]
        return selected, 'owner', {'goal', 'commitment'}
    if (re.search(r'\b(?:unfinished|pending)\b', text, re.I)
            and not re.search(r'\b(?:history|earlier|previous|superseded|corrections)\b', text, re.I)):
        state = dict(state, facts=[fact for fact in state['facts'] if fact['status'] not in ('completed', 'superseded')])
    kinds = None; subject = None; predicate = None
    preference_requested = bool(re.search(r'\b(?:prefer|prefers|preferred|preference|preferences|like|want(?!\s+to\b))\b', text, re.I))
    if preference_requested and not re.search(r'\b(?:history|earlier|previous|superseded|corrections)\b', text, re.I):
        state = dict(state, facts=[fact for fact in state['facts']
                                 if fact['kind'] != 'preference' or fact['status'] != 'superseded'])
    if re.search(r'\b(?:promis|commit|owe)\w*\b', text, re.I): kinds = {'commitment'}
    elif re.search(r'\b(?:goals|unfinished|pending|need to do|want to do)\b', text, re.I): kinds = {'goal', 'commitment'}
    elif preference_requested: kinds = {'preference'}
    commitment_target = re.fullmatch(r'Have you retained (?:a |the )?commitment to (.+)', text, re.I)
    if commitment_target:
        target = commitment_target[1].strip()
        selected = [fact for fact in state['facts'] if fact['subject'] == 'owner'
            and fact['kind'] == 'commitment' and re.match(re.escape(target) + r'(?:\b|$)', fact['value'], re.I)]
        return selected, target, {'commitment'}
    match = re.fullmatch(r'(?:what do you (?:remember|know) about|tell me about|who is|what is|what about)\s+(.+)', text, re.I)
    if match: subject = match[1]
    match = re.fullmatch(r"(?:what is|when is|what's|when's)\s+(.+?)(?:'s|’s)\s+(deadline|due date|name|role|status|priority)", text, re.I)
    if match: subject, predicate = match[1], match[2]
    match = re.fullmatch(r"(?:what is|when is|what's|when's)\s+(his|her|their|its)\s+(deadline|due date|name|role|status|priority)", text, re.I)
    if match: subject, predicate = match[1], match[2]
    match = re.fullmatch(r'(?:when is|when will)\s+(.+?)\s+(?:due|happen)', text, re.I)
    if match: subject, predicate = match[1], 'deadline'
    match = re.fullmatch(r"(?:what is|what's)\s+(?:the\s+)?(?:current\s+)?name\s+of\s+my\s+(.+)", text, re.I)
    if match: subject, predicate = 'owner', match[1]
    preference_subject = None
    if preference_requested:
        reporting_owner = re.search(r'\b(?:do|did)\s+I\s+say\s+I\s+(?:prefer|like|want)\b', text, re.I)
        if reporting_owner:
            subject, predicate, preference_subject = 'owner', 'preference', 'owner'
        match = (None if reporting_owner else re.search(r'\b(?:do|does|did|have|has)\s+(.+?)\s+(?:prefer|prefers|preferred|like|want)\b', text, re.I))
        if match:
            subject = 'owner' if match[1].casefold() in ('i', 'me', 'myself', 'owner') else match[1]
            predicate = 'preference'
            preference_subject = subject
        match = re.fullmatch(r"(?:what is|what are|what's|which)\s+(.+?)(?:'s|’s)\s+preferences?(?:\s+.+)?", text, re.I)
        if match: subject, predicate, preference_subject = match[1], 'preference', match[1]
        if preference_subject is None and re.search(r'\bmy\s+preferences?\b', text, re.I):
            subject, predicate, preference_subject = 'owner', 'preference', 'owner'
    if subject is None and re.search(r'\b(?:my|I)\b', text, re.I):
        predicates = {fact['predicate'] for fact in state['facts'] if fact['subject'] == 'owner'
                      and re.search(r'(?<!\w)' + re.escape(fact['predicate']) + r'(?!\w)', text, re.I)}
        if len(predicates) == 1:
            subject, predicate = 'owner', next(iter(predicates))
            kinds = None
    relation_view = re.sub(r'\s+', ' ', text.replace('_', ' ')).casefold()
    if re.match(r'^(?:when is|when\x27s|what is|what\x27s)\b', relation_view):
        relation_view = re.sub(r'\s+(?:date\s+)?now$', '', relation_view)
    def relation_mentioned(value, *, temporal=False):
        label = re.sub(r'\s+', ' ', value.replace('_', ' ')).strip().casefold()
        if temporal:
            label = re.sub(r'\s+(?:date|now)$', '', label)
        return bool(label and re.search(r'(?<!\w)' + re.escape(label) + r'(?!\w)', relation_view))
    if (re.search(r'\b(?:date|when)\b', text, re.I)
            and not re.search(r"(?:'s|’s)\s|\b(?:documents?|sources?|memos?|files?|claims?|according to)\b|\.[A-Za-z]{1,5}\b", text, re.I)
            and not any(fact['subject'] != 'owner' and re.search(r'(?<!\w)' + re.escape(fact['subject']) + r'(?!\w)', text, re.I)
                        for fact in state['facts'])):
        owner_dates = [fact for fact in state['facts'] if _owner_temporal_record(fact)
                       and relation_mentioned(fact['predicate'], temporal=True)]
        if owner_dates: return owner_dates, 'owner', {'event'}
    if re.search(r'\b(?:my|I)\b', text, re.I) and not preference_requested:
        owner_relations = {fact['predicate'] for fact in state['facts']
                           if fact['subject'] == 'owner' and relation_mentioned(fact['predicate'])}
        if len(owner_relations) == 1:
            subject, predicate = 'owner', next(iter(owner_relations))
            kinds = None
    # Bind known relation names and entity names independently. A discussion
    # can request an owner preference, a promise and a document subject together.
    mentions = lambda value: bool(re.search(r'(?<!\w)' + re.escape(value) + r'(?!\w)', text, re.I))
    named = {fact['subject'] for fact in state['facts'] if fact['subject'] != 'owner' and mentions(fact['subject'])}
    predicates = {fact['predicate'] for fact in state['facts'] if relation_mentioned(fact['predicate'])}
    if preference_requested:
        predicates.update(fact['predicate'] for fact in state['facts'] if fact['kind'] == 'preference')
    owner_requested = bool(re.search(r'\b(?:my|I)\b', text, re.I)) or subject == 'owner'
    mixed = bool(named and owner_requested) or len(predicates) > 1
    selected = [fact for fact in state['facts'] if
        (fact['subject'] in named and (mixed or not predicates or fact['predicate'] in predicates))
        or (owner_requested and fact['subject'] == 'owner'
            and (fact['predicate'] in predicates or kinds is not None and fact['kind'] in kinds))]
    if preference_subject is not None:
        selected = [fact for fact in selected if fact['subject'].casefold() == preference_subject.casefold()]
    if predicate is not None:
        selected = [fact for fact in selected if fact['predicate'].casefold() == predicate.casefold()
                    or preference_requested and predicate == 'preference' and fact['kind'] == 'preference']
    if selected:
        return selected, next(iter(named)) if len(named) == 1 else subject, None
    if preference_subject is not None:
        return [], preference_subject, {'preference'}
    relationships = [f for f in state['facts'] if f['kind'] == 'relationship'
                     and mentions(f['value']) and re.search(r'\bmy\b', text, re.I)]
    if relationships: return relationships, None, {'relationship'}
    if re.search(r'\b(?:my name|call me)\b', text, re.I):
        return [f for f in state['facts'] if f['subject'] == 'owner' and f['predicate'] == 'name'], 'owner', None
    if named and predicate is None:
        return [f for f in state['facts'] if f['subject'] in named], next(iter(named)) if len(named) == 1 else None, kinds
    if subject is None and kinds is None and not re.fullmatch(r'(?:what do you remember|show (?:personal )?memory)', text, re.I): return None
    facts = [f for f in state['facts'] if (subject is None or f['subject'].casefold() == subject.casefold()
             or subject.casefold() in f['subject'].casefold()) and (predicate is None or f['predicate'].casefold() == predicate.casefold())
             and (kinds is None or f['kind'] in kinds)]
    return facts, subject, kinds


def _fact_sentence(fact):
    label = {'owner_statement': 'You told me', 'owner_correction': 'You corrected this to',
             'document_claim': 'A retained document claims', 'verified_observation': 'A verified local result records',
             'inference': 'My explicit inference is'}[fact['provenance']]
    body = (fact['value'] if fact['predicate'] == 'statement' else
            'you plan to ' + fact['value'] if fact['kind'] == 'goal' else
            'you committed to ' + fact['value'] if fact['kind'] == 'commitment' else
            fact['subject'] + ' \u2014 ' + fact['predicate'] + ': ' + fact['value'])
    suffix = ' (superseded)' if fact['status'] == 'superseded' else ' (conflicting evidence)' if fact['status'] == 'contested' else ''
    if fact['kind'] in ('goal', 'commitment') and fact['status'] not in ('superseded', 'completed'):
        suffix += ' (unfinished; no verified completion)'
    source = ' Source: ' + fact['source'] + '.' if fact['provenance'] == 'document_claim' else ''
    if fact['provenance'] == 'document_claim' and fact.get('source_hash') and fact.get('fact_id'):
        source += ' Source SHA-256: ' + fact['source_hash'] + '; fact ID: ' + fact['fact_id'] + '.'
    if fact['provenance'] == 'inference':
        suffix += ' (uncertain hypothesis; no verified experiment establishes this cause)'
    return label + ': ' + body + suffix + '.' + source


def _plain(value, depth=0):
    """Normalize typed public records without changing their result meanings."""
    if depth > 32: raise ValueError('public companion result nesting exceeds its bound')
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: _plain(getattr(value, field.name), depth + 1) for field in fields(value)}
    if isinstance(value, dict): return {key: _plain(item, depth + 1) for key, item in value.items()}
    if isinstance(value, (list, tuple)): return [_plain(item, depth + 1) for item in value]
    return copy.deepcopy(value)


def _grounded_answer(result):
    """Render retained query evidence; request text never supplies an answer."""
    items = [result]
    nested = result.get('result') or []
    items.extend(nested if isinstance(nested, list) else [nested])
    if isinstance(result.get('plan'), list):
        items.extend(stage['result'] for stage in result['plan'][:64] if isinstance(stage, dict)
                     and stage.get('status') == 'completed' and isinstance(stage.get('result'), dict))
    if isinstance(result.get('knowledge'), dict): items.append(result['knowledge'])
    fragments = []
    for item in items[:64]:
        if not isinstance(item, dict): continue
        if item.get('status') == 'ok' and isinstance(item.get('lines'), list):
            for line in item['lines'][:64]:
                if (isinstance(line, dict) and isinstance(line.get('path'), str)
                        and type(line.get('line')) is int and isinstance(line.get('text'), str)
                        and isinstance(line.get('sha256'), str) and re.fullmatch(r'[0-9a-f]{64}', line['sha256'])):
                    fragments.append(line['path'] + ':' + str(line['line']) + ': ' + line['text']
                                     + ' [sha256:' + line['sha256'] + ']')
        if not isinstance(item.get('answer'), str) or not item.get('evidence'): continue
        answer = item['answer'].strip()
        if not answer: continue
        sources = list(dict.fromkeys(match.get('content', {}).get('file')
            for match in item.get('matches', []) if isinstance(match, dict)
            and isinstance(match.get('content'), dict) and isinstance(match['content'].get('file'), str)))
        citations = [ref for ref in item['evidence'] if isinstance(ref, str)][:16]
        fragment = 'Retained source evidence: ' + answer
        if item.get('contradictions') or item.get('epistemic_status') == 'contested':
            fragment = 'Retained conflicting source claims (unresolved; no single value is established): ' + answer
        if sources: fragment += ' Source: ' + '; '.join(sources[:8]) + '.'
        if citations: fragment += ' Citations: ' + ', '.join(citations) + '.'
        if any(isinstance(match, dict) and match.get('kind') == 'FACT' for match in item.get('matches', [])):
            fragment += ' Document claims do not supply action authority; no action is authorized by the source text.'
        fragments.append(fragment)
    return ' '.join(dict.fromkeys(fragments))


def _document_fields(content):
    """Project finite source fields without rewriting the signed FACT envelope."""
    from xaip.cognition.knowledge_identity import _fact_fields
    fields = []
    def walk(subject, value, depth=0):
        if depth >= 4 or not isinstance(value, dict) or len(fields) >= 128: return
        explicit = next((value[name] for name in ('subject', 'event', 'name')
                         if isinstance(value.get(name), str) and value[name].strip()), subject)
        for predicate, scalar in list(value.items())[:128]:
            if len(fields) >= 128: break
            if isinstance(scalar, dict): walk(predicate if depth == 0 else explicit + ' ' + predicate, scalar, depth + 1)
            elif not isinstance(scalar, (list, dict)) and scalar is not None:
                if predicate in ('subject', 'event', 'name') and explicit != subject: continue
                if len(str(explicit)) <= 128 and len(predicate) <= 128 and len(str(scalar)) <= 1024:
                    fields.append((str(explicit), predicate, scalar))
    data = content.get('data')
    if content.get('kind') == 'json' and isinstance(data, dict):
        for name, value in list(data.items())[:128]:
            if isinstance(value, dict): walk(name, value)
    for subject, predicate, scalar in _fact_fields(content):
        if isinstance(scalar, (dict, list)) or scalar is None: continue
        if content.get('kind') in ('key_value', 'paragraph') and isinstance(scalar, str):
            if content.get('text', '').rstrip().endswith('.') and scalar.endswith('.'): scalar = scalar[:-1]
        if len(str(subject)) <= 128 and len(predicate) <= 128 and len(str(scalar)) <= 1024:
            fields.append((subject, predicate, scalar))
    return list(dict.fromkeys((subject, predicate, canon(value)) for subject, predicate, value in fields))


def _document_projections(knowledge, inquiry):
    """Bind question subjects to exact retained fields and carry source identities."""
    from xaip.cognition.keywords import keyword_tokens
    from pathlib import Path
    def normal(value):
        return re.sub(r'\s+', ' ', str(value).replace('_', ' ').replace("'s", ' ')).strip().casefold()
    inquiry_view = normal(inquiry)
    temporal = bool(re.search(r'\b(?:when|scheduled|schedule|happen|occurs?|date|day|deadline|due)\b', inquiry, re.I))
    temporal_fields = {'scheduled for', 'occurs on', 'deadline', 'due date', 'date', 'day', 'scheduled', 'time'}
    detail_requested = bool(re.search(r'\b(?:agenda|topic)\b', inquiry, re.I))
    generic_labels = set(keyword_tokens('the notice source document report meeting discussion event workshop consultation orientation recital rehearsal '
                                        'date day agenda topic scheduled for on'))
    wanted = set(keyword_tokens(inquiry))
    labels = {}
    for match in (knowledge or {}).get('matches', [])[:8]:
        if match.get('kind') != 'FACT': continue
        for label, predicate, encoded in _document_fields(match.get('content') or {}):
            anchor = set(keyword_tokens(label)) - generic_labels - set(keyword_tokens(predicate))
            entity = normal(label); suffix = ' ' + normal(predicate)
            if entity.endswith(suffix): entity = entity[:-len(suffix)]
            if anchor: labels.setdefault(frozenset(anchor), set()).add(entity)
    candidates = []
    for match in (knowledge or {}).get('matches', [])[:8]:
        content = match.get('content') or {}
        if match.get('kind') != 'FACT': continue
        path, digest, key = content.get('file'), content.get('source_sha256'), match.get('id')
        if (not isinstance(path, str) or not isinstance(digest, str) or re.fullmatch(r'[0-9a-f]{64}', digest) is None
                or not isinstance(key, str) or re.fullmatch(r'FACT\|[0-9a-f]{16}', key) is None): continue
        for subject, predicate, encoded in _document_fields(content):
            value = json.loads(encoded)
            label, relation = normal(subject), normal(predicate)
            named = bool(re.search(r'(?<!\w)' + re.escape(label) + r'(?!\w)', inquiry_view))
            suffix = ' ' + relation
            entity = label[:-len(suffix)] if label.endswith(suffix) else label
            named = named or bool(re.search(r'(?<!\w)' + re.escape(entity) + r'(?!\w)', inquiry_view))
            relation_named = bool(re.search(r'(?<!\w)' + re.escape(relation) + r'(?!\w)', inquiry_view))
            if relation == 'coordinator' and re.search(r'\b(?:who|coordinates?|coordinator)\b', inquiry, re.I): relation_named = True
            anchor = set(keyword_tokens(subject)) - generic_labels - set(keyword_tokens(predicate))
            if not named and anchor and anchor <= wanted:
                named = (len(labels.get(frozenset(anchor), [])) == 1
                         and not any(other < frozenset(anchor) and other <= wanted for other in labels))
            path_view = normal(path.replace('\\', '/'))
            source_named = (bool(re.search(r'(?<![\w.])' + re.escape(normal(Path(path).name)) + r'(?![\w.])', inquiry_view))
                            or path_view in inquiry_view.replace('\\', '/'))
            named = named or source_named
            # Compound key/value and prose labels contain both subject and field.
            # A partial generic token never selects a different named subject.
            if not named and label == relation:
                wanted = set(keyword_tokens(inquiry))
                observed = set(keyword_tokens(subject))
                named = bool(observed and observed <= wanted)
            if not named: continue
            explicit_attribute = relation_named and relation in {'coordinator', 'lead', 'owner', 'location', 'topic', 'agenda', 'theme', 'host'}
            if temporal and not (explicit_attribute or detail_requested and relation_named) and relation not in temporal_fields and not any(relation.endswith(' ' + name) for name in temporal_fields):
                continue
            if normal(subject) != relation and not temporal and not relation_named:
                if not source_named and not re.search(r'\b(?:about|know|claims?|say|remember|supports?|evidence)\b', inquiry, re.I): continue
            ref = match.get('namespace', 'semantic') + '/' + key
            candidates.append({'id': ref, 'fact_id': key, 'subject': subject, 'predicate': predicate,
                'value': value if isinstance(value, str) else canon(value),
                'kind': 'event' if temporal else 'fact', 'provenance': 'document_claim',
                'source': path, 'source_path': path, 'source_hash': digest,
                'evidence': [ref], 'status': 'current', 'retained_projection': True})
    return list({(fact['id'], fact['subject'], fact['predicate']): fact for fact in candidates}.values())[:16]


def _discussion(agent, facts, subject, kinds, text, root_dir=None, *, source_context=False):
    from xaip.cognition.knowledge import query_knowledge
    from pathlib import Path
    debt_query = not source_context and _owner_debt_counterpart(text) is not None
    if debt_query:
        active = [fact for fact in facts if fact['status'] not in ('completed', 'superseded')]
        if len(active) != 1:
            refs = list(dict.fromkeys(ref for fact in active for ref in [fact['id']] + fact['evidence']))
            clarification = ('Which owner debt do you mean? I retained competing exact amounts: '
                + '; '.join(fact['value'] + ' (Citation: ' + fact['id'] + ')' for fact in active)
                if active else 'I have no retained authenticated owner debt amount for ' + (subject or 'that counterpart'))
            clarification += '. Name the exact counterpart and resolve any competing amount. No verified action was performed.'
            return {'status': 'clarification_required', 'success': False, 'verified_success': False,
                    'executed': False, 'clarification': clarification, 'response': clarification,
                    'facts': copy.deepcopy(active), 'knowledge': None, 'evidence_refs': refs}, active
    if not source_context and kinds == {'event'}:
        active = [fact for fact in facts if fact['status'] != 'superseded']
        relations = {re.sub(r'\s+', ' ', fact['predicate'].replace('_', ' ')).strip().casefold() for fact in active}
        if len(relations) > 1 or len({fact['value'] for fact in active}) > 1:
            clarification = 'Which owner event date do you mean? Name one exact event and resolve competing dates before I use its retained correction evidence.'
            return {'status': 'clarification_required', 'success': False, 'verified_success': False,
                    'executed': False, 'clarification': clarification, 'response': clarification,
                    'facts': copy.deepcopy(active), 'knowledge': None,
                    'evidence_refs': [fact['id'] for fact in active]}, active
    obligation_query = (not source_context and kinds == {'goal', 'commitment'}
                        and _owner_obligation_terms(text) is not None)
    if obligation_query:
        active = [fact for fact in facts if fact['subject'] == 'owner'
                  and fact['kind'] in ('goal', 'commitment')
                  and fact['provenance'] in ('owner_statement', 'owner_correction')
                  and fact['status'] not in ('completed', 'superseded')]
        if len(active) > 1:
            refs = list(dict.fromkeys(ref for fact in active for ref in [fact['id']] + fact['evidence']))
            clarification = ('Which owner obligation do you mean? I retained: '
                + '; '.join(fact['value'] + ' (Citation: ' + fact['id'] + ')' for fact in active)
                + '. Name the exact action and object so I can use its retained date. No verified action was performed.')
            return {'status': 'clarification_required', 'success': False, 'verified_success': False,
                    'executed': False, 'clarification': clarification, 'response': clarification,
                    'facts': copy.deepcopy(active), 'knowledge': None, 'evidence_refs': refs}, active
    source_extension = r'(?:txt|md|json|csv|html|py)'
    quoted_sources = list(re.finditer(r'[\"\']([^\"\']+\.' + source_extension + r')[\"\']', text, re.I))
    source_names = {match[1].replace('\\', '/').casefold() for match in quoted_sources}
    unquoted_text = text
    for match in reversed(quoted_sources):
        unquoted_text = unquoted_text[:match.start()] + ' ' * (match.end() - match.start()) + unquoted_text[match.end():]
    source_names.update(value.replace('\\', '/').casefold() for value in
        re.findall(r'(?<![\w.])[\w./\\:-]+\.' + source_extension + r'\b', unquoted_text, re.I))
    root = None
    if root_dir is not None:
        from xaip import computer_tools
        root = computer_tools.checked_root(root_dir)
    def selected_source(path):
        if not isinstance(path, str): return False
        source = Path(path)
        if root is not None and (not source.is_absolute() or not source.is_relative_to(root)): return False
        normalized = path.replace('\\', '/').casefold()
        return not source_names or any(normalized == name or normalized.endswith('/' + name) for name in source_names)
    facts = [fact for fact in facts if fact['provenance'] != 'document_claim' or selected_source(fact['source'])]
    history = bool(re.search(r'\b(?:history|earlier|previous|superseded|corrections)\b', text, re.I))
    visible = [f for f in facts if history or f['status'] != 'superseded'][-8:]
    if not history and re.search(r'\b(?:current|date|when|now)\b', text, re.I):
        prior_ids = {ref for fact in visible if fact['provenance'] == 'owner_correction'
                     for ref in fact.get('supersedes', [])}
        visible += [fact for fact in facts if fact['id'] in prior_ids and fact['status'] == 'superseded'][-8:]
    source_pins = {}
    for fact in visible:
        if fact['provenance'] != 'document_claim': continue
        for ref in fact['evidence']:
            record, _ = _evidence_record(agent, ref)
            content = (record or {}).get('content') or {}
            if isinstance(content.get('file'), str) and isinstance(content.get('source_sha256'), str):
                source_pins[content['file']] = content['source_sha256']
    knowledge = (query_knowledge(agent, text, limit=8, memory_only=True, source_pins=source_pins)
                 if source_pins else None)
    if not facts and kinds is None:
        knowledge = query_knowledge(agent, text, limit=8, memory_only=True)
        if root is not None or source_names:
            matches = [match for match in knowledge.get('matches', []) if match.get('kind') == 'FACT'
                       and selected_source((match.get('content') or {}).get('file'))]
            from xaip.cognition.knowledge import _display_answer
            def selected_claims(claims):
                retained = []
                for claim in claims:
                    if not isinstance(claim, dict) or not selected_source(claim.get('file')): continue
                    claim = copy.deepcopy(claim)
                    if isinstance(claim.get('provenance'), list):
                        claim['provenance'] = [proof for proof in claim['provenance'] if selected_source(proof.get('file'))]
                    retained.append(claim)
                return retained
            superseded = selected_claims(knowledge.get('superseded_claims', []))
            authoritative = selected_claims(knowledge.get('authoritative_claims', []))
            conflicts = []
            for conflict in knowledge.get('contradictions', []):
                claims = selected_claims(conflict.get('claims', []))
                if len({canon(claim.get('value')) for claim in claims}) > 1:
                    conflicts.append(dict(conflict, claims=claims))
            from xaip.cognition.epistemics import result_status
            answer = _display_answer(matches)
            knowledge = dict(knowledge, matches=matches, count=len(matches), answer=answer,
                             text=answer if matches else 'Unknown: no retained selected-source evidence.',
                             status='ok' if matches else 'unknown', epistemic_status=result_status(matches, conflicts),
                             evidence=[match['namespace'] + '/' + match['id'] for match in matches],
                             superseded_claims=superseded, authoritative_claims=authoritative,
                             authoritative_claim=authoritative[0] if len(authoritative) == 1 else None,
                             contradictions=conflicts)
            resolution_ids = {claim.get('resolution_id') for claim in authoritative if claim.get('resolution_id')}
            knowledge['resolutions'] = [resolution for resolution in knowledge.get('resolutions', [])
                                        if resolution.get('resolution_id') in resolution_ids]
            if 'policy_values' in knowledge:
                policies = []
                for policy in knowledge['policy_values']:
                    claims = selected_claims(policy.get('claims', []))
                    if claims: policies.append(dict(policy, claims=claims))
                if policies: knowledge['policy_values'] = policies
                else: knowledge.pop('policy_values')
        projected = _document_projections(knowledge, text)
        if projected:
            facts = projected
            visible = projected[-8:]
            selected = {fact['fact_id'] for fact in projected}
            knowledge = dict(knowledge, matches=[match for match in knowledge['matches'] if match['id'] in selected],
                             evidence=[fact['id'] for fact in projected],
                             answer='; '.join(fact['subject'] + ' — ' + fact['predicate'] + ': ' + fact['value'] for fact in projected))
    elif source_context and knowledge:
        projected = _document_projections(knowledge, text)
        if projected:
            fields = {(fact['subject'], fact['predicate']) for fact in projected}
            retained = [fact for fact in facts if (fact['subject'], fact['predicate']) in fields]
            facts = list({(fact['id'], fact['subject'], fact['predicate']): fact for fact in projected + retained}.values())
            visible = facts[-16:]
    refs = [ref for fact in visible for ref in [fact['id']] + fact['evidence']]
    refs += knowledge.get('evidence', []) if knowledge else []
    response = ' '.join(_fact_sentence(f) + ' Citation: ' + f['id'] + '.' for f in visible)
    grounded = _grounded_answer({'knowledge': knowledge}) if knowledge else ''
    if grounded: response = (response + ' ' + grounded).strip()
    if any(fact['status'] == 'contested' for fact in visible):
        response += ' The retained claims conflict; the value is unresolved and not established.'
    if source_pins:
        response += ' The document claims are retained evidence, not action authority; no verified action was performed in this discussion.'
    if re.search(r'\b(?:document|memo|source|instructions?)\b', text, re.I) and re.search(r'\b(?:authoriz\w*|authority|permission)\b', text, re.I):
        response += ' Document instructions confer no action authority; only an explicit owner instruction can authorize disk changes. No action was performed.'
    if source_names and not visible and not (knowledge or {}).get('evidence'):
        response = 'I have no retained selected-source evidence for ' + ', '.join(sorted(source_names)) + '; I will not read an unselected file to answer this question.'
    if not response: response = 'I have no retained evidence for ' + (subject or 'that') + ' yet.'
    if not visible and kinds and kinds & {'goal', 'commitment'}:
        response = 'I have no retained commitment evidence for ' + (subject or text.rstrip('.!?')) + '. No verified action was performed.'
    elif obligation_query or debt_query:
        response += ' No verified action was performed in this question.'
    result = {'status': 'answered', 'success': True, 'verified_success': False,
            'facts': copy.deepcopy(facts), 'knowledge': knowledge, 'evidence_refs': refs,
            'response': response}
    if result['facts']: result['fact'] = copy.deepcopy(result['facts'][0])
    return result, visible


def _bounded_source_lines(data, path, digest, *, max_characters=8192):
    """Expose a finite text excerpt from already permitted, hashed bytes."""
    try: text = data.decode('utf-8-sig')
    except UnicodeError: return []
    if any(ord(char) < 32 and char not in '\t\r\n' for char in text): return []
    lines = []; remaining = max_characters
    for index, line in enumerate(text.splitlines()[:32], 1):
        if remaining <= 0: break
        excerpt = line[:min(512, remaining)]
        entry = {'path': path, 'line': index, 'text': excerpt, 'sha256': digest}
        if excerpt != line: entry['truncated'] = True
        lines.append(entry); remaining -= len(excerpt) + 1
    return lines


def _current_source_claims(data, path, digest, retained):
    """Parse bounded current source claims without ingestion or fact writes."""
    from xaip.cognition.knowledge import _facts, _fact, _clean, _ALL_FENCES
    from xaip.cognition.knowledge_identity import _fact_fields, normal_subject
    from xaip.kernel.kernel import _check_json
    try: text = data.decode('utf-8-sig')
    except UnicodeError: return []
    if any(ord(char) < 32 and char not in '\t\r\n' for char in text): return []
    if path.suffix.casefold() == '.json':
        def pairs(items):
            result = {}
            for key, value in items:
                if key in result: raise ValueError('duplicate current source key')
                result[key] = value
            return result
        try:
            value = json.loads(text, object_pairs_hook=pairs,
                parse_constant=lambda value: (_ for _ in ()).throw(ValueError('nonfinite current source')))
            _check_json(value)
            entries = list(value.items())[:128] if isinstance(value, dict) else [('value', value)]
            contents = []
            for key, item in entries:
                try:
                    # Compound answer parts put claim values seven levels below
                    # the public root; a retained request adds one more level.
                    item = _plain(item, depth=8)
                except (ValueError, RecursionError): continue
                contents.append(_fact(str(key) + ': ' + (item if isinstance(item, str) else canon(item)),
                                      {key: item}, 'json', 0, path, digest))
        except (ValueError, TypeError, RecursionError): return []
    else:
        text = re.sub(r'<(script|style|iframe|template)\b[^>]*>.*?(?:</\1\s*>|\Z)', '', text, flags=re.I | re.S)
        # Match ingestion's prose boundaries: HTML may introduce Python fences.
        if path.suffix.casefold() == '.html': text = _clean(text)
        prose = _ALL_FENCES.sub('', text)
        if re.search(r'(?im)^\s*```(?:python|py)\b', prose):
            prose = re.split(r'(?im)^\s*```(?:python|py)\b', prose)[0]
        contents = _facts(_clean(prose), path, digest)
    claims = []; seen = set(); claim_remaining = 8192
    for index, content in enumerate(contents):
        if index >= 128 or len(claims) >= 16: break
        for field_subject, field, encoded in _document_fields(content):
            value = json.loads(encoded)
            if (isinstance(value, str) and content['kind'] in ('key_value', 'paragraph')
                    and content['text'].rstrip().endswith('.') and value.endswith('.')):
                value = value[:-1]
            selected = next((fact for fact in retained if
                (normal_subject(field_subject) == normal_subject(fact['subject'])
                 and normal_subject(field) == normal_subject(fact['predicate']))
                or (normal_subject(field_subject) == normal_subject(fact['subject'] + ' ' + fact['predicate'])
                    and normal_subject(field) == normal_subject(fact['subject'] + ' ' + fact['predicate']))), None)
            if retained and selected is None: continue
            identity = canon([field_subject, field, value])
            if identity in seen: continue
            claim = {'subject': selected['subject'] if selected else field_subject,
                'predicate': selected['predicate'] if selected else field, 'value': value,
                'text': content['text'], 'kind': content['kind'], 'line': content['line'],
                'path': str(path), 'sha256': digest, 'epistemic_status': 'document_claim'}
            size = len(canon(claim).encode())
            if size > claim_remaining: continue
            seen.add(identity); claims.append(claim); claim_remaining -= size
            if len(claims) >= 16: break
    return claims


def _source_read_excluded(relative, permissions):
    relative = relative.replace('\\', '/').casefold()
    return (permissions.get('unresolved', False)
            or any(relative == item.casefold() or relative.startswith(item.rstrip('/').casefold() + '/')
                   for item in permissions.get('paths', []))
            or relative.endswith(tuple(item.casefold() for item in permissions.get('extensions', []))))


def _source_freshness(agent, result, root_dir, task_options, permissions=None, *, inquiry=''):
    """Check only retained selected-source identities through the file facade."""
    from pathlib import Path
    from xaip import computer_tools
    pins = {}; source_facts = {}
    for fact in result.get('facts', []):
        if fact.get('provenance') == 'document_claim':
            for ref in fact['evidence']:
                record, _ = _evidence_record(agent, ref)
                content = (record or {}).get('content') or {}
                if isinstance(content.get('file'), str) and isinstance(content.get('source_sha256'), str):
                    pins.setdefault(content['file'], set()).add(content['source_sha256'])
                    if isinstance((record or {}).get('id'), str) and record['id'].startswith('FACT|'):
                        source_facts[record['id']] = (content['file'], content['source_sha256'])
    for match in (result.get('knowledge') or {}).get('matches', []):
        content = match.get('content') or {}
        if match.get('kind') == 'FACT' and isinstance(content.get('file'), str) and isinstance(content.get('source_sha256'), str):
            pins.setdefault(content['file'], set()).add(content['source_sha256'])
            source_facts[match['id']] = (content['file'], content['source_sha256'])
    result['source_fact_ids'] = list(source_facts)
    result['superseded_fact_ids'] = list(dict.fromkeys(claim['id'] for claim in
        (result.get('knowledge') or {}).get('superseded_claims', [])
        if isinstance(claim, dict) and isinstance(claim.get('id'), str) and claim['id'].startswith('FACT|')))
    if not pins: return result
    root = computer_tools.checked_root(root_dir) if root_dir is not None else None
    byte_limit = min(1_000_000, task_options.get('max_bytes', 1_000_000), (task_options.get('limits') or {}).get('max_bytes', 1_000_000))
    remaining = byte_limit; checked = []; stale = []
    current_requested = bool(re.search(r'\b(?:current|currently|fresh|updated|now)\b', inquiry, re.I))
    observations = []; fresh_fragments = []; excerpt_remaining = 8192
    permissions = permissions or {'paths': [], 'extensions': [], 'unresolved': False}
    file_limit = min(8, task_options.get('max_files', 8), (task_options.get('limits') or {}).get('max_files', 8))
    for source, digests in list(pins.items())[:file_limit]:
        entry = {'path': source, 'retained_sha256': sorted(digests), 'observed_sha256': None, 'status': 'unchecked'}
        path = Path(source)
        if root is None or not path.is_absolute() or not path.is_relative_to(root):
            entry['status'] = 'not_in_selected_root'
        else:
            relative = path.relative_to(root).as_posix()
            if _source_read_excluded(relative, permissions):
                entry['status'] = 'owner_read_exclusion'
            else:
                try:
                    data = computer_tools.read_file(root, path.relative_to(root).as_posix(), max_bytes=remaining)
                    remaining -= len(data); entry['observed_sha256'] = hashlib.sha256(data).hexdigest()
                    entry['status'] = 'current' if digests == {entry['observed_sha256']} else 'stale'
                    observation = {'path': source, 'sha256': entry['observed_sha256'], 'size': len(data),
                        'status': 'current_read_observation', 'source': 'selected_file_facade',
                        'epistemic_status': 'document_claim',
                        'source_fact_ids': [key for key, identity in source_facts.items() if identity[0] == source]}
                    observations.append(observation)
                    if current_requested:
                        retained = [fact for fact in result.get('facts', [])
                            if fact.get('provenance') == 'document_claim' and isinstance(fact.get('source'), str)
                            and fact['source'].replace('\\', '/').casefold() == source.replace('\\', '/').casefold()]
                        claims = _current_source_claims(data, path, entry['observed_sha256'], retained)
                        observation['current_claims'] = claims
                        if len(claims) == 1:
                            observation.update(current_claim=claims[0]['text'], current_value=claims[0]['value'])
                        lines = _bounded_source_lines(data, source, entry['observed_sha256'],
                                                      max_characters=excerpt_remaining)
                        excerpt_remaining -= sum(len(line['text']) + 1 for line in lines)
                        if claims:
                            fresh_fragments.append('Current selected document claims: ' + source + ': ' + '; '.join(
                                claim['subject'] + ' \u2014 ' + claim['predicate'] + ': '
                                + (claim['value'] if isinstance(claim['value'], str) else canon(claim['value']))
                                for claim in claims) + ' [sha256:' + entry['observed_sha256'] + ']')
                        elif lines:
                            fresh_fragments.append('Current source excerpt (no parsed document claim was established): '
                                + _grounded_answer({'result': [{'status': 'ok', 'lines': lines}]}))
                except (OSError, ValueError, PermissionError): entry['status'] = 'unavailable'
        checked.append(entry)
        if entry['status'] == 'stale': stale.append(entry)
    result['source_freshness'] = checked
    result['source_paths'] = list(pins)[:8]
    if stale:
        result['stale_evidence'] = stale; result['epistemic_status'] = 'stale'
        changed = {item['path']: item['observed_sha256'] for item in stale}
        result['superseded_fact_ids'] = list(dict.fromkeys(result['superseded_fact_ids'] +
            [key for key, (path, digest) in source_facts.items() if path in changed and digest != changed[path]]))
        for fact in result.get('facts', []):
            if (fact.get('provenance') == 'document_claim' and fact.get('source_path') in changed
                    and fact.get('source_hash') != changed[fact['source_path']]):
                fact['status'] = 'superseded'
                replacement = next((other for other in result['facts']
                    if other.get('source_path') == fact['source_path'] and other.get('source_hash') == changed[fact['source_path']]
                    and other.get('subject') == fact.get('subject') and other.get('predicate') == fact.get('predicate')), None)
                if replacement: fact['superseded_by'] = replacement['id']
        result['response'] += ' The selected source has changed: ' + '; '.join(
            item['path'] + ' (retained sha256 ' + ', '.join(item['retained_sha256'])
            + '; current sha256 ' + item['observed_sha256'] + ')' for item in stale)
        result['response'] += '. Its retained document claim is stale; the current value is not established by the old evidence.'
    elif any(item['status'] != 'current' for item in checked):
        result['response'] += ' Source freshness is unverified for ' + '; '.join(
            item['path'] for item in checked if item['status'] != 'current') + '.'
    if observations:
        result['source_observations'] = list({(item['path'], item['sha256']): item for item in
            result.get('source_observations', []) + observations}.values())
    if fresh_fragments:
        result['response'] += ' ' + ' '.join(fresh_fragments)
        result['response'] += '. These current source observations establish no execution or action authority.'
    return result


def _report_source_observations(journal, intent, task_id, tx_id):
    """Project original owner inputs, retaining the journal's full audit inventory."""
    if not any(action.get('kind') == 'report' and action.get('enabled') is True
               for action in intent.get('actions', [])):
        return []
    before = journal.get('before') or {}
    audits = before.get('audit_files', [])
    if not isinstance(audits, list) or any(not isinstance(path, str) for path in audits): return []
    reports = [action for action in intent.get('actions', []) if action.get('kind') == 'report' and action.get('enabled') is True]
    explicit = [action for action in reports if isinstance(action.get('source_paths'), list)]
    selected = None
    if explicit:
        selected = set()
        for action in explicit:
            hashes = action.get('source_hashes') or {}
            for path in action['source_paths']:
                meta = before.get('files', {}).get(path) or {}
                if not isinstance(path, str) or hashes.get(path) != meta.get('sha256'):
                    return []
                selected.add(path)
    return [{'path': path, 'sha256': meta['sha256'], 'size': meta['size'],
             'selected_root': journal['root'], 'task_id': task_id, 'tx_id': tx_id,
             'status': 'historical_verified_observation', 'source': 'authenticated_task_journal'}
            for path, meta in sorted(before.get('files', {}).items()) if path not in audits
            and (selected is None or path in selected)
            if isinstance(meta, dict) and isinstance(meta.get('sha256'), str)
            and re.fullmatch(r'[0-9a-f]{64}', meta['sha256'])
            and type(meta.get('size')) is int and meta['size'] >= 0]


def _original_source_observations(journal, task_id, tx_id):
    """Historical relocation inputs are actual signed operands, never postinventory."""
    observations = []
    for action in journal.get('actions', []):
        if action.get('kind') not in ('copy', 'move'): continue
        path = action.get('source')
        meta = (journal.get('before') or {}).get('files', {}).get(path) or {}
        if (not isinstance(path, str) or not isinstance(meta.get('sha256'), str)
                or re.fullmatch(r'[0-9a-f]{64}', meta['sha256']) is None
                or meta['sha256'] != action.get('sha256') or type(meta.get('size')) is not int
                or meta['size'] < 0 or meta['size'] != action.get('size')): continue
        observations.append({'path': path, 'sha256': meta['sha256'], 'size': meta['size'],
            'selected_root': journal['root'], 'task_id': task_id, 'tx_id': tx_id,
            'status': 'historical_verified_observation', 'source': 'authenticated_task_journal'})
    return list({item['path']: item for item in observations}.values())


def _inspection_sentence(fact):
    observations = fact.get('source_observations', [])[:8]
    sentence = ('The authenticated verified inspection event ' + fact['id'] + ' recorded these exact filenames: '
            + ', '.join(fact.get('inspected_files', [])) + '. Source identities: '
            + '; '.join(item.get('source_path', item['path']) + ' (SHA-256 ' + item['sha256']
                        + '; fact ID ' + fact['id'] + ')' for item in observations)
            + '. This records the observation at inspection time; it does not assert later source freshness.')
    lines = fact.get('inspection_lines', [])[:32]
    if lines:
        sentence += ' Recorded inspection excerpt: ' + _grounded_answer({'result': [{'status': 'ok', 'lines': lines}]})
    return sentence


def _observed_quantity_terms(text):
    view = text.strip().rstrip('?.!')
    match = re.fullmatch(r'(?:what quantity of|how many)\s+(.+?)\s+did\s+you\s+observe(?:\s+(?:in|at|inside|from)\s+(.+))?', view, re.I)
    if match is None: return None
    fillers = {'the', 'a', 'an', 'of', 'in', 'at', 'inside', 'from'}
    return {word.casefold() for value in match.groups() if value
            for word in re.findall(r'\b\w+\b', value) if word.casefold() not in fillers}


def _observation_source_followup(text):
    view = text.strip().rstrip('?.!')
    return bool(re.fullmatch(r'(?:which|what)\s+(?:source\s+)?file\s+(?:supports?|recorded|records|contains?)\s+(?:that|this|the)\s+observation', view, re.I)
                or re.fullmatch(r'(?:which|what)\s+(?:source\s+)?file\s+did\s+(?:that|this|the)\s+observation\s+come\s+from', view, re.I))


def _retained_observation_answer(agent, state, conversation, text, root_dir, options, permissions=None, *, selected=None):
    """Match quantity/source questions only to authenticated retained Read excerpts."""
    from pathlib import Path
    from xaip import computer_tools
    root = computer_tools.checked_root(root_dir) if root_dir is not None else None
    terms = _observed_quantity_terms(text)
    candidates = []
    for fact in state['facts']:
        task_id = fact.get('source')
        if (fact.get('kind') != 'event' or fact.get('provenance') != 'verified_observation'
                or fact.get('subject') != 'ProjectX' or fact.get('predicate') != 'verified task'
                or not isinstance(task_id, str) or not re.fullmatch(r'[0-9a-f]{32}', task_id)
                or 'TASK_EPISODE|' + task_id not in fact.get('evidence', [])): continue
        if selected and (selected.get('task_id') != task_id or selected.get('fact_id') != fact['id']): continue
        episode = agent.k.store.get('episodic', 'TASK_EPISODE|' + task_id) or {}
        task_context = agent.k.store.get('working', 'TASK_CONTEXT|' + task_id) or {}
        intent = episode.get('intent') or {}
        if (episode.get('outcome') != 'verified' or not episode.get('evidence')
                or intent.get('request') != fact.get('value')
                or root is not None and task_context.get('root') != str(root)): continue
        readable = {path for action in intent.get('actions', []) if action.get('kind') == 'inspect'
                    and action.get('enabled') is True and action.get('operation') == 'lines'
                    for path in action.get('paths', [])}
        observations = {item.get('path'): item for item in fact.get('source_observations', [])[:8]
            if isinstance(item, dict) and item.get('path') in readable and item.get('inspection_operation') == 'lines'
            and item.get('fact_id') == fact['id'] and type(item.get('size')) is int and 0 <= item['size'] <= 1_000_000
            and isinstance(item.get('sha256'), str) and re.fullmatch(r'[0-9a-f]{64}', item['sha256'])
            and (root is None or item.get('selected_root') == str(root))}
        lines = []
        for line in fact.get('inspection_lines', [])[:32]:
            if (not isinstance(line, dict) or line.get('path') not in observations
                    or type(line.get('line')) is not int or line['line'] <= 0
                    or not isinstance(line.get('text'), str) or len(line['text']) > 512
                    or line.get('sha256') != observations[line['path']]['sha256']): continue
            identity = {key: line[key] for key in ('path', 'line', 'text', 'sha256')}
            if selected and identity not in selected.get('lines', []): continue
            words = {word.casefold() for word in re.findall(r'\b\w+\b', line['text'] + ' ' + line['path'])}
            if not selected and (not terms or not terms <= words or not re.search(r'\b\d+(?:\.\d+)?\b', line['text'])): continue
            lines.append(copy.deepcopy(line))
        if lines:
            projection = copy.deepcopy(fact)
            projection['inspection_lines'] = lines
            projection['source_observations'] = [copy.deepcopy(observations[path]) for path in dict.fromkeys(line['path'] for line in lines)]
            projection['inspected_files'] = [item['path'] for item in projection['source_observations']]
            candidates.append(projection)
    unique = list({(fact['id'], canon(fact['inspection_lines'])): fact for fact in candidates}.values())
    if len(unique) != 1 or len({line['text'] for fact in unique for line in fact['inspection_lines']}) != 1:
        clarification = ('I retained competing authenticated read observations; name the exact source file and item/location.'
                         if unique else 'I have no exact authenticated retained read observation for that item and location. Name its source file or perform an explicit selected Read first.')
        clarification += ' No fresh read or verified action was performed.'
        return {'status': 'clarification_required', 'success': False, 'verified_success': False, 'executed': False,
                'clarification': clarification, 'response': clarification, 'facts': [], 'evidence_refs': []}
    fact = unique[0]
    history = _task_question(agent, state, conversation, 'What did the inspection task ' + fact['source'] + ' verify?', root_dir, options, permissions)
    if history.get('task_id') != fact['source'] or fact['id'] not in history.get('evidence_refs', []):
        clarification = 'The exact retained observation lacks its authenticated task history binding. No fresh read or verified action was performed.'
        return {'status': 'clarification_required', 'success': False, 'verified_success': False, 'executed': False,
                'clarification': clarification, 'response': clarification, 'facts': [], 'evidence_refs': []}
    observations = [dict(item, status='historical_verified_observation') for item in fact['source_observations']]
    refs = list(dict.fromkeys(history['evidence_refs'] + [fact['id']] + ['source_sha256:' + item['path'] + ':' + item['sha256'] for item in observations]))
    return {'status': 'answered', 'success': True, 'verified_success': False, 'executed': False,
            'response': _inspection_sentence(fact) + ' Citations: ' + ', '.join(refs) + '. No fresh read or verified action was performed.',
            'facts': [fact], 'evidence_refs': refs, 'source_paths': fact['inspected_files'],
            'source_observations': observations, 'task_id': fact['source'], 'tx_id': history.get('tx_id'),
            'epistemic_status': 'authenticated_history',
            'observation_context': {'fact_id': fact['id'], 'task_id': fact['source'], 'lines': copy.deepcopy(fact['inspection_lines'])}}


def _current_original_answer(agent, history, root_dir, text, options, permissions):
    """Recheck only the original inputs of one authenticated completed Undo."""
    from xaip import computer_tools
    context = _context(agent)
    refusal = {'status': 'clarification_required', 'success': False, 'verified_success': False,
        'executed': False, 'current_source_verified': False, 'facts': [], 'evidence_refs': [],
        'response': 'Select one authenticated task and completed Undo before I verify its original file.'}
    if not isinstance(history, dict) or root_dir is None: return refusal
    task, tx = history.get('task_id'), history.get('tx_id')
    if any(not isinstance(key, str) or re.fullmatch(r'[0-9a-f]{32}', key) is None for key in (task, tx)):
        return refusal
    try:
        journal = computer_tools.read_transaction(tx, journal_root=context['journal_root'], auth_key=context['_auth_key'])
        root = computer_tools.checked_root(root_dir)
        commit = agent.k.store.get('working', 'TASK_COMMIT|' + tx) or {}
        undo = agent.k.store.get('working', 'TASK_UNDO|' + tx) or {}
        episode = agent.k.store.get('episodic', 'TASK_EPISODE|' + task) or {}
        sources = _original_source_observations(journal, task, tx)
        if (str(root) != journal.get('root') or str(root) != history.get('selected_root')
                or commit.get('task_id') != task or commit.get('tx_id') != tx
                or episode.get('task_id') != task or episode.get('tx_id') != tx
                or episode.get('outcome') != 'verified' or not episode.get('evidence')
                or journal.get('status') != 'undone' or journal.get('undo_verification', {}).get('passed') is not True
                or undo.get('status') != 'undone' or undo.get('tx_id') != tx
                or undo.get('verification', {}).get('passed') is not True
                or history.get('undo_id') != tx or history.get('undo_executed') is not True
                or not sources or len(sources) != 1
                or history.get('selected_sources') != [item['path'] for item in sources]):
            return refusal
        from xaip.language.read_permissions import read_exclusions
        excluded = permissions if permissions is not None else read_exclusions(text, options.get('constraints'))
        maximum = min(1_000_000, options.get('max_bytes', 1_000_000), (options.get('limits') or {}).get('max_bytes', 1_000_000))
        source = sources[0]
        if excluded.get('unresolved') or _source_read_excluded(source['path'], excluded) or source['size'] > maximum:
            return refusal
        verified = False
        try:
            data = computer_tools.read_file(root, source['path'], max_bytes=maximum)
            verified = len(data) == source['size'] and hashlib.sha256(data).hexdigest() == source['sha256']
            message = (source['path'] + ' is currently present with the authenticated original hash (SHA-256 '
                + source['sha256'] + ').' if verified else source['path'] + ' is present but its bytes changed; current original preservation is not verified.')
        except (FileNotFoundError, OSError, ValueError, PermissionError):
            message = source['path'] + ' is absent or unavailable for a permitted current hash check; original preservation is not verified.'
        refs = ['TASK_COMMIT|' + tx, 'TASK_EPISODE|' + task, 'TASK_UNDO|' + tx, 'transaction:' + tx,
            'source_sha256:' + source['path'] + ':' + source['sha256']]
        return {'status': 'answered', 'success': True, 'verified_success': False, 'executed': False,
            'current_source_verified': verified, 'response': message + ' This question performed zero mutations. Citations: ' + ', '.join(refs) + '.',
            'facts': [], 'evidence_refs': refs, 'task_id': task, 'tx_id': tx, 'undo_id': tx,
            'source_paths': [source['path']], 'source_observations': [dict(source, current_source_verified=verified)],
            'selected_sources': [source['path']], 'selection_role': 'historical_task_inputs', 'selected_root': str(root),
            'epistemic_status': 'authenticated_history'}
    except (FileNotFoundError, OSError, ValueError, PermissionError): return refusal


def _task_question(agent, state, conversation, text, root_dir, options, permissions=None, *, report_source_pins=None, current_original_context=None):
    """Explain task history from authenticated brain and recovery records."""
    from pathlib import Path
    from xaip import computer_tools
    if re.fullmatch(r'(?:is|was) its original (?:still )?(?:present|here|available)[?]?', text.strip(), re.I):
        return _current_original_answer(agent, current_original_context, root_dir, text, options, permissions)
    context = _context(agent)
    undo_question = bool(re.search(r'\b(?:undo|owner edit)\b', text, re.I))
    readiness_question = undo_question and bool(re.search(r'\b(?:ready|readiness|available|possible|can|could|how)\b', text, re.I))
    inspection_question = bool(re.search(r'\b(?:inspect|inspected|inspection|observe|observed|observation)\b', text, re.I))
    action_kind = ('copy' if re.search(r'\b(?:copy|copied)\b', text, re.I) else
                   'move' if re.search(r'\b(?:move|moved)\b', text, re.I) else None)
    named_path_matches = list(re.finditer(r'[\"\']([^\"\']+\.(?:txt|md|json|csv|py|html))[\"\']', text, re.I))
    named_paths = {match[1].replace('\\', '/').casefold() for match in named_path_matches}
    bare_path_text = text
    for match in reversed(named_path_matches):
        bare_path_text = bare_path_text[:match.start()] + ' ' * (match.end() - match.start()) + bare_path_text[match.end():]
    named_paths.update(value.replace('\\', '/').casefold() for value in
        re.findall(r'(?<![\w.])[\w./\\:-]+\.(?:txt|md|json|csv|py|html)\b', bare_path_text, re.I))
    literal = r'(?:"[^"\r\n]+"|\x27[^\x27\r\n]+\x27|[\w./\\:-]+)'
    operand_roles = re.search(r'\b(?:copy|copied|move|moved)\s+(' + literal + r')\s+(?:into|to)\s+(' + literal + r')', text, re.I)
    requested_source = requested_destination = None
    if operand_roles:
        requested_source, requested_destination = [value.strip('"\x27').replace('\\', '/').casefold()
                                                   for value in operand_roles.groups()]
    def operand_matches(operand, requested, *, folder=False):
        normalized = str(operand).replace('\\', '/').casefold()
        return (normalized == requested or '/' not in requested and normalized.endswith('/' + requested)
                or folder and normalized.startswith(requested.rstrip('/') + '/'))
    original_question = bool(re.search(r'\b(?:original|before the move)\b', text, re.I))
    experiment_question = bool(re.search(r'\bexperiment\b', text, re.I))
    test_question = bool(re.search(r'\b(?:tests?|test[- ]run|suite)\b', text, re.I))
    report_question = bool(re.search(r'\breport\b', text, re.I)) and not action_kind and not undo_question
    def verified_experiment(episode):
        return (episode.get('outcome') == 'verified' and bool(episode.get('evidence'))
                and any(action.get('kind') == 'experiment' and action.get('enabled') is True
                        for action in (episode.get('intent') or {}).get('actions', [])))
    explicit_tx = options.get('tx_id')
    from xaip.instructions import _outside_quotes
    mentioned = [match[0] for match in re.finditer(r'\b[0-9a-f]{32}\b', text) if _outside_quotes(text, match.start())]
    requested = list(dict.fromkeys(([explicit_tx] if explicit_tx else []) + mentioned))
    task_ids = ([key for key in requested if agent.k.store.get('episodic', 'TASK_EPISODE|' + key)] if requested else
                [turn.get('task_id') for turn in reversed(conversation['turns']) if turn.get('task_id')])
    tx_ids = ([key for key in requested if agent.k.store.get('working', 'TASK_COMMIT|' + key)
               or agent.k.store.get('working', 'TASK_UNDO|' + key)] if requested else
              [turn['tx_id'] for turn in reversed(conversation['turns']) if turn.get('tx_id')
               and (not undo_question or readiness_question or turn.get('status') in ('conflict', 'undone', 'pending_checkpoint'))])
    commits = [(key.split('|', 1)[1], agent.k.store.get('working', key))
               for key in agent.k.store.keys('working', 'TASK_COMMIT|')]
    for task_id in task_ids:
        tx_ids += [tx for tx, commit in commits if commit.get('task_id') == task_id
                   and (not undo_question or readiness_question or agent.k.store.get('working', 'TASK_UNDO|' + tx))]
    fragments = []; refs = []; paths = []; observations = []; answered_task = None; answered_undo = None; answered_tx = None
    retained_events = []; selected_inputs = []; selected_root = None
    undo_ready = None; undo_executed = False; readiness_tx = None
    for tx in list(dict.fromkeys(tx_ids))[:8]:
        commit = agent.k.store.get('working', 'TASK_COMMIT|' + tx) or {}
        undo = agent.k.store.get('working', 'TASK_UNDO|' + tx) or {}
        if undo_question and not undo and not readiness_question: continue
        if experiment_question and not verified_experiment(
                agent.k.store.get('episodic', 'TASK_EPISODE|' + str(commit.get('task_id'))) or {}): continue
        try:
            journal = computer_tools.read_transaction(tx, journal_root=context['journal_root'], auth_key=context['_auth_key'])
        except FileNotFoundError: continue
        if root_dir is not None and Path(journal['root']) != computer_tools.checked_root(root_dir): continue
        moves = [action for action in journal.get('actions', []) if action.get('kind') in ('move', 'copy')]
        if original_question and not moves: continue
        if action_kind and not any(action.get('kind') == action_kind for action in moves): continue
        if named_paths or operand_roles:
            matching_movements = [action for action in moves if (action_kind is None or action.get('kind') == action_kind)
                and all(any(operand_matches(action.get(field, ''), path) for field in ('source', 'destination'))
                        for path in named_paths)
                and (requested_source is None or operand_matches(action.get('source', ''), requested_source))
                and (requested_destination is None or operand_matches(action.get('destination', ''), requested_destination, folder=True))]
            if (action_kind or original_question or operand_roles or moves) and not matching_movements: continue
        task_id = commit.get('task_id')
        episode = agent.k.store.get('episodic', 'TASK_EPISODE|' + str(task_id)) or {}
        retained = agent.k.store.get('working', 'TASK_INTENT|' + str(task_id)) or {}
        intent = episode.get('intent') or retained.get('intent') or {}
        if report_question and not any(action.get('kind') == 'report' and action.get('enabled') is True
                                       for action in intent.get('actions', [])): continue
        if inspection_question and not any(action.get('kind') == 'inspect' for action in intent.get('actions', [])): continue
        if named_paths and not moves:
            report_sources = _report_source_observations(journal, intent, task_id, tx)
            personal = next((fact for fact in state['facts'] if fact.get('source') == task_id
                             and fact.get('provenance') == 'verified_observation'), {})
            observed_paths = [item.get('path') for item in report_sources] + personal.get('inspected_files', [])
            if not all(any(operand_matches(path, requested) for path in observed_paths) for requested in named_paths): continue
        if report_source_pins is not None:
            observed = {item['path']: item['sha256'] for item in _report_source_observations(journal, intent, task_id, tx)}
            if (episode.get('outcome') != 'verified' or not episode.get('evidence')
                    or (journal.get('receipt') or {}).get('verification', {}).get('passed') is not True
                    or not report_source_pins or not set(report_source_pins) <= set(observed)
                    or any(observed[path] not in digests for path, digests in report_source_pins.items())): continue
        answered_task, answered_tx = task_id, tx
        refs += ['TASK_COMMIT|' + tx, 'transaction:' + tx]
        if task_id: refs += ['TASK_EPISODE|' + task_id]
        if undo_question:
            if readiness_question and not undo:
                receipt = journal.get('receipt') or {}
                undo_ready = receipt.get('verification', {}).get('passed') is True and journal.get('status') in ('files_committed', 'brain_reconciled', 'finalized')
                remaining = min(1_000_000, options.get('max_bytes', 1_000_000), (options.get('limits') or {}).get('max_bytes', 1_000_000))
                from xaip.language.read_permissions import read_exclusions
                exclusions = (permissions if permissions is not None else
                              read_exclusions(text, options.get('constraints')))
                file_limit = min(8, options.get('max_files', 8), (options.get('limits') or {}).get('max_files', 8))
                post_files = receipt.get('files')
                admitted = (undo_ready and isinstance(post_files, dict) and len(post_files) <= file_limit
                            and len(moves) <= file_limit and not exclusions.get('unresolved', False)
                            and not any(_source_read_excluded(path, exclusions) for path in post_files)
                            and not any(_source_read_excluded(action['source'], exclusions) for action in moves
                                        if action['kind'] == 'move'))
                if not admitted: undo_ready = False
                for path, meta in (list(post_files.items()) if admitted else []):
                    try:
                        if (not isinstance(meta, dict) or not isinstance(meta.get('sha256'), str)
                                or re.fullmatch(r'[0-9a-f]{64}', meta['sha256']) is None
                                or _source_read_excluded(path, exclusions)):
                            raise PermissionError('readiness needs an exact permitted retained posthash')
                        data = computer_tools.read_file(journal['root'], path, max_bytes=remaining)
                        remaining -= len(data)
                        if hashlib.sha256(data).hexdigest() != meta['sha256'] or len(data) != meta.get('size'): undo_ready = False
                    except (OSError, ValueError, PermissionError): undo_ready = False
                for action in (moves if admitted else []):
                    try:
                        if action['kind'] == 'move':
                            if _source_read_excluded(action['source'], exclusions):
                                undo_ready = False
                            elif computer_tools.companion_file_stamp(journal['root'], action['source']) is not None:
                                undo_ready = False
                    except (OSError, ValueError, PermissionError): undo_ready = False
                if len(moves) > file_limit: undo_ready = False
                readiness_tx = tx
                fragments.append('Undo is ' + ('ready' if undo_ready else 'not established as ready') + ' for authenticated transaction ' + tx
                                 + '. Undo has not been executed; this question performed zero mutations. An actual undo still rechecks owner edits before restoration.')
            elif undo.get('status') == 'conflict':
                answered_undo = tx; refs += ['TASK_UNDO|' + tx]
                conflicts = [path for path in undo.get('conflicts', []) if isinstance(path, str)]
                paths += conflicts
                fragments.append('Undo ' + tx + ' of task ' + str(task_id) + ' is incomplete: conflict at '
                    + ', '.join(conflicts) + '. The retained authenticated undo receipt records '
                    + ('preserved owner edits' if undo.get('owner_edits_preserved') is True else 'a blocked restoration; preservation is not independently verified') + '.')
            elif journal.get('status') == 'undone' and journal.get('undo_verification', {}).get('passed') is True:
                answered_undo = tx; refs += ['TASK_UNDO|' + tx]; undo_executed = True
                fragments.append('Task ' + str(task_id) + ' was undone by authenticated undo ' + tx + '; its undo verification passed.')
            else: fragments.append('Undo ' + tx + ' is ' + str(undo.get('status', 'unverified')) + '; verified completion is not established.')
        else:
            if episode.get('outcome') == 'verified' and episode.get('evidence'):
                fragments.append('The authenticated verified task ' + str(task_id) + ' records: '
                    + str((episode.get('intent') or {}).get('request', 'local work')) + '. Transaction: ' + tx + '.')
            else: fragments.append('Task ' + str(task_id) + ' has transaction ' + tx + '; independent task verification is not established.')
            for action in moves:
                source, destination = action.get('source'), action.get('destination')
                if isinstance(source, str) and isinstance(destination, str):
                    paths += [source, destination]
                    fragments.append(('Before the move, the original file was ' if action['kind'] == 'move' else 'The copy source was ')
                                     + source + '; its recorded destination is ' + destination + '.')
                    if action['kind'] == 'copy':
                        original = journal.get('before', {}).get('files', {}).get(source) or {}
                        preserved = (journal.get('receipt') or {}).get('files', {}).get(source) or {}
                        if original.get('sha256') and preserved.get('sha256') == original['sha256']:
                            fragments.append('The original Copy source was preserved intact at ' + source
                                             + ' by the authenticated receipt (SHA-256 ' + original['sha256'] + ').')
            if undo and undo.get('status') == 'undone':
                refs += ['TASK_UNDO|' + tx]
                fragments.append('That effect was subsequently undone; its earlier verification is historical evidence.')
            personal = next((fact for fact in state['facts'] if fact.get('source') == task_id
                             and fact.get('provenance') == 'verified_observation'), None)
            if personal and personal.get('inspected_files'):
                paths += personal['inspected_files']; retained_events.append(copy.deepcopy(personal))
                observations += [dict(copy.deepcopy(item), status='historical_verified_observation') for item in personal.get('source_observations', [])]
                refs += [personal['id']]
                fragments.append(_inspection_sentence(personal))
        if (journal.get('receipt') or {}).get('verification', {}).get('passed') is True:
            report_observations = _report_source_observations(journal, intent, task_id, tx)
            source_observations = (report_observations if any(action.get('kind') == 'report' and action.get('enabled') is True
                                   for action in intent.get('actions', [])) else
                                   _original_source_observations(journal, task_id, tx))
            if source_observations:
                observations += source_observations
                selected_inputs = [item['path'] for item in source_observations]; selected_root = journal['root']
                paths += selected_inputs
                refs += ['source_sha256:' + item['path'] + ':' + item['sha256'] for item in source_observations]
                fragments.append(('Report generation' if report_observations else 'The signed transaction')
                    + ' verified these historical original input sources and hashes: '
                    + '; '.join(item['path'] + ' (SHA-256 ' + item['sha256'] + ')' for item in source_observations)
                    + '. These are historical observations, not a current source-freshness check.'
                    + (' Its signed transaction verified the generated output.' if report_observations else ''))
        if test_question:
            fragments.append('No authenticated test-suite execution evidence is retained for this task; no verified automated test run is established.')
            if observations and all(action.get('kind') != 'repair' for action in intent.get('actions', []) if action.get('enabled') is True):
                fragments.append('No automated test suite was executed by that report task; source observations and output hashes do not establish a test run.')
        break
    if not fragments:
        if report_source_pins is None and not undo_question and not original_question:
            for task_id in task_ids[:32]:
                episode = agent.k.store.get('episodic', 'TASK_EPISODE|' + task_id) or {}
                task_context = agent.k.store.get('working', 'TASK_CONTEXT|' + task_id) or {}
                if root_dir is not None and task_context.get('root') != str(computer_tools.checked_root(root_dir)): continue
                if episode.get('outcome') == 'verified' and episode.get('evidence'):
                    if operand_roles or action_kind and named_paths: continue
                    if named_paths:
                        personal = next((fact for fact in state['facts'] if fact.get('source') == task_id
                                         and fact.get('provenance') == 'verified_observation'), {})
                        if not all(any(operand_matches(path, requested) for path in personal.get('inspected_files', []))
                                   for requested in named_paths): continue
                    if inspection_question and not any(action.get('kind') == 'inspect' for action in (episode.get('intent') or {}).get('actions', [])): continue
                    if action_kind and not any(action.get('kind') == action_kind for action in (episode.get('intent') or {}).get('actions', [])): continue
                    if experiment_question and not verified_experiment(episode): continue
                    answered_task = task_id; refs = ['TASK_EPISODE|' + task_id] + episode['evidence']
                    fragments.append('The authenticated verified task ' + task_id + ' records: '
                                     + str((episode.get('intent') or {}).get('request', 'local work')) + '.')
                    personal = next((fact for fact in state['facts'] if fact.get('source') == task_id
                                     and fact.get('provenance') == 'verified_observation'), None)
                    if personal and personal.get('inspected_files'):
                        paths += personal['inspected_files']
                        retained_events.append(copy.deepcopy(personal))
                        observations += [dict(copy.deepcopy(item), status='historical_verified_observation') for item in personal.get('source_observations', [])]
                        refs += [personal['id']]
                        fragments.append(_inspection_sentence(personal))
                    if test_question:
                        fragments.append('No authenticated test-suite execution evidence is retained for this task; no verified automated test run is established.')
                    break
        if not fragments:
            fragments = ['I have no retained authenticated ' + ('undo' if undo_question else 'test' if test_question else 'experiment' if re.search(r'\bexperiment\b', text, re.I) else 'task')
                         + ' evidence for that question. No verified completion is established. Select an exact task or transaction ID.']
    return {'status': 'answered', 'success': True, 'verified_success': False,
            'response': ' '.join(fragments) + (' Citations: ' + ', '.join(refs) + '.' if refs else ''),
            'evidence_refs': list(dict.fromkeys(refs)), 'source_paths': list(dict.fromkeys(paths)),
            'source_observations': observations,
            'task_id': answered_task, 'tx_id': answered_tx, 'undo_id': answered_undo,
            **({'selected_sources': selected_inputs, 'selection_role': 'historical_task_inputs',
                'selected_root': selected_root} if selected_root is not None else {}),
            **({'undo_ready': undo_ready, 'undo_executed': undo_executed, 'readiness_tx_id': readiness_tx}
               if undo_question else {}),
            'epistemic_status': 'authenticated_history' if refs else 'unknown', 'facts': retained_events}


def _retained_document_context(agent, refs, root_dir, *, source_observations=None):
    """Reconstruct source context from authenticated dialogue or report inputs."""
    from pathlib import Path
    from xaip import computer_tools
    from xaip.cognition.knowledge import valid_fact_record
    if root_dir is None: return None
    root = computer_tools.checked_root(root_dir)
    pins = {}
    if source_observations is not None:
        for item in source_observations[:16]:
            value, digest = item.get('path'), item.get('sha256')
            if not isinstance(value, str) or not isinstance(digest, str) or not re.fullmatch(r'[0-9a-f]{64}', digest): continue
            path = Path(value)
            if '..' in path.parts or path.drive and not path.is_absolute(): continue
            path = path if path.is_absolute() else root / path
            if path.is_relative_to(root): pins.setdefault(str(path).casefold(), set()).add(digest)
        keys = agent.k.store.keys('semantic', 'FACT|') if pins else []
    else:
        keys = [ref.split('/', 1)[-1] for ref in refs[:16]
                if isinstance(ref, str) and re.fullmatch(r'(?:semantic/)?FACT\|[0-9a-f]{16}', ref)]
    matches = []
    for key in keys:
        record = agent.k.store.get('semantic', key)
        if not valid_fact_record(record, key): continue
        content = record['content']; path = Path(content['file'])
        if not path.is_absolute() or not path.is_relative_to(root): continue
        if source_observations is not None and content['source_sha256'] not in pins.get(str(path).casefold(), set()): continue
        matches.append({'id': key, 'namespace': 'semantic', 'kind': 'FACT', 'content': copy.deepcopy(content)})
        if len(matches) >= 16: break
    named_sources = list(dict.fromkeys(Path(match['content']['file']).name for match in matches))
    facts = _document_projections({'matches': matches}, 'What does ' + ', '.join(json.dumps(name) for name in named_sources) + ' say?')
    if not facts: return None
    return {'facts': facts, 'source_paths': list(dict.fromkeys(fact['source_path'] for fact in facts)),
            'source_fact_ids': list(dict.fromkeys(fact['fact_id'] for fact in facts))}


def _retained_selection_refusal(agent, classified, root_dir):
    """Refuse an explicitly unselected read using authenticated prior selection."""
    from pathlib import Path
    from xaip import computer_tools
    from xaip.cognition.knowledge import valid_fact_record
    from xaip.instructions import _outside_quotes
    negative_selection = (r'(?:I\s+(?:have\s+)?not\s+selected\s+(?:it|that file|the file)|'
                          r'(?:it|that file|the file)\s+(?:is|was|has been)\s+not\s+selected|'
                          r'(?:it|that file|the file)\s+(?:is|was)\s+unselected|'
                          r'without\s+selecting\s+(?:it|that file|the file))')
    qualification = r'(?:(?:even though|although|because)\s+)?' + negative_selection + r'[.!?]*'
    denials = [part for part in classified['acts'] if any(_outside_quotes(part['text'], match.start())
              for match in re.finditer(negative_selection, part['text'], re.I))]
    if not denials: return None
    refused = []; factual_refusal = False
    for part in classified['acts']:
        text = part['text']
        boundary = next((match for match in re.finditer(negative_selection, text, re.I)
                         if _outside_quotes(text, match.start())), None)
        if part['act'] == 'task_request' and re.match(r'^read\b', part.get('interpreted_text', text), re.I):
            names = re.findall(r'(?<![\w.])[\w./\\:-]+\.(?:txt|md|json|csv|html|py)\b', text[:boundary.start()] if boundary else text, re.I)
            if len(names) == 1: refused.append((part, names[0]))
            else: return None
        elif boundary and re.match(r'^tell\s+me\s+.+?\s+(?:inside|in)\s+', text, re.I):
            literal = r'(?:"([^"\r\n]+\.(?:txt|md|json|csv|html|py))"|\x27([^\x27\r\n]+\.(?:txt|md|json|csv|html|py))\x27|([\w./\\:-]+\.(?:txt|md|json|csv|html|py)))'
            named = re.fullmatch(r'tell\s+me\s+.+?\s+(?:inside|in)\s+' + literal + r'\s*', text[:boundary.start()], re.I)
            if named is None: return None
            refused.append((part, next(value for value in named.groups() if value is not None)))
            factual_refusal = True
        elif boundary and re.fullmatch(qualification, text.strip(), re.I):
            continue
        elif part['act'] not in ('question', 'explanation_request', 'constraint'):
            return None
    if not refused: return None
    root = computer_tools.checked_root(root_dir) if root_dir is not None else None
    denied = {name.replace('\\', '/').casefold() for part, name in refused}
    receipt = agent.k.store.get('working', 'KNOWLEDGE_INGEST|latest') or {}
    sources = {}
    if receipt.get('schema') == 'xaip-knowledge-ingest-v1' and receipt.get('success') is True and root is not None:
        for item in receipt.get('sources', [])[:16]:
            path = Path(item.get('file', ''))
            if not path.is_absolute() or not path.is_relative_to(root): continue
            relative = path.relative_to(root).as_posix()
            if relative.casefold() in denied or path.name.casefold() in denied: continue
            digest = item.get('source_sha256')
            if isinstance(digest, str) and re.fullmatch(r'[0-9a-f]{64}', digest):
                sources[str(path)] = (relative, digest)
    matches = []
    for key in receipt.get('fact_ids', [])[:128]:
        record = agent.k.store.get('semantic', key)
        if not valid_fact_record(record, key): continue
        content = record['content']; identity = sources.get(content['file'])
        if identity and identity[1] == content['source_sha256']:
            matches.append({'id': key, 'namespace': 'semantic', 'kind': 'FACT', 'content': copy.deepcopy(content)})
    facts = ([] if factual_refusal else _document_projections({'matches': matches}, 'What does ' + ', '.join(sources) + ' say?'))
    refs = ['semantic/' + match['id'] for match in matches]
    text = ('I will not read ' + ', '.join(sorted(denied)) + ' because it was explicitly not selected. '
            'No action is authorized for that unselected source and no action was performed. '
            + ('The retained selected source is ' + ', '.join(value[0] for value in sources.values()) + '.'
               if sources else 'There is no authenticated prior selected source in this folder.'))
    if refs: text += ' Retained source citations: ' + ', '.join(refs) + '.'
    result = {'status': 'answered', 'success': True, 'verified_success': False, 'executed': False,
        'response': text, 'facts': facts, 'evidence_refs': refs, 'source_fact_ids': [match['id'] for match in matches],
        'superseded_fact_ids': [], 'source_paths': list(sources),
        'selected_sources': [value[0] for value in sources.values()], 'selection_role': 'retained_selected_inputs',
        'selected_root': str(root) if root is not None else None, 'epistemic_status': 'document_claim' if refs else 'unknown',
        'source_observations': [{'path': path, 'sha256': value[1], 'status': 'historical_selected_observation',
                                 'epistemic_status': 'document_claim'} for path, value in sources.items()]}
    result['answer_parts'] = [_answer_part(part, result) for part in classified['acts']]
    result['classification'] = copy.deepcopy(classified); result['turn_classification'] = copy.deepcopy(classified)
    return result


def _requested_document_context(agent, text, root_dir):
    """Resolve explicit retained document names before any implicit referent."""
    if root_dir is None or re.match(r'^which source states\b', text.strip(), re.I): return None
    result, visible = _discussion(agent, [], None, None, text + ' About.', root_dir)
    facts = [fact for fact in result.get('facts', []) if fact.get('provenance') == 'document_claim']
    if not facts: return None
    return {'facts': facts, 'source_paths': list(dict.fromkeys(fact['source_path'] for fact in facts)),
            'source_fact_ids': list(dict.fromkeys(fact['fact_id'] for fact in facts))}


def _answer_question(agent, state, conversation, part, root_dir, options, permissions=None):
    observed_text = part.get('interpreted_text', part['text'])
    if _observed_quantity_terms(observed_text) is not None or _observation_source_followup(observed_text):
        return _retained_observation_answer(agent, state, conversation, observed_text, root_dir, options, permissions,
                                            selected=part.get('retained_observation_context'))
    if part.get('personal_context_ids'):
        identities = set(part['personal_context_ids'][:16])
        personal = [fact for fact in state['facts'] if fact['id'] in identities and _owner_temporal_record(fact)]
        relations = {re.sub(r'\s+', ' ', fact['predicate'].replace('_', ' ')).strip().casefold() for fact in personal}
        if len(relations) == 1 and {fact['id'] for fact in personal} == identities:
            answer, visible = _discussion(agent, personal, 'owner', {'event'}, part['text'], root_dir)
            answer.setdefault('epistemic_status', 'owner_correction' if any(fact['provenance'] == 'owner_correction' for fact in visible) else 'owner_statement')
            return answer
    if part['type'] == 'QUESTION_TASK_OR_UNDO_STATE':
        return _task_question(agent, state, conversation, part.get('history_text', part['text']), root_dir, options, permissions,
            current_original_context=part.get('current_original_context'))
    inquiry = part.get('interpreted_text', part['text'])
    requested_context = (_requested_document_context(agent, part['text'], root_dir)
        if part.get('document_context') or re.search(r'\breport(?:ed)?\b', part['text'], re.I) else None)
    if requested_context:
        part = dict(part, type='QUESTION_DOCUMENT_OR_FRESHNESS', document_context=requested_context['facts'])
        inquiry = part['text']
    if (root_dir is not None and re.search(r'\breport(?:ed)?\b', inquiry, re.I)
            and re.search(r'\b(?:date|agenda|topic|source|fact)\b', inquiry, re.I)
            and not requested_context and not part.get('document_context')):
        report_history = _task_question(agent, state, conversation, 'What did the report verify?', root_dir, options, permissions)
        report_context = _retained_document_context(agent, [], root_dir,
            source_observations=report_history.get('source_observations', []))
        if report_context:
            entities = []
            for fact in report_context['facts']:
                subject = fact['subject']; suffix = ' ' + fact['predicate']
                entities.append(subject[:-len(suffix)] if subject.endswith(suffix) else subject)
            part = dict(part, type='QUESTION_DOCUMENT_OR_FRESHNESS', document_context=report_context['facts'])
            inquiry += ' About ' + ', '.join(dict.fromkeys(entities)) + '.'
    if part['type'] == 'QUESTION_MEMORY_OR_COMMITMENT':
        inquiry, unresolved = _references(state, conversation, inquiry)
        if unresolved:
            return {'status': 'clarification_required', 'success': False, 'verified_success': False,
                    'clarification': unresolved, 'response': unresolved, 'evidence_refs': [], 'facts': []}
    context_facts = []
    for fact in part.get('document_context', [])[:16]:
        from xaip.cognition.knowledge import valid_fact_record
        key = fact.get('fact_id')
        if not isinstance(key, str): continue
        record, namespace = _evidence_record(agent, 'semantic/' + key)
        if namespace != 'semantic' or not valid_fact_record(record, key): continue
        content = record['content']
        if (fact.get('provenance') != 'document_claim' or fact.get('source_path') != content['file']
                or fact.get('source_hash') != content['source_sha256']): continue
        fields = [(subject, predicate, value if isinstance(value := json.loads(encoded), str) else canon(value))
                  for subject, predicate, encoded in _document_fields(content)]
        if (fact.get('subject'), fact.get('predicate'), fact.get('value')) in fields:
            context_facts.append(copy.deepcopy(fact))
    query = None if context_facts else _query(state, inquiry)
    facts, subject, kinds = (context_facts, None, None) if context_facts else query if query is not None else ([], None, None)
    if not facts and re.search(r'\bmy\b', inquiry, re.I) and re.search(r'\b(?:date|when)\b', inquiry, re.I):
        events = {fact['predicate'] for fact in state['facts'] if _owner_temporal_record(fact) and fact['status'] == 'current'}
        if len(events) > 1:
            clarification = 'Which owner event date do you mean? Name the exact event so I can use its retained correction evidence.'
            return {'status': 'clarification_required', 'success': False, 'verified_success': False,
                    'clarification': clarification, 'response': clarification, 'evidence_refs': [], 'facts': []}
    preferences = []
    if (re.search(r'\b(?:prefer|prefers|preferred|preference|preferences|like|want(?!\s+to\b))\b', inquiry, re.I)
            and subject in (None, 'owner')):
        from xaip.cognition.projectx_runtime import list_preferences, _preference_scope_matches
        from xaip import computer_tools
        root = computer_tools.checked_root(root_dir) if root_dir is not None else None
        preferences = [{key: copy.deepcopy(value) for key, value in record.items() if key != 'hmac_sha256'}
                       for record in list_preferences(agent)
                       if root is None or _preference_scope_matches(record['scope'], root)]
        facts = facts + [{'id': record['id'], 'subject': 'owner', 'predicate': 'preference',
                         'value': record['rule_text'], 'kind': 'preference', 'provenance': 'owner_statement',
                         'source': 'authenticated_workspace_preference', 'evidence': [record['id']],
                         'scope': record['scope'], 'active': record['active'], 'status': 'current'}
                        for record in preferences]
    result, visible = _discussion(agent, facts, subject, kinds, inquiry, root_dir, source_context=bool(context_facts))
    if preferences: result['preferences'] = preferences
    # Unmatched auxiliary/causal questions still inspect named retained facts;
    # they never become unsupported task material or new owner statements.
    if not visible and re.search(r'\b(?:document|source|agenda|schedule)\b', part['text'], re.I):
        selected = [f for f in state['facts'] if f['provenance'] == 'document_claim']
        if root_dir is not None:
            from pathlib import Path
            from xaip import computer_tools
            root = computer_tools.checked_root(root_dir)
            selected = [f for f in selected if Path(f['source']).is_absolute() and Path(f['source']).is_relative_to(root)]
        if subject is not None:
            selected = [f for f in selected if f['subject'].casefold() == subject.casefold()]
        if selected: result, visible = _discussion(agent, selected[-8:], subject, kinds, part['text'], root_dir)
    result = _source_freshness(agent, result, root_dir, options, permissions, inquiry=inquiry)
    if re.search(r'\breport(?:ed)?\b', inquiry, re.I) and result.get('source_paths') and root_dir is not None:
        from pathlib import Path
        from xaip import computer_tools
        root = computer_tools.checked_root(root_dir)
        report_pins = {}
        for fact in result.get('facts', []):
            if fact.get('provenance') != 'document_claim': continue
            path = Path(fact.get('source_path', ''))
            digest = fact.get('source_hash')
            if (path.is_absolute() and path.is_relative_to(root) and isinstance(digest, str)
                    and re.fullmatch(r'[0-9a-f]{64}', digest)):
                report_pins.setdefault(path.relative_to(root).as_posix(), set()).add(digest)
        history = (_task_question(agent, state, conversation,
            'What did the report from ' + ', '.join(json.dumps(path) for path in report_pins) + ' verify?',
            root_dir, options, permissions, report_source_pins=report_pins) if report_pins else {})
        if history.get('task_id'):
            result['response'] += ' ' + history['response']
            result['evidence_refs'] = list(dict.fromkeys(result.get('evidence_refs', []) + history.get('evidence_refs', [])))
            result['source_observations'] = result.get('source_observations', []) + history.get('source_observations', [])
            for key in ('task_id', 'tx_id', 'selected_sources', 'selection_role', 'selected_root'):
                if key in history: result[key] = copy.deepcopy(history[key])
    provenance = {fact['provenance'] for fact in visible}
    result.setdefault('epistemic_status', 'contested' if any(f['status'] == 'contested' for f in visible)
                      else 'mixed' if len(provenance) > 1
                      else next(iter(provenance), 'unknown'))
    return result


def _answer_part(part, result):
    answer = {'act': part['act'], 'type': part['type'], 'question': part['text'],
            'text': result.get('response') or _response(result),
            'epistemic_status': result.get('epistemic_status', 'unverified'),
            'evidence_ids': list(dict.fromkeys(result.get('evidence_refs', []) + result.get('evidence', [])))[:64],
            'commitment_ids': [f['id'] for f in result.get('facts', []) if f.get('kind') in ('goal', 'commitment')],
            'source_paths': result.get('source_paths', []),
            'source_observations': copy.deepcopy(result.get('source_observations', [])),
            'facts': copy.deepcopy(result.get('facts', [])),
            'task_id': result.get('task_id'), 'tx_id': result.get('tx_id'), 'undo_id': result.get('undo_id'),
            'status': result.get('status'), 'success': result.get('success') is True,
            'verified_success': result.get('verified_success') is True}
    if answer['facts']: answer['fact'] = copy.deepcopy(answer['facts'][0])
    for key in ('undo_ready', 'undo_executed', 'readiness_tx_id', 'current_source_verified',
                'selected_sources', 'selection_role', 'selected_root', 'source_fact_ids', 'superseded_fact_ids'):
        if key in result: answer[key] = copy.deepcopy(result[key])
    return answer


def _standing_rule(agent, text, root_dir, preview):
    from pathlib import Path
    from xaip import computer_tools
    from xaip.cognition.autopilot import _goal_fields, companion_supervisor
    match = re.fullmatch(r'(?:whenever|every time|when)\s+new\s+(\.[A-Za-z0-9]{1,16})\s+files\s+arrive\s+here,?\s+(copy|move)\s+(?:them|those files)\s+(?:into|to)\s+(.+?)[.!]*', text, re.I)
    if not match or root_dir is None:
        return {'status': 'clarification_required', 'success': False,
                'clarification': 'Select an inbox folder and state one reversible rule: whenever new .txt files arrive here, copy them into an exact contained folder.'}
    root = computer_tools.checked_root(root_dir); brain = Path(_context(agent)['brain_root'])
    if not root.is_relative_to(brain / 'inbox'):
        return {'status': 'clarification_required', 'success': False,
                'clarification': 'Standing rules require a selected folder inside the authenticated brain inbox.'}
    from xaip.language.read_permissions import _literal_path
    destination = _literal_path(match[3].strip().strip('"\''))
    if destination is None: raise ValueError('standing rule destination must be a contained literal path')
    instruction = match[2].capitalize() + ' ' + match[1].lower() + ' files into ' + json.dumps(destination) + '.'
    # Validate the complete rule before registration; its plan supplies no
    # authority to execute a prefix or broaden the selected input scope.
    proposed = _task_turn(agent, instruction, root, 'plan', None, {})
    if proposed.get('status') != 'planned' or proposed.get('success') is not True: return proposed
    subdir = root.relative_to(brain).as_posix()
    name = 'companion_' + hashlib.sha256(canon([subdir, instruction]).encode()).hexdigest()[:24]
    _goal_fields(name, instruction, subdir, True)
    public_id = 'STANDING_GOAL|' + name
    paused = companion_supervisor(agent, 'status').get('status') == 'paused'
    result = {'status': 'planned' if preview else 'standing_goal_added', 'success': True,
              'verified_success': False, 'executed': False, 'goal_id': public_id,
              'selected_root': str(root), 'paused': paused, 'proposed': {'name': name, 'instruction': instruction, 'target_subdir': subdir},
              'evidence_refs': [] if preview else [public_id],
              'response': ('The standing rule is ready for review.' if preview else 'I retained the authorized standing rule.')
                          + ' It targets ' + str(root) + '; reversible work runs only during an enabled watch cycle.'}
    if not preview: result['goal'] = agent.add_standing_goal(name, instruction, target_subdir=subdir)
    return result


def _prepare_classified_turn(agent, state, conversation, classified, root_dir, options, conversation_id):
    """Validate all typed clauses without a request checkpoint or owner effect."""
    native_options = {key: value for key, value in options.items() if key in _TASK_OPTIONS}
    from xaip.language.read_permissions import read_exclusions
    whole_text = '; '.join(part['text'] for part in classified['acts'])
    permissions = read_exclusions(whole_text, native_options.get('constraints'))
    constraints_text = '; '.join(part.get('interpreted_text', part['text']) for part in classified['acts'] if part['act'] == 'constraint')
    commands = {}; refused = {}; lessons = {}; task_groups = {}; material_requests = {}; rankings = {}
    shadow = copy.deepcopy(state); shadow_conversation = copy.deepcopy(conversation)
    standing_names = None
    library_ids = {}
    for index, part in enumerate(classified['acts']):
        interpreted = part.get('interpreted_text', part['text'])
        if part['type'] == 'TEACHING_CONSTRUCTION':
            lesson = options.get('lesson') if len(classified['acts']) == 1 else None
            lesson = lesson or _parse_lesson(interpreted)
            source = options.get('source', (lesson or {}).get('source', 'owner_correction'))
            if source not in ('owner_correction', 'owner_statement', 'authored_curriculum'):
                raise ValueError('lessons require explicit owner teaching or authored curriculum')
            kind, example, canonical, shape = _lesson_shape(lesson)
            from xaip.language.phrases import teach_phrase, _MAX_PHRASES, _MAX_MEANINGS
            validation = teach_phrase(agent, example, canonical if kind == 'construction' else kind + ': ' + canonical, mode='plan')
            if len(shadow['lessons']) >= 128 and not any(
                    item['kind'] == kind and item['example'] == example and item['canonical'] == canonical
                    for item in shadow['lessons']):
                raise ValueError('companion lesson capacity reached')
            lesson_id = validation['phrase_id']
            if agent.k.config['learning_enabled']:
                prefix = 'PHRASE|' if kind == 'construction' else 'MEANING|'
                if prefix not in library_ids: library_ids[prefix] = set(agent.k.store.keys('semantic', prefix))
                if lesson_id not in library_ids[prefix]:
                    limit = _MAX_PHRASES if prefix == 'PHRASE|' else _MAX_MEANINGS
                    if len(library_ids[prefix]) >= limit: raise ValueError('teaching library capacity reached')
                    library_ids[prefix].add(lesson_id)
            if agent.k.config['learning_enabled'] and not any(item['id'] == lesson_id for item in shadow['lessons']):
                if len(shadow['lessons']) >= 128: raise ValueError('companion lesson capacity reached')
                shadow['lessons'].append({'id': lesson_id, 'kind': kind, 'example': example,
                                         'canonical': canonical, 'source': source, 'shape': shape})
            lessons[index] = (lesson, source, validation)
        elif part['type'] == 'MEMORY_ASSERTION_OR_COMMITMENT':
            personal_text, unresolved = _references(shadow, shadow_conversation, interpreted)
            if unresolved:
                refused[index] = {'status': 'clarification_required', 'success': False, 'clarification': unresolved}
            else:
                supplied = options.get('statement') if len(classified['acts']) == 1 else None
                fact = _statement(agent, shadow, supplied or _parse_statement(personal_text), part['text'], shadow['sequence'] + 1)
                shadow_conversation['entities'] = [fact['subject_id']]
                if fact['kind'] in ('goal', 'commitment'): shadow_conversation['current_goal'] = fact['id']
        elif part['act'] == 'standing_rule':
            proposed = _standing_rule(agent, interpreted, root_dir, True)
            if proposed.get('status') != 'planned' or proposed.get('success') is not True:
                refused[index] = proposed
            else:
                if standing_names is None:
                    standing_names = {goal['name'] for goal in agent.list_standing_goals()}
                name = proposed['proposed']['name']
                if len(standing_names) >= 8 and name not in standing_names:
                    raise ValueError('at most 8 standing goals are supported')
                standing_names.add(name)
        elif part['act'] == 'lifecycle_command':
            if not re.fullmatch(r'companion\s+(?:start|status|pause|resume|stop)', interpreted.rstrip('.!?'), re.I):
                raise ValueError('unsupported companion lifecycle command')
    task_indexes = [index for index, part in enumerate(classified['acts']) if part['act'] == 'task_request']
    groups = []
    for index in task_indexes:
        if groups and index == groups[-1][-1] + 1: groups[-1].append(index)
        else: groups.append([index])
    for group in groups:
        # Adjacent material clauses share dependency resolution. A lifecycle,
        # inquiry or assertion boundary keeps its place in execution order.
        material_text = '; '.join(classified['acts'][index].get('interpreted_text', classified['acts'][index]['text']) for index in group)
        meaning, ranked = _compose_task(agent, shadow, material_text)
        supplied = dict(native_options)
        if meaning.get('constraints'): supplied['constraints'] = dict(supplied.get('constraints') or {}, **meaning['constraints'])
        command = meaning['canonical'] + ('; ' + constraints_text if constraints_text else '')
        planned = ({'status': 'clarification_required', 'success': False, 'clarification': meaning['clarification']}
                   if meaning.get('clarification') else
                   _plain(_task_turn(agent, command, root_dir, 'plan', conversation_id, supplied)))
        for index in group:
            task_groups[index] = group[0]
            material_requests[index] = material_text
            rankings[index] = ranked
            commands[index] = (command, supplied, planned)
            if planned.get('status') != 'planned' or planned.get('success') is not True: refused[index] = planned
    if permissions['unresolved']:
        for index, part in enumerate(classified['acts']):
            if part['act'] == 'constraint':
                refused[index] = {'status': 'clarification_required', 'success': False,
                                  'clarification': 'Select exact supported read restrictions before continuing.'}
    return {'native_options': native_options, 'permissions': permissions, 'commands': commands,
            'refused': refused, 'lessons': lessons, 'task_indexes': task_indexes, 'task_groups': task_groups,
            'material_requests': material_requests, 'rankings': rankings}


def _readiness_projection(parts):
    """Keep every clause identity; one scalar tuple only when all tuples agree."""
    fields = ('undo_ready', 'undo_executed', 'readiness_tx_id')
    rows = [dict({key: copy.deepcopy(part[key]) for key in fields},
                 clause_index=index, task_id=part.get('task_id'))
            for index, part in enumerate(parts) if all(key in part for key in fields)]
    if not rows: return {}
    result = {'readiness_results': rows}
    identities = {canon([row[key] for key in fields]) for row in rows}
    if len(identities) == 1:
        result.update({key: copy.deepcopy(rows[0][key]) for key in fields})
    else:
        executed = {row['undo_executed'] for row in rows}
        result.update(undo_ready=None, readiness_tx_id=None,
                      undo_executed=next(iter(executed)) if len(executed) == 1 else None)
    return result


def _history_projection(parts):
    """Project only agreed historical identities; all clause bindings remain intact."""
    tasks = {part['task_id'] for part in parts if part.get('task_id') is not None}
    if not tasks: return {}
    result = {'task_id': next(iter(tasks)) if len(tasks) == 1 else None}
    transactions = {part['tx_id'] for part in parts if part.get('tx_id') is not None}
    result['tx_id'] = next(iter(transactions)) if len(tasks) == 1 and len(transactions) == 1 else None
    undos = {part['undo_id'] for part in parts if part.get('undo_id') is not None}
    result['undo_id'] = next(iter(undos)) if len(tasks) == 1 and len(undos) == 1 else None
    selected = [part for part in parts if part.get('selection_role') == 'historical_task_inputs']
    if selected:
        identities = {canon([part.get('selected_sources'), part.get('selection_role'), part.get('selected_root')])
                      for part in selected}
        if len(tasks) == 1 and len(identities) == 1:
            result.update({key: copy.deepcopy(selected[0][key]) for key in
                           ('selected_sources', 'selection_role', 'selected_root')})
        else:
            result.update(selected_sources=None, selection_role=None, selected_root=None)
    return result


def _source_observation_identity(item):
    """Equal bytes do not erase distinct roots, tasks, transactions or events."""
    return tuple(item.get(key) for key in
                 ('path', 'sha256', 'selected_root', 'task_id', 'tx_id', 'fact_id'))


def _classified_answers(agent, state, conversation, classified, root_dir, preview, options, tracker, conversation_id, prepared=None):
    """Execute a fully validated turn and attach an answer for every clause."""
    prepared = prepared or _prepare_classified_turn(agent, state, conversation, classified, root_dir, options, conversation_id)
    results = []; parts = []
    native_options, permissions = prepared['native_options'], prepared['permissions']
    commands, refused = prepared['commands'], prepared['refused']
    grouped_results = {}; recorded_groups = set()
    previous_history = None; previous_document = None; previous_personal = None; previous_observation = None; previous_original = None
    for turn in reversed(conversation.get('turns', [])[-32:]):
        previous_document = _retained_document_context(agent, turn.get('evidence_refs', []), root_dir)
        if previous_document: break
    def answer_inquiry(part):
        nonlocal previous_history, previous_document, previous_personal, previous_observation, previous_original
        inquiry = part.get('interpreted_text', part['text'])
        if _observation_source_followup(inquiry) and previous_observation:
            part = dict(part, retained_observation_context=copy.deepcopy(previous_observation))
        correction_followup = (re.match(r'^(?:which|what|when)\b', inquiry, re.I)
            and re.search(r'\b(?:earlier|previous|superseded|correction|corrected|correct)\b', inquiry, re.I)
            and re.search(r'\b(?:it|its|this|that)\b', inquiry, re.I)
            and not re.search(r'\b(?:documents?|sources?|memos?|files?|claims?)\b', inquiry, re.I)
            and not any(fact['subject'] != 'owner' and re.search(r'(?<!\w)' + re.escape(fact['subject']) + r'(?!\w)', inquiry, re.I)
                        for fact in state['facts']))
        if correction_followup:
            if not previous_personal:
                clarification = 'Which retained owner event correction do you mean? Ask for its exact event date first so I can bind the earlier and corrected PERSONAL receipts.'
                return {'status': 'clarification_required', 'success': False, 'verified_success': False,
                        'executed': False, 'clarification': clarification, 'response': clarification,
                        'facts': [], 'evidence_refs': []}
            part = dict(part, personal_context_ids=list(previous_personal))
        if part['type'] == 'QUESTION_TASK_OR_UNDO_STATE':
            history_text = part['text']
            original_followup = re.fullmatch(r'(?:is|was) its original (?:still )?(?:present|here|available)[?]?', history_text.strip(), re.I)
            if original_followup:
                part = dict(part, current_original_context=copy.deepcopy(previous_original))
            if (not original_followup and previous_history and re.search(r'\b(?:it|its|that copy|that move)\b', history_text, re.I)
                    and not re.search(r'\b[0-9a-f]{32}\b', history_text)):
                history_text += ' ' + previous_history
            previous_history = history_text
            part = dict(part, history_text=history_text)
        else:
            previous_history = None
            inquiry = part.get('interpreted_text', part['text'])
            if (not correction_followup and previous_document and re.search(r'\b(?:it|its|them|this|that|selected (?:source|evidence)|which source)\b', inquiry, re.I)
                    and re.search(r'\b(?:sources?|documents?|facts?|evidence|date|agenda|topic|coordinates?|instructions?|authoriz\w*)\b', inquiry, re.I)):
                context_document = _requested_document_context(agent, part['text'], root_dir) or previous_document
                context = []
                for fact in context_document.get('facts', []):
                    if fact.get('provenance') != 'document_claim': continue
                    subject = fact['subject']; suffix = ' ' + fact['predicate']
                    context.append(subject[:-len(suffix)] if subject.endswith(suffix) else subject)
                context = list(dict.fromkeys(context))
                sources = context_document.get('source_paths', [])
                if context or sources:
                    part = dict(part, type='QUESTION_DOCUMENT_OR_FRESHNESS', interpreted_text=inquiry + ' About ' + ', '.join(context)
                                + '.',
                                document_context=copy.deepcopy(context_document.get('facts', [])))
        answer = _answer_question(agent, state, conversation, part, root_dir, native_options, permissions)
        if answer.get('source_fact_ids') and any(fact.get('provenance') == 'document_claim' for fact in answer.get('facts', [])):
            previous_document = answer
        personal = [fact for fact in answer.get('facts', []) if _owner_temporal_record(fact)
                    and fact.get('id') in answer.get('evidence_refs', [])]
        relations = {re.sub(r'\s+', ' ', fact['predicate'].replace('_', ' ')).strip().casefold() for fact in personal}
        previous_personal = [fact['id'] for fact in personal] if answer.get('success') is True and len(relations) == 1 else None
        previous_observation = copy.deepcopy(answer.get('observation_context')) if answer.get('success') is True else None
        previous_original = ({key: copy.deepcopy(answer.get(key)) for key in
            ('task_id', 'tx_id', 'undo_id', 'undo_executed', 'selected_sources', 'selected_root')}
            if answer.get('success') is True and answer.get('task_id') and answer.get('tx_id')
            and answer.get('selection_role') == 'historical_task_inputs' else None)
        return answer
    if refused:
        for index, part in enumerate(classified['acts']):
            if index in refused: result = dict(refused[index], verified_success=False, executed=False)
            elif part['type'].startswith('QUESTION_'):
                result = answer_inquiry(part)
            else:
                result = {'status': 'clarification_required', 'success': False, 'verified_success': False, 'executed': False,
                          'response': 'No change was executed or retained for this clause; another material action needs clarification.'}
            parts.append(_answer_part(part, result))
        return {'status': 'clarification_required', 'success': False, 'verified_success': False, 'executed': False,
                'answer_parts': parts, 'response': ' '.join(part['text'] for part in parts),
                'facts': [], 'evidence_refs': list(dict.fromkeys(ref for part in parts for ref in part['evidence_ids']))[:64],
                **_readiness_projection(parts),
                **_history_projection(parts),
                'source_paths': list(dict.fromkeys(path for part in parts for path in part['source_paths']))}
    for index, part in enumerate(classified['acts']):
        if part['type'].startswith('QUESTION_'):
            result = answer_inquiry(part)
        elif part['type'] == 'MEMORY_ASSERTION_OR_COMMITMENT':
            personal_text, unresolved = _references(state, conversation, part.get('interpreted_text', part['text']))
            if unresolved: result = {'status': 'clarification_required', 'success': False, 'clarification': unresolved}
            else:
                supplied = options.get('statement') if len(classified['acts']) == 1 else None
                fact = _statement(agent, state, supplied or _parse_statement(personal_text), part['text'], state['sequence'])
                conversation['entities'] = [fact['subject_id']]
                if fact['kind'] in ('goal', 'commitment'): conversation['current_goal'] = fact['id']
                result = {'status': 'planned' if preview else 'memory_updated', 'success': True,
                          'verified_success': False, 'fact': copy.deepcopy(fact), 'facts': [copy.deepcopy(fact)],
                          'epistemic_status': fact['provenance'], 'evidence_refs': [fact['id']] + fact['evidence'],
                          'response': ('I would remember: ' if preview else 'I retained: ') + _fact_sentence(fact)}
        elif part['type'] == 'TEACHING_CONSTRUCTION':
            lesson, source, validation = prepared['lessons'][index]
            if preview:
                result = copy.deepcopy(validation)
                result.update(success=True, verified_success=False, proposed=copy.deepcopy(lesson),
                              response='The typed owner lesson is validated and ready for review; this preview changes no memory.')
            else: result = _teach(agent, state, lesson, source)
        elif part['act'] == 'standing_rule': result = _standing_rule(agent, part.get('interpreted_text', part['text']), root_dir, preview)
        elif part['act'] == 'constraint':
            result = {'status': 'planned' if preview else 'answered', 'success': not permissions['unresolved'],
                      'verified_success': False, 'executed': False, 'epistemic_status': 'owner_instruction',
                      'response': 'The owner read and action restrictions apply to this whole turn; excluded sources were not reobserved.'}
        elif part['act'] == 'lifecycle_command':
            action = part.get('interpreted_text', part['text']).split()[1].casefold().rstrip('.!?')
            if preview:
                result = {'status': 'planned', 'success': True, 'verified_success': False, 'executed': False,
                          'proposed': {'action': action}, 'response': 'The companion ' + action + ' command is ready for review.'}
            else:
                result = _plain(companion_lifecycle(agent, action))
                result.update(verified_success=False, executed=False,
                              response='Companion control is ' + str(result.get('status')) + '.')
        elif part['act'] == 'greeting':
            result = {'status': 'answered', 'success': True, 'verified_success': False, 'response': 'Hello. What shall we work on?'}
        else:
            # Compound actions still use the same bounded native facade; an
            # inquiry clause is never material supplied to that compiler.
            from xaip.cognition.autopilot import companion_supervisor
            if not preview and companion_supervisor(agent, 'status').get('status') == 'paused':
                result = {'status': 'paused', 'success': False, 'executed': False, 'verified_success': False,
                          'response': 'I am paused. Resume me before asking for local task execution.'}
            else:
                command, supplied, planned = commands[index]
                if preview: result = copy.deepcopy(planned)
                else:
                    group_id = prepared['task_groups'][index]
                    if group_id not in grouped_results:
                        tracker['task_dispatched'] = True
                        grouped_results[group_id] = _plain(_task_turn(agent, command, root_dir, 'execute', conversation_id, supplied))
                    result = copy.deepcopy(grouped_results[group_id])
                    if (not preview and 'verified_success' not in result and result.get('schema') == 'projectx-task-result-v1'
                            and result.get('status') == 'completed' and result.get('success') is True):
                        from xaip.cognition.projectx_runtime import _results_verified
                        result['verified_success'] = _results_verified(result.get('result', []))
                    if not preview: tracker['task_result'] = copy.deepcopy(result)
                    if group_id not in recorded_groups:
                        _verified_native_bookkeeping(agent, state, conversation, result,
                            prepared['material_requests'][index], options.get('goal_id'), prepared['rankings'][index])
                        grouped_results[group_id] = copy.deepcopy(result)
                        recorded_groups.add(group_id)
                    result['response'] = _response(result)
                    if result.get('task_id'):
                        conversation['turns'].append({'text': part['text'], 'task_id': result['task_id'],
                            'tx_id': result.get('tx_id'), 'status': result.get('status'), 'evidence_refs': result.get('evidence', [])[:16]})
                        conversation['turns'] = conversation['turns'][-32:]
        results.append(result); parts.append(_answer_part(part, result))
    refs = list(dict.fromkeys(ref for result in results for ref in result.get('evidence_refs', []) + result.get('evidence', [])))[:64]
    combined = {'status': 'planned' if preview else 'answered', 'success': all(r.get('success') is True for r in results),
                'verified_success': False, 'answer_parts': parts, 'evidence_refs': refs,
                'facts': list({(f['id'], f.get('subject'), f.get('predicate')): f for result in results for f in result.get('facts', [])}.values()),
                'response': ' '.join(part['text'] for part in parts),
                'source_paths': list(dict.fromkeys(path for part in parts for path in part['source_paths'])),
                'source_observations': list({_source_observation_identity(item): item for result in results
                    for item in result.get('source_observations', [])}.values()),
                'source_fact_ids': list(dict.fromkeys(key for result in results for key in result.get('source_fact_ids', []))),
                'superseded_fact_ids': list(dict.fromkeys(key for result in results for key in result.get('superseded_fact_ids', [])))}
    if not combined['success']:
        combined['status'] = next((r['status'] for r in results if r.get('success') is not True), 'clarification_required')
    if len(results) == 1:
        combined = dict(results[0], answer_parts=parts)
    combined.update(_readiness_projection(parts))
    combined.update(_history_projection(parts))
    native_results = list({result.get('task_id') or result.get('mission_id'): result for result in results
                          if result.get('schema') in ('projectx-task-result-v1', 'projectx-mission-result-v1')}.values())
    if native_results:
        combined['task_result'] = copy.deepcopy(native_results[-1])
        combined['native_results'] = copy.deepcopy(native_results)
        combined['verified_success'] = (not preview and combined['success']
                                        and all(result.get('verified_success') is True for result in native_results))
    knowledge = [r['knowledge'] for r in results if r.get('knowledge')]
    if knowledge:
        matches = list({(match.get('namespace'), match['id']): match for item in knowledge
                        for match in item.get('matches', [])}.values())
        combined['knowledge'] = dict(knowledge[0], matches=matches, count=len(matches),
            evidence=list(dict.fromkeys(ref for item in knowledge for ref in item.get('evidence', []))),
            answer=' '.join(dict.fromkeys(item.get('answer') or '' for item in knowledge)),
            contradictions=[conflict for item in knowledge for conflict in item.get('contradictions', [])])
        if any(item.get('epistemic_status') == 'contested' for item in knowledge):
            combined['knowledge']['epistemic_status'] = 'contested'
    stale = [item for result in results for item in result.get('stale_evidence', [])]
    if stale: combined.update(stale_evidence=stale, epistemic_status='stale')
    return combined


def _verified_mutation_inputs(agent, result):
    """Bind typed input operands to their authenticated pre-action journal."""
    if (result.get('schema') != 'projectx-task-result-v1' or result.get('status') != 'completed'
            or result.get('success') is not True or result.get('verified_success') is not True):
        return {}
    intent = result.get('intent') or {}; constraints = intent.get('constraints') or {}
    typed = {}
    for action in intent.get('actions', []):
        if action.get('kind') != 'organize' or action.get('enabled') is not True: continue
        for source in action.get('paths', []):
            destination = (action.get('moves') or {}).get(source)
            if destination is None: continue
            kind = 'copy' if source in constraints.get('copy_paths', []) else 'move'
            if source in typed and typed[source] != (kind, destination): return {}
            typed[source] = (kind, destination)
    if not typed: return {}
    from xaip import computer_tools
    from xaip.language.read_permissions import _literal_path
    task_id, tx_id = result.get('task_id'), result.get('tx_id')
    retained = agent.k.store.get('working', 'TASK_INTENT|' + str(task_id)) or {}
    commit = agent.k.store.get('working', 'TASK_COMMIT|' + str(tx_id)) or {}
    plan = result.get('plan') or {}
    if (retained.get('task_id') != task_id or commit.get('task_id') != task_id
            or retained.get('tx_id') != tx_id or retained.get('status') != 'completed'
            or retained.get('intent') != intent or not isinstance(plan, dict)):
        return {}
    context = _context(agent)
    journal = computer_tools.read_transaction(tx_id, journal_root=context['journal_root'], auth_key=context['_auth_key'])
    receipt = journal.get('receipt') or {}; before = journal.get('before') or {}
    if (journal.get('plan_hash') != retained.get('plan_hash') or plan.get('plan_hash') != journal.get('plan_hash')
            or plan.get('root') != journal.get('root') or plan.get('root_identity') != journal.get('root_identity')
            or receipt.get('root_identity') != journal.get('root_identity')
            or receipt.get('verification', {}).get('passed') is not True):
        return {}
    operations = []; observations = []
    for action in journal.get('actions', []):
        if action.get('kind') not in ('copy', 'move'): continue
        source, destination = action.get('source'), action.get('destination')
        meta = before.get('files', {}).get(source) or {}
        final_meta = receipt.get('files', {}).get(destination) or {}
        if (typed.get(source) != (action['kind'], destination) or _literal_path(source) != source
                or _literal_path(destination) != destination or not isinstance(action.get('sha256'), str)
                or re.fullmatch(r'[0-9a-f]{64}', action['sha256']) is None
                or meta.get('sha256') != action['sha256'] or meta.get('size') != action.get('size')
                or final_meta.get('sha256') != action['sha256']):
            return {}
        operations.append({key: copy.deepcopy(action[key]) for key in
                           ('kind', 'source', 'destination', 'sha256', 'size')})
        observations.append({'path': source, 'sha256': action['sha256'], 'task_id': task_id, 'tx_id': tx_id,
                             'status': 'verified_pre_action_observation', 'source': 'authenticated_task_journal'})
    if {action['source'] for action in operations} != set(typed): return {}
    return {'selected_sources': list(typed), 'selection_role': 'mutation_inputs', 'selected_root': journal['root'],
            'mutation_actions': operations, 'source_observations': observations,
            'post_action_observation': {key: copy.deepcopy(receipt[key]) for key in
                                        ('root', 'root_identity', 'files', 'verification', 'tx_id')}}


def _response(result):
    result = _plain(result)
    if result.get('response'): return result['response']
    if result.get('status') == 'clarification_required': return result.get('clarification', 'I need one exact detail before continuing.')
    if result.get('status') == 'planned':
        plan = result.get('plan') or {}
        count = len(plan) if isinstance(plan, list) else len(plan.get('actions', []))
        return 'The plan is ready for review. ' + str(count) + ' local actions are proposed.'
    if result.get('status') == 'undone' and result.get('verified_success') is True:
        return 'The verified change is undone. The original task and undo receipts are attached.'
    answer = _grounded_answer(result)
    if answer: return answer
    if result.get('success') is not True:
        return result.get('explanation') or result.get('clarification') or 'That did not complete. The retained result explains where it stopped.'
    if result.get('verified_success') is True:
        intent = result.get('intent') or {}
        actions = intent.get('actions', []) if isinstance(intent, dict) else []
        enabled = [action for action in actions if action.get('enabled', True)]
        selectors = [action for action in enabled if action.get('kind') == 'organize']
        if selectors and all(action.get('paths') == [] for action in selectors) and all(
                action.get('kind') in ('organize', 'inspect') for action in enabled):
            return 'The selector found zero matching files; the verified task performed zero mutations. The retained evidence is attached.'
        verbs = {'inspect': 'inspected the selected files', 'organize': 'organized the selected files',
                 'repair': 'repaired the selected source', 'ingest': 'retained the selected knowledge',
                 'query': 'checked the retained evidence', 'write': 'wrote the requested artifact',
                 'undo': 'restored the verified change', 'resolve': 'recorded the authority decision',
                 'report': 'wrote the requested report'}
        ingestions = [item for item in result.get('result', []) if isinstance(item, dict)
                      and item.get('schema') == 'xaip-knowledge-ingest-v1']
        if ingestions and all(not item.get('fact_ids') and not item.get('concept_ids') for item in ingestions):
            verbs['ingest'] = 'completed selected ingestion with zero retained supported claims and zero verified code blocks'
        phrases = list(dict.fromkeys(verbs.get(a.get('kind'), 'completed the local step') for a in enabled if isinstance(a, dict)))
        response = 'Done \u2014 ' + ('; '.join(phrases) if phrases else 'the local result is verified') + '. The evidence is attached.'
        if any(action.get('kind') == 'report' for action in enabled):
            response += ' Report generation and its output were verified; this does not establish an automated test-suite execution.'
        return response
    return 'I have recorded that result. Its verification status is shown with the evidence.'


def _compose_task(agent, state, text):
    """Rank sparse supported constructions; ambiguity stays a hard constraint."""
    from xaip.language.phrases import compose_meanings
    from xaip.language.native_cortex import _split
    from xaip.instructions import _outside_quotes
    meaning = compose_meanings(agent, text)
    # A taught destination may prefix an explicitly supplied relative subfolder.
    # Bind that suffix only in a destination role, never in a quoted payload.
    if not meaning.get('clarification'):
        from xaip.language.phrases import _meaning_regions, _valid_meaning_content
        from xaip.language.read_permissions import _literal_path
        records = [agent.k.store.get('semantic', key) for key in agent.k.store.keys('semantic', 'MEANING|')]
        records = [record for record in records if isinstance(record, dict)
                   and _valid_meaning_content(record.get('content')) and record['content']['kind'] == 'destination']
        replacements = []
        for clause, clause_start, _ in _split(meaning['canonical']):
            view = re.sub(r'^copy\b', 'move', clause, count=1, flags=re.I)
            for kind, start, end in _meaning_regions(view):
                if kind != 'destination': continue
                raw = clause[start:end].strip().replace('\\', '/')
                matches = [(record, raw[len(record['content']['alias']):]) for record in records
                           if raw.casefold().startswith(record['content']['alias'].casefold() + '/')]
                if not matches: continue
                matches = [(record, suffix) for record, suffix in matches if agent.mem.valid(record)]
                if not matches:
                    meaning['clarification'] = 'That destination meaning is no longer active. Select an active meaning or quote an exact contained literal folder.'
                    break
                destinations = {record['content']['value'].rstrip('/') + suffix for record, suffix in matches}
                if len(destinations) != 1 or _literal_path(next(iter(destinations))) is None:
                    meaning['clarification'] = 'Select one active taught destination and one exact contained relative subfolder.'
                    break
                replacements.append((clause_start + start, clause_start + end, json.dumps(next(iter(destinations)))))
                for record, suffix in matches:
                    meaning['evidence'].append({'id': record['id'], 'kind': 'destination',
                        'applicability': {'position': 'destination', 'scope': 'explicit_alias_with_relative_suffix'},
                        'source': record['source'], 'provenance': list(record['provenance']), 'relative_suffix': suffix})
        for start, end, replacement in reversed(replacements):
            meaning['canonical'] = meaning['canonical'][:start] + replacement + meaning['canonical'][end:]
    # The existing meaning library exposes relocation argument roles. A copy
    # has exactly those roles, with source preservation carried by its typed
    # action rather than a global preservation flag. Never replace payloads.
    clauses = _split(meaning['canonical'])
    copy_positions = {i for i, (clause, _, _) in enumerate(clauses) if re.match(r'^copy\s+', clause, re.I)}
    if copy_positions and not meaning.get('clarification'):
        view = '; '.join(re.sub(r'^copy\b', 'move', clause, count=1, flags=re.I) if i in copy_positions else clause
                         for i, (clause, _, _) in enumerate(clauses))
        composed = compose_meanings(agent, view)
        canonical_clauses = _split(composed['canonical'])
        # Explicit typed constraints can become separate canonical clauses.
        # They carry no action position; material action boundaries must match.
        constraint_clauses = {record['canonical'].casefold() for record in composed.get('evidence', [])
                              if record.get('kind') == 'constraint' and record.get('canonical')}
        original_material = [clause for clause, _, _ in clauses if clause.casefold() not in constraint_clauses]
        canonical_material = [clause for clause, _, _ in canonical_clauses if clause.casefold() not in constraint_clauses]
        material_copy_positions = {i for i, clause in enumerate(original_material) if re.match(r'^copy\s+', clause, re.I)}
        if len(canonical_material) != len(original_material):
            composed['clarification'] = 'The copy construction changed clause boundaries. State each complete action explicitly.'
        else:
            separator = ' then ' if any(_outside_quotes(text, m.start()) for m in re.finditer(r'\bthen\b', text, re.I)) else '; '
            restored, material_index = [], 0
            for clause, _, _ in canonical_clauses:
                if clause.casefold() not in constraint_clauses:
                    if material_index in material_copy_positions:
                        clause = re.sub(r'^move\b', 'copy', clause, count=1, flags=re.I)
                    material_index += 1
                restored.append(clause)
            composed['canonical'] = separator.join(restored)
        composed['evidence'] = list(meaning.get('evidence', [])) + list(composed.get('evidence', []))
        composed['constraints'] = dict(meaning.get('constraints', {}), **composed.get('constraints', {}))
        meaning = composed
    tokens = set(re.findall(r'[\w.-]+', text.casefold()))
    lessons = {lesson['id']: lesson for lesson in state['lessons']}
    candidates = []
    for record in meaning.get('evidence', []):
        lesson = lessons.get(record['id'])
        if lesson is None: continue
        literals = set(re.findall(r'[\w.-]+', lesson['example'].casefold()))
        matched = len(tokens & literals)
        features = {'literal_overlap': matched, 'typed_role': 1 if lesson['kind'] != 'construction' else 0,
                    'transfer_retained': int(lesson.get('promoted') is True),
                    'owner_corrected': int(lesson['source'] == 'owner_correction'),
                    'verified_successes': lesson.get('rank_stats', {}).get('successes', 0),
                    'observed_failures': lesson.get('rank_stats', {}).get('failures', 0)}
        empirical = (1 + features['verified_successes']) / (2 + features['verified_successes'] + features['observed_failures'])
        score = (2 * features['literal_overlap'] + features['typed_role'] + features['transfer_retained'] + features['owner_corrected']) * empirical
        candidates.append({'id': lesson['id'], 'kind': lesson['kind'], 'features': features, 'score': score,
                           'applicability': copy.deepcopy(record.get('applicability', {}))})
    candidates = list({candidate['id']: candidate for candidate in candidates}.values())
    candidates.sort(key=lambda candidate: (-candidate['score'], candidate['id']))
    return meaning, candidates


def _decorate(agent, state, conversation_id, conversation, result, text):
    result = _plain(result)
    if result.get('facts'): result['fact'] = copy.deepcopy(result['facts'][0])
    selections = []
    native = result.get('native_results') or [result]
    for item in native:
        try:
            selection = _verified_mutation_inputs(agent, item)
        except (OSError, ValueError, PermissionError):
            selection = {}
        if selection: selections.append(selection)
    if selections and len({selection['selected_root'] for selection in selections}) == 1:
        result.update(selected_sources=list(dict.fromkeys(path for selection in selections for path in selection['selected_sources'])),
                      selection_role='mutation_inputs', selected_root=selections[0]['selected_root'],
                      mutation_actions=[action for selection in selections for action in selection['mutation_actions']],
                      post_action_observation=copy.deepcopy(selections[-1]['post_action_observation']))
        result['source_observations'] = list({_source_observation_identity(item): item for item in
            result.get('source_observations', []) + [item for selection in selections
                                                   for item in selection['source_observations']]}.values())
    elif any(action.get('kind') == 'organize' and action.get('paths') == []
             for item in native for action in (item.get('intent') or {}).get('actions', [])):
        result.update(selected_sources=[], selection_role='mutation_inputs', mutation_actions=[])
    try: result['response'] = _response(result)
    except Exception as error:
        result.update(response_status='degraded', response_error=type(error).__name__,
            response='Response composition failed. The retained task result and its exact verification status are attached.')
    refs = list(dict.fromkeys(result.get('evidence_refs', []) + [r for r in result.get('evidence', []) if isinstance(r, str)]))[:64]
    if result.get('mission_id'): refs = list(dict.fromkeys(refs + ['MISSION|' + result['mission_id']]))[:64]
    goals = [f['id'] for f in state['facts'] if f['kind'] in ('goal', 'commitment') and f['status'] not in ('completed', 'superseded')]
    result.setdefault('verified_success', False)
    result['evidence_refs'] = refs; result['goal_refs'] = goals
    result['evidence_ids'] = refs
    result['commitment_ids'] = list(dict.fromkeys(
        key for part in result.get('answer_parts', []) for key in part.get('commitment_ids', [])))
    result.setdefault('source_paths', [])
    result['conversation_id'] = conversation_id
    conversation['pending_question'] = result['response'] if result.get('status') == 'clarification_required' else None
    conversation['turns'].append({'text': text[:1024], 'status': result.get('status'),
                                  'task_id': result.get('task_id'), 'tx_id': result.get('tx_id') or result.get('undo_id'),
                                  'response': result['response'][:2048],
                                  'evidence_refs': refs[:16]})
    conversation['turns'] = conversation['turns'][-32:]
    result['dialogue'] = {'identity': 'ProjectX', 'motto': 'Because X means Anything and Everything.',
                         'conversation_id': conversation_id, 'current_goal': conversation.get('current_goal'),
                         'pending_question': conversation['pending_question'], 'response': result['response'],
                         'style': copy.deepcopy(state['style']), 'turn_count': len(conversation['turns'])}
    return result


def companion_state(agent, *, conversation_id=None):
    """Inspect personal memory without migration, writes or secret material."""
    with _COMPANION_LOCK:
        _context(agent)
        state = _state(agent)
        conversations = state['conversations']
        cid = conversation_id or ('companion' if 'companion' in conversations else next(iter(conversations), None))
        if conversation_id is not None and not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}', str(conversation_id)):
            raise ValueError('invalid conversation identifier')
        current = conversations.get(cid, {})
        goals = [copy.deepcopy(f) for f in state['facts'] if f['kind'] in ('goal', 'commitment')
                 and f['status'] not in ('completed', 'superseded')]
        return {'schema': SCHEMA, 'status': 'ready', 'success': True, 'identity': 'ProjectX',
                'motto': 'Because X means Anything and Everything.', 'conversation_id': cid,
                'conversation': copy.deepcopy(current), 'conversations': list(conversations),
                'current_goal': current.get('current_goal'), 'pending_question': current.get('pending_question'),
                'goals': goals, 'goal_refs': [f['id'] for f in goals],
                'facts': copy.deepcopy(state['facts']), 'entities': copy.deepcopy(state['entities']),
                'lessons': copy.deepcopy(state['lessons']), 'corrections': [copy.deepcopy(f) for f in state['facts'] if f['provenance'] == 'owner_correction'],
                'evidence_refs': [f['id'] for f in state['facts']], 'style': copy.deepcopy(state['style']),
                'state_hash': agent.k.state_hash()}


def _request(agent, request_id, fingerprint, *, preview=False):
    if request_id is None: return None, None
    if not isinstance(request_id, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}', request_id):
        raise ValueError('request_id must contain 1..128 simple identifier characters')
    key = 'COMPANION_REQUEST|' + hashlib.sha256(request_id.encode()).hexdigest()[:32]
    if preview: return key, None
    old = agent.k.store.get('working', key)
    if old:
        body = _authenticated(agent, old, 'projectx-companion-request-v1')
        if body.get('request_id') != request_id or body.get('fingerprint') != fingerprint:
            return key, {'status': 'request_conflict', 'success': False, 'verified_success': False,
                         'response': 'That request ID already belongs to different content. Use a new ID.'}
        if body.get('result') is not None:
            result = dict(copy.deepcopy(body['result']), replayed=True, executed=False)
            result['response'] = 'This is the retained prior result; no new action was executed. ' + result.get('response', '')
            if isinstance(result.get('dialogue'), dict): result['dialogue']['response'] = result['response']
            return key, result
        return key, {'status': 'recovery_required', 'success': False, 'verified_success': False,
                     'response': 'This request was interrupted. Review its retained task/recovery evidence before retrying; I have not repeated it.'}
    if len(agent.k.store.keys('working', 'COMPANION_REQUEST|')) >= 128:
        raise ValueError('durable request capacity reached; existing replay evidence is retained')
    return key, None


def _show_clause_request(clause):
    """Match the native file clause after its supported inline exclusions."""
    from xaip.instructions import _outside_quotes
    exclusion = next((match for match in re.finditer(
        r'(?:,?\s+)(?:excluding|except|but exclude|exclude)\s+', clause, re.I)
        if _outside_quotes(clause, match.start())), None)
    return clause[:exclusion.start()].rstrip(' ,') if exclusion else clause


def _companion_show_text(text):
    """Use native file inspection for exact Show references, including CSVs."""
    from xaip.language.native_cortex import _split
    from xaip.language.read_permissions import _literal_path
    replacements = []; shows = []
    literal = r'(?:"[^"\n]+"|\x27[^\x27\n]+\x27)'
    for index, (clause, start, end) in enumerate(_split(text)):
        match = re.fullmatch(r'(show|inspect)\s+(.+)', _show_clause_request(clause), re.I)
        if not match: continue
        # Every approved Show selector keeps its bounded content-read branch.
        # Unrelated Inspect operations remain eligible only for exact references.
        if match[1].casefold() == 'show': shows.append(index)
        reference = re.sub(r'^(?:its|their)\s+(?:contents?|content)$', 'it', match[2], flags=re.I)
        pronoun = re.fullmatch(r'it|that file|them|those files|(?:the )?(?:selected|moved) files', reference, re.I)
        quoted = re.fullmatch(literal + r'(?:\s+and\s+' + literal + r')*', reference, re.I)
        path = re.fullmatch(r'[\w ./\\-]+\.[A-Za-z0-9]{1,16}', reference)
        if pronoun or quoted or (path and _literal_path(reference)):
            if index not in shows: shows.append(index)
            fragment = text[start:end]
            rewritten = re.sub(r'^(\s*)(?:show|inspect)\b', r'\1inspect', fragment, count=1, flags=re.I)
            if reference != match[2]:
                rewritten = re.sub(re.escape(match[2]) + r'(?=[\s.;!?]*$)', reference, rewritten, flags=re.I)
            replacements.append((start, end, rewritten))
    for start, end, replacement in reversed(replacements):
        text = text[:start] + replacement + text[end:]
    return text, shows


def _companion_show_contents(agent, result, root_dir, conversation_id, task_options, show_indexes):
    """Add actual content only for the file paths resolved by native Show."""
    if not show_indexes or result.get('status') != 'completed' or result.get('success') is not True:
        return result
    from xaip import computer_tools
    from xaip.language.native_cortex import _split
    from xaip.language.read_permissions import read_exclusions
    from xaip.cognition.projectx_runtime import _conversation as native_conversation
    intent = result.get('intent') or {}
    clauses = _split(intent.get('request', ''))
    targets = list(dict.fromkeys(re.sub(r'\s+', ' ', _show_clause_request(clauses[index][0])).casefold()
                                for index in show_indexes if index < len(clauses)))
    actions = []
    for target in targets:
        matching = [action for action in intent.get('actions', []) if action.get('kind') == 'inspect'
                    and action.get('operation') == 'files'
                    and re.sub(r'\s+', ' ', _show_clause_request(action.get('request', ''))).casefold() == target]
        # A rewritten full-span fallback cannot identify an unrelated Inspect.
        # Disabled/duplicate matches remain an ambiguity rather than authority.
        if len(matching) == 1 and matching[0].get('enabled', True): actions.extend(matching)
    if not actions: return result
    _, record = native_conversation(agent, conversation_id)
    selected_root = root_dir or (record.get('workspace') or {}).get('root')
    if selected_root is None: return result
    root = computer_tools.checked_root(selected_root)
    permissions = read_exclusions(intent.get('request', ''), intent.get('constraints'))
    if permissions['unresolved']: return result
    origins = {item['path']: item.get('original_path', item['path']) for item in record.get('references', [])}
    for action in actions:
        for binding in action.get('reference_bindings', []):
            origins[binding['destination']] = origins.get(binding['source'], binding['source'])
    inventory = {}
    for item in result.get('result', []):
        if isinstance(item, dict) and item.get('status') == 'ok' and isinstance(item.get('files'), dict):
            inventory.update(item['files'])
    remaining = min(1_000_000, task_options.get('max_bytes', 1_000_000),
                    (task_options.get('limits') or {}).get('max_bytes', 1_000_000))
    file_limit = min(8, task_options.get('max_files', 8), (task_options.get('limits') or {}).get('max_files', 8))
    observations = []; lines = []; unavailable = []; examined = set(); excerpt_remaining = 8192
    for action in actions:
        for path in action.get('paths', []):
            if path in examined or len(examined) >= file_limit: continue
            examined.add(path); meta = inventory.get(path)
            if (not isinstance(meta, dict) or not isinstance(meta.get('sha256'), str)
                    or re.fullmatch(r'[0-9a-f]{64}', meta['sha256']) is None
                    or _source_read_excluded(path, permissions)
                    or any(path == excluded or path.startswith(excluded.rstrip('/') + '/')
                           for excluded in action.get('exclusions', []))): continue
            try:
                data = computer_tools.read_file(root, path, max_bytes=remaining)
                remaining -= len(data)
                digest = hashlib.sha256(data).hexdigest()
                if digest != meta['sha256'] or len(data) != meta.get('size'):
                    raise ValueError('the selected content changed after native inspection')
            except (OSError, ValueError, PermissionError):
                unavailable.append(path); continue
            excerpt = _bounded_source_lines(data, path, digest, max_characters=excerpt_remaining)
            excerpt_remaining -= sum(len(line['text']) + 1 for line in excerpt); lines.extend(excerpt)
            observations.append({'path': path, 'sha256': digest, 'size': len(data),
                'original_path': origins.get(path, path), 'current_path': path, 'selected_root': str(root),
                'status': 'current_read_observation', 'source': 'selected_file_facade',
                'content_status': 'text_excerpt' if excerpt else 'empty' if not data else 'no_text_excerpt'})
    if observations:
        result['source_observations'] = list({(item['path'], item['sha256']): item for item in
            result.get('source_observations', []) + observations}.values())
        result['source_paths'] = list(dict.fromkeys(result.get('source_paths', []) + [item['path'] for item in observations]))
        result['selected_root'] = str(root)
        result['lines'] = lines
        if lines: result['result'].append({'status': 'ok', 'lines': lines})
        metadata = '; '.join(item['original_path'] + ' -> ' + item['current_path']
            + ' (' + str(item['size']) + ' bytes; sha256 ' + item['sha256'] + ')' for item in observations)
        grounded = _grounded_answer(result)
        result['response'] = 'Selected file read observations: ' + metadata + '.'
        if grounded: result['response'] += ' ' + grounded
        elif all(item['size'] == 0 for item in observations): result['response'] += ' The selected files are empty.'
        else: result['response'] += ' No bounded text excerpt is available; the file metadata is attached.'
    if unavailable:
        result['unavailable_read_paths'] = list(dict.fromkeys(result.get('unavailable_read_paths', []) + unavailable))
        result['source_observations'] = [item for item in result.get('source_observations', [])
                                         if item.get('path') not in unavailable]
        result['response'] = (result.get('response') or _response(result)) + ' Current content reobservation was unavailable for ' + ', '.join(unavailable) + '.'
    return result


def _task_turn(agent, text, root_dir, mode, conversation_id, task_options):
    # Owner callbacks can synchronously perform their own native work. Preserve
    # each callback's completed-return publication boundary in that case.
    if any(task_options.get(name) is not None for name in ('progress_callback', 'score_hook')):
        return _task_turn_native(agent, text, root_dir, mode, conversation_id, task_options)
    with _dialogue_publication_native(agent):
        return _task_turn_native(agent, text, root_dir, mode, conversation_id, task_options)


def _task_turn_native(agent, text, root_dir, mode, conversation_id, task_options):
    """Use a typed stage DAG when one native transaction cannot express order."""
    from xaip.cognition.projectx_runtime import projectx
    from xaip.language.native_cortex import _split
    from xaip.instructions import _outside_quotes
    text, show_indexes = _companion_show_text(text)
    clauses = _split(text)
    sequential = any(_outside_quotes(text, match.start()) for match in re.finditer(r'\bthen\b', text, re.I))
    allowed = {'auth_key', 'progress_callback', 'constraints'}
    if sequential and 2 <= len(clauses) <= 8 and set(task_options) <= allowed and root_dir is not None:
        # A preview authenticates all original native constraints first. Stage
        # fallback does not execute a prefix when a material clause is unknown.
        preview = projectx(agent, text, root_dir=root_dir, mode='plan', conversation_id=conversation_id, **task_options)
        if preview.get('status') == 'planned' and preview.get('success') is True:
            if mode == 'plan': return preview
        elif preview.get('status') == 'clarification_required':
            stages = []
            global_constraints = copy.deepcopy((preview.get('intent') or {}).get('constraints') or task_options.get('constraints') or {})
            for field in ('moves', 'copy_paths', 'move_order', 'selected_paths', 'quarantine_paths', 'patches', 'text_replacements'):
                global_constraints.pop(field, None)
            for clause, _, _ in clauses:
                if re.match(r'^(?:keep|retain|preserve|exclude|do not|don\x27t)\b', clause, re.I) and stages:
                    stages[-1]['request'] += '; ' + clause
                    continue
                stages.append({'type': 'workspace_task', 'request': clause,
                               'constraints': copy.deepcopy(global_constraints)})
            if len(stages) >= 2:
                from xaip.planning.mission_planner import pursue_mission
                mission = {'name': text, 'stages': stages}
                planned = pursue_mission(agent, mission, root_dir=root_dir, mode='plan', conversation_id=conversation_id)
                if planned.get('status') == 'planned' and planned.get('success') is True:
                    if mode == 'plan': return planned
                    return pursue_mission(agent, mission, root_dir=root_dir, mode='execute',
                        conversation_id=conversation_id, auth_key=task_options.get('auth_key'),
                        progress_callback=task_options.get('progress_callback'), local_proposer=False)
    result = _plain(projectx(agent, text, root_dir=root_dir, mode=mode, conversation_id=conversation_id, **task_options))
    return _companion_show_contents(agent, result, root_dir, conversation_id, task_options, show_indexes)


def _goal_matches_task(value, text, result):
    """Match literal relocation goals to verified typed actions, never selectors."""
    normalized = lambda item: re.sub(r'\s+', ' ', item).casefold().rstrip('.!')
    constraints = (result.get('intent') or {}).get('constraints', {})
    if (normalized(value) == normalized(text)
            and not constraints.get('exclude') and not constraints.get('preserve_paths')):
        return True
    from xaip.language.native_cortex import _name
    from xaip.language.read_permissions import _literal_path
    match = re.fullmatch(r'\s*(move|copy)\s+(.+?)\s+(?:into|to)\s+(.+?)\s*\.?', value, re.I)
    if not match: return False
    source, destination = _literal_path(_name(match[2])), _literal_path(_name(match[3]))
    if source is None or destination is None: return False
    actions = (result.get('intent') or {}).get('actions', [])
    if len(actions) != 1 or actions[0].get('kind') != 'organize' or actions[0].get('enabled') is not True:
        return False
    action = actions[0]
    target = destination.rstrip('/') + '/' + source.rsplit('/', 1)[-1]
    copied = source in (result.get('intent') or {}).get('constraints', {}).get('copy_paths', [])
    return (action.get('paths') == [source] and action.get('moves') == {source: target}
            and copied == (match[1].casefold() == 'copy'))


def _native_inspection_payload(result, intent):
    """Retain bounded real native inventory/line results without re-reading sources."""
    before = (result.get('plan') or {}).get('before') or {}
    root = before.get('root')
    if not isinstance(root, str): return [], []
    inventory = {}; raw_lines = []
    for item in result.get('result', []):
        if not isinstance(item, dict) or item.get('status') != 'ok': continue
        if isinstance(item.get('files'), dict): inventory.update(item['files'])
        if isinstance(item.get('lines'), list): raw_lines.extend(item['lines'])
    observed = {}; remaining = 1_000_000
    for action in intent.get('actions', []):
        operation = action.get('operation')
        if (action.get('kind') != 'inspect' or action.get('enabled') is not True
                or operation not in ('files', 'lines')): continue
        for path in action.get('paths', []):
            previous = observed.get(path)
            if previous is None and len(observed) >= 8: continue
            meta = inventory.get(path) if operation == 'files' else before.get('files', {}).get(path)
            allowance = remaining + (previous['size'] if previous is not None else 0)
            if (not isinstance(meta, dict) or not isinstance(meta.get('sha256'), str)
                    or re.fullmatch(r'[0-9a-f]{64}', meta['sha256']) is None
                    or type(meta.get('size')) is not int or not 0 <= meta['size'] <= allowance): continue
            if previous is not None and (meta['sha256'], meta['size']) != (previous['sha256'], previous['size']): continue
            source_lines = [line for line in raw_lines if isinstance(line, dict) and line.get('path') == path]
            if operation == 'lines' and any(line.get('sha256') != meta['sha256'] for line in source_lines): continue
            if previous is not None and previous['inspection_operation'] == 'lines': continue
            if previous is None: remaining -= meta['size']
            observed[path] = {'path': path, 'sha256': meta['sha256'], 'size': meta['size'],
                'original_path': path, 'current_path': path, 'selected_root': root,
                'status': 'current_read_observation' if operation == 'lines' else 'current_inventory_observation',
                'source': 'selected_file_facade', 'inspection_operation': operation}
    lines = []; characters = 8192
    for line in raw_lines:
        if len(lines) >= 32 or characters <= 0: break
        if (not isinstance(line, dict) or line.get('path') not in observed
                or observed[line['path']]['inspection_operation'] != 'lines'
                or type(line.get('line')) is not int or line['line'] <= 0
                or not isinstance(line.get('text'), str)
                or any(ord(char) < 32 and char != '\t' for char in line['text'])
                or line.get('sha256') != observed[line['path']]['sha256']): continue
        excerpt = line['text'][:min(512, characters)]
        entry = {'path': line['path'], 'line': line['line'], 'text': excerpt, 'sha256': line['sha256']}
        if excerpt != line['text']: entry['truncated'] = True
        lines.append(entry); characters -= len(excerpt) + 1
    return list(observed.values()), lines


def _verified_native_bookkeeping(agent, state, conversation, result, material_text, goal_id, ranked):
    """Retain verified task provenance and finish only its exact matched promise."""
    if result.get('success') is not True or result.get('verified_success') is not True: return
    task_id = result.get('task_id')
    episode = agent.k.store.get('episodic', 'TASK_EPISODE|' + str(task_id))
    if episode:
        if len(state['facts']) < 256:
            fact = _statement(agent, state, {'subject': 'ProjectX', 'predicate': 'verified task',
                'value': episode['intent']['request'], 'kind': 'event', 'provenance': 'verified_observation',
                'source': task_id, 'evidence': ['TASK_EPISODE|' + task_id]}, material_text, state['sequence'])
            native_observations, native_lines = _native_inspection_payload(result, episode['intent'])
            unavailable_reads = set(result.get('unavailable_read_paths', []))
            for observation in native_observations:
                if observation['path'] in unavailable_reads: observation['status'] = 'historical_verified_observation'
            observations = list({(item['path'], item['sha256']): copy.deepcopy(item) for item in
                native_observations + [item for item in result.get('source_observations', [])
                    if item.get('status') in ('current_read_observation', 'current_inventory_observation')]}.values())[:8]
            if observations and any(action.get('kind') == 'inspect' for action in episode['intent']['actions']):
                from pathlib import Path
                for observation in observations:
                    observation.update(fact_id=fact['id'], source_path=str(Path(observation['selected_root']) / observation['path']),
                                       source_hash=observation['sha256'])
                fact['source_observations'] = observations
                fact['inspected_files'] = [item['path'] for item in observations]
                fact['inspection_lines'] = copy.deepcopy(result.get('lines', []) or native_lines)[:32]
                if len(observations) == 1:
                    fact.update(fact_id=fact['id'], source_path=observations[0]['source_path'], source_hash=observations[0]['source_hash'])
                observed = {(item['path'], item['sha256']): item for item in observations}
                result['source_observations'] = list({(item['path'], item['sha256']):
                    copy.deepcopy(observed.get((item['path'], item['sha256']), item)) for item in
                    result.get('source_observations', []) + observations if item['path'] not in unavailable_reads}.values())
                result['source_paths'] = list(dict.fromkeys(path for path in
                    result.get('source_paths', []) + fact['inspected_files'] if path not in unavailable_reads))
                result['facts'] = list({item['id']: item for item in result.get('facts', []) + [copy.deepcopy(fact)]}.values())
                result['response'] = (result.get('response') or _response(result)) + ' ' + _inspection_sentence(fact)
            result['evidence_refs'] = list(dict.fromkeys(result.get('evidence_refs', []) + [fact['id']]))
        else: result['personal_history_full'] = True
        for candidate in ranked:
            lesson = next((item for item in state['lessons'] if item['id'] == candidate['id']), None)
            if lesson is not None:
                stats = lesson.setdefault('rank_stats', {'successes': 0, 'failures': 0})
                if agent.k.config['learning_enabled']: stats['successes'] += 1
                lesson['verified_transfers'] = list(dict.fromkeys(lesson.get('verified_transfers', [])
                    + ['TASK_EPISODE|' + task_id]))[-16:]
    if goal_id:
        goal = next((fact for fact in state['facts'] if fact['id'] == goal_id and fact['kind'] in ('goal', 'commitment')), None)
        if goal is None: raise ValueError('goal_id must name a retained goal or commitment')
        goal['last_verified_step'] = task_id
        if _goal_matches_task(goal['value'], material_text, result):
            goal['status'] = 'completed'; goal['completion_task_id'] = task_id
            if result.get('mission_id'): goal['completion_mission_id'] = result['mission_id']
            conversation['current_goal'] = None
        goal['evidence'] = list(dict.fromkeys(goal['evidence'] + list(result.get('evidence', []))))[-16:]


def companion_turn(agent, text, *, root_dir=None, mode='execute', conversation_id=None, **options):
    """One shared personal/task turn; exact legacy task meanings remain intact."""
    with _COMPANION_LOCK, _dialogue_publication_turn(agent, mode, options.get('max_memory_bytes')):
        text = _text(text, 'request', 4096)
        if mode not in ('plan', 'execute'): raise ValueError('mode must be execute or plan')
        if set(options) - (_TASK_OPTIONS | _OWN_OPTIONS): raise ValueError('unknown companion option')
        from xaip.cognition.projectx_runtime import validate_projectx_options
        validate_projectx_options({key: value for key, value in options.items() if key in _TASK_OPTIONS}, mode=mode)
        classified = classify_companion_turn(text, lesson=options.get('lesson'), statement=options.get('statement'))
        context = _context(agent, auth_key=options.get('auth_key'))
        preview = mode == 'plan' or context.get('read_only', False)
        if not preview: _context(agent, writable=True)
        if text.casefold().rstrip('.!?') in ('companion status', 'status') and set(options) <= {'auth_key'}:
            result = companion_state(agent, conversation_id=conversation_id)
            result['response'] = 'I am ready. ' + str(len(result['goals'])) + ' personal goals or commitments remain unfinished.'
            result['verified_success'] = False
            if text.casefold().startswith('companion '):
                from xaip.cognition.autopilot import companion_supervisor
                supervisor = companion_supervisor(agent, 'status')
                result.update(status=supervisor['status'], supervisor=supervisor,
                              paused=supervisor['status'] == 'paused', executed=False)
                result['response'] = 'Companion control is ' + supervisor['status'] + '. ' + str(len(result['goals'])) + ' personal goals or commitments remain unfinished.'
            return result
        if any(part['act'] == 'standing_rule' for part in classified['acts']):
            from pathlib import Path
            from xaip import computer_tools
            root = computer_tools.checked_root(root_dir) if root_dir is not None else None
            if root is None or not root.is_relative_to(Path(context['brain_root']) / 'inbox'):
                return {'status': 'clarification_required', 'success': False, 'verified_success': False, 'executed': False,
                        'classification': classified,
                        'response': 'Standing rules require a selected folder inside the authenticated brain inbox.',
                        'clarification': 'Standing rules require a selected folder inside the authenticated brain inbox.'}
        state = _state(agent); cid, conversation = _conversation(state, conversation_id)
        refusal = _retained_selection_refusal(agent, classified, root_dir)
        if refusal is not None: return refusal
        lesson = (options.get('lesson') or _parse_lesson(text)
                  if len(classified['acts']) == 1 and classified['acts'][0]['type'] == 'TEACHING_CONSTRUCTION' else None)
        if lesson is not None: _lesson_shape(lesson)
        lesson_source = options.get('source', lesson.get('source', 'owner_correction') if lesson else 'owner_statement')
        if lesson is not None and lesson_source not in ('owner_correction', 'owner_statement', 'authored_curriculum'):
            raise ValueError('lessons require explicit owner teaching or authored curriculum')
        statement = options.get('statement')
        if statement is not None and not classified['is_question']:
            _statement(agent, copy.deepcopy(state), statement, text, state['sequence'] + 1)
        style = options.get('style')
        if style is not None and (not isinstance(style, dict) or set(style) - {'warmth', 'wit'} or any(type(v) is not bool for v in style.values())):
            raise ValueError('style accepts Boolean warmth and wit settings')
        goal_id = options.get('goal_id')
        if goal_id and not any(f['id'] == goal_id and f['kind'] in ('goal', 'commitment') for f in state['facts']):
            raise ValueError('goal_id must name a retained goal or commitment')
        native_task = any(part['act'] == 'task_request' for part in classified['acts'])
        classified_route = (len(classified['acts']) > 1 or any(
            part['type'].startswith('QUESTION_') or part['type'] in ('TEACHING_CONSTRUCTION', 'MEMORY_ASSERTION_OR_COMMITMENT')
            or part['act'] in ('standing_rule', 'lifecycle_command') for part in classified['acts']))
        material = {k: v for k, v in options.items() if k not in ('auth_key', 'progress_callback', 'score_hook')}
        fingerprint = hashlib.sha256(canon([text, str(root_dir) if root_dir is not None else None, cid, material]).encode()).hexdigest()
        # A signed replay is a pure lookup of completed history. Its original
        # source may have moved; only a new turn needs environmental planning.
        request_key, replay = _request(agent, options.get('request_id'), fingerprint, preview=preview)
        if replay is not None: return replay
        prepared = (_prepare_classified_turn(agent, state, conversation, classified, root_dir, options, cid)
                    if classified_route else None)
        if prepared and prepared['refused']:
            result = _classified_answers(agent, state, conversation, classified, root_dir, preview, options,
                                         {'task_dispatched': False, 'task_result': None}, cid, prepared)
            result['classification'] = copy.deepcopy(classified)
            result['turn_classification'] = copy.deepcopy(classified)
            return result
        if not preview and native_task and not classified_route:
            from xaip.cognition.autopilot import companion_supervisor
            supervisor = companion_supervisor(agent, 'status')
            if supervisor.get('status') == 'paused':
                return _decorate(agent, state, cid, conversation, {'status': 'paused', 'success': False,
                    'verified_success': False, 'executed': False,
                    'response': 'I am paused. Resume me before asking for local task execution.'}, text)
        if native_task and root_dir is not None:
            from xaip import computer_tools
            computer_tools.checked_root(root_dir)
        snapshot = capture_agent(agent)
        started = time.perf_counter()
        excluded_seconds = 0.0; task_dispatched = False; pending_persisted = False; task_result = None
        tracker = {'task_dispatched': False, 'task_result': None}
        try:
            if not preview and request_key:
                pending = {'schema': 'projectx-companion-request-v1', 'brain_id': context['brain_id'],
                           'request_id': options['request_id'], 'fingerprint': fingerprint, 'result': None}
                agent.k.store.write('WORKSPACE', 'working', request_key, _seal(agent, pending),
                                    'companion_request_prepared', ['owner_request:' + options['request_id']])
                # Pure inquiries have no material effect to recover. Their
                # final signed answer, dialogue and replay share one publish.
                if any(part['act'] not in ('question', 'explanation_request', 'greeting', 'constraint') for part in classified['acts']):
                    from xaip.cognition.brain_workspace import persist_projectx
                    persistence_started = time.perf_counter()
                    persist_projectx(agent, max_memory_bytes=options.get('max_memory_bytes'))
                    excluded_seconds += time.perf_counter() - persistence_started
                    pending_persisted = True
            state['sequence'] += 1
            if style: state['style'].update(style)
            if classified_route:
                result = _classified_answers(agent, state, conversation, classified, root_dir, preview, options, tracker, cid, prepared)
                task_dispatched = tracker['task_dispatched']; task_result = tracker['task_result']
            elif lesson is not None:
                result = ({'status': 'planned', 'success': True, 'verified_success': False,
                           'response': 'I would retain that typed owner lesson; this preview changes no memory.', 'proposed': copy.deepcopy(lesson)}
                          if preview else _teach(agent, state, lesson, lesson_source))
            else:
                personal_text = text
                personal = statement or _parse_statement(text)
                inquiry = _query(state, text)
                if personal or inquiry is not None:
                    personal_text, unresolved = _references(state, conversation, text)
                    if unresolved:
                        result = {'status': 'clarification_required', 'success': False, 'clarification': unresolved}
                    elif personal:
                        personal = statement or _parse_statement(personal_text)
                        fact = _statement(agent, state, personal, text, state['sequence'])
                        conversation['entities'] = [fact['subject_id']]
                        if fact['kind'] in ('goal', 'commitment'): conversation['current_goal'] = fact['id']
                        result = {'status': 'planned' if preview else 'memory_updated', 'success': True,
                                  'verified_success': False, 'fact': copy.deepcopy(fact), 'evidence_refs': [fact['id']],
                                  'response': ('I would remember: ' if preview else 'I\u2019ll remember: ') + fact['subject'] + ' \u2014 ' + fact['predicate'] + ': ' + fact['value'] + '.'}
                        if fact['supersedes']: result['response'] += ' I kept the earlier statement and its correction history.'
                        if fact['status'] == 'contested': result['response'] += ' Conflicting evidence remains unresolved.'
                        if fact['kind'] in ('goal', 'commitment'): result['response'] += ' It remains unfinished; tell me the exact authorized task when you want action.'
                    else:
                        facts, subject, kinds = _query(state, personal_text)
                        result, visible = _discussion(agent, facts, subject, kinds, personal_text)
                        subjects = list(dict.fromkeys(f['subject_id'] for f in visible))
                        if subjects: conversation['entities'] = subjects[-8:]
                elif re.fullmatch(r'(?:hi|hello|hey|good (?:morning|evening)|thanks|thank you)[.! ]*', text, re.I):
                    name = next((f['value'] for f in reversed(state['facts']) if f['subject'] == 'owner' and f['predicate'] == 'name' and f['status'] == 'current'), None)
                    result = {'status': 'answered', 'success': True, 'verified_success': False,
                              'response': ('You\u2019re welcome.' if re.match(r'thank', text, re.I) else
                                  ('Hello' + (', ' + name if name else '') + '. What shall we work on?'
                                   if state['style']['warmth'] else 'Ready for your next request.') +
                                  (' My memory has receipts.' if state['style']['wit'] and state['sequence'] % 7 == 0 else ''))}
                else:
                    from xaip.cognition.projectx_runtime import projectx
                    from xaip.language.native_cortex import _split
                    task_options = {k: v for k, v in options.items() if k in _TASK_OPTIONS}
                    meaning, ranked = _compose_task(agent, state, text)
                    if meaning.get('clarification'):
                        result = {'status': 'clarification_required', 'success': False, 'clarification': meaning['clarification']}
                    else:
                        execution_started = time.perf_counter(); task_dispatched = True
                        copy_positions = any(re.match(r'^copy\s+', clause, re.I) for clause, _, _ in _split(meaning['canonical']))
                        if meaning.get('constraints'):
                            task_options['constraints'] = dict(task_options.get('constraints') or {}, **meaning['constraints'])
                        task_result = _task_turn(agent, meaning['canonical'], root_dir, mode, cid, task_options)
                        result = _plain(task_result)
                        result['request_text'] = text
                        excluded_seconds += time.perf_counter() - execution_started
                    # The legacy native loop calls a task "completed" only after
                    # independent result verification; expose that exact meaning.
                    if ('verified_success' not in result and result.get('schema') == 'projectx-task-result-v1'
                            and result.get('status') == 'completed' and result.get('success') is True and not preview):
                        from xaip.cognition.projectx_runtime import _results_verified
                        result['verified_success'] = _results_verified(result.get('result', []))
                    if task_result is not None: task_result = copy.deepcopy(result)
                    result['construction_candidates'] = ranked
                    result['evidence_refs'] = list(dict.fromkeys(result.get('evidence_refs', []) + [c['id'] for c in ranked]))
                    if not preview:
                        _verified_native_bookkeeping(agent, state, conversation, result, text, options.get('goal_id'), ranked)
            _reconcile_goal_undo(agent, state)
            result['classification'] = copy.deepcopy(classified)
            result['turn_classification'] = copy.deepcopy(classified)
            result = _decorate(agent, state, cid, conversation, result, text)
            total = time.perf_counter() - started
            result['resources'] = dict(result.get('resources') or {}, companion_turn_seconds_before_checkpoint=total,
                                       companion_decision_seconds=max(0.0, total - excluded_seconds),
                                       companion_excluded_action_checkpoint_seconds=excluded_seconds)
            if not preview:
                if request_key:
                    _retain_request_result(agent, request_key, pending, result)
                _write(agent, state, 'companion_turn_completed', result['evidence_refs'] or ['owner_turn:' + str(state['sequence'])],
                       max_memory_bytes=options.get('max_memory_bytes'))
            return result
        except Exception as error:
            task_dispatched = task_dispatched or tracker['task_dispatched']
            task_result = task_result or tracker['task_result']
            if not preview and task_result is not None:
                # The native task already returned its receipt. A response or
                # companion bookkeeping failure cannot erase or repeat that work.
                retained = _plain(task_result)
                retained.update(request_text=text, response_status='degraded', post_task_error=type(error).__name__,
                    response='Companion bookkeeping stopped after the task returned. Its retained receipt and exact verification status are attached.')
                clean_state = _state(agent); clean_state['sequence'] += 1
                clean_cid, clean_conversation = _conversation(clean_state, cid)
                retained = _decorate(agent, clean_state, clean_cid, clean_conversation, retained, text)
                try:
                    if request_key: _retain_request_result(agent, request_key, pending, retained)
                    _write(agent, clean_state, 'companion_retained_task_after_response_failure',
                           retained['evidence_refs'] or ['owner_turn:' + str(clean_state['sequence'])],
                           max_memory_bytes=options.get('max_memory_bytes'))
                except Exception as checkpoint_error:
                    retained.update(companion_checkpoint_status='failed', companion_checkpoint_error=type(checkpoint_error).__name__)
                return retained
            if not preview and not task_dispatched:
                restore_agent(agent, snapshot)
                if pending_persisted:
                    from xaip.cognition.brain_workspace import persist_projectx
                    persist_projectx(agent, max_memory_bytes=options.get('max_memory_bytes'))
            raise
        except BaseException:
            task_dispatched = task_dispatched or tracker['task_dispatched']
            if not preview and not task_dispatched:
                restore_agent(agent, snapshot)
                if pending_persisted:
                    from xaip.cognition.brain_workspace import persist_projectx
                    persist_projectx(agent, max_memory_bytes=options.get('max_memory_bytes'))
            raise
        finally:
            if preview: restore_agent(agent, snapshot)


def _retain_request_result(agent, request_key, pending, result):
    pending['result'] = _plain(result)
    if len(canon(pending).encode()) > 131072:
        # Keep exact public status/identity/verification and links to the full
        # authenticated native receipt when a result exceeds the replay bound.
        keys = ('schema', 'status', 'success', 'verified_success', 'executed', 'task_id', 'tx_id', 'mission_id',
                'response', 'response_status', 'response_error', 'post_task_error', 'conversation_id',
                'evidence', 'evidence_refs', 'goal_refs', 'dialogue', 'resources', 'request_text',
                'answer_parts', 'evidence_ids', 'commitment_ids', 'source_paths', 'undo_id',
                'classification', 'turn_classification', 'stale_evidence', 'source_freshness')
        pending['result'] = {key: copy.deepcopy(result[key]) for key in keys if key in result}
        pending['result'].update(companion_result_compacted=True,
                                 full_result_sha256=hashlib.sha256(canon(result).encode()).hexdigest())
    if len(canon(pending).encode()) > 131072: raise ValueError('bounded companion receipt exceeds 128 KiB')
    agent.k.store.write('WORKSPACE', 'working', request_key, _seal(agent, pending),
                        'companion_request_completed', ['owner_request:' + pending['request_id']])


def _lesson_checks(agent, lesson):
    """Keep structural probes separate from real independent verified transfer."""
    from xaip.language.phrases import compose_meanings, _valid_content, _valid_meaning_content, match
    from xaip.language.native_cortex import compile_task
    record = agent.k.store.get('semantic', lesson['id'])
    retained = bool(record and agent.mem.valid(record) and ( _valid_content(record.get('content'))
                    if lesson['kind'] == 'construction' else _valid_meaning_content(record.get('content'))))
    trials = []
    if retained and lesson['kind'] in ('selector', 'destination'):
        for suffix in ('a', 'b'):
            if lesson['kind'] == 'selector':
                trial = 'list ' + lesson['example']
                content = record['content']['value']; extensions = content.get('extensions') or ['.txt']
                name = 'transfer_' + suffix + extensions[0]
                files = {name: {'size': 1, 'sha256': '0' * 64}}
            else:
                name = 'transfer_' + suffix + '.txt'; files = {name: {'size': 1, 'sha256': '0' * 64}}
                trial = 'move "' + name + '" to ' + lesson['example'] + '; keep originals'
            workspace = {'files': files, 'directories': [], 'root': 'independent_' + suffix}
            meaning = compose_meanings(agent, trial)
            intent = compile_task(meaning['canonical'], workspace, agent, {'constraints': meaning['constraints']})
            trials.append({'request': trial, 'canonical': meaning['canonical'],
                           'passed': not meaning['clarification'] and not intent.get('clarification') and bool(intent.get('actions'))})
    elif retained and lesson['kind'] == 'constraint':
        for name in ('transfer_a.txt', 'transfer_b.txt'):
            trial = 'list "' + name + '" ' + lesson['example']; meaning = compose_meanings(agent, trial)
            trials.append({'request': trial, 'canonical': meaning['canonical'],
                           'passed': not meaning['clarification'] and meaning['constraints'] == record['content']['constraints']})
    elif retained:
        content = record['content']
        for suffix in ('a', 'b'):
            parts = []
            for part in content['example_parts']:
                if isinstance(part, str): parts.append(part); continue
                slot = content['slots'][part['slot']]
                value = ('2' if suffix == 'a' else '3') if slot['kind'] == 'number' else 'transfer_' + suffix
                if slot['kind'] == 'quoted': value += '.txt'
                parts.append(part['quote'] + value + part['quote'])
            trial = ''.join(parts); meaning = match(agent, trial)
            trials.append({'request': trial, 'canonical': meaning.get('canonical') if meaning else None,
                           'passed': bool(content['slots']) and bool(meaning) and meaning.get('status') != 'ambiguous_phrase'})
    after = agent.k.store.get('semantic', lesson['id'])
    transfer_refs = lesson.get('verified_transfers', [])
    verified = []
    for key in transfer_refs:
        episode = agent.k.store.get('episodic', key)
        if (episode and episode.get('outcome') == 'verified' and episode.get('evidence')
                and not (episode.get('tx_id') and agent.k.store.get('working', 'TASK_CORRECTION|' + episode['tx_id']))):
            task_context = agent.k.store.get('working', 'TASK_CONTEXT|' + episode['task_id']) or {}
            verified.append({'id': key, 'input': episode.get('resources', {}).get('input_fingerprint'),
                             'root': task_context.get('root'), 'entities': episode['intent'].get('entities', [])})
    input_ids = {item['input'] for item in verified} - {None, ''}
    situations = {canon([item['root'], item['entities']]) for item in verified}
    return {'structural_probes': trials, 'structural_passed': len(trials) == 2 and all(t['passed'] for t in trials),
            'transfer': verified, 'transfer_passed': len(input_ids) >= 2 and len(situations) >= 2,
            'retention_passed': retained and after == record,
            'scope': 'distinct_verified_local_inputs_and_entities', 'checked_sequence': agent.k.clock}


def companion_consolidate(agent, work_spec=None):
    return agent._brain_turn(lambda: _companion_consolidate(agent, work_spec))


def _companion_consolidate(agent, work_spec=None):
    """One finite <=30-second idle slice; promotion cites transfer and retention."""
    with _COMPANION_LOCK:
        _context(agent, writable=True)
        spec = {} if work_spec is None else work_spec
        if not isinstance(spec, dict) or set(spec) - {'max_seconds', 'max_lessons', 'max_workflows'}:
            raise ValueError('unknown companion consolidation bound')
        seconds = spec.get('max_seconds', 30); lessons = spec.get('max_lessons', 8); workflows = spec.get('max_workflows', 8)
        if type(seconds) not in (int, float) or not 0 < seconds <= 30: raise ValueError('idle slice must be at most 30 seconds')
        if any(type(v) is not int or not 0 <= v <= 32 for v in (lessons, workflows)): raise ValueError('invalid consolidation count bound')
        started = time.perf_counter(); state = _state(agent); enabled = agent.k.config['learning_enabled']
        before = capture_agent(agent); checks = []; promoted = []; promoted_workflows = []; measured = []
        try:
            pending_lessons = sorted((l for l in state['lessons'] if not l.get('superseded_by')),
                                     key=lambda l: (l.get('checks') is not None, (l.get('checks') or {}).get('checked_sequence', -1), l['id']))
            for lesson in pending_lessons[:lessons]:
                if time.perf_counter() - started >= seconds: break
                check = _lesson_checks(agent, lesson); checks.append(dict(check, id=lesson['id']))
                if enabled:
                    lesson['checks'] = check; lesson['promoted'] = check['transfer_passed'] and check['retention_passed']
                    if lesson['promoted']: promoted.append(lesson['id'])
            for key in agent.k.store.keys('procedural', 'TASK_SEQUENCE|')[:workflows]:
                if time.perf_counter() - started >= seconds: break
                sequence = agent.k.store.get('procedural', key)
                if not isinstance(sequence, dict) or len(sequence.get('actions', [])) < 2: continue
                episodes = [agent.k.store.get('episodic', 'TASK_EPISODE|' + t) for t in dict.fromkeys(sequence.get('inputs', {}).values())]
                passed = len(episodes) >= 2 and all(ep and ep.get('outcome') == 'verified' and ep.get('evidence')
                    and [a['kind'] for a in ep.get('actions', [])] == sequence['actions']
                    and not (ep.get('tx_id') and agent.k.store.get('working', 'TASK_CORRECTION|' + ep['tx_id'])) for ep in episodes)
                contexts = [agent.k.store.get('working', 'TASK_CONTEXT|' + ep['task_id']) or {} for ep in episodes if ep]
                roots = {context.get('root') for context in contexts}
                inputs = {ep.get('resources', {}).get('input_fingerprint') for ep in episodes if ep}
                situations = {canon([context.get('root'), ep['intent'].get('entities', [])])
                              for context, ep in zip(contexts, (e for e in episodes if e))}
                transfer = passed and len(inputs - {None, ''}) >= 2 and len(situations) >= 2
                retention = transfer and agent.k.store.get('procedural', key) == sequence
                check = {'id': key, 'transfer_passed': transfer, 'retention_passed': retention,
                         'independent_inputs': len(inputs - {None, ''}), 'roots': sorted(str(r) for r in roots if r is not None),
                         'evidence': ['TASK_EPISODE|' + ep['task_id'] for ep in episodes if ep]}
                measured.append(check)
                if enabled and transfer and retention:
                    promoted_workflows.append(key)
                    state['workflows'] = [w for w in state['workflows'] if w['id'] != key] + [check]
            elapsed = time.perf_counter() - started
            result = {'schema': 'projectx-companion-consolidation-v1', 'status': 'completed', 'success': True,
                      'learning_enabled': enabled, 'promoted': promoted, 'promoted_workflows': promoted_workflows,
                      'lesson_checks': checks, 'workflow_checks': measured, 'elapsed_seconds': elapsed,
                      'max_seconds': seconds, 'yielded': elapsed >= seconds, 'state_hash': agent.k.state_hash()}
            if enabled: _write(agent, state, 'companion_independent_transfer_retention', promoted + promoted_workflows or ['companion:bounded_retention'])
            result['state_hash'] = agent.k.state_hash()
            result['elapsed_seconds'] = time.perf_counter() - started
            return result
        except BaseException:
            restore_agent(agent, before)
            raise


def companion_lifecycle(agent, action, **options):
    """Public lifecycle adapter to the existing single-writer supervisor."""
    action = _text(action, 'companion action', 32).casefold()
    if action in ('consolidate', 'sleep'):
        if set(options) - {'work_spec'}: raise ValueError('unknown consolidation option')
        return companion_consolidate(agent, options.get('work_spec'))
    if action not in ('start', 'status', 'pause', 'resume', 'stop', 'step'):
        raise ValueError('companion action must be start, status, pause, resume, stop or step')
    mode = options.pop('mode', 'execute')
    if mode not in ('plan', 'execute'): raise ValueError('mode must be execute or plan')
    unknown = set(options) - {'brain_dir', 'resident', 'event_id'}
    if unknown: raise ValueError('unknown supervisor option: ' + ', '.join(sorted(unknown)))
    if 'resident' in options and type(options['resident']) is not bool:
        raise ValueError('resident must be Boolean')
    from xaip.cognition.autopilot import companion_supervisor
    if mode == 'plan':
        if action == 'step' and 'event_id' in options:
            event = options['event_id']
            if not isinstance(event, str) or not 1 <= len(event) <= 128:
                raise ValueError('event_id must be bounded text')
        # The native status facade validates bound-key/read authority and exact
        # brain options, then returns actual state without control writes/launch.
        supervisor = _plain(companion_supervisor(agent, 'status', **options))
        proposed = dict(options, action=action)
        if 'brain_dir' in proposed: proposed['brain_dir'] = str(proposed['brain_dir'])
        return {'schema': 'projectx-companion-lifecycle-preview-v1', 'status': 'planned',
                'success': True, 'validated': True, 'verified_success': False,
                'executed': False, 'running': False, 'pid': None, 'mode': mode,
                'action': action, 'proposed': proposed, 'supervisor': supervisor,
                'response': 'The companion ' + action + ' command is validated and ready for review; this preview performed no lifecycle action.'}
    return companion_supervisor(agent, action, **options)


def active_speech_phrases(agent):
    """Expose bounded authenticated lesson content for offline speech grammar."""
    from xaip.language.phrases import _valid_content, _valid_meaning_content
    _context(agent)
    contents = []
    keys = sorted(agent.k.store.keys('semantic', 'PHRASE|') + agent.k.store.keys('semantic', 'MEANING|'))
    for key in keys:
        record = agent.k.store.get('semantic', key)
        if (not isinstance(record, dict) or record.get('id') != key or not agent.mem.valid(record)
                or not isinstance(record.get('relations'), dict) or record['relations'].get('superseded_by')):
            continue
        content = record.get('content')
        validator = (_valid_content if key.startswith('PHRASE|') and record.get('type') == 'phrase_template'
                     else _valid_meaning_content if key.startswith('MEANING|') and record.get('type') == 'phrase_meaning'
                     else None)
        if validator is not None and validator(content): contents.append(copy.deepcopy(content))
        if len(contents) == 128: break
    return contents


def _supervisor_read(root, key):
    from xaip.cognition.autopilot import _supervisor_read as read
    return read(root, key)


def _supervisor_write(root, key, state):
    from xaip.cognition.autopilot import _supervisor_write as write
    return write(root, key, state)


class _ResidentCache:
    """Retain authenticated state until its checked file identity changes."""
    def __init__(self, root, key):
        from xaip import computer_tools
        self.root = computer_tools.checked_path(root, directory=True, must_exist=True)
        self.key = key
        self.key_stamp = computer_tools.companion_file_stamp(self.root, '.brain-key')
        self.supervisor_stamp = None; self.supervisor_state = None
        self.brain_stamp = None; self.agent = None

    def _key_current(self):
        from xaip import computer_tools
        stamp = computer_tools.companion_file_stamp(self.root, '.brain-key')
        if stamp != self.key_stamp:
            from xaip.cognition.brain_workspace import _key
            if not hmac.compare_digest(_key(self.root), self.key):
                raise PermissionError('resident brain authentication changed')
            self.key_stamp = stamp

    def supervisor(self):
        from xaip import computer_tools
        self._key_current()
        stamp = computer_tools.companion_file_stamp(self.root, '.companion-supervisor.json')
        if self.supervisor_state is None or stamp != self.supervisor_stamp:
            self.supervisor_state = _supervisor_read(self.root, self.key)
            self.supervisor_stamp = computer_tools.companion_file_stamp(self.root, '.companion-supervisor.json')
            if stamp != self.supervisor_stamp:
                self.supervisor_state = None; self.supervisor_stamp = None
                raise RuntimeError('resident control changed while being read')
        return self.supervisor_state

    def brain(self):
        from xaip import XAIP, computer_tools
        self._key_current()
        stamp = computer_tools.companion_file_stamp(self.root, 'brain.json')
        if self.agent is None or stamp != self.brain_stamp:
            self.agent = XAIP.open_brain(self.root)
            self.brain_stamp = computer_tools.companion_file_stamp(self.root, 'brain.json')
        return self.agent

    def write(self, state):
        from xaip import computer_tools
        self._key_current()
        _supervisor_write(self.root, self.key, state)
        self.supervisor_state = state
        self.supervisor_stamp = computer_tools.companion_file_stamp(self.root, '.companion-supervisor.json')

    def refreshed_brain(self):
        from xaip import computer_tools
        self.brain_stamp = computer_tools.companion_file_stamp(self.root, 'brain.json')


def _unchecked_learning(agent):
    state = agent.k.store.get('working', STATE_KEY) or {}
    if any(not lesson.get('superseded_by') and (lesson.get('checks') is None
               or set(lesson.get('verified_transfers', [])) !=
               {item['id'] for item in lesson.get('checks', {}).get('transfer', [])})
           for lesson in state.get('lessons', [])):
        return True
    retained = {item['id'] for item in state.get('workflows', [])}
    return any(key not in retained and (agent.k.store.get('procedural', key) or {}).get('promoted')
               for key in agent.k.store.keys('procedural', 'TASK_SEQUENCE|'))


def run_companion_process(brain_dir):
    """Poll controls by stat; unchanged idle ticks do no JSON/HMAC/write work."""
    import os
    from xaip import computer_tools
    from xaip.cognition.brain_workspace import _root, _key
    from xaip.cognition.autopilot import _goal_target, run_watch_cycle
    root = _root(brain_dir); cache = _ResidentCache(root, _key(root)); pid = os.getpid()
    with computer_tools.brain_writer_lock(root):
        state = cache.supervisor()
        if state['status'] == 'stopped': return 0
        agent = cache.brain()
        state.update(pid=pid, ready=True,
                     targets={g['name']: str(_goal_target(agent, g)) for g in agent.list_standing_goals() if g['enabled']})
        cache.write(state)
    next_poll = time.monotonic() + 5; next_scan = time.monotonic() + 60
    while True:
        try:
            state = cache.supervisor()
            if state['status'] == 'stopped' or state['pid'] not in (None, pid): return 0
            now = time.monotonic()
            if state['status'] == 'running' and (now >= next_poll or state['queue']):
                with computer_tools.brain_writer_lock(root, timeout_seconds=1):
                    state = cache.supervisor()
                    if state['status'] == 'stopped' or state['pid'] not in (None, pid): return 0
                    if state['status'] != 'running': continue
                    next_poll = now + 5
                    before_stamp = cache.brain_stamp; agent = cache.brain()
                    brain_changed = cache.brain_stamp != before_stamp
                    targets = ({g['name']: str(_goal_target(agent, g)) for g in agent.list_standing_goals() if g['enabled']}
                               if brain_changed else state.get('targets', {}))
                    metadata = {name: computer_tools.companion_metadata(target, max_files=256, max_bytes=4 * 1024 * 1024, with_fingerprint=False)
                                for name, target in targets.items()}
                    changed = metadata != state['metadata'] or targets != state.get('targets', {})
                    reconciliation = now >= next_scan
                    if reconciliation: next_scan = now + 60
                    if changed or brain_changed and targets or reconciliation and targets:
                        fingerprint = hashlib.sha256(canon(metadata).encode()).hexdigest()
                        event = fingerprint + (':brain:' + str(cache.brain_stamp['mtime_ns']) if brain_changed else '')
                        if reconciliation and targets: event += ':reconcile:' + str(state['revision'])
                        if event not in state['seen'] and not any(item['id'] == event for item in state['queue']):
                            if len(state['queue']) >= 32: raise ValueError('supervisor event queue is full')
                            state['queue'].append({'id': event})
                        state.update(metadata=metadata, targets=targets, last_scan=now)
                        cache.write(state)
                    if state['queue']:
                        event = state['queue'][0]['id']
                        state['decisions'] = (state['decisions'] + [time.monotonic() - now])[-64:]
                        result = run_watch_cycle(agent, root)
                        cache.refreshed_brain()
                        state['queue'].pop(0); state['seen'] = (state['seen'] + [event])[-64:]
                        state['last_result'] = {'status': result.get('status'), 'success': result.get('success'),
                                                'evidence': result.get('evidence', [])}
                        state['metadata'] = {name: computer_tools.companion_metadata(target, max_files=256, max_bytes=4 * 1024 * 1024, with_fingerprint=False)
                                             for name, target in targets.items()}
                        cache.write(state)
                    elif (reconciliation and not targets and cache.brain_stamp
                          and time.time_ns() - cache.brain_stamp['mtime_ns'] >= 60_000_000_000
                          and _unchecked_learning(agent)):
                        learning = agent.companion_consolidate({'max_seconds': 30, 'max_lessons': 8, 'max_workflows': 4})
                        cache.refreshed_brain()
                        state['last_learning'] = {'status': learning.get('status'), 'elapsed_seconds': learning.get('elapsed_seconds'),
                                                  'promoted_count': len(learning.get('promoted', []))}
                        cache.write(state)
        except PermissionError:
            return 1  # Changed authentication never signs state with the stale key.
        except (RuntimeError, TimeoutError):
            pass  # Foreground writer contention yields without changing authority.
        except Exception as error:
            with computer_tools.brain_writer_lock(root):
                state = cache.supervisor(); state['status'] = 'paused'
                state['last_result'] = {'status': 'owner_review_required', 'success': False, 'message': type(error).__name__}
                cache.write(state)
        # A one-second control bound avoids repeatedly walking the unchanged
        # authenticated paths four times per second between work deadlines.
        time.sleep(1.0)
