"""Bounded, deterministic phrase learning over the existing closed grammar.

Templates are lists of literal spans and typed slot references, never executable
format strings. Only values shared with canonical command arguments become slots.
Matching revalidates the rendered command and considers every stored template.
"""
from __future__ import annotations

import copy
import hashlib
import re

from xaip.kernel.kernel import canon, _check_json

_MAX_TEXT = 4096
_MAX_SLOTS = 16
_MAX_PHRASES = 256
_NUMBER = re.compile(r'(?<![\w.+-])[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?(?![\w.])')
_IDENTIFIER = re.compile(r'[a-zA-Z0-9_][a-zA-Z0-9_|-]*')
_QUERY_OPS = {'query_knowledge', 'memory_search'}
_MAX_MEANINGS = 128
_MEANING_HEAD = re.compile(r'^(selector|destination|constraint)\s*:\s*(.+)$', re.I)
_MEANING_ACTION = (r'(?:move|copy|put|place|sort|gather|collect|group|file|relocate|rename|'
                   r'inspect|list|show|display|enumerate|index|catalog|survey|find|read|'
                   r'report|count|compare|identify|ingest|load|quarantine|repair|fix|'
                   r'compose|write|produce|generate|save|create|make)')
_MEANING_CONSTRAINTS = {
    'keep originals': {'keep_originals': True},
    'keep backups': {'preserve_backups': True},
    'do not rename python files': {'preserve_python_names': True, 'rename_allowed': False},
    'quarantine nothing': {'no_quarantine': True},
    'do not change any source': {'no_target_changes': True},
}


def _quote_end(text, start):
    quote, index = text[start], start + 1
    while index < len(text):
        if text[index] == '\\':
            index += 2
            continue
        if text[index] == quote:
            return index + 1
        index += 1
    raise ValueError('phrase contains an unclosed quote')


def _quoted_spans(text):
    index = 0
    while index < len(text):
        char = text[index]
        if char in '\"\'' and not (char == "'" and index and text[index - 1].isalnum()):
            end = _quote_end(text, index)
            yield index, end, char, text[index + 1:end - 1]
            index = end
        else:
            index += 1


def _normalize(text):
    if not isinstance(text, str):
        raise TypeError('phrase must be text')
    if not text.strip() or len(text) > _MAX_TEXT:
        raise ValueError('phrase must be nonempty and at most 4096 characters')
    if any(ord(char) < 32 and char != '\t' or ord(char) == 127 for char in text):
        raise ValueError('phrase contains a control character')
    # Normalize separators only; quoted whitespace is a payload, not syntax.
    parts, last = [], 0
    for start, end, _, _ in _quoted_spans(text):
        parts.append(re.sub(r'\s+', ' ', text[last:start]))
        parts.append(text[start:end])
        last = end
    parts.append(re.sub(r'\s+', ' ', text[last:]))
    return ''.join(parts).strip()


def _compile(canonical):
    from xaip.instructions import compile_clause, split_clauses
    from xaip.language.interface import parse
    native = re.match(r'^projectx\s+(.+)$', canonical, re.I)
    if native:
        from xaip.language.native_cortex import eligible_task
        task = native[1]
        if not eligible_task(task):
            raise ValueError('native phrase must name a ProjectX task')
        # Quoted values remain typed slots; actual entities and every material
        # clause are checked by the same task compiler at invocation time.
        return 'projectx', 'projectx', (task, *(value for _, _, _, value in _quoted_spans(task)))
    if re.match(r'^(?:pursue\s+)?mission\s+\S',canonical,re.I):
        return 'instruction','pursue_mission',(canonical,)
    if len(split_clauses(canonical)) != 1:
        raise ValueError('canonical phrase must be a single command')
    prepared = compile_clause(canonical, None, False)
    if prepared is not None:
        return 'instruction', prepared[0], prepared[1]
    intent, groups = parse(canonical)
    if intent is None:
        raise ValueError('canonical utterance is not a deterministic XAIP command')
    return 'language', intent, groups


def _leaves(value):
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from _leaves(item)
    elif isinstance(value, str) and value:
        yield value
    elif type(value) in (int, float):
        yield value


def _argument_spans(text, compiled):
    """Locate parsed arguments from the right, avoiding command keywords.

    Quote tokens remain indivisible and decimal/sign tokens retain their lexical
    spelling even when the instruction compiler returns an integer.
    """
    quoted = list(_quoted_spans(text))
    occupied = []
    result = []
    for value in reversed(list(_leaves(compiled[2]))):
        candidates = []
        if isinstance(value, str):
            for start, end, quote, raw in quoted:
                if raw == value or compiled[0] == 'language' and raw.casefold() == value.casefold():
                    candidates.append((start, end, 'quoted', raw, quote))
            for found in re.finditer(re.escape(value), text, re.IGNORECASE if compiled[0] == 'language' else 0):
                start, end = found.span()
                if any(start < qend and end > qstart for qstart, qend, _, _ in quoted):
                    continue
                if (start and (text[start - 1].isalnum() or text[start - 1] in '_|-')
                        or end < len(text) and (text[end].isalnum() or text[end] in '_|-')):
                    continue
                kind = 'query' if compiled[1] in _QUERY_OPS and end == len(text) else 'identifier'
                if kind == 'identifier' and _IDENTIFIER.fullmatch(found.group()) is None:
                    kind = 'text'
                candidates.append((start, end, kind, found.group(), ''))
        else:
            for found in _NUMBER.finditer(text):
                if any(found.start() < end and found.end() > start for start, end, _, _ in quoted):
                    continue
                try:
                    equal = float(found.group()) == value
                except (ValueError, OverflowError):
                    equal = False
                if equal:
                    candidates.append((*found.span(), 'number', found.group(), ''))
        candidates = [item for item in candidates
                      if not any(item[0] < end and item[1] > start for start, end in occupied)]
        if candidates:
            chosen = max(candidates, key=lambda item: (item[0], item[1]))
            result.append(chosen)
            occupied.append(chosen[:2])
    return sorted(result)


def _shared_spans(text, kind, value):
    quoted = list(_quoted_spans(text))
    result = [(start, end, quote) for start, end, quote, raw in quoted if raw == value]
    for found in re.finditer(re.escape(value), text):
        start, end = found.span()
        if any(start < qend and end > qstart for qstart, qend, _, _ in quoted):
            continue
        if (start and (text[start - 1].isalnum() or text[start - 1] in '_|.-')
                or end < len(text) and (text[end].isalnum() or text[end] in '_|.-')):
            continue
        if (kind in ('query', 'text') or kind == 'quoted' and _IDENTIFIER.fullmatch(value) is None) and end != len(text):
            continue
        result.append((start, end, ''))
    return result


def _parts(text, spans):
    parts, last = [], 0
    for start, end, index, quote in sorted(spans):
        if start < last:
            raise ValueError('overlapping phrase slots')
        if start > last:
            parts.append(text[last:start])
        parts.append({'slot': index, 'quote': quote})
        last = end
    if last < len(text):
        parts.append(text[last:])
    return parts


def _template(example, canonical, compiled):
    slots, example_spans, canonical_spans = [], [], []
    bindings = {}
    arguments = _argument_spans(canonical, compiled)
    # A shared number can occupy only part of a query argument. Prefer a whole
    # shared query first; otherwise extract its numeric lexical spans.
    candidates = list(arguments)
    for start, end, kind, _, _ in arguments:
        if kind in ('query', 'text'):
            for found in _NUMBER.finditer(canonical[start:end]):
                candidates.append((start + found.start(), start + found.end(), 'number', found.group(), ''))
    for start, end, kind, value, quote in sorted(candidates, key=lambda item: (item[0], -item[1])):
        if any(start < old[1] and end > old[0] for old in canonical_spans):
            continue
        shared = _shared_spans(example, kind, value)
        shared = [item for item in shared if not any(item[0] < old[1] and item[1] > old[0]
                                                   for old in example_spans)]
        identity = kind, value
        if identity in bindings:
            canonical_spans.append((start, end, bindings[identity], quote))
            continue
        if not shared:
            continue
        # A quote-delimited source payload must remain quote-delimited when
        # inserted into an originally unquoted command argument.
        target_quote = quote or ('"' if kind != 'number' and any(item[2] for item in shared) else '')
        index = len(slots)
        if index >= _MAX_SLOTS:
            raise ValueError('phrase supports at most sixteen shared slots')
        bindings[identity] = index
        slots.append({'name': 'slot' + str(index), 'kind': kind, 'value': value})
        example_spans.extend((s, e, index, q) for s, e, q in shared)
        canonical_spans.append((start, end, index, target_quote))
    return _parts(example, example_spans), _parts(canonical, canonical_spans), slots


def _display(parts):
    return ''.join(part if isinstance(part, str) else '{slot' + str(part['slot']) + '}' for part in parts)


def _identity(example_parts, canonical_parts, slots):
    # Samples are evidence, not template identity: teaching the same shape with
    # another argument must not create a duplicate durable record.
    folded = [part.casefold() if isinstance(part, str) else part for part in example_parts]
    return 'PHRASE|' + hashlib.sha256(canon([folded, canonical_parts, [s['kind'] for s in slots]]).encode()).hexdigest()[:16]


def teach_phrase(agent, example_utterance, canonical_utterance, *, mode='execute'):
    """Validate one reusable phrase; a plan returns its derivation without learning."""
    if mode not in ('plan', 'execute'): raise ValueError('teaching mode must be execute or plan')
    context = getattr(agent, '_projectx_context', None)
    if mode != 'plan' and context and context['read_only']:
        raise PermissionError('a read-only brain cannot learn phrases')
    example, canonical = _normalize(example_utterance), _normalize(canonical_utterance)
    meaning = _MEANING_HEAD.fullmatch(canonical)
    if meaning:
        return _teach_meaning(agent, example, meaning[1].casefold(), meaning[2], mode=mode)
    compiled = _compile(canonical)
    example_parts, canonical_parts, slots = _template(example, canonical, compiled)
    phrase_id = _identity(example_parts, canonical_parts, slots)
    content = {'format_version': 1, 'example': example, 'canonical': canonical,
               'example_template': _display(example_parts), 'canonical_template': _display(canonical_parts),
               'example_parts': example_parts, 'canonical_parts': canonical_parts, 'slots': slots,
               'route': compiled[0], 'operation': compiled[1],
               'keywords': [part.casefold() for part in example_parts if isinstance(part, str)]}
    _check_json(content)
    agent.k.store.verify_integrity()
    existing = agent.k.store.get('semantic', phrase_id)
    if existing is not None and (not isinstance(existing, dict) or not isinstance(existing.get('relations'), dict)
                                 or not agent.mem.valid(existing) or not _valid_content(existing.get('content'))):
        raise ValueError('existing phrase record is invalid or has been revoked')
    enabled = agent.k.config['learning_enabled']
    if existing is None and enabled:
        if len(agent.k.store.keys('semantic', 'PHRASE|')) >= _MAX_PHRASES:
            raise ValueError('phrase library supports at most 256 records')
    if mode == 'plan':
        return {'status': 'planned', 'stored': False, 'validated': True,
                'phrase_id': phrase_id, 'example_template': content['example_template'],
                'canonical_template': content['canonical_template'], 'slots': copy.deepcopy(slots),
                'state_hash': agent.k.state_hash()}
    if existing is None and enabled:
        agent.mem.store('LEARNING', 'semantic', 'phrase_template', content,
                        source='user_taught_phrase', provenance=['phrase:' + phrase_id],
                        reason='phrase_taught', key=phrase_id)
    stored = existing is not None or enabled
    return {'status': 'taught' if enabled else 'learning_disabled', 'stored': stored, 'validated': True,
            'phrase_id': phrase_id, 'example_template': content['example_template'],
            'canonical_template': content['canonical_template'], 'slots': copy.deepcopy(slots),
            'state_hash': agent.k.state_hash()}


def _meaning_content(alias, kind, value):
    """Derive a bounded explicit semantic rule without observing any workspace."""
    alias, value = _normalize(alias), _normalize(value)
    connective_words = (re.sub(r'^(?:with|using)\s+', '', alias, flags=re.I)
                        if kind == 'constraint' else alias)
    if (len(alias) > 128 or re.fullmatch(r'[^\W\d_][\w-]*(?: [^\W\d_][\w-]*){0,7}', alias) is None
            or re.search(r'\b(?:and|or|then|if|unless|when|with|using|into|under|to|in)\b', connective_words, re.I)):
        raise ValueError('A reusable meaning requires one to eight literal words, without command connectives.')
    constraints = {}
    if kind == 'selector':
        from xaip.language.native_cortex import prevalidate_selector
        semantic_value = prevalidate_selector(value)
    elif kind == 'destination':
        quoted = list(_quoted_spans(value))
        if len(quoted) != 1 or quoted[0][:2] != (0, len(value)):
            raise ValueError('A reusable destination requires one quoted relative folder.')
        semantic_value = quoted[0][3]
        parts = semantic_value.replace('\\', '/').split('/')
        if (not semantic_value or semantic_value != semantic_value.strip()
                or any(part in ('', '.', '..') for part in parts)
                or any(char in semantic_value for char in ':<>|?*"\'') or len(semantic_value) > 256):
            raise ValueError('A reusable destination must stay inside a named relative folder.')
    elif kind == 'constraint':
        value = value.casefold()
        synonyms = {'preserve originals': 'keep originals', 'retain originals': 'keep originals',
                    'preserve backups': 'keep backups', 'retain backups': 'keep backups',
                    'leave all files untouched': 'do not change any source'}
        value = synonyms.get(value, value)
        if value not in _MEANING_CONSTRAINTS:
            raise ValueError('Unsupported reusable constraint; specify keep originals, keep backups, a Python naming prohibition, quarantine nothing or source preservation.')
        constraints = copy.deepcopy(_MEANING_CONSTRAINTS[value])
        semantic_value = copy.deepcopy(constraints)
    else:
        raise ValueError('Unknown reusable meaning type.')
    return {'format_version': 1, 'alias': alias, 'kind': kind, 'canonical': value,
            'value': semantic_value, 'constraints': constraints,
            'applicability': {'position': kind, 'scope': 'explicit_alias', 'generalized': False},
            'keywords': [alias.casefold()]}


def _meaning_identity(content):
    return 'MEANING|' + hashlib.sha256(canon([content['alias'].casefold(), content['kind'],
                                             content['canonical'], content['value']]).encode()).hexdigest()[:16]


def _valid_meaning_content(content):
    try:
        return (isinstance(content, dict) and content == _meaning_content(content['alias'], content['kind'], content['canonical']))
    except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
        return False


def _teach_meaning(agent, alias, kind, value, *, mode='execute'):
    content = _meaning_content(alias, kind, value)
    _check_json(content)
    meaning_id = _meaning_identity(content)
    agent.k.store.verify_integrity()
    existing = agent.k.store.get('semantic', meaning_id)
    if existing is not None and (not isinstance(existing, dict) or existing.get('id') != meaning_id
                                or existing.get('type') != 'phrase_meaning'
                                or not isinstance(existing.get('relations'), dict)
                                or not agent.mem.valid(existing) or not _valid_meaning_content(existing.get('content'))):
        raise ValueError('Existing meaning record is invalid or has been revoked.')
    enabled = agent.k.config['learning_enabled']
    if existing is None and enabled:
        if len(agent.k.store.keys('semantic', 'MEANING|')) >= _MAX_MEANINGS:
            raise ValueError('Meaning library supports at most 128 records.')
    receipt = {'status': 'planned' if mode == 'plan' else 'taught' if enabled else 'learning_disabled',
               'stored': False if mode == 'plan' else existing is not None or enabled, 'validated': True,
               'phrase_id': meaning_id, 'meaning_id': meaning_id, 'kind': kind,
               'example_template': alias, 'canonical_template': kind + ': ' + content['canonical'], 'slots': []}
    if kind == 'selector': receipt['selector'] = copy.deepcopy(content['value'])
    if mode == 'plan': return dict(receipt, state_hash=agent.k.state_hash())
    if existing is None and enabled:
        agent.mem.store('LEARNING', 'semantic', 'phrase_meaning', content,
                        source='user_taught_meaning', provenance=['meaning:' + meaning_id],
                        reason='meaning_taught', key=meaning_id)
    return dict(receipt, state_hash=agent.k.state_hash())


def _meaning_spans(text, alias, start=0, end=None):
    end = len(text) if end is None else end
    quoted = list(_quoted_spans(text))
    pattern = r'(?<![\w./\\-])' + re.escape(alias) + r'(?![\w./\\-])'
    return [(m.start(), m.end()) for m in re.finditer(pattern, text, re.I)
            if start <= m.start() and m.end() <= end
            and not any(m.start() < qe and m.end() > qs for qs, qe, _, _ in quoted)]


def _meaning_regions(clause):
    """Expose semantic argument positions; query subjects and write payloads are excluded."""
    from xaip.instructions import _outside_quotes
    opening = re.match(r'^' + _MEANING_ACTION + r'\s+', clause, re.I)
    if opening is None:
        return []
    verb = opening[0].strip().casefold()
    if verb in ('show', 'list') and any(_outside_quotes(clause, match.start())
                                      for match in re.finditer(r'\b(?:claims?|facts?|remembered|evidence|settled|source|cap)\b', clause, re.I)):
        return []
    if verb in ('move', 'copy', 'put', 'place', 'sort', 'gather', 'collect', 'group', 'file', 'relocate', 'rename'):
        connective = next((m for m in re.finditer(r'\s+(?:together\s+)?(?:into|under|beneath|to|in)\s+', clause, re.I)
                           if m.start() >= opening.end() and _outside_quotes(clause, m.start())), None)
        if connective:
            return [('selector', opening.end(), connective.start()), ('destination', connective.end(), len(clause))]
        return [('selector', opening.end(), len(clause))]
    if verb in ('compose', 'write', 'produce', 'generate', 'save', 'create', 'make'):
        report = re.match(r'^(?:compose|write|produce|generate|save|create)\s+(?:(?:a|the)\s+)?(?:(?:local|workspace)\s+)*(?:report|dossier)'
                          r'(?:\s+about\s+(?:this|the)\s+(?:folder|workspace)|\s+from\s+(?:"[^"\n]+"|\'[^\'\n]+\'|[\w./\\-]+))?'
                          r'\s+(?:to|into|at|as|named|in)\s+', clause, re.I)
        folder = re.match(r'^(?:create|make)\s+(?:a\s+)?(?:folder|directory)\s+(?:named\s+)?', clause, re.I)
        head = report or folder
        return [('destination', head.end(), len(clause))] if head else []
    # An observation or ingestion can have a type selector, but material
    # content tests and their payloads never acquire this substitution scope.
    end = len(clause)
    material = next((m for m in re.finditer(r'\s+(?:contains|containing|says|saying|only\s+if|provided|unless|excluding|except)\b', clause, re.I)
                     if _outside_quotes(clause, m.start())), None)
    if material: end = material.start()
    return [('selector', opening.end(), end)]


def compose_meanings(agent, text):
    """Pure authenticated recall; fresh observations ground the returned grammar.

    Explicit aliases are substituted only at supported argument positions.
    No examples are inferred, generalized, credited or persisted by this call.
    """
    original = _normalize(text)
    agent.k.store.verify_integrity()
    receipt = {'canonical': original, 'evidence': [], 'clarification': None, 'constraints': {}}
    whole = match(agent, original)
    if whole:
        receipt['whole_phrase'] = copy.deepcopy(whole)
        for key in whole['phrase_ids']:
            record = agent.k.store.get('semantic', key)
            receipt['evidence'].append({'id': key, 'kind': 'whole_phrase',
                                        'canonical': record['content']['canonical'], 'source': record['source'],
                                        'provenance': list(record['provenance']),
                                        'applicability': {'position': 'whole_phrase', 'scope': 'explicit_template'}})
    if whole and whole.get('status') == 'ambiguous_phrase':
        receipt['clarification'] = 'The taught whole phrase has conflicting meanings. Select its exact canonical command.'
        return receipt
    normalized = original
    if whole:
        normalized = re.sub(r'^projectx\s+', '', whole['canonical'], flags=re.I)
    from xaip.language.task_semantics import normalize_task_opening
    from xaip.language.native_cortex import _split, normalize_action_typos
    normalized = normalize_action_typos(normalize_task_opening(normalized))
    records, inactive = [], []
    for key in sorted(agent.k.store.keys('semantic', 'MEANING|'))[:_MAX_MEANINGS]:
        record = agent.k.store.get('semantic', key)
        if (isinstance(record, dict) and record.get('id') == key and record.get('type') == 'phrase_meaning'
                and isinstance(record.get('relations'), dict)
                and _valid_meaning_content(record.get('content')) and key == _meaning_identity(record['content'])):
            (records if agent.mem.valid(record) else inactive).append(record)
    active_aliases = {(record['content']['alias'].casefold(), record['content']['kind']) for record in records}
    for record in inactive:
        content = record['content']
        if (content['alias'].casefold(), content['kind']) in active_aliases: continue
        for clause, _, _ in _split(normalized):
            spans = []
            if content['kind'] == 'constraint':
                spans = [(start, end) for start, end in _meaning_spans(clause, content['alias'])
                         if end == len(clause) and (start == 0 or any(b == len(clause[:start].rstrip())
                            for _, _, b in _meaning_regions(clause[:start].rstrip())))]
            else:
                for kind, start, end in _meaning_regions(clause):
                    if kind == content['kind']:
                        spans.extend(_meaning_spans(clause, content['alias'], start, end))
            if spans:
                receipt['clarification'] = 'The taught ' + content['kind'] + ' meaning of "' + content['alias'] + '" was revoked. Select an active meaning or an exact quoted literal.'
                receipt['evidence'].append({'id': record['id'], 'alias': content['alias'], 'kind': content['kind'],
                                           'source': record['source'], 'provenance': list(record['provenance']),
                                           'applicability': copy.deepcopy(content['applicability']), 'applied': False})
                return receipt
    if not records:
        receipt['canonical'] = normalized
        return receipt
    evidence = list(receipt['evidence']); constraints = {}; output = []

    def select(candidates, alias):
        meanings = {canon([r['content']['kind'], r['content']['value']]) for r in candidates}
        if len(meanings) > 1:
            for record in candidates:
                applied(record, (0, len(normalized)))
            raise ValueError('The taught meaning of "' + alias + '" conflicts. Select one exact ' + candidates[0]['content']['kind'] + ' meaning.')
        return candidates

    def applied(record, span):
        content = record['content']
        evidence.append({'id': record['id'], 'alias': content['alias'], 'kind': content['kind'],
                         'canonical': content['canonical'], 'value': copy.deepcopy(content['value']),
                         'source': record['source'], 'provenance': list(record['provenance']),
                         'applicability': copy.deepcopy(content['applicability']), 'span': list(span)})
        for key, value in content['constraints'].items():
            if key in constraints and constraints[key] != value:
                raise ValueError('The taught constraints conflict. Select one complete source-preservation rule.')
            constraints[key] = value

    try:
        for clause, _, _ in _split(normalized):
            suffixes = []
            # A constraint can stand alone or follow a supported task argument.
            # Query subjects and unrecognized write payloads are never suffixes.
            for _ in range(16):
                candidates = []
                for record in records:
                    content = record['content']
                    if content['kind'] != 'constraint': continue
                    for start, end in _meaning_spans(clause, content['alias']):
                        if end != len(clause): continue
                        prefix = clause[:start].rstrip()
                        if not prefix or any(end == len(prefix) for _, _, end in _meaning_regions(prefix)):
                            candidates.append((start, record))
                if not candidates: break
                start = min(item[0] for item in candidates)
                selected = [r for s, r in candidates if s == start]
                select(selected, selected[0]['content']['alias'])
                for record in selected: applied(record, (start, len(clause)))
                suffixes.insert(0, selected[0]['content']['canonical'])
                clause = re.sub(r'\s+(?:with|using|while|and)$', '', clause[:start].rstrip(), flags=re.I).rstrip(' ,')
                if not clause: break
            replacements = []
            for kind, start, end in _meaning_regions(clause):
                for record in records:
                    content = record['content']
                    if content['kind'] != kind: continue
                    for a, b in _meaning_spans(clause, content['alias'], start, end):
                        replacements.append((a, b, record))
            groups = {}
            for start, end, record in replacements:
                groups.setdefault((start, end), []).append(record)
            ordered = sorted(groups)
            if any(b > c for (a, b), (c, d) in zip(ordered, ordered[1:])):
                raise ValueError('The taught aliases overlap. Select the exact meaning to use in this task.')
            for start, end in reversed(ordered):
                selected = select(groups[(start, end)], groups[(start, end)][0]['content']['alias'])
                for record in selected: applied(record, (start, end))
                clause = clause[:start] + selected[0]['content']['canonical'] + clause[end:]
            output.extend(([clause] if clause else []) + suffixes)
    except ValueError as error:
        receipt['clarification'] = str(error)
        receipt['evidence'] = [dict(item, applied=False) for item in evidence]
        return receipt
    canonical = '; '.join(output)
    if len(canonical) > _MAX_TEXT:
        receipt['clarification'] = 'The composed task exceeds 4096 characters. Select a smaller complete task.'
        return receipt
    # With no applied meaning, preserve the original separators and payloads.
    receipt.update(canonical=canonical if evidence != receipt['evidence'] else normalized,
                   evidence=evidence, constraints=constraints)
    return receipt


def _valid_content(content):
    """Reconstruct the derivation instead of trusting persisted regex/code."""
    if not isinstance(content, dict) or content.get('format_version') != 1:
        return False
    try:
        example, canonical = _normalize(content['example']), _normalize(content['canonical'])
        compiled = _compile(canonical)
        ep, cp, slots = _template(example, canonical, compiled)
        return (content.get('example_parts') == ep and content.get('canonical_parts') == cp
                and content.get('slots') == slots and content.get('route') == compiled[0]
                and content.get('operation') == compiled[1])
    except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
        return False


def _pattern(content):
    parts = []
    for part in content['example_parts']:
        if isinstance(part, str):
            parts.append(re.escape(part))
        else:
            kind = content['slots'][part['slot']]['kind']
            if part['quote']:
                parts.append(r'(\"(?:\\.|[^\"\\])*\"|\'(?:\\.|[^\'\\])*\')')
            elif kind == 'number':
                parts.append(r'([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)')
            elif kind == 'identifier' or kind == 'quoted' and _IDENTIFIER.fullmatch(content['slots'][part['slot']]['value']):
                parts.append(r'([a-zA-Z0-9_][a-zA-Z0-9_|-]*)')
            else:
                # A query slot is always a tail, so this has no combinatorial
                # backtracking with subsequent variable-width captures.
                parts.append(r'(.+)')
    return ''.join(parts)


def _render(content, groups):
    values, position = {}, 0
    for part in content['example_parts']:
        if isinstance(part, str):
            continue
        value = groups[position]
        position += 1
        index = part['slot']
        if part['quote']:
            value = value[1:-1]
        if not value or index in values and values[index] != value:
            return None
        values[index] = value
    parts = []
    for part in content['canonical_parts']:
        if isinstance(part, str):
            parts.append(part)
            continue
        value, quote = values[part['slot']], part['quote']
        if quote:
            # Preserve lexical payloads; reject a cross-delimiter substitution
            # that would change quote structure instead of guessing an escape.
            try:
                if _quote_end(quote + value + quote, 0) != len(value) + 2:
                    return None
            except ValueError:
                return None
            value = quote + value + quote
        parts.append(value)
    return ''.join(parts), values


def match(agent, text):
    """Return None, one canonical command, or an ambiguous_phrase receipt."""
    try:
        normalized = _normalize(text)
    except (ValueError, TypeError):
        return None
    agent.k.store.verify_integrity()
    results, interpretations = [], set()
    for key in sorted(agent.k.store.keys('semantic', 'PHRASE|'))[:_MAX_PHRASES]:
        record = agent.k.store.get('semantic', key)
        if (not isinstance(record, dict) or record.get('id') != key
                or record.get('type') != 'phrase_template' or not isinstance(record.get('relations'), dict)
                or not agent.mem.valid(record) or not _valid_content(record.get('content'))):
            continue
        content = record['content']
        if key != _identity(content['example_parts'], content['canonical_parts'], content['slots']):
            continue
        found = re.fullmatch(_pattern(content), normalized, re.IGNORECASE)
        if not found:
            continue
        rendered = _render(content, found.groups())
        if rendered is None:
            continue
        canonical, values = rendered
        try:
            compiled = _compile(_normalize(canonical))
        except (ValueError, TypeError, OverflowError, RecursionError):
            continue
        if compiled[:2] != (content['route'], content['operation']):
            continue
        interpretations.add(canon(compiled))
        results.append({'id': key, 'canonical': canonical,
                        'slots': {content['slots'][index]['name']: value for index, value in values.items()}})
    if not results:
        return None
    phrase_ids = [item['id'] for item in results]
    if len(interpretations) > 1:
        return {'status': 'ambiguous_phrase', 'matches': results, 'phrase_ids': phrase_ids}
    return dict(results[0], phrase_ids=phrase_ids)


def _read_teaching_quote(text, start):
    if start >= len(text) or text[start] not in '\"\'':
        raise ValueError('teaching requires two quoted utterances')
    end = _quote_end(text, start)
    raw, quote = text[start + 1:end - 1], text[start]
    # Decode only the outer quote layer. Unknown escapes (Windows paths, regex
    # payloads) retain their slash rather than passing through unicode_escape.
    value, index = [], 0
    while index < len(raw):
        if raw[index] == '\\' and index + 1 < len(raw) and raw[index + 1] in (quote, '\\'):
            value.append(raw[index + 1])
            index += 2
        else:
            value.append(raw[index])
            index += 1
    return ''.join(value), end


def parse_teaching(text):
    """Parse teach "..." -> "..." / when I say "..." I mean "...".

    Nonteaching input returns None; a malformed teaching input raises ValueError.
    """
    if not isinstance(text, str):
        raise TypeError('teaching instruction must be text')
    text = text.strip()
    start = re.match(r'(teach\b|when\s+i\s+say\b)\s*', text, re.IGNORECASE)
    if start is None:
        return None
    if len(text) > _MAX_TEXT * 2 + 64 or any(char in '\r\n\x00' for char in text):
        raise ValueError('invalid or oversized teaching instruction')
    example, end = _read_teaching_quote(text, start.end())
    separator = r'\s*->\s*' if start.group(1).casefold() == 'teach' else r'\s+i\s+mean\s+'
    middle = re.match(separator, text[end:], re.IGNORECASE)
    if middle is None:
        raise ValueError('teaching requires -> or I mean between utterances')
    canonical, end = _read_teaching_quote(text, end + middle.end())
    if text[end:].strip():
        raise ValueError('unexpected text after teaching instruction')
    return example, canonical
