"""Pure, complete workspace language productions; no environment operations."""
from __future__ import annotations

import re


LITERAL = r'(?:"[^"\n]+"|\'[^\'\n]+\'|[^\s,;"\']+\.[A-Za-z0-9]{1,12})'
TERM = r'(?:"[^"\n]+"|\'[^\'\n]+\'|[\w.*?-]+)'
CARDINALS = dict(zip(('zero one two three four five six seven eight nine ten eleven twelve '
                      'thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty').split(), range(21)))


def cardinal(value):
    result = int(value) if re.fullmatch(r'\d+', value) else CARDINALS.get(value.casefold())
    if result is None or not 0 <= result <= 4096:
        raise ValueError('State a bounded nonnegative integer count.')
    return result


def normalize_workspace_task(text):
    """Consume complete structural wrappers before ordinary clause splitting."""
    constraints = {}
    text = re.sub(r'^before\s+(?:touching|changing)\s+anything,\s*(?=(?:count|list|inspect)\b)', '', text, flags=re.I)
    ordered = re.fullmatch(r'(?:file|move|place)\s+(?:the\s+)?(\d+|[A-Za-z]+)\s+named\s+items\s+in\s+this\s+order:\s*(.+?)'
                           r'\.\s*stop\s+before\s+the\s+next\s+item\s+if\s+a\s+destination\s+conflicts\.?', text, re.I)
    if ordered:
        from xaip.instructions import _outside_quotes
        names = []; start = 0
        for separator in re.finditer(r',\s*(?:and\s+)?|\s+and\s+', ordered[2], re.I):
            if _outside_quotes(ordered[2], separator.start()):
                names.append(ordered[2][start:separator.start()]); start = separator.end()
        names.append(ordered[2][start:])
        if len(names) != cardinal(ordered[1]) or not 1 <= len(names) <= 64:
            raise ValueError('The ordered item count must match the complete stated selections.')
        clauses = []
        for name in names:
            item = re.fullmatch(r'(' + LITERAL + r')\s+(?:in|into|under|to)\s+(.+)', name.strip(), re.I)
            if item is None: raise ValueError('Pair every ordered item with one literal destination.')
            clauses.append('Move ' + item[1] + ' into ' + item[2])
        text = ' then '.join(clauses)
        constraints.update(ordered_partial=True, stop_on_conflict=True)
    # A complete explicit units definition supplies the conversion itself.
    sized = re.fullmatch(r'among\s+files\s+at\s+the\s+root,\s*(?:report|show|list)\s+those\s+over\s+'
                         r'(\d+|[A-Za-z]+)\s+(\w+);\s*use\s+1\s+\2\s*=\s*(\d+)\s+bytes\s+and\s+'
                         r'omit\s+anything\s+inside\s+projects\.?', text, re.I)
    if sized:
        bound = cardinal(sized[1]) * int(sized[3])
        if not 1 <= bound <= 2**63 - 1: raise ValueError('State a positive bounded byte size.')
        text = 'List root-level files larger than ' + str(bound) + ' bytes'
    empty = re.fullmatch(r'((?:if|when)\s+.+?\s+is\s+empty,\s*quarantine\s+.+?)(?:;\s*otherwise\s+'
                         r'leave\s+everything\s+unchanged)\.?', text, re.I)
    if empty: text = empty[1]
    confirmed = re.fullmatch(r'(quarantine\s+(' + LITERAL + r'))\s+only\s+after\s+confirming\s+that\s+'
                             r'it\s+contains\s+(the\s+word\s+|the\s+literal\s+text\s+)(' + TERM + r')(.*)', text, re.I)
    if confirmed:
        text = confirmed[1] + ' only if ' + confirmed[2] + ' contains ' + confirmed[3] + confirmed[4] + confirmed[5]
    return text, constraints


def normalize_workspace_clause(clause):
    count = re.match(r'^(if\s+(?:the|that|this|the observed)\s+count\s+(?:equals|is equal to|is|is at least|is at most|is greater than|is less than)\s+)'
                     r'(\d+|[A-Za-z]+)(,\s*.*)$', clause, re.I)
    if count: clause = count[1] + str(cardinal(count[2])) + count[3]
    clause = re.sub(r'^if\s+the\s+count\s+(?=(?:equals|is)\b)', 'if that count ', clause, flags=re.I)
    explanatory_exclusion = re.fullmatch(r'(remember\s+.+?\s+from\s+' + LITERAL + r'),\s*excluding\s+('
                                         + LITERAL + r')\s+even\s+though\s+it\s+mentions\s+the\s+same\s+[\w -]+', clause, re.I)
    if explanatory_exclusion:
        clause = explanatory_exclusion[1] + ', excluding ' + explanatory_exclusion[2]
    creation = re.fullmatch(r'create\s+a\s+(.+?)\s+folder\s+for\s+(' + LITERAL + r')', clause, re.I)
    if creation: return 'Move ' + creation[2] + ' into ' + creation[1]
    return clause


def bounded_excerpt(clause, select, positive):
    match = re.fullmatch(r'(?:read|show|display)\s+(?:only\s+)?(?:the\s+)?first\s+(\d+|[A-Za-z]+)\s+lines?\s+'
                         r'(?:of|from)\s+(' + LITERAL + r')\s+and\s+(?:say|tell me)\s+whether\s+(' + TERM + r')\s+'
                         r'(?:occurs|appears)\s+in\s+that\s+bounded\s+excerpt', clause, re.I)
    if match is None: return None
    return {'kind': 'inspect', 'operation': 'lines', 'paths': select(match[2]),
            'line_limit': positive(match[1]), 'line_terms': [match[3].strip('"\'')],
            'line_mode': 'excerpt', 'request': clause}


def inventory_sets(clause, workspace):
    match = re.fullmatch(r'(?:give me|provide)\s+a\s+(?:compact\s+)?inventory:\s*(.+?),\s*as\s+'
                         r'(\d+|[A-Za-z]+)\s+separate\s+lists', clause, re.I)
    if match is None: return None
    items = re.split(r',\s*(?:and\s+)?|\s+and\s+', match[1])
    operations = []
    for item in items:
        item = re.sub(r'^(?:all|every|the)\s+', '', item.strip(), flags=re.I).casefold()
        names = {'empty directories': 'empty_directories', 'zero-byte files': 'zero_byte_files',
                 'duplicate groups': 'duplicates', 'duplicate group': 'duplicates'}
        if item not in names: raise ValueError('Select complete supported inventory sets.')
        operations.append(names[item])
    if len(operations) != cardinal(match[2]) or len(set(operations)) != len(operations):
        raise ValueError('Each inventory list must name one distinct observed set.')
    return {'kind': 'inspect', 'operation': 'inventory_sets', 'paths': list(workspace.get('files', {})),
            'scope': {'workspace': True}, 'inventory_sets': operations, 'request': clause}


def knowledge_clause(clause, select, previous_actions=()):
    """Explicit memory operations and authority decisions consume their whole clause."""
    preview = re.fullmatch(r'preview\s+a\s+decision\s+choosing\s+(.+?)\s+(-?\d+)\s+from\s+('
                           + LITERAL + r'),\s*with\s+reason\s+(.+)', clause, re.I)
    chosen = re.fullmatch(r'(?:I\s+)?choose\s+(.+?)\s+(-?\d+)\s+from\s+(' + LITERAL + r')\s+for\s+'
                          r'this\s+context', clause, re.I)
    if preview or chosen:
        match = preview or chosen
        paths = select(match[3])
        if len(paths) != 1: raise ValueError('Select one exact observed authority source.')
        if abs(int(match[2])) > 2**63 - 1: raise ValueError('Select a bounded integer winning value.')
        action = {'kind': 'resolve', 'subject': match[1], 'winning_token': match[2],
                  'authority': paths[0],
                  'reason': preview[4] if preview else 'owner selected this source'}
        if preview: action['preview_only'] = True
        return action
    memory = re.fullmatch(r'answer\s+(.+?)\s+(?:using|from)\s+memory\s+alone(?:,\s*and\s+explicitly\s+'
                          r'distinguish\s+(.+?)\s+from\s+the\s+unselected\s+(.+?)\s+file\s+rather\s+than\s+'
                          r'reading\s+that\s+file)?', clause, re.I)
    if memory:
        action = {'kind': 'query', 'query': memory[1], 'memory_only': True, 'show_evidence': True, 'limit': 50}
        if memory[2]: action['distinguish_unselected'] = {'remembered': memory[2], 'unselected_description': memory[3]}
        return action
    remember = re.fullmatch(r'remember\s+(.+?)\s+from\s+(' + LITERAL + r')', clause, re.I)
    if remember:
        return {'kind': 'ingest', 'paths': select(remember[2]), 'subject_query': remember[1]}
    query = re.fullmatch(r'(?:show|report)\s+(?:the\s+)?(active\s+value|chosen\s+policy\s+and\s+all\s+provenance)', clause, re.I)
    if query:
        prior = next((a for a in reversed(previous_actions) if a['kind'] in ('resolve', 'ingest')), None)
        if prior is None: raise ValueError('Select the source or authority before asking for its active value.')
        action = {'kind': 'query', 'query': prior.get('subject', prior.get('subject_query', 'stored facts')),
                  'show_evidence': True, 'memory_only': True}
        if query[1].casefold().startswith('chosen'):
            action['claim_provenance'] = {'all_original': True, 'expected_count': None}
        return action
    return None
