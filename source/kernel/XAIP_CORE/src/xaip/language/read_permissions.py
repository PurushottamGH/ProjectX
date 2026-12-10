"""Pure literal read prohibitions extracted before workspace content observation."""
from __future__ import annotations

import keyword
import re


_DEVICES = {'con', 'prn', 'aux', 'nul', 'conin$', 'conout$'}
_DEVICES.update(prefix + number for prefix in ('com', 'lpt') for number in '123456789¹²³')
_SUFFIX_WORDS = {'csv', 'tsv', 'txt', 'md', 'rst', 'log', 'py', 'json', 'jsonl', 'ndjson',
                 'toml', 'ini', 'cfg', 'yaml', 'yml', 'xml', 'pdf', 'doc', 'docx', 'xlsx', 'xls',
                 'zip', 'bak', 'backup', 'png', 'jpg', 'jpeg', 'gif', 'parquet'}
_READ = re.compile(r'\b(?:read|inspect|ingest|analyze|analyse|list|show|display|enumerate|catalog|survey|count|compare|find|summarize|summarise)\b', re.I)
_WRITE = re.compile(r'\b(?:move|rename|relocate|organize|organise|restructure|sort|tidy|repair|fix|quarantine|delete|remove|write|save|create|generate|produce|replace|undo|restore|upload|send|publish|encrypt)\b', re.I)
_MOVE_ALIAS = r'(?:put|place|gather|collect|group|file)'
_COMMAND_START = r'(?:^|[;!?\r\n]|[.,]\s+|\b(?:and|then|but)\s+)\s*'
_COMMAND_WRITE = re.compile(_COMMAND_START + r'(?P<verb>' + _WRITE.pattern + r')', re.I)
_ALIAS_WRITE = re.compile(_COMMAND_START + r'(?:' + _MOVE_ALIAS + r'|move|relocate|sort|rename)'
                         + r'\b(?!\s+by\b)|\b(?:after|before)\s+(?:collecting|placing|moving)\b'
                         + r'|\b(?:is|are)\s+(?:collected|placed|moved)\b', re.I)
_MOVE_DESTINATION = re.compile(r'\s+(?:together\s+)?(?:into|under|beneath|to|in)\s+\S', re.I)
_RENAME_DESTINATION = re.compile(r'\s+to\s+\S', re.I)
_WRITER_OPERAND = re.compile(r'\x01|\b(?:project|workspace|folder|directory|files?|code|script|module|function|tool|report|dossier)\b|[A-Za-z_]\w*\s*\(', re.I)
_BREAK = re.compile(r'[;!?](?:\s|$)|\.(?:\s|$)|[\r\n]|,?\s+(?:and|then|but)\s+(?=(?:do\s+not|don\x27t|never|keep|leave|exclude|read|inspect|ingest|analyze|analyse|list|show|move|write|save|organize|repair|' + _MOVE_ALIAS + r')\b)', re.I)
_DIRECT = re.compile(r'\b(?:do\s+not|don\x27t|never)\s+(?:read|ingest|inspect|analyze|analyse)\b\s*', re.I)
_DOMAIN = r'(?:inspection|ingestion|reading|read(?:\s+scope)?|analysis)'
_FROM = re.compile(r'\bexclude\s+(?P<target>[^\r\n;!?]+?)\s+from\s+(?:the\s+)?' + _DOMAIN + r'\b', re.I)
_OUT = re.compile(r'(?:\b(?:keep|leave)\s+|(?:^|[;!?]\s+)(?:(?:keep|leave)\s+)?)(?P<target>[^\r\n;!?]+?)\s+(?:is\s+)?out(?:\s+of\s+|-of-)(?:the\s+)?' + _DOMAIN + r'\b', re.I)
_GENERIC = re.compile(r'\b(?:except(?:\s+for)?|excluding|exclude|other\s+than)\b\s*', re.I)
_LIST = re.compile(r',\s*(?:and\s+)?|\s+(?:and|or)\s+', re.I)
_MARKERS = re.compile(r'\b(?:do\s+not\s+(?:read|ingest|inspect|analyze|analyse)|don\x27t\s+(?:read|ingest|inspect|analyze|analyse)|never\s+(?:read|ingest|inspect|analyze|analyse)|except|excluding|exclude|keep|leave|other\s+than)\b', re.I)
_MUTATION = r'(?:' + _WRITE.pattern + r'|\b' + _MOVE_ALIAS + r'\b)'
_NEGATED = re.compile(r'\b(?:do\s+not|don\x27t|never)\s+' + _MUTATION
                      + r'(?:(?:\s*,\s*(?:(?:and|or)\s+)?|\s+(?:and|or)\s+)'
                      + _MUTATION + r')*', re.I)
_FROM_DOMAIN = re.compile(r'\bfrom\s+(?:the\s+)?' + _DOMAIN + r'\b', re.I)
_OUT_DOMAIN = re.compile(r'\bout(?:\s+of\s+|-of-)(?:the\s+)?' + _DOMAIN + r'\b', re.I)


def _mask_literals(text):
    """Keep offsets while masking ordinary quoted filenames and filter values."""
    result = list(text)
    index, unclosed = 0, False
    while index < len(text):
        quote = text[index]
        if quote not in '\"\x27' or quote == "'" and index and text[index - 1].isalnum():
            index += 1
            continue
        end = index + 1
        while end < len(text):
            if text[end] == '\\' and end + 1 < len(text) and text[end + 1] in (quote, '\\'):
                end += 2
            elif text[end] == quote:
                end += 1
                break
            else:
                end += 1
        else:
            unclosed = True
        result[index:end] = ' ' * (end - index)
        result[index] = '\x01'
        result[end - 1] = '\x01'
        index = end
    return ''.join(result), unclosed


def _mask_source_tokens(masked):
    """Keep literal source/path token offsets separate from command verbs."""
    result = list(masked)
    def mask(start, end):
        if end > start:
            result[start:end] = ' ' * (end - start)
            result[start] = result[end - 1] = '\x01'
    for match in re.finditer(r'[^\s;!?,"\x27\x01]+', masked):
        token = match[0]
        end = match.end() - (1 if token.endswith('.') else 0)
        body = masked[match.start():end]
        if any(char in body for char in './\\') and any(char.isalnum() for char in body):
            mask(match.start(), end)
    source_mask = ''.join(result)
    contexts = (
        (r'\b(?:one|files?)\s+(?:under|in|within)\s+(?:the\s+)?(?P<path>[\w-]+)\b', True),
        (r'\b(?:read|inspect|ingest)\s+(?:the\s+)?(?P<path>[\w-]+)\b', False),
        (r'\b(?:read|inspect|ingest)\s+(?:the\s+)?(?:folder|directory)\s+(?P<path>[\w-]+)\b', False),
        (r'\b(?:folder|directory)\s+(?:named|called)\s+(?P<path>[\w-]+)\b', True),
        (r'\b(?:read|inspect|ingest|exclude|except|excluding|keep|leave)\s+(?:the\s+)?(?P<path>[\w-]+)\s+(?:folder|directory)\b', True),
    )
    literal_end = re.compile(r'\s*(?:[.,;!?]|$)|\s+(?:except|excluding|exclude|other\s+than|out\s+of|from\s+(?:the\s+)?' + _DOMAIN + r'|and|then|but)\b', re.I)
    for pattern, marker_name_bound in contexts:
        for match in re.finditer(pattern, source_mask, re.I):
            value = match['path']
            if (_WRITE.fullmatch(value) or _READ.fullmatch(value) or re.fullmatch(_MOVE_ALIAS, value, re.I)
                    or marker_name_bound and _MARKERS.fullmatch(value)
                    and literal_end.match(source_mask, match.end())):
                mask(match.start('path'), match.end('path'))
    return ''.join(result)


def _literal_path(value):
    if not isinstance(value, str) or not value or len(value) > 4096:
        return None
    value = value.replace('\\', '/')
    if value.endswith('/'):
        value = value[:-1]
    for part in value.split('/'):
        if (not part or part in ('.', '..') or part.rstrip(' .') != part
                or any(ord(char) < 32 or char in '<>:"|?*' for char in part)
                or part.split('.', 1)[0].casefold() in _DEVICES
                or part.casefold() in ('.brain-key', '.git')):
            return None
    return value


def _literal_target(value):
    value = re.sub(r'^(?:the|all|any)\s+', '', value.strip(), flags=re.I)
    value = value.rstrip(' ;!?')
    if value.endswith('.'):
        value = value[:-1].rstrip()
    if not value:
        return None, None
    quoted = re.fullmatch(r'(["\x27])(.+)\1(?:\s+(?:files?|folders?|directories|directory))?', value)
    if quoted:
        return _literal_path(quoted[2]), None
    named = re.fullmatch(r'(?:folder|directory)\s+(?:named|called)\s+(.+)', value, re.I)
    if named:
        quoted_name = re.fullmatch(r'(["\x27])(.+)\1', named[1])
        if quoted_name:
            return _literal_path(quoted_name[2]), None
        return (_literal_path(named[1]), None) if re.fullmatch(r'[^\s]+', named[1]) else (None, None)
    scope = re.fullmatch(r'(?:one|files?)\s+(?:under|in|within)\s+(?:the\s+)?(.+)', value, re.I)
    if scope:
        directory = scope[1]
        quoted_directory = re.fullmatch(r'(["\x27])(.+)\1', directory)
        if quoted_directory:
            return _literal_path(quoted_directory[2]), None
        literal_directory = re.fullmatch(r'(?:folder\s+|directory\s+)?([^\s]+?)(?:\s+(?:folder|directory))?', directory, re.I)
        return (_literal_path(literal_directory[1]), None) if literal_directory else (None, None)
    suffix = re.fullmatch(r'(\*?\.[A-Za-z0-9][A-Za-z0-9_.-]{0,63})(?:\s+files?)?', value, re.I)
    if suffix:
        extension = suffix[1].lstrip('*').casefold()
        return (None, extension) if not extension.endswith('.') else (None, None)
    extension_word = re.fullmatch(r'([A-Za-z0-9]+)\s+files?', value, re.I)
    if extension_word and extension_word[1].casefold() in _SUFFIX_WORDS:
        return None, '.' + extension_word[1].casefold()
    literal = re.fullmatch(r'(?:file\s+|folder\s+|directory\s+)?([^\s]+?)(?:\s+(?:file|folder|directory))?', value, re.I)
    if literal and ('.' in literal[1] or '/' in literal[1] or '\\' in literal[1]
                    or re.search(r'\b(?:file|folder|directory)\b', value, re.I)):
        return _literal_path(literal[1]), None
    return None, None


def _generic_predicate(target, masked):
    """Metadata categories and join row policies are not source permissions."""
    value = target.strip().rstrip(' .;!?')
    if value.startswith(('"', "'")):
        return False
    if (re.fullmatch(r'rows\s+with\s+zero\s+[A-Za-z_][A-Za-z0-9_]*', value, re.I)
            and re.search(r'\bdefine\s+stock\s+value\s+as\s+[A-Za-z_][A-Za-z0-9_]*\s+times\s+[A-Za-z_][A-Za-z0-9_]*\b', masked, re.I)):
        return True
    if re.fullmatch(r'(?:the\s+)?(?:directories|folders)', value, re.I):
        from xaip.language.native_cortex import _canonical_clause
        from xaip.language.task_semantics import normalize_task_opening
        # Share the pure native inventory grammar instead of a second alias list.
        inventory = ' '.join(_canonical_clause(normalize_task_opening(clause).strip())
                             for clause in _BREAK.split(masked))
        if (re.search(r'\b(?:list|show|display|inspect)\b', inventory, re.I)
                and not re.search(r'\b(?:read|ingest|analyze|analyse)\b', masked, re.I)):
            return True
    return bool(re.search(r'\bjoin\b', masked, re.I)
                and re.fullmatch(r'unmatched(?:\s+[A-Za-z_][A-Za-z0-9_]*)?', value, re.I))


def _definite_alias_writer(clauses):
    """Ambiguous move words need an object, connective, and destination."""
    for clause in clauses:
        # Native destination-first filing has its connective before the alias.
        first = re.match(r'^under\s+.+?,\s*file\s+', clause, re.I)
        if first is not None:
            exclusion = _GENERIC.search(clause)
            end = exclusion.start() if exclusion else len(clause)
            if clause[first.end():end].strip():
                return True
        match = _ALIAS_WRITE.search(clause)
        if match is None:
            continue
        if (re.match(r'^(?:after|before|is|are)\b', match[0], re.I)
                and _GENERIC.search(clause, 0, match.start())):
            continue
        exclusion = _GENERIC.search(clause, match.end())
        end = exclusion.start() if exclusion else len(clause)
        connective = _RENAME_DESTINATION if re.search(r'\brename$', match[0], re.I) else _MOVE_DESTINATION
        destination = connective.search(clause, match.end(), end)
        if destination is None:
            continue
        if clause[match.end():destination.start()].strip():
            return True
        if (re.match(r'^(?:is|are)\b', match[0], re.I)
                and re.sub(r'^(?:after|before)\s+', '', clause[:match.start()].strip(), flags=re.I)):
            return True
    return False


def _definite_writer(masked):
    from xaip.language.task_semantics import normalize_task_opening
    clauses = [normalize_task_opening(clause) for clause in _BREAK.split(masked)]
    for clause in clauses:
        match = _COMMAND_WRITE.search(clause)
        if match is None:
            continue
        exclusion = _GENERIC.search(clause, match.end())
        end = exclusion.start() if exclusion else len(clause)
        if (_WRITER_OPERAND.search(clause, match.end(), end)
                or match['verb'].casefold() in ('undo', 'restore') and not clause[match.end():end].strip()):
            return True
    return _definite_alias_writer(clauses)


def _valid_taught_repair_name(name):
    return (isinstance(name, str) and 1 <= len(name) <= 4096
            and re.fullmatch(r'[a-z][a-z0-9_]*', name) is not None
            and not keyword.iskeyword(name))


def taught_repair_operand(text):
    """Return one initial repair identifier; authenticity is the caller's job."""
    if not isinstance(text, str) or len(text) > 4096:
        return None
    from xaip.language.task_semantics import normalize_task_opening
    request = normalize_task_opening(text).strip()
    header = re.match(r'^(?:repair|fix)\s+(?:the\s+function\s+)?(?P<name>[A-Za-z][A-Za-z0-9_]*)', request, re.I)
    if header is None:
        return None
    exclusion = _GENERIC.search(request, header.end())
    end = exclusion.start() if exclusion else len(request)
    operand = request[header.start('name'):end]
    if re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*\s*[.,;?]?\s*', operand) is None:
        return None
    name = header['name'].lower()
    return name if _valid_taught_repair_name(name) else None


def read_exclusions(text, constraints=None, *, taught_repair_names=()):
    """Return exact literal paths/suffixes; unresolved restrictions block reads."""
    if (type(taught_repair_names) not in (list, tuple) or len(taught_repair_names) > 256
            or any(not _valid_taught_repair_name(name) for name in taught_repair_names)):
        return {'paths': [], 'extensions': [], 'unresolved': True}
    if not isinstance(text, str) or len(text) > 100000:
        return {'paths': [], 'extensions': [], 'unresolved': True}
    masked, unclosed = _mask_literals(text)
    masked = _mask_source_tokens(masked)
    # Negation shares a contiguous verb list, and ends before its object or a new clause.
    affirmative = _NEGATED.sub(' ', masked)
    affirmative_writer = _definite_writer(affirmative)
    if taught_repair_names:
        affirmative_writer = affirmative_writer or taught_repair_operand(text) in taught_repair_names
    # Literal prohibitions are conservative even for unsupported reader openings.
    reads_only = not affirmative_writer
    from_domain, out_domain = _FROM_DOMAIN.search(masked), _OUT_DOMAIN.search(masked)
    # Text syntax has a separate finite allowance from literal API path lists.
    # Reject repeated material markers before searching their target spans.
    if reads_only or _DIRECT.search(masked) or from_domain or out_domain:
        for count, _ in enumerate(_MARKERS.finditer(masked)):
            if count >= 128:
                return {'paths': [], 'extensions': [], 'unresolved': True}
    ranges, explicit = [], []
    for pattern in (_FROM, _OUT):
        if pattern is _FROM and not from_domain or pattern is _OUT and not out_domain:
            continue
        for match in pattern.finditer(masked):
            ranges.append((match.start('target'), match.end('target'), False))
            explicit.append((match.start(), match.end()))
    for match in _DIRECT.finditer(masked):
        end = _BREAK.search(masked, match.end())
        ranges.append((match.end(), end.start() if end else len(text), False))
    if reads_only:
        for match in _GENERIC.finditer(masked):
            if any(start <= match.start() < end for start, end in explicit):
                continue
            end = _BREAK.search(masked, match.end())
            ranges.append((match.end(), end.start() if end else len(text), True))
    paths, extensions, unresolved = [], [], unclosed
    for start, end, generic in sorted(set(ranges)):
        segment, segment_mask = text[start:end], masked[start:end]
        position, targets = 0, []
        for match in _LIST.finditer(segment_mask):
            targets.append(segment[position:match.start()])
            position = match.end()
        targets.append(segment[position:])
        for target in targets:
            if generic and _generic_predicate(target, masked):
                continue
            path, extension = _literal_target(target)
            if path is None and extension is None:
                unresolved = True
            elif path is not None and path not in paths:
                paths.append(path)
            elif extension is not None and extension not in extensions:
                extensions.append(extension)
    if reads_only and constraints is not None:
        if (not isinstance(constraints, dict) or not isinstance(constraints.get('exclude', []), list)
                or len(constraints.get('exclude', [])) > 10000):
            unresolved = True
        else:
            for selected in constraints.get('exclude', []):
                path = _literal_path(selected)
                if path is None:
                    unresolved = True
                elif path not in paths:
                    paths.append(path)
    if len(paths) + len(extensions) > 10000:
        return {'paths': [], 'extensions': [], 'unresolved': True}
    return {'paths': paths, 'extensions': extensions, 'unresolved': unresolved}
