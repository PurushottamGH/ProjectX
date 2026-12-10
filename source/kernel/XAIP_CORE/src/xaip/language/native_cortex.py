"""Local compositional task compiler grounded in observed paths and schemas.

The grammar is intentionally explicit. An unrecognized material clause blocks
the entire request, and fuzzy entity suggestions never authorize a file action.
"""
from __future__ import annotations
import copy
import json
import re

from xaip.planning.task_types import TaskIntent

_EXTENSIONS = {'text': ('.txt',), 'txt': ('.txt',), 'document': ('.txt', '.md', '.pdf'), 'documents': ('.txt', '.md', '.pdf'), 'pdf': ('.pdf',),
               'png': ('.png',), 'image': ('.png', '.jpg', '.jpeg', '.gif'), 'images': ('.png', '.jpg', '.jpeg', '.gif'),
               'csv': ('.csv',), 'zip': ('.zip',), 'log': ('.log',), 'python': ('.py',)}
_VERB = r'(?:undo|restore|rename|move|copy|put|place|sort|gather|collect|group|file|relocate|organize|organise|restructure|tidy|inspect|list|show|display|enumerate|index|catalog|survey|(?:give\s+me|provide)\s+an?\s+(?:inventory|catalog|index|listing)|find|read|report|count|compare|identify|tell|ingest|load|query|answer|search|ask|repair|fix|resolve|settle|choose|use|compose|produce|write|generate|save|create|make|quarantine|email|upload|download|execute|run|delete|send|publish|encrypt|summarize|keep|retain|preserve|leave|exclude|do\s+not|don\'t|what|who|which|how|does|is|are|retrieve|quote|analyze|analyse|define|filter|join|for\s+each)'


def normalize_action_typos(text):
    """Correct unique distance-one action verbs while retaining literal targets.

    Only action openings outside quotes are candidates. Exact supported verbs,
    filename tokens, selectors and quoted payloads keep their original bytes;
    an uncertain target still requires the ordinary grounding clarification.
    """
    if not isinstance(text, str) or len(text) > 4096:
        return text
    from xaip.directory_perception import checked_token_similarity
    from xaip.instructions import _outside_quotes
    openings = (r'(?:^\s*|[.;?]\s+|,\s*(?:(?:and|but)\s+)?|'
                r'\s+(?:then|and(?:\s+then)?)\s+)'
                r'(?:(?:please|first)\s+|(?:could|would|can|will)\s+you\s+)*'
                r'([A-Za-z]+)(?=\s|$)')
    corrections = []
    for match in re.finditer(openings, text, re.I):
        start, end = match.span(1)
        if not _outside_quotes(text, start):
            continue
        token = match[1]
        if re.fullmatch(_VERB, token, re.I):
            continue
        candidates = [verb for verb in ('organize', 'summarize', 'repair')
                      if checked_token_similarity(token, verb)['edit_distance'] == 1]
        if len(candidates) == 1:
            replacement = candidates[0]
            if token.isupper(): replacement = replacement.upper()
            elif token.istitle(): replacement = replacement.title()
            corrections.append((start, end, replacement))
    for start, end, replacement in reversed(corrections):
        text = text[:start] + replacement + text[end:]
    return text


def eligible_task(text):
    if not isinstance(text, str): return False
    from xaip.language.task_semantics import is_explicit_repair_request, normalize_task_opening
    text = normalize_action_typos(normalize_task_opening(text))
    if is_explicit_repair_request(text): return True
    if re.match(r'^\s*tell\s+me\s+about\b', text, re.I): return False
    return bool(re.match(r'^\s*(?:please\s+|first\s+|if\s+)?(?:take|apply|before|after)\b', text, re.I)
                or re.match(r'^\s*(?:please\s+|first\s+|if\s+|after\s+)?' + _VERB + r'\b', text, re.I)
                or re.match(r'^\s*(?:preview\s+a\s+decision\s+choosing|remember\b|I\s+choose\b|among\s+files\s+at\s+the\s+root|(?:give\s+me|provide)\s+a\s+compact\s+inventory)', text, re.I)
                or re.match(r'^\s*(?:under\s+.+?,\s*file\b|only\s+.+?\s+belongs\s+in\b|the\s+.+?\s+is\s+disposable packaging\b)', text, re.I))


def _split(text):
    from xaip.instructions import _outside_quotes
    start = 0; clauses = []
    separator = r'(?:[.;?]\s+(?!reason\s*:)|,\s*(?:(?:and|but)\s+)?(?=' + _VERB + r'\b)|,\s*(?=(?:leaving|keeping|preserving|retaining)\b)|\s+while\s+(?=leaving\b)|,?\s+(?:then|and\s+then)\s+|\s+(?:and|but)\s+(?=' + _VERB + r'\b))'
    for match in re.finditer(separator, text, re.I):
        if _outside_quotes(text, match.start()):
            if (re.match(r'^once\s+the\s+move\s+is\s+verified,\s*undo\s+that\s+move\s+and\s+restore\s+the\s+folder\s+layout(?:[.;]|$)', text[start:].lstrip(), re.I)
                    and re.match(r',\s*undo\b|\s+and\s+restore\b', text[match.start():], re.I)): continue
            if (re.match(r'^for\s+.+?,\s*treat\s+', text[start:], re.I)
                    and re.match(r'\s+and\s+resolve\s+the\s+conflicting\s+value\b|;\s*the\s+owner\s+selected\s+this\s+source\b', text[match.start():], re.I)): continue
            if match[0].startswith(','):
                opening = text[start:match.start()].lstrip().casefold()
                if opening.startswith(('if ', 'when ')): continue
                if (opening.startswith(('do not ', "don't ")) and re.match(r',\s*(?:(?:and|or)\s+)?(?:move|rename|remove|alter|change|touch|delete|quarantine)\b', text[match.start():], re.I)): continue
            if (text[start:match.start()].lstrip().casefold().startswith('compare ')
                    and re.match(r'\s+and\s+tell\s+me\s+whether\s+their\s+bytes\s+are\s+identical(?=[.;]|$)', text[match.start():], re.I)): continue
            clauses.append((text[start:match.start()], start, match.start())); start = match.end()
    clauses.append((text[start:], start, len(text)))
    return [(clause.strip(' ,;?') if re.search(r'[/\\]\.\.$', clause.strip(' ,;?')) else clause.strip(' ,.;?'), a, b)
            for clause, a, b in clauses if clause.strip(' ,.;?')]


def _name(value):
    value = value.strip()
    if len(value) >= 2 and value[0] in ('"', "'") and value[-1] == value[0]: return value[1:-1]
    return value.strip(' .;,')


def _query_text(clause):
    # Retrieval verbs describe the operation, not the subject of its evidence.
    return re.sub(r'^(?:list|show|tell me whether|summarize|retrieve|quote)\s+', '', clause, flags=re.I)


def _unquoted(text):
    return re.sub(r'"[^"\n]*"|\'[^\'\n]*\'', lambda m: ' ' * len(m[0]), text)


def _destination(description, workspace=None):
    """A destination is one literal path, not an unparsed condition or action."""
    if re.fullmatch(r'"[^"\n]+"|\'[^\'\n]+\'', description.strip()):
        return _name(description)
    descriptive = re.fullmatch(r'(?:the\s+)?(.+?)\s+(?:folder|directory)', description.strip(), re.I)
    if descriptive or re.fullmatch(r'(?:the\s+)?(?:folder|directory)', description.strip(), re.I):
        directory = _directory(descriptive[1], workspace or {}) if descriptive else None
        if directory is None: raise ValueError('Select an exact observed directory for the descriptive destination, or name a new literal folder.')
        return directory
    if (not re.fullmatch(r'[\w ./\\-]+', description.strip())
            or re.search(r'\b(?:if|unless|when|with|without|provided|assuming|while|where|whose|and|or|then|after|before|until|once|upon|following|pending|whenever|because|since)\b', description, re.I)):
        raise ValueError('Quote the exact destination folder and state any selection condition separately.')
    return _name(description)


def _directory(description, workspace):
    """Resolve an observed directory without choosing between matching basenames."""
    raw = description.strip().strip('"\'')
    if re.search(r'(?:^|[/\\])\.\.(?:[/\\]|$)', raw):
        raise ValueError('Select a contained observed directory without parent traversal.')
    name = _name(description).replace('\\', '/').rstrip('/')
    directories = workspace.get('directories', [])
    matches = [p for p in directories if p == name]
    if not matches:
        matches = [p for p in directories if p.casefold() == name.casefold()
                   or p.rsplit('/', 1)[-1].casefold() == name.casefold()]
    if len(matches) > 1: raise ValueError('Which exact directory should be inspected?')
    return matches[0] if matches else None


def _type_extensions(description):
    """Intersect descriptors within a type phrase; combine stated alternatives."""
    extensions = set()
    for group in re.split(r'\b(?:and|or)\b|,', description, flags=re.I):
        constraints = [set(values) for kind, values in _EXTENSIONS.items()
                       if re.search(r'(?<![\w.])' + re.escape(kind) + r'\b', group, re.I)]
        constraints.extend({m[0].casefold()} for m in re.finditer(r'(?<!\w)\.[A-Za-z0-9]+\b', group))
        if constraints:
            compatible = set.intersection(*constraints)
            if not compatible: raise ValueError('The stated file type and category constraints conflict; select compatible types.')
            extensions.update(compatible)
    return extensions


def _selector_directory(description):
    """Validate a literal contained directory without claiming it is observed."""
    value = _destination(description).replace('\\', '/')
    if (not value or len(value) > 256 or value != value.strip()
            or any(part in ('', '.', '..') for part in value.split('/'))
            or any(char in value for char in ':<>|?*"\'')
            or any(ord(char) < 32 or ord(char) == 127 for char in value)):
        raise ValueError('Select a bounded relative subdirectory without parent traversal.')
    return value


def _selector_name(value, field):
    """One literal filename condition, with no unconsumed material clause."""
    quoted = re.fullmatch(r'"[^"\n]+"|\'[^\'\n]+\'', value.strip())
    value = value.strip()[1:-1] if quoted else value.strip()
    if (not value or len(value) > 128 or value != value.strip() or '..' in value
            or re.fullmatch(r'[\w. -]+' if quoted else r'[\w.-]+', value) is None
            or field == 'name_token' and re.fullmatch(r'[^\W_]+', value) is None):
        raise ValueError('State one bounded literal filename prefix, suffix, token or substring.')
    return value


def selector_name_matches(path, scope):
    """Match filename fields identically in teaching, compilation and fresh reads."""
    name = path.rsplit('/', 1)[-1].casefold()
    matched = True
    for field in ('name_prefix', 'name_suffix', 'name_token', 'name_contains'):
        if field not in scope: continue
        value = scope[field]
        if type(value) is not str or _selector_name('"' + value + '"', field) != value:
            raise ValueError('State one bounded literal filename condition.')
        value = value.casefold()
        if field == 'name_prefix' and not name.startswith(value): matched = False
        if field == 'name_suffix' and not name.endswith(value): matched = False
        if field == 'name_token' and value not in re.findall(r'[^\W_]+', name.rsplit('.', 1)[0]): matched = False
        if field == 'name_contains' and value not in name: matched = False
    return matched


def prevalidate_selector(description):
    """Derive a complete reusable selector without reading or modifying a workspace."""
    if (type(description) is not str or not description.strip() or len(description) > 4096
            or any(ord(char) < 32 and char != '\t' or ord(char) == 127 for char in description)):
        raise ValueError('A selector must contain 1..4096 characters without controls.')
    _, scope = _selection(description, {'files': {}, 'directories': []}, _validation_only=True)
    if scope is None or not (scope.get('workspace') or 'directory' in scope):
        raise ValueError('A reusable selector must be a complete supported filename, file type or directory scope.')
    if len(scope.get('extensions', [])) > 8:
        raise ValueError('A reusable selector supports at most eight file extensions.')
    return copy.deepcopy(scope)


def _selection(description, workspace, references=None, *, _validation_only=False):
    """Consume a complete observed file selector, including scope and byte size."""
    description = description.strip()
    directory_name = re.sub(r'^(?:the\s+)?(?:folder|directory)\s+', '', description, flags=re.I)
    directory_name = re.sub(r'\s+(?:folder|directory)$', '', directory_name, flags=re.I)
    explicit_directory = bool(re.fullmatch(r'"[^"\n]+"|\'[^\'\n]+\'', description)
                              or re.match(r'^(?:the\s+)?(?:folder|directory)\s+', description, re.I)
                              or re.search(r'\s+(?:folder|directory)$', description, re.I))
    selector_words = re.search(r'\b(?:files?|contents|workspace|folder|directory|all|every|each|root-level|loose|nested)\b', description, re.I)
    selected_directory = (_directory(directory_name, workspace)
                          if explicit_directory or not selector_words and not _type_extensions(description) else None)
    if (_validation_only and explicit_directory
            and not re.search(r'\bfiles?\b', description, re.I)
            and not re.fullmatch(r'"[^"\n]+"|\'[^\'\n]+\'', description)):
        selected_directory = _selector_directory(directory_name)
    if selected_directory is not None:
        return [p for p in workspace.get('files', {}) if p.startswith(selected_directory + '/')], {'directory': selected_directory}
    counted = re.fullmatch(r'those\s+(\d+|[A-Za-z]+)', description, re.I)
    if counted and counted[1].casefold() != 'files':
        from xaip.language.workspace_clauses import cardinal
        if references is None: raise ValueError('Count the exact observed selection before referring to its cardinality.')
        # A false condition may refer to a count that was not observed; the
        # dependent disabled action still retains its requested cardinality.
        cardinal(counted[1])
        return list(references), None
    if re.fullmatch(r'(?:those|those files|the selected files|them|it|that file|each|each file|each copy)', description, re.I):
        if references is None: raise ValueError('Select the observed files before referring to them.')
        return list(references), None
    size = re.search(r'\s+(larger than|greater than|at least|smaller than|less than|at most|equal to)\s+(\d+)\s+bytes$', description, re.I)
    if size: description = description[:size.start()]
    from xaip.instructions import _outside_quotes
    recursive = next((match for match in re.finditer(r'\s+recursively,\s*including\s+those\s+inside\s+(.+)$', description, re.I)
                      if _outside_quotes(description, match.start())), None)
    if recursive:
        inclusion = recursive[1]; start = 0; names = []
        for separator in re.finditer(r',\s*(?:and\s+)?|\s+and\s+', inclusion, re.I):
            if _outside_quotes(inclusion, separator.start()):
                names.append(inclusion[start:separator.start()]); start = separator.end()
        names.append(inclusion[start:])
        for name in names:
            if not name.strip() or (_selector_directory(name.strip()) if _validation_only else
                                    _directory(_destination(name.strip()), workspace)) is None:
                raise ValueError('State each exact observed directory in the complete recursive file scope.')
        description = description[:recursive.start()] + ' recursively'
    within = next((m for m in re.finditer(r'\s+(?:within|in|under|inside)\s+(.+)$', description, re.I)
                   if _outside_quotes(description, m.start())
                   and not re.fullmatch(r'this\s+(?:folder|directory|workspace)', m[1], re.I)), None)
    directory = None
    if within:
        directory = _selector_directory(within[1]) if _validation_only else _directory(within[1], workspace)
        if directory is None: raise ValueError('Select an exact observed directory for the file scope.')
        description = description[:within.start()]
    root_suffix = re.search(r'\s+at\s+the\s+root\s+of\s+this\s+(?:directory|folder|workspace)$', description, re.I)
    if root_suffix: description = description[:root_suffix.start()]
    description = re.sub(r'\s+(?:in|within|under)\s+this\s+(?:folder|directory|workspace)$', '', description, flags=re.I)
    description = re.sub(r'\s+here$', '', description, flags=re.I)
    description = re.sub(r'\s+recursively$', '', description, flags=re.I)
    # Selection vocabulary is mapped only outside quoted literal payloads.
    from xaip.instructions import _outside_quotes
    description = re.sub(r'\btop-level\b', lambda m: 'root-level' if _outside_quotes(description, m.start()) else m[0], description, flags=re.I)
    nested = re.match(r'((?:(?:the|all|every|each)\s+)?)nested\s+', description, re.I)
    if nested: description = nested[1] + description[nested.end():]
    named = re.fullmatch(r'(.*?\bfiles?)\s+((?:beginning|starting)\s+with|ending\s+(?:with|in)|'
                         r'(?:containing|with)\s+(?:the\s+)?(?:token|keyword|substring)|'
                         r'with\s+(?:the\s+)?(?:prefix|suffix|extension))\s+(.+)', description, re.I)
    broad = re.fullmatch(r'(?:(?:the|all|every|each)\s+)?(?:(root-level|loose)\s+)?(?:files|contents)(?:\s+here)?|(?:all|every|each)\s+file|(?:this|the)\s+(?:workspace|directory|folder)|(?:workspace|directory|folder)', description, re.I)
    if named:
        paths, scope = _selection(named[1], workspace, references, _validation_only=_validation_only)
        if scope is None: raise ValueError('A filename condition requires one complete reusable file selection.')
        rule = named[2].casefold()
        if rule.endswith('extension'):
            extension = named[3].strip()
            if re.fullmatch(r'\.[A-Za-z0-9]{1,12}', extension) is None:
                raise ValueError('State one literal bounded file extension.')
            current = set(scope.get('extensions', [extension.casefold()]))
            if extension.casefold() not in current: raise ValueError('The stated file extension constraints conflict.')
            scope['extensions'] = [extension.casefold()]
            paths = [p for p in paths if p.casefold().endswith(extension.casefold())]
        else:
            field = ('name_prefix' if rule.startswith(('beginning', 'starting')) or rule.endswith('prefix') else
                     'name_suffix' if rule.startswith('ending') or rule.endswith('suffix') else
                     'name_contains' if rule.endswith('substring') else 'name_token')
            scope[field] = _selector_name(named[3], field)
            paths = [p for p in paths if selector_name_matches(p, scope)]
    elif broad:
        paths = list(workspace.get('files', {}))
        root_only = bool(root_suffix or re.search(r'\b(?:root-level|loose)\b', description, re.I))
        if root_only: paths = [p for p in paths if '/' not in p]
        scope = {'workspace': True, **({'root_level': True} if root_only else {})}
    else:
        paths = _entities(description, workspace, strict=True)
        scope = None
        if root_suffix: paths = [p for p in paths if '/' not in p]
        # Fully consumed type selectors can be applied again after a file action.
        # Exact names, observed stems and anaphoric selections remain fixed paths.
        tokens = re.findall(r'(?<![\w/])[^\s,;"\']+\.[A-Za-z0-9]{1,12}(?!\w)', description)
        literals = re.search(r'["\']', description) or any(not re.fullmatch(r'\.[A-Za-z0-9]+', token) for token in tokens)
        extensions = set()
        if not literals:
            extensions = _type_extensions(description)
        if extensions:
            scope = {'workspace': True, 'extensions': sorted(extensions)}
            if root_suffix or re.search(r'\b(?:root-level|loose)\b', description, re.I): scope['root_level'] = True
    if named and root_suffix:
        paths = [p for p in paths if '/' not in p]
        scope['root_level'] = True
    if nested:
        paths = [p for p in paths if '/' in p]
        if scope is not None: scope['nested_only'] = True
    if directory is not None:
        paths = [p for p in paths if p.startswith(directory + '/')]
        if scope is not None: scope = {'directory': directory, **{k: v for k, v in scope.items() if k != 'workspace'}}
    if size:
        comparison, bound = size[1].casefold(), int(size[2])
        def qualifies(path):
            value = workspace['files'][path].get('size')
            if type(value) is not int or value < 0: raise ValueError('The selected source needs an observed byte size.')
            return {'larger than': value > bound, 'greater than': value > bound, 'at least': value >= bound,
                    'smaller than': value < bound, 'less than': value < bound, 'at most': value <= bound,
                    'equal to': value == bound}[comparison]
        paths = [p for p in paths if qualifies(p)]
        if scope is not None:
            comparison_names = {'larger than': 'greater_than', 'greater than': 'greater_than', 'at least': 'at_least',
                                'smaller than': 'less_than', 'less than': 'less_than', 'at most': 'at_most', 'equal to': 'equal_to'}
            scope['size'] = {'comparison': comparison_names[comparison], 'bytes': bound}
    return paths, scope


def _positive_bound(value):
    cardinals = dict(zip(('zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty').split(), range(21)))
    result = int(value) if re.fullmatch(r'-?\d+', value) else cardinals.get(value.casefold())
    if result is None or result <= 0: raise ValueError('State a positive integer inspection bound.')
    return result


def _file_inquiry(clause, workspace, references=None):
    """A complete observed file selector keeps scope names out of memory syntax."""
    opening = re.match(r'^(?:show|list)\s+', clause, re.I)
    if opening is None: return False
    description = clause[opening.end():]
    if re.match(r'^(?:the\s+)?(?:claims?|facts?|remembered|evidence|settled|source|cap)\b', description, re.I):
        return False
    try: _selection(description, workspace, references)
    except ValueError: return False
    return True


def _bounded_inspection(clause, workspace):
    """Complete first-N productions keep bounds and inquiry terms literal."""
    literal = r'("[^"\n]+"|\'[^\'\n]+\')'
    excerpt = re.fullmatch(r'(?:show|display|read)\s+(?:the\s+)?first\s+([\w-]+)\s+lines?\s+(?:of|from)\s+' + literal
                          + r'(?:\s+and\s+whether\s+' + literal + r'\s+appears\s+in\s+them)?', clause, re.I)
    matching = re.fullmatch(r'(?:show|display|read)\s+lines?\s+containing\s+' + literal
                           + r'\s+within\s+(?:the\s+)?first\s+([\w-]+)\s+lines?\s+(?:of|from)\s+' + literal, clause, re.I)
    byte = re.fullmatch(r'(?:show|display|read)\s+(?:the\s+)?first\s+([\w-]+)\s+bytes?\s+(?:of|from)\s+' + literal + r'\s+as\s+hex', clause, re.I)
    if excerpt:
        paths = _entities(excerpt[2], workspace)
        fields = {'operation': 'lines', 'line_limit': _positive_bound(excerpt[1]), 'line_mode': 'excerpt'}
        if excerpt[3]: fields['line_terms'] = [excerpt[3][1:-1]]
    elif matching:
        paths = _entities(matching[3], workspace)
        fields = {'operation': 'lines', 'line_limit': _positive_bound(matching[2]),
                  'line_mode': 'matching', 'line_terms': [matching[1][1:-1]]}
    elif byte:
        paths = _entities(byte[2], workspace)
        fields = {'operation': 'bytes', 'byte_limit': _positive_bound(byte[1])}
    elif re.match(r'^(?:show|display|read)\s+(?:(?:the\s+)?first\b|lines?\s+containing\b)', clause, re.I):
        raise ValueError('State the complete bounded inspection, literal source and any literal matching term.')
    else: return None
    return {'kind': 'inspect', 'paths': paths, 'request': clause, **fields}


def _exact_file_comparison(clause, workspace):
    """Consume two literal file operands before generic property classification."""
    operand = r'(?:"[^"\n]+"|\'[^\'\n]+\'|[^\s"\']+\.[A-Za-z0-9]{1,12})'
    match = re.fullmatch(r'compare\s+(' + operand + r')\s+(?:with|and|to)\s+(' + operand
                         + r')\s+(?:by\s+exact\s+contents|for\s+byte\s+equality|and\s+tell\s+me\s+whether\s+their\s+bytes\s+are\s+identical)', clause, re.I)
    if match is None: return None
    paths = []
    for value in (match[1], match[2]):
        literal = value if value.startswith(('"', "'")) else json.dumps(value)
        selected = _entities(literal, workspace)
        if len(selected) != 1: raise ValueError('Select one exact observed source for each comparison operand.')
        paths.extend(selected)
    if len(set(paths)) != 2: raise ValueError('Select two distinct exact observed files to compare.')
    return {'kind': 'inspect', 'operation': 'duplicates', 'paths': paths,
            'comparison': 'exact_contents', 'request': clause}


def _line_inspection(clause, workspace, references=None):
    """Consume a source and literal OR filter, retaining source line order."""
    term = r'(?:"[^"\n]+"|\'[^\'\n]+\'|ERROR|WARNING|deadline)'
    terms = term + r'(?:\s+or\s+' + term + r')*'
    question = re.fullmatch(r'which\s+lines?\s+of\s+(.+?)\s+contains?\s+(' + terms + r')\??', clause, re.I)
    filtered = re.fullmatch(r'(?:show|display|read|list|inspect)\s+(?:only\s+)?(.+?)\s+lines?\s+containing\s+('
                            + terms + r')(?:,?\s+in\s+original\s+order)?', clause, re.I)
    match = question or filtered
    if match is None: return None
    selector = match[1]
    if re.fullmatch(r'(?:the\s+)?log', selector, re.I): selector += ' files'
    paths, scope = _selection(selector, workspace, references)
    selected_terms = [_name(value[0]) for value in re.finditer(term, match[2], re.I)]
    if len(selected_terms) > 16: raise ValueError('Select no more than sixteen literal line terms.')
    action = {'kind': 'inspect', 'operation': 'lines', 'paths': paths, 'request': clause,
              'line_terms': selected_terms, 'line_mode': 'matching'}
    if scope: action['scope'] = scope
    return action


def _inspection(clause, workspace, references=None):
    """Compile a file observation with an explicit, possibly empty, selection."""
    from xaip.language.workspace_clauses import bounded_excerpt, inventory_sets
    sets = inventory_sets(clause, workspace)
    if sets is not None: return sets
    excerpt = bounded_excerpt(clause, lambda source: _entities(source, workspace), _positive_bound)
    if excerpt is not None: return excerpt
    comparison = _exact_file_comparison(clause, workspace)
    if comparison is not None: return comparison
    file_selector = re.match(r'^(inspect|list|show|display|find|read|report|count)\s+(.+)', clause, re.I)
    if file_selector and re.search(r'\bfiles?\s+(?:(?:beginning|starting)\s+with|ending\s+(?:with|in)|'
                                   r'(?:containing|with)\s+(?:the\s+)?(?:token|keyword|substring)|'
                                   r'with\s+(?:the\s+)?(?:prefix|suffix|extension))\s+', file_selector[2], re.I):
        paths, scope = _selection(file_selector[2], workspace, references)
        return {'kind': 'inspect', 'operation': 'lines' if file_selector[1].casefold() == 'read' else 'files',
                'paths': paths, 'scope': scope, 'request': clause}
    included = re.fullmatch(r'(.+?),\s*including\s+(.+?)\s+as\s+data', clause, re.I)
    if included:
        paths = _entities(included[2], workspace)
        action = _inspection(included[1], workspace, references)
        if action['operation'] != 'duplicates' or not set(paths) <= set(action['paths']):
            raise ValueError('State one complete duplicate observation including the exact declared data source.')
        action['declared_data_paths'] = paths; action['request'] = clause
        return action
    from xaip.instructions import _outside_quotes
    vague = next((match[0].lower() for match in re.finditer(r'\b(?:important|best|latest)\b(?!\.[A-Za-z0-9])', clause, re.I)
                  if _outside_quotes(clause, match.start())), None)
    if vague:
        raise ValueError('Which source is latest, or which ordering should define latest?' if vague == 'latest'
                         else 'What criterion defines ' + vague + '?')
    bounded = _bounded_inspection(clause, workspace)
    if bounded is not None: return bounded
    lines = _line_inspection(clause, workspace, references)
    if lines is not None: return lines
    description = re.sub(r'^(?:inspect|list|show|display|give me an? inventory of|find|read|report|count|compare|identify|tell me whether|which line|are the)\s+', '', clause, flags=re.I)
    if re.fullmatch(r'(?:the\s+)?files you will relocate', description, re.I):
        return {'kind': 'inspect', 'operation': 'planned_files', 'paths': [], 'request': clause}
    if re.fullmatch(r'(?:the\s+)?existing project boundar(?:y|ies)(?: and its local import)?', description, re.I):
        return {'kind': 'inspect', 'operation': 'project_boundaries', 'paths': [], 'request': clause}
    content = re.fullmatch(r'(?:the\s+)?(.+?)\s+has\s+any\s+contents', description, re.I)
    if content:
        directory = _directory(content[1], workspace)
        if directory is None: raise ValueError('Which exact observed directory should be inspected?')
        return {'kind': 'inspect', 'operation': 'directory_contents', 'directory': directory,
                'paths': [p for p in workspace.get('files', {}) if p.startswith(directory + '/')], 'request': clause}
    syntax = _unquoted(clause)
    if re.search(r'\b(?:module|imports?|dependencies)\b', syntax, re.I):
        module = re.fullmatch(r'(?:the\s+)?(?:(?:helper|Python)\s+)?module\s+(?:used\s+by\s+|imported\s+by\s+)?(.+)|(?:the\s+)?(?:imports?|dependencies)\s+(?:of|for)\s+(.+)', description, re.I)
        if not module: raise ValueError('State the complete module or dependency observation and its exact source.')
        paths, scope = _selection(module[1] or module[2], workspace, references)
        if any(not p.endswith('.py') for p in paths): raise ValueError('Select the exact Python module to inspect.')
        action = {'kind': 'inspect', 'operation': 'code_dependencies', 'paths': paths, 'request': clause}
        if scope: action['scope'] = scope
        return action
    if re.search(r'\s+(?:larger than|greater than|at least|smaller than|less than|at most|equal to)\s+', _unquoted(description), re.I):
        paths, scope = _selection(description, workspace, references)
        action = {'kind': 'inspect', 'operation': 'files', 'paths': paths, 'request': clause}
        if scope: action['scope'] = scope
        return action
    operation = 'files'
    if re.search(r'\b(?:duplicates|byte-identical|duplicate (?:file )?contents|exact contents|memo copies)\b', syntax, re.I): operation = 'duplicates'
    elif re.search(r'\bempty files\b', syntax, re.I): operation = 'empty'
    elif re.search(r'\b(?:byte size|length|hex|bytes)\b', syntax, re.I): operation = 'bytes'
    elif re.search(r'\b(?:lines?|quote|read)\b', syntax, re.I): operation = 'lines'
    if operation in ('bytes', 'lines'):
        selector = description
        if operation == 'bytes':
            property_match = re.fullmatch(r'(?:the\s+)?(?:byte\s+(?:size|length)|length|bytes|hex)(?:\s+and\s+hex)?\s+of\s+(.+)|(.+?)\s+(?:as\s+bytes(?:,\s*not\s+as\s+a\s+document)?(?:\s+and\s+hex)?|bytes(?:\s+and\s+hex)?|and\s+hex)', description, re.I)
            if property_match: selector = property_match[1] or property_match[2]
        else:
            property_match = re.fullmatch(r'(?:the\s+)?(?:ERROR|WARNING|deadline)\s+lines?\s+(?:of|from|in)\s+(.+)|(.+?)\s+(?:ERROR|WARNING|deadline)\s+lines?', description, re.I)
            if property_match: selector = property_match[1] or property_match[2]
        paths, scope = _selection(selector, workspace, references)
        action = {'kind': 'inspect', 'operation': operation, 'paths': paths, 'request': clause}
        if scope: action['scope'] = scope
        return action
    if operation in ('duplicates', 'empty'):
        property_scope = re.fullmatch(
            r'(?:(?:the|all|every|each)\s+)?((?:(?:root-level|top-level|loose|nested)\s+)?)'
            r'(?:duplicates|byte-identical\s+(?:files|duplicates)|duplicate\s+(?:file\s+)?contents|empty\s+files|files\s+with\s+exact\s+contents)'
            r'((?:\s+(?:in|within|under|inside|at|recursively|here)\b.*)?)',
            description, re.I)
        if property_scope:
            paths, scope = _selection(property_scope[1] + 'files' + property_scope[2], workspace, references)
            action = {'kind': 'inspect', 'operation': operation, 'paths': paths, 'request': clause}
            if scope: action['scope'] = scope
            return action
        shape = r'(?:the\s+)?(?:duplicates|byte-identical\s+files|empty\s+files|files\s+with\s+exact\s+contents)|(?:the\s+)?(?:two|both)\s+[\w -]+\s+copies\s+duplicates\??'
        if not re.fullmatch(shape, description, re.I):
            raise ValueError('State the complete supported file-property inquiry and its exact scope.')
    directory = (None if operation == 'files' else
                 _directory(re.sub(r'^(?:the\s+|directory\s+|folder\s+)', '', description, flags=re.I), workspace))
    scope = None
    if directory is not None:
        paths = [p for p in workspace.get('files', {}) if p.startswith(directory + '/')]
        scope = {'directory': directory}
    elif operation == 'files':
        paths, scope = _selection(description, workspace, references)
    elif operation in ('bytes', 'lines') or re.search(r'["\']|\.[a-z0-9]+\b', description, re.I):
        paths = _entities(description, workspace, strict=False)
    elif operation != 'files' or re.fullmatch(r'(?:the\s+)?(?:root-level\s+|loose\s+)?(?:files|folder|directory|workspace|contents)(?:\s+(?:here|in this folder)| recursively(?:, including those inside [\w /.-]+)?)?', description, re.I):
        paths = list(workspace.get('files', {}))
        scope = {'workspace': True}
    else:
        paths = _entities(description, workspace, strict=False)
    if re.search(r'\b(?:root-level|loose)\b', _unquoted(description), re.I):
        paths = [p for p in paths if '/' not in p]
        if scope: scope['root_level'] = True
    action = {'kind': 'inspect', 'operation': operation, 'paths': paths, 'request': clause}
    if scope: action['scope'] = scope
    return action


def _entities(description, workspace, *, allow_all=False, strict=True):
    """Resolve all stated selectors and reject unconsumed material for actions.

    Observation grammars may add read-property words; mutating and ingestion
    callers must account for every word in the selection itself.
    """
    files = workspace.get('files', {})
    root_only = bool(re.search(r'\b(?:loose|root-level)\b', _unquoted(description), re.I))
    plural = bool(re.search(r'\b(?:files|copies|images|documents|each|every|all|both)\b', _unquoted(description), re.I))
    both = bool(re.search(r'\bboth\b', _unquoted(description), re.I))
    residue = description.strip()
    requested = []
    for match in reversed(list(re.finditer(r'"[^"]+"|\'[^\']+\'', residue))):
        requested.insert(0, _name(match[0]))
        residue = residue[:match.start()] + ' ' * len(match[0]) + residue[match.end():]
    for match in reversed(list(re.finditer(r'(?<![\w/])[^\s,;"\']+\.[A-Za-z0-9]{1,12}(?!\w)', residue))):
        if re.fullmatch(r'\.[A-Za-z0-9]+', match[0]): continue
        requested.insert(0, _name(match[0]))
        residue = residue[:match.start()] + ' ' * len(match[0]) + residue[match.end():]
    selected = []
    for name in requested:
        if name in files: matches = [name]
        else:
            matches = [path for path in files if path.rsplit('/', 1)[-1] == name]
            if not matches: matches = [path for path in files if path.casefold() == name.casefold() or path.rsplit('/', 1)[-1].casefold() == name.casefold()]
        if len(matches) != 1: raise ValueError('Which exact path should be used for ' + name + '?')
        if root_only and '/' in matches[0]: raise ValueError('The selected path is not at the root; choose the intended file scope.')
        selected.extend(matches)
    if selected and not strict: return list(dict.fromkeys(selected))
    kinds = []; extensions = _type_extensions(residue)
    for kind in _EXTENSIONS:
        pattern = r'(?<![\w.])' + re.escape(kind) + r'\b'
        if re.search(pattern, residue, re.I):
            kinds.append(kind)
            residue = re.sub(pattern, ' ', residue, flags=re.I)
    residue = re.sub(r'(?<!\w)\.[A-Za-z0-9]+\b', ' ', residue)
    if extensions:
        matches = [p for p in files if p.casefold().endswith(tuple(extensions)) and (not root_only or '/' not in p)]
        if not plural and len(matches) != 1: raise ValueError('Which exact file of the selected type should be used?')
        selected.extend(matches)
    filler = r'\b(?:the|a|an|only|just|loose|root-level|selected|files?|copies|both|each|every|all|and|named)\b'
    remainder = re.sub(filler + r'|[\s,;]', '', residue, flags=re.I)
    if not remainder:
        if not selected and not extensions: raise ValueError('Which exact file or selected paths should be used?')
    elif selected or extensions:
        if strict: raise ValueError('State the exact files and a supported selection rule; part of the selection is not understood.')
    elif allow_all and re.fullmatch(r'(?:(?:the|this|all|selected)\s+)*(?:files|folder|workspace|directory|everything)', description, re.I):
        selected = [p for p in files if not root_only or '/' not in p]
    else:
        stem = re.sub(filler, '', residue, flags=re.I).strip().casefold()
        copies = bool(re.search(r'\bcopies\b', description, re.I))
        for path in files:
            if (root_only or copies) and '/' in path: continue
            observed = path.rsplit('/', 1)[-1].rsplit('.', 1)[0].casefold()
            if copies:
                observed = re.sub(r'^copy(?:\s*\(\d+\))?\s+of\s+', '', observed)
                observed = re.sub(r'(?:[ -]+copy(?:\s*\(\d+\)|\s+\d+)?|\s+\(copy\))$', '', observed)
            if observed == stem: selected.append(path)
        if len(selected) != 1 and not (copies and selected):
            raise ValueError('Which exact file or selected paths should be used?')
    selected = list(dict.fromkeys(selected))
    if both and len(selected) != 2: raise ValueError('Which two exact file paths are the requested copies?')
    return selected


def _condition(clause, intent, workspace, references=None, sources=None):
    masked = _unquoted(clause)
    match = re.search(r'(?<!\S)only\s+if\b', masked, re.I)
    prefix = re.match(r'^(?:if|when)\b', masked, re.I)
    if match:
        expression = clause[match.end():].strip()
        clause = clause[:match.start()].rstrip()
    elif prefix:
        separator = masked.find(',', prefix.end())
        if separator < 0: raise ValueError('Separate the complete condition from its requested action with a comma.')
        expression = clause[prefix.end():separator].strip()
        clause = clause[separator + 1:].strip()
    else: return clause, True
    directories = set(workspace.get('directories', []))
    name_pattern = r'(?:"[^"\n]+"|\'[^\'\n]+\'|[\w /.-]+?)'
    item = re.fullmatch(r'(?:an?\s+)?(' + name_pattern + r')\s+directory\s+already\s+exists', expression, re.I)
    missing = re.fullmatch(r'(' + name_pattern + r')\s+does\s+not\s+exist', expression, re.I)
    def directory_name(value):
        directory = _name(value)
        quoted = value.startswith(('"', "'")) and value.endswith(value[0])
        if (not quoted and directory not in directories
                and re.search(r'\b(?:and|or|if|unless|only|does|not|already|exists|is|are)\b', directory, re.I)):
            raise ValueError('Quote the exact directory name or state one complete supported condition.')
        return directory
    count = re.fullmatch(r'(?:that|the observed|this)\s+count\s+(equals|is equal to|is|is at least|is at most|is greater than|is less than)\s+(\d+)', expression, re.I)
    file_exists = re.fullmatch(r'("[^"\n]+"|\'[^\'\n]+\')\s+exists', expression, re.I)
    equal = re.fullmatch(r'(.+?)\s+is\s+byte-identical\s+to\s+(.+)', expression, re.I)
    pair = re.fullmatch(r'(.+?)\s+and\s+(.+?)\s+have\s+(different|identical)\s+bytes', expression, re.I)
    prior_pair = re.fullmatch(r'their\s+bytes\s+(match|are\s+identical)', expression, re.I)
    empty = re.fullmatch(r'(.+?)\s+is\s+empty', expression, re.I)
    content = re.fullmatch(r'(.+?)\s+contains\s+(?:the\s+)?(word|literal\s+text)\s+("[^"\n]+"|\'[^\'\n]+\'|[\w.*?-]+)', expression, re.I)
    if count:
        prior = intent.actions[-1] if intent.actions else None
        if prior is None or prior.get('operation') != 'files' or not re.match(r'^count\b', prior.get('request', ''), re.I) or not prior.get('enabled'):
            raise ValueError('Count an explicit observed file selection immediately before testing that count.')
        if any(a['kind'] == 'organize' and a['enabled'] and a.get('paths') for a in intent.actions[:-1]):
            raise ValueError('Count a freshly observed workspace in a separate request after file changes before testing that count.')
        paths = [p for p in prior['paths'] if not any(p == e or p.startswith(e.rstrip('/') + '/') for e in intent.constraints.get('exclude', []))]
        value, bound, comparison = len(paths), int(count[2]), count[1].casefold()
        allowed = {'equals': value == bound, 'is equal to': value == bound, 'is': value == bound,
                   'is at least': value >= bound, 'is at most': value <= bound,
                   'is greater than': value > bound, 'is less than': value < bound}[comparison]
        condition = {'kind': 'observed_count', 'action_id': prior['id'], 'paths': paths,
                     'value': value, 'comparison': comparison, 'bound': bound}
    elif empty or content:
        description = (empty or content)[1]
        paths, _ = _selection(description, workspace, references)
        if len(paths) != 1: raise ValueError('Select one exact source for the file condition.')
        path = paths[0]; metadata = workspace['files'][path]
        if any(path == excluded or path.startswith(excluded.rstrip('/') + '/')
               for excluded in intent.constraints.get('exclude', [])):
            raise ValueError('An explicitly excluded file cannot supply the content condition.')
        digest = metadata.get('sha256'); size = metadata.get('size')
        if type(size) is not int or size < 0 or not isinstance(digest, str) or re.fullmatch(r'[0-9a-f]{64}', digest) is None:
            raise ValueError('The file condition needs permitted authenticated source metadata.')
        if empty:
            allowed = size == 0
            condition = {'kind': 'file_empty', 'path': path, 'size': size, 'source_sha256': digest}
        else:
            import hashlib
            payload = (sources or {}).get(path)
            if isinstance(payload, str): payload = payload.encode('utf-8')
            if not isinstance(payload, bytes) or hashlib.sha256(payload).hexdigest() != digest:
                raise ValueError('The content condition requires the exact permitted observed source bytes.')
            try: value = payload.decode('utf-8')
            except UnicodeError as error: raise ValueError('Select UTF-8 content for a literal text condition.') from error
            term = _name(content[3]); mode = 'word' if content[2].casefold() == 'word' else 'substring'
            if not 1 <= len(term) <= 1024: raise ValueError('State a literal condition term from one through 1024 characters.')
            allowed = bool(re.search(r'(?<!\w)' + re.escape(term) + r'(?!\w)', value)) if mode == 'word' else term in value
            condition = {'kind': 'file_content', 'path': path, 'source_sha256': digest, 'term': term, 'match': mode}
    elif item:
        directory = directory_name(item[1]); condition = {'kind': 'directory_exists', 'path': directory}
        allowed = directory in directories
    elif file_exists:
        path = _name(file_exists[1]); files = workspace.get('files', {})
        matches = [name for name in files if name == path]
        if not matches: matches = [name for name in files if name.casefold() == path.casefold() or name.rsplit('/', 1)[-1].casefold() == path.casefold()]
        if len(matches) > 1: raise ValueError('Select one exact observed path for the file-existence condition.')
        path = matches[0] if matches else path; allowed = bool(matches)
        condition = {'kind': 'file_exists', 'path': path}
    elif equal or pair or prior_pair:
        if prior_pair:
            if references is None or len(references) != 2: raise ValueError('Identify the two exact sources before comparing their bytes.')
            paths = list(references); expected_equal = True
        else:
            left, right = (equal[1], equal[2]) if equal else (pair[1], pair[2])
            if left.casefold() in ('it', 'the file'):
                if references is None or len(references) != 1: raise ValueError('Identify one exact source before comparing its bytes.')
                first = list(references)
            else: first = _entities(left, workspace)
            second = _entities(right, workspace)
            if len(first) != 1 or len(second) != 1 or first == second: raise ValueError('Select two distinct exact sources for the byte condition.')
            paths = first + second; expected_equal = bool(equal or pair[3].casefold() == 'identical')
        hashes = [workspace['files'][path].get('sha256') for path in paths]
        if any(not isinstance(value, str) or re.fullmatch(r'[0-9a-f]{64}', value) is None for value in hashes):
            raise ValueError('The byte condition requires authenticated observed source hashes.')
        allowed = (hashes[0] == hashes[1]) == expected_equal
        condition = {'kind': 'byte_comparison', 'paths': paths, 'source_hashes': hashes,
                     'comparison': 'equal' if expected_equal else 'not_equal'}
    elif re.fullmatch(r'(?:(?:it|the file|each file|they|the files)\s+(?:is|are)\s+)?(?:currently\s+)?at\s+the\s+root', expression, re.I):
        condition = {'kind': 'root_level'}; allowed = True
    elif missing:
        directory = directory_name(missing[1])
        condition = {'kind': 'directory_missing', 'path': directory}; allowed = directory not in directories
    else: raise ValueError('State the exact supported file or directory condition.')
    condition['observed'] = allowed; intent.conditions.append(condition)
    return clause, allowed


def _table(clause, workspace, options):
    from xaip.language.table_semantics import compile_table_request
    action = compile_table_request(clause, workspace, options)
    if action is None:
        raise ValueError('Provide the exact table columns and complete analytical request or structured query.')
    return action


def _move_parts(clause):
    """Select the move connective outside quoted filenames and destinations."""
    from xaip.instructions import _outside_quotes
    verb = re.match(r'^(?:move|copy|put|place|sort|gather|collect|group|file|relocate)\s+', clause, re.I)
    if verb is None: return None
    for connective in reversed(list(re.finditer(r'\s+(?:together\s+)?(?:into|under|beneath|to|in)\s+', clause, re.I))):
        if connective.start() >= verb.end() and _outside_quotes(clause, connective.start()):
            description = clause[verb.end():connective.start()]
            destination = re.sub(r'^a\s+folder\s+named\s+', '', clause[connective.end():], flags=re.I)
            if description and destination: return description, destination
    return None


def _grounded_paths(description, workspace, references=None, originals=None):
    description = description.strip()
    if re.fullmatch(r'(?:the\s+)?original', description, re.I):
        if not originals: raise ValueError('Identify the exact original before preserving it.')
        return list(originals)
    if re.fullmatch(r'(?:both\s+files?|both|any\s+of\s+them|them|the\s+source\s+file|every\s+source\s+file)', description, re.I):
        if references is None: raise ValueError('Identify the selected sources before referring to them.')
        if re.match(r'^both', description, re.I) and len(references) != 2: raise ValueError('Identify the two exact sources before referring to both.')
        return list(references)
    folder = re.fullmatch(r'(?:the\s+)?(?:folder|directory)\s+(.+?)(?:\s+and\s+everything\s+inside\s+it)?', description, re.I)
    directory = _directory(folder[1] if folder else description, workspace)
    if directory is not None: return [directory]
    if folder: raise ValueError('Select the exact observed folder to preserve.')
    return _entities(description, workspace)


def _preservation(clause, workspace, references=None, originals=None, actions=()):
    """Represent writer preservation separately from explicit read exclusions."""
    if re.fullmatch(r'(?:keep|retain|preserve)\s+(?:the\s+)?originals', clause, re.I):
        return 'keep_originals', True
    if re.fullmatch(r'quarantine\s+nothing', clause, re.I): return 'no_quarantine', True
    if re.fullmatch(r'(?:keep|retain|preserve)\s+(?:the\s+|all\s+)?empty\s+directories', clause, re.I):
        paths = list(workspace.get('files', {})) + list(workspace.get('directories', []))
        return 'preserve_paths', [directory for directory in workspace.get('directories', [])
                                  if not any(path.startswith(directory.rstrip('/') + '/') for path in paths)]
    if re.fullmatch(r'leave\s+(?:the\s+)?rest\s+(?:where\s+it\s+is|untouched|in\s+place)', clause, re.I):
        selected = {path for action in actions if action['kind'] in ('organize', 'repair') for path in action.get('paths', [])}
        destinations = {path for action in actions for path in action.get('moves', {}).values()}
        if not selected: raise ValueError('Select the exact changed sources before preserving the rest.')
        remaining = [path for path in workspace.get('files', {}) if path not in selected]
        remaining.extend(directory for directory in workspace.get('directories', [])
                         if not any(path == directory or path.startswith(directory.rstrip('/') + '/') for path in selected | destinations))
        return 'preserve_paths', list(dict.fromkeys(remaining))
    if re.fullmatch(r'(?:keep|retain|preserve)\s+(?:(?:all|every|each|the)\s+)?backups?|(?:do not|don\'t)\s+(?:rename\s+Python\s+files|delete\s+(?:any\s+)?backups?)', clause, re.I):
        return None
    retained = re.fullmatch(r'(?:keep|retain|preserve)\s+(.+\bcopies)', clause, re.I)
    if retained: return 'selected_retained_paths', _entities(retained[1], workspace)
    if re.fullmatch(r'(?:keep|preserve|retain)\s+(?:the\s+)?conflicting\s+claims?\s+as\s+history', clause, re.I):
        return 'preserve_claim_history', True
    if re.fullmatch(r'(?:leave\s+(?:every|all|each)\s+files?\s+(?:where\s+it\s+is|in\s+place|untouched)|do\s+not\s+change\s+any\s+source)', clause, re.I):
        return 'no_target_changes', True
    global_negative = re.fullmatch(r'(?:do\s+not|don\'t)\s+(.+?)\s+(any\s+files?|any\s+sources?|any\s+of\s+them|them)', clause, re.I)
    if global_negative:
        verbs = re.split(r',\s*(?:or\s+)?|\s+(?:and|or)\s+', global_negative[1].casefold())
        if not verbs or any(verb not in ('move', 'rename', 'remove', 'alter', 'change', 'touch', 'delete', 'quarantine') for verb in verbs):
            raise ValueError('State the complete supported mutation prohibition.')
        if global_negative[2].casefold() in ('any of them', 'them'):
            return 'preserve_paths', _grounded_paths(global_negative[2], workspace, references, originals)
        if verbs == ['quarantine']: return 'no_quarantine', True
        return 'no_target_changes', True
    if re.fullmatch(r'(?:keeping|preserving)\s+(?:its|their|the)\s+contents\s+exactly\s+as\s+they\s+are', clause, re.I):
        return 'preserve_contents', True
    excluded = re.fullmatch(r'(?:exclude|excluding)\s+(.+)|leaving\s+(.+?)\s+out\s+of\s+the\s+inspection', clause, re.I)
    if excluded: return 'exclude', _grounded_paths(excluded[1] or excluded[2], workspace, references, originals)
    match = re.fullmatch(r'(?:keep|preserve|retain|leave|keeping|preserving|retaining|leaving)\s+(.+?)(?:\s+(?:in\s+its\s+current\s+location|in\s+place|untouched|intact|unchanged|byte\s+for\s+byte|where\s+it\s+is))?', clause, re.I)
    if match:
        description = match[1]
        if re.fullmatch(r'(?:the\s+)?other\s+files', description, re.I):
            selected = {path for action in actions if action['kind'] in ('organize', 'repair') for path in action.get('paths', [])}
            if not selected: raise ValueError('Identify the changed sources before preserving the other files.')
            return 'preserve_paths', [path for path in workspace.get('files', {}) if path not in selected]
        if re.fullmatch(r'every\s+source\s+file', description, re.I): return 'preserve_paths', list(workspace.get('files', {}))
        return 'preserve_paths', _grounded_paths(description, workspace, references, originals)
    negative = re.fullmatch(r'(?:do\s+not|don\'t)\s+(move|rename|change|touch|modify|alter|repair|read|ingest)\s+(.+)', clause, re.I)
    if negative:
        key = 'exclude' if negative[1].casefold() in ('read', 'ingest') else 'preserve_paths'
        return key, _grounded_paths(negative[2], workspace, references, originals)
    return None


def content_condition_sources(text, workspace):
    """Return only explicit condition sources for the runtime's permitted reader."""
    from xaip.language.workspace_clauses import normalize_workspace_task
    text, _ = normalize_workspace_task(text.strip())
    selected = []
    for clause, _, _ in _split(text):
        marker = re.search(r'(?<!\S)only\s+if\b', _unquoted(clause), re.I)
        if marker is None: continue
        expression = clause[marker.end():].strip()
        match = re.fullmatch(r'(.+?)\s+contains\s+(?:the\s+)?(?:word|literal\s+text)\s+(?:"[^"\n]+"|\'[^\'\n]+\'|[\w.*?-]+)', expression, re.I)
        if match is None: continue
        description = match[1]
        if description.casefold() in ('it', 'that file', 'the file'):
            header = re.fullmatch(r'quarantine\s+(.+)', clause[:marker.start()].strip(), re.I)
            if header is None: raise ValueError('Select the exact file for the content condition.')
            description = header[1]
        selected.extend(_entities(description, workspace))
    return list(dict.fromkeys(selected))


def _resolution(clause, workspace):
    """Ground an explicit winning integer, source authority and owner reason."""
    literal = r'(?:"[^"\n]+"|\'[^\'\n]+\')'
    patterns = [
        r'resolve\s+(?:the\s+contradiction\s+for\s+)?(?P<subject>' + literal + r')\s+by\s+choosing\s+the\s+integer\s+(?P<value>-?\d+)\s+from\s+(?P<source>' + literal + r')\s+as\s+(?:the\s+)?authority[.;]?\s+reason\s*:\s*(?P<reason>.+)',
        r'resolve\s+(?P<subject>' + literal + r')\s+to\s+the\s+integer\s+(?P<value>-?\d+),?\s+using\s+(?P<source>' + literal + r')\s+as\s+authority,?\s+because\s+(?P<reason>.+)',
        r'for\s+(?P<subject>' + literal + r'),\s*treat\s+(?P<source>' + literal + r')\s+with\s+value\s+(?P<value>-?\d+)\s+as\s+authoritative\s+and\s+resolve\s+the\s+conflicting\s+value;\s*(?P<reason>the\s+owner\s+selected\s+this\s+source)',
    ]
    match = next((m for pattern in patterns if (m := re.fullmatch(pattern, clause, re.I))), None)
    if match is None: return None
    paths = _entities(match['source'], workspace)
    if len(paths) != 1: raise ValueError('Select one exact observed authority source.')
    value = int(match['value'])
    if abs(value) > 2**63 - 1: raise ValueError('Select a bounded integer winning value.')
    return {'kind': 'resolve', 'subject': _name(match['subject']), 'winning_token': str(value),
            'authority': paths[0], 'reason': match['reason'].strip(), 'value_type': 'int'}


def _canonical_clause(clause):
    clause = re.sub(r'^(?:enumerate|index|catalog|survey)\s+', 'Inspect ', clause, flags=re.I)
    if re.fullmatch(r'report(?:\s+(?:on|about))?\s+(?:this|the)\s+(?:folder|directory|workspace)', clause, re.I):
        return 'write report to "PROJECTX_REPORT.md"'
    clause = re.sub(r'^(?:give me|provide)\s+an?\s+(?:inventory|catalog|index|listing)\s+of\s+', 'Inspect ', clause, flags=re.I)
    count = re.fullmatch(r'how many\s+(.+?\bfiles?)\s+(?:are\s+)?in\s+this\s+(?:folder|directory|workspace)\??', clause, re.I)
    if count: clause = 'Count ' + count[1] + ' in this folder'
    return clause


def _ordered_task(text):
    """A complete two-action ordering construction, split outside literals."""
    from xaip.instructions import _outside_quotes
    prefix = re.match(r'^(after|before)\s+', text, re.I)
    if not prefix: return text
    comma = next((m.start() for m in re.finditer(',', text) if _outside_quotes(text, m.start())), None)
    if comma is None: return text
    first, second = text[prefix.end():comma].strip(), text[comma + 1:].strip().rstrip('.')
    verbs = {'listing': 'List', 'inspecting': 'Inspect', 'counting': 'Count', 'showing': 'Show',
             'collecting': 'Collect', 'moving': 'Move', 'placing': 'Place', 'ingesting': 'Ingest', 'loading': 'Load'}
    gerund = re.match(r'([A-Za-z]+)\s+(.+)', first)
    if gerund is not None and gerund[1].casefold() in verbs:
        first = verbs[gerund[1].casefold()] + ' ' + gerund[2]
    else:
        passive = re.fullmatch(r'(.+?)\s+(?:is|are)\s+(listed|inspected|counted|shown|enumerated|indexed|cataloged|surveyed|collected|moved|placed|ingested|loaded)(.*)', first, re.I)
        if passive is None: return text
        participles = {'listed': 'List', 'inspected': 'Inspect', 'counted': 'Count', 'shown': 'Show',
                      'enumerated': 'Inspect', 'indexed': 'Inspect', 'cataloged': 'Inspect', 'surveyed': 'Inspect',
                      'collected': 'Collect', 'moved': 'Move', 'placed': 'Place', 'ingested': 'Ingest', 'loaded': 'Load'}
        first = participles[passive[2].casefold()] + ' ' + passive[1] + passive[3]
    if prefix[1].casefold() == 'after': return first + ' then ' + second
    # A forward file reference binds to the concrete later selection itself.
    forward = re.fullmatch(r'(list|inspect|show|display|count)\s+(?:those files|the selected files)', second, re.I)
    move = _move_parts(first)
    if forward and move: second = forward[1] + ' ' + move[0]
    return second + ' then ' + first


def compile_task(text, workspace=None, agent=None, options=None, *, observed_sources=None):
    if not isinstance(text, str) or not text.strip() or len(text) > 4096: raise ValueError('task text must contain 1..4096 characters')
    workspace = workspace or {}; options = options or {}; intent = TaskIntent(text)
    intent.constraints.update(copy.deepcopy(options.get('constraints') or {}))
    from xaip.language.task_semantics import normalize_task_opening
    text = normalize_action_typos(normalize_task_opening(text.strip()))
    external = [clause for clause, start, end in _split(text)
                if re.match(r'^(?:upload|download|email|send|publish)\b', clause, re.I)]
    if external:
        intent.unsupported = external
        intent.clarification = 'External transfer clauses are unsupported. Select the local task and its complete behavior.'
        return intent.to_dict()
    try:
        from xaip.language.table_semantics import compile_table_request
        from xaip.language.task_semantics import compile_repair, compile_tool_request, is_explicit_repair_request, ToolTypeMismatch
        action = compile_table_request(text, workspace, options)
        generic_repair = re.match(r'^(?:repair|fix)\s+(?:(?:this|the)\s+)?(?:project|folder|directory)\b', text, re.I)
        if action is None and not generic_repair and is_explicit_repair_request(text):
            from xaip.python_tools import known_tools
            action = compile_repair(text, workspace, sources=observed_sources,
                                    excluded_paths=intent.constraints.get('exclude', []),
                                    preserved_paths=intent.constraints.get('preserve_paths', []),
                                    taught_tools=known_tools(agent) if agent is not None else ())
        if action is None and agent is not None:
            from xaip.python_tools import known_tools
            action = compile_tool_request(text, known_tools(agent))
        if action is not None:
            intent.constraints['exclude'] = list(dict.fromkeys(intent.constraints.get('exclude', []) + action.get('exclusions', [])))
            if action.get('preserve_paths'):
                intent.constraints['preserve_paths'] = list(dict.fromkeys(intent.constraints.get('preserve_paths', []) + action['preserve_paths']))
            used_sources = list(action.get('paths', [])) + list(action.get('sources', {}).values())
            excluded = intent.constraints.get('exclude', [])
            if any(p == e or p.startswith(e.rstrip('/') + '/') for p in used_sources for e in excluded):
                raise ValueError('An explicitly excluded source is required by this request; select the intended source or change the exclusion.')
            action.update(id='action_1', depends_on=[], span=[0, len(intent.request)], enabled=True,
                          exclusions=list(intent.constraints.get('exclude', [])))
            intent.actions.append(action); intent.entities.extend(action.get('paths', []))
            return intent.to_dict()
    except ToolTypeMismatch as error:
        return dict(intent.to_dict(), type_rejected=copy.deepcopy(error.details))
    except ValueError as error:
        intent.unsupported.append(text); intent.clarification = str(error)
        return intent.to_dict()
    after_ingest = re.fullmatch(r'After ingesting\s+(.+?),\s*answer\s+(.+?)\s+and\s+name the source\.?', text, re.I)
    if after_ingest: text = 'Ingest ' + after_ingest[1] + ' then query ' + after_ingest[2]
    from xaip.language.workspace_clauses import normalize_workspace_task, normalize_workspace_clause, knowledge_clause
    try:
        text, structural_constraints = normalize_workspace_task(text)
        intent.constraints.update(structural_constraints)
    except ValueError as error:
        intent.unsupported.append(text); intent.clarification = str(error)
        return intent.to_dict()
    text = _ordered_task(text)
    text = re.sub(r'\?\s+Use only facts already ingested\.?$', '?', text, flags=re.I)
    text = re.sub(r',\s+and show its length and hex\.?$', ' and hex', text, flags=re.I)
    text = re.sub(r'\?\s+Tell me;\s+do not quarantine either\.?$', '', text, flags=re.I)
    text = re.sub(r'\s+and keep the (.+?) evidence visible\.?$', r', keeping the \1 evidence visible', text, flags=re.I)
    text = re.sub(r'\s+and quote its (.+?) line\.?$', r' \1 line', text, flags=re.I)
    under = re.fullmatch(r'under\s+(.+?),\s*file\s+(.+)', text.rstrip('.'), re.I)
    if under:
        body = re.split(r'\s+(?=but exclude\b|except\b|excluding\b)', under[2], maxsplit=1, flags=re.I)
        text = 'Move ' + body[0] + ' under ' + under[1] + (' ' + body[1] if len(body) > 1 else '')
    pending_destination = None; selected_references = None; original_references = None
    for original, start, end in _split(text):
        clause = normalize_task_opening(re.sub(r'^(?:first\s+|then\s+)', '', original, flags=re.I))
        clause = re.sub(r'\s+first$', '', clause, flags=re.I)
        clause = _canonical_clause(clause)
        try:
            clause = normalize_workspace_clause(clause)
            if re.fullmatch(r'(?:retain|preserve|keep)\s+the\s+old\s+.+?\s+and\s+duplicate\s+source\s+records', clause, re.I):
                prior = intent.actions[-1] if intent.actions else None
                if prior is None or prior['kind'] not in ('resolve', 'query'):
                    raise ValueError('State the authority decision or query whose original source records should remain visible.')
                prior['preserve_claim_history'] = True; prior['show_evidence'] = True; continue
            if re.fullmatch(r'do\s+not\s+save\s+that\s+decision', clause, re.I):
                if not intent.actions or intent.actions[-1]['kind'] != 'resolve' or intent.actions[-1].get('preview_only') is not True:
                    raise ValueError('State the complete authority decision to preview without saving.')
                continue
            if re.fullmatch(r'once\s+the\s+move\s+is\s+verified,\s*undo\s+that\s+move\s+and\s+restore\s+the\s+folder\s+layout', clause, re.I):
                if not intent.actions or intent.actions[-1]['kind'] != 'organize' or not intent.actions[-1].get('moves'):
                    raise ValueError('Select the exact earlier move before requesting verified undo.')
                action = {'kind': 'undo', 'id': 'action_' + str(len(intent.actions) + 1),
                          'depends_on': [intent.actions[-1]['id']], 'after_action': intent.actions[-1]['id'],
                          'restore_layout': True, 'tx_id': None, 'correction': False, 'reason': '',
                          'enabled': True, 'span': [start, end]}
                intent.actions.append(action); continue
            if re.fullmatch(r'report\s+the\s+retained\s+backup\s+beside\s+it', clause, re.I):
                prior = intent.actions[-1] if intent.actions else None
                if prior is None or not prior.get('quarantine') or len(prior.get('paths', [])) != 1:
                    raise ValueError('Identify one exact quarantined source before inspecting its retained backup.')
                parent = prior['paths'][0].rsplit('/', 1)[0] if '/' in prior['paths'][0] else ''
                paths = [p for p in workspace.get('files', {}) if (p.rsplit('/', 1)[0] if '/' in p else '') == parent
                         and (p.lower().endswith(('.bak', '.backup')) or re.search(r'(?<!\w)backup(?!\w)', p.rsplit('/', 1)[-1], re.I))]
                intent.actions.append({'kind': 'inspect', 'operation': 'files', 'paths': paths,
                                       'scope': {'directory': parent} if parent else {'workspace': True},
                                       'id': 'action_' + str(len(intent.actions) + 1), 'depends_on': [prior['id']],
                                       'span': [start, end], 'enabled': True, 'request': clause,
                                       'retained_backups': True})
                continue
            belongs = re.fullmatch(r'only\s+(.+?)\s+belongs\s+in\s+(.+)', clause, re.I)
            disposable = re.fullmatch(r'(?:the\s+)?(.+?)\s+is\s+disposable(?:\s+packaging)?', clause, re.I)
            if belongs:
                selected_references = _entities(belongs[1], workspace)
                pending_destination = _destination(belongs[2]); continue
            if disposable:
                description = re.sub(r'^(?:zip|file)\s+named\s+', '', disposable[1], flags=re.I)
                selected_references = _entities(description, workspace); continue
            copy_declaration = re.fullmatch(r'it\s+is\s+a\s+disposable\s+byte-identical\s+copy\s+of\s+(.+)', clause, re.I)
            if copy_declaration:
                prior = intent.actions[-1] if intent.actions else None
                if prior is None or not prior.get('quarantine') or len(prior.get('paths', [])) != 1:
                    raise ValueError('Identify one exact quarantined source before declaring its original.')
                original_paths = _entities(copy_declaration[1], workspace)
                if len(original_paths) != 1: raise ValueError('Select one exact original for the disposable copy.')
                original_references = original_paths
                before = len(intent.conditions)
                _, matching = _condition('quarantine it only if ' + json.dumps(prior['paths'][0]) + ' is byte-identical to ' + json.dumps(original_paths[0]), intent, workspace)
                prior.setdefault('conditions', []).extend(intent.conditions[before:]); prior['enabled'] = prior['enabled'] and matching
                prior['disposable_copy_of'] = original_paths[0]; continue
            if re.fullmatch(r'restore\s+its\s+original\s+paths\s+and\s+bytes|preserving\s+any\s+later\s+edits', clause, re.I):
                if not intent.actions or intent.actions[-1]['kind'] != 'undo': raise ValueError('Select the exact undo action before describing its restoration scope.')
                intent.actions[-1]['preserve_later_edits'] = True; continue
            provenance = re.fullmatch(r'preserving\s+references\s+to\s+(?:(both)|all(?:\s+(\d+|[A-Za-z]+))?)\s+original\s+claims', clause, re.I)
            if provenance:
                if not intent.actions or intent.actions[-1]['kind'] != 'query': raise ValueError('State the exact memory query whose original claims should remain visible.')
                count = 2 if provenance[1] else _positive_bound(provenance[2]) if provenance[2] else None
                if count is not None and count > 4096: raise ValueError('State an original-claim count from one through 4096.')
                prior = intent.actions[-1].get('claim_provenance', {}).get('expected_count')
                if prior is not None and count is not None and prior != count:
                    raise ValueError('The original-claim counts conflict; select one complete count requirement.')
                if count is None: count = prior
                intent.actions[-1]['claim_provenance'] = {'all_original': True, 'expected_count': count}
                intent.actions[-1]['show_evidence'] = True; continue
            if re.fullmatch(r'keeping\s+the\s+.+?\s+evidence\s+visible', clause, re.I):
                if not intent.actions or intent.actions[-1]['kind'] != 'query': raise ValueError('State the exact memory query whose claim evidence should remain visible.')
                intent.actions[-1]['query'] += ', ' + clause
                intent.actions[-1]['show_evidence'] = True; continue
            material_constraint = _preservation(clause, workspace, selected_references, original_references, intent.actions)
            if material_constraint:
                key, value = material_constraint
                if key in ('exclude', 'preserve_paths'):
                    intent.constraints[key] = list(dict.fromkeys(intent.constraints.get(key, []) + value)); intent.entities.extend(value)
                elif key in ('no_target_changes', 'keep_originals'): intent.constraints[key] = value
                elif key == 'selected_retained_paths': selected_references = value; intent.entities.extend(value)
                elif intent.actions:
                    intent.actions[-1][key] = value
                else: raise ValueError('State the task to which this preservation clause applies.')
                continue
            if re.fullmatch(r'show\s+their\s+names', clause, re.I):
                if not intent.actions or intent.actions[-1].get('operation') != 'files': raise ValueError('Inspect the selected file names before referring to them.')
                intent.actions[-1]['show_names'] = True; continue
            if re.fullmatch(r'show\s+its\s+evidence', clause, re.I):
                if not intent.actions or intent.actions[-1]['kind'] != 'query': raise ValueError('State the exact preceding memory query whose evidence should be shown.')
                intent.actions[-1]['show_evidence'] = True; continue
            # Constraints are retained even when attached to an action clause.
            from xaip.instructions import _outside_quotes
            exclusions = next((match for match in re.finditer(r'(?:,?\s+)(?:excluding|except|but exclude|exclude)\s+', clause, re.I)
                               if _outside_quotes(clause, match.start())), None)
            if exclusions:
                exclusion_end = len(clause)
                if re.match(r'^(?:move|copy|put|place|sort|gather|collect|group|file|relocate)\b', clause, re.I):
                    trailing = [m for m in re.finditer(r',?\s+(?:together\s+)?(?:into|under|beneath|to|in)\s+', clause, re.I)
                                if m.start() >= exclusions.end() and _outside_quotes(clause, m.start())]
                    if trailing: exclusion_end = trailing[-1].start()
                value = clause[exclusions.end():exclusion_end].strip(' ,')
                under = re.fullmatch(r'(?:the\s+)?(one|files?)\s+under\s+(.+)', value, re.I)
                if value.casefold() == 'directories' and re.match(r'^(?:inspect|list|show|find|read|report|count)\b', clause, re.I):
                    excluded = []  # Observation already lists ordinary files only.
                elif under:
                    directory = _directory(under[2], workspace)
                    if directory is None: raise ValueError('Which exact observed directory should be excluded?')
                    scope = _inspection(clause[:exclusions.start()], workspace)['paths']
                    excluded = [p for p in scope if p.startswith(directory + '/')]
                    if under[1].casefold() == 'one' and len(excluded) != 1:
                        raise ValueError('Which exact file under that directory should be excluded?')
                elif re.search(r'all\s+\.[a-z]+\s+files', value, re.I):
                    extension = re.search(r'\.[a-z]+', value, re.I)[0]
                    excluded = [p for p in workspace.get('files', {}) if p.lower().endswith(extension.lower())]
                else: excluded = _entities(value, workspace)
                intent.constraints['exclude'] = list(dict.fromkeys(intent.constraints['exclude'] + excluded))
                clause = clause[:exclusions.start()].rstrip(' ,') + clause[exclusion_end:]
            constraint = re.fullmatch(r'(?:keep|retain|preserve)\s+(?:(?:all|every|each|the)\s+)?backups?|(?:do not|don\'t)\s+(?:rename\s+Python\s+files|delete\s+(?:any\s+)?backups?)', clause, re.I)
            if constraint or re.fullmatch(r'use only facts already ingested', clause, re.I): continue
            preserved = re.fullmatch(r'(?:keep|retain|preserve)\s+(.+?)(?:\s+intact)?', clause, re.I)
            if preserved:
                description = preserved[1]
                directories = [p for p in workspace.get('directories', []) if p == _name(description)]
                paths = directories or _entities(description, workspace)
                if re.search(r'\b(?:both|each|copies)\b', description, re.I): selected_references = paths
                else: intent.constraints['exclude'] += paths
                continue
            negative = re.fullmatch(r'(?:do not|don\'t)\s+(?:move|rename|delete|quarantine|change|ingest|read)\s+(.+)', clause, re.I)
            if negative:
                intent.constraints['exclude'] += _entities(negative[1], workspace)
                continue
            if re.fullmatch(r'leave\s+(?:the\s+)?rest\s+(?:where\s+it\s+is|untouched)|do nothing to the directories', clause, re.I): continue
            clause = re.sub(r'\s+(?:without\s+changing\s+(?:the\s+|its\s+)?(?:spelling\s+of\s+the\s+)?filename|without changing it|without moving its modules|do not quarantine either)$', '', clause, flags=re.I)
            if re.match(r'^quarantine\s+', clause, re.I):
                marker = re.search(r'(?<!\S)only\s+if\b', _unquoted(clause), re.I)
                header = clause[:marker.start()].rstrip(' ,') if marker else clause
                annotation = re.fullmatch(r'quarantine\s+(.+?),\s*a\s+disposable\s+(?:byte-identical\s+)?copy\s+of\s+(.+)', header, re.I)
                if annotation:
                    copies = _entities(annotation[1], workspace)
                    originals = _entities(annotation[2], workspace)
                    if len(copies) != 1 or len(originals) != 1 or copies == originals:
                        raise ValueError('Select one exact disposable copy and one distinct original.')
                    # The explicit pair in this action supersedes an earlier broad
                    # inspection binding before a condition resolves "their".
                    selected_references = copies + originals
                    original_references = originals
            prior_conditions = len(intent.conditions)
            conditional_quarantine = re.fullmatch(r'quarantine\s+(.+?)\s+only\s+if\s+(?:it|that file|the file)\s+contains\s+.+', clause, re.I)
            if conditional_quarantine: selected_references = _entities(conditional_quarantine[1], workspace)
            clause, allowed = _condition(clause, intent, workspace, selected_references, observed_sources)
            action_conditions = intent.conditions[prior_conditions:]
            for condition in action_conditions:
                if condition['kind'] == 'byte_comparison':
                    original_references = [condition['paths'][1]]
                    if selected_references is None: selected_references = list(condition['paths'])
                elif condition['kind'] in ('file_empty', 'file_content'):
                    selected_references = [condition['path']]
            conditional_references = next((condition['paths'] for condition in reversed(action_conditions) if condition['kind'] == 'byte_comparison'), selected_references)
            material_constraint = _preservation(clause, workspace, conditional_references, original_references, intent.actions)
            if material_constraint:
                key, value = material_constraint
                if allowed:
                    if key in ('exclude', 'preserve_paths'):
                        intent.constraints[key] = list(dict.fromkeys(intent.constraints.get(key, []) + value)); intent.entities.extend(value)
                    elif key in ('no_target_changes', 'keep_originals'): intent.constraints[key] = value
                    elif intent.actions: intent.actions[-1][key] = value
                    else: raise ValueError('State the task to which this preservation clause applies.')
                continue
            before_move = re.fullmatch(r'create\s+it\s+before\s+moving\s+(.+?)\s+into\s+it', clause, re.I)
            if before_move and action_conditions and 'path' in action_conditions[-1]:
                clause = 'Move ' + before_move[1] + ' into ' + json.dumps(action_conditions[-1]['path']); allowed = True
            material = re.split(r'\breason\s*:\s*|\band\s+reason\s+', _unquoted(clause), maxsplit=1, flags=re.I)[0]
            if re.search(r'\b(?:after|before|until|once|upon|following|pending|whenever|when|unless|provided|assuming|while|if)\s+', material, re.I):
                raise ValueError('State one complete supported observable condition; owner approval and temporal conditions cannot be assumed.')
            creation = re.fullmatch(r'create\s+(?:a\s+folder\s+(?:named\s+)?)?(.+)', clause, re.I)
            if creation and not re.match(r'^create\s+(?:(?:a|the)\s+)?(?:(?:local|workspace)\s+)*(?:report|dossier)(?=\s|$)', clause, re.I):
                pending_destination = _destination(creation[1]); continue
            action = knowledge_clause(clause, lambda source: _entities(source, workspace), intent.actions)
            if action is not None: pass
            elif re.match(r'^(?:ingest|(?:read|load)\s+.+\s+into\s+memory)\b', clause, re.I):
                description = re.sub(r'^ingest\s+(?:only\s+)?|^(?:read|load)\s+', '', clause, flags=re.I)
                description = re.sub(r'\s+(?:into\s+memory|as\s+local\s+knowledge)$', '', description, flags=re.I)
                paths, scope = _selection(description, workspace, selected_references)
                action = {'kind': 'ingest', 'paths': paths}
                if scope: action['scope'] = scope
            elif re.match(r'^answer\b', clause, re.I):
                inquiry = re.fullmatch(r'answer\s+(.+?)\s+from\s+remembered\s+facts', clause, re.I)
                if not inquiry: raise ValueError('State the complete inquiry to answer from remembered facts.')
                action = {'kind': 'query', 'query': inquiry[1]}
            elif re.match(r'^(?:query|search memory|search remembered|search facts|ask)\b', clause, re.I):
                query = re.sub(r'^(?:query\s+local\s+knowledge\s+for|query|search\s+memory\s+for\s+(?:the\s+literal\s+term\s+)?|search remembered facts for|search facts for|ask)\s*', '', clause, flags=re.I)
                action = {'kind': 'query', 'query': _name(query) if re.fullmatch(r'"[^"\n]*"|\'[^\'\n]*\'', query) else query}
            elif re.match(r'^(?:for\s+.+?,\s*treat|resolve|settle|choose|use\s+.+as\s+(?:the\s+)?chosen\s+authority)\b', clause, re.I):
                action = _resolution(clause, workspace)
                selected_authority = re.fullmatch(r'use\s+(.+?)\s+as\s+(?:the\s+)?chosen authority for\s+(.+?),\s*recording\s+(\S+)\s+and reason\s+(.+)', clause, re.I)
                if selected_authority:
                    action = {'kind': 'resolve', 'subject': selected_authority[2], 'winning_token': selected_authority[3],
                              'authority': _name(selected_authority[1]), 'reason': selected_authority[4]}
                match = re.fullmatch(r'(?:(?:resolve|settle)\s+(.+?)\s+(?:to|as)\s+(\S+)|choose\s+(\S+)\s+for\s+(.+?))'
                                     r'(?:,?\s+using\s+(.+?)\s+as\s+authority)?(?:;?\s+reason\s*:\s*(.+))?', clause, re.I)
                if action is None and not match:
                    unresolved = re.fullmatch(r'resolve\s+(.+)', clause, re.I)
                    raise ValueError('Which value and authority should resolve ' + unresolved[1] + '?' if unresolved
                                     else 'Select the winning value and its subject; an authority and reason may be supplied.')
                if action is None:
                    subject, winning = (match[1], match[2]) if match[1] else (match[4], match[3])
                    action = {'kind': 'resolve', 'subject': _name(subject.strip()), 'winning_token': winning,
                              'authority': _destination(match[5]) if match[5] else None, 'reason': match[6] or ''}
            elif re.match(r'^(?:repair|fix)\b', clause, re.I):
                description = re.sub(r'^(?:repair|fix)\s+(?:the\s+)?(?:Python\s+)?(?:project\s+(?:in\s+)?|code\s+in\s+)?', '', clause, flags=re.I)
                directories = workspace.get('project_roots', []) or workspace.get('directories', [])
                exact = _name(description)
                matches = [p for p in directories if p == exact or p.rsplit('/', 1)[-1] == exact]
                if not matches and description.casefold() in ('this project', 'project', 'code', 'this folder'): matches = ['']
                if len(matches) != 1: raise ValueError('Which project, observed failure and expected behavior should be repaired?')
                action = {'kind': 'repair', 'directory': matches[0]}
            elif re.match(r'^(?:undo|restore the last)', clause, re.I):
                exact_undo = re.fullmatch(r'undo\s+transaction\s+["\']([a-f0-9]{16,64})["\']', clause, re.I)
                ordinary_undo = re.fullmatch(r'undo\s+the\s+previous\s+ProjectX\s+workspace\s+action|restore\s+the\s+last\s+workspace\s+change\s+with\s+undo', clause, re.I)
                if exact_undo: clause = 'Undo ' + exact_undo[1]
                elif ordinary_undo: clause = 'Undo last'
                undo = re.fullmatch(r'(?:undo|restore)(?:\s+(?:the\s+)?(?:last|most recent)(?:\s+(?:transaction|action|task|change))?|\s+([a-f0-9]{16,64}))?'
                                    r'(?:\s+(?:because|as\s+a\s+correction)\s+(.+)|[;,]?\s+reason\s*:\s*(.+))?', clause, re.I)
                if not undo: raise ValueError('State the exact transaction to undo, or request the last transaction; give any correction reason separately.')
                reason = undo[2] or undo[3] or ''
                correction = bool(re.search(r'\b(?:incorrect|wrong|mistake|correction)\b', clause, re.I))
                action = {'kind': 'undo', 'tx_id': undo[1] or options.get('tx_id'), 'correction': correction, 'reason': reason if correction else ''}
            elif re.match(r'^quarantine\s+', clause, re.I):
                description = re.sub(r'^quarantine\s+', '', clause, flags=re.I)
                annotation = re.fullmatch(r'(.+?),\s*a\s+disposable\s+(?:byte-identical\s+)?copy\s+of\s+(.+)', description, re.I)
                if annotation:
                    description = annotation[1]
                    originals = _entities(annotation[2], workspace)
                    selected = _entities(description, workspace)
                    if len(originals) != 1 or len(selected) != 1: raise ValueError('Select one exact disposable copy and one original.')
                    original_references = originals
                    before = len(intent.conditions)
                    _, matching = _condition('quarantine it only if ' + json.dumps(selected[0]) + ' is byte-identical to ' + json.dumps(originals[0]), intent, workspace)
                    action_conditions.extend(intent.conditions[before:]); allowed = allowed and matching
                description = re.sub(r'^(?:the\s+)?duplicate\s+', '', description, flags=re.I)
                paths = selected_references if description.casefold() in ('it', 'them', 'that file', 'the file') and selected_references else _entities(description, workspace)
                intent.constraints['quarantine_paths'] = paths
                action = {'kind': 'organize', 'paths': paths, 'quarantine': True}
            elif re.match(r'^use\s+.+\s+for\s+', clause, re.I):
                associations = re.split(r'\s+and\s+(?=[^,]+?\s+for\s+)', re.sub(r'^use\s+', '', clause, flags=re.I), flags=re.I)
                moves = {}; paths = []
                for association in associations:
                    mapping = re.fullmatch(r'(.+?)\s+for\s+(.+)', association, re.I)
                    if not mapping: raise ValueError('Pair each destination with its selected files.')
                    selected = _entities(mapping[2], workspace); destination = _destination(mapping[1])
                    paths.extend(selected); moves.update({p: destination.rstrip('/') + '/' + p.rsplit('/', 1)[-1] for p in selected})
                intent.constraints.setdefault('moves', {}).update(moves)
                action = {'kind': 'organize', 'paths': paths, 'moves': moves}
            elif re.match(r'^separate\s+', clause, re.I):
                mapping = re.fullmatch(r'separate\s+(.+?)\s+and\s+(.+?)\s+into\s+(.+?)\s+and\s+(.+?),?\s+respectively', clause, re.I)
                if not mapping: raise ValueError('Pair each selected file type with its destination.')
                moves = {}; paths = []
                for description, destination in ((mapping[1], mapping[3]), (mapping[2], mapping[4])):
                    selected = _entities(description, workspace); paths.extend(selected)
                    moves.update({p: _destination(destination).rstrip('/') + '/' + p.rsplit('/', 1)[-1] for p in selected})
                intent.constraints.setdefault('moves', {}).update(moves)
                action = {'kind': 'organize', 'paths': paths, 'moves': moves}
            elif re.match(r'^(?:compose|write|produce|generate|save|create|make)\s+(?:(?:a|the)\s+)?(?:(?:local|workspace)\s+)*(?:report|dossier)(?=\s|$)', clause, re.I):
                head = r'(?:compose|write|produce|generate|save|create|make)\s+(?:(?:a|the)\s+)?(?:(?:local|workspace)\s+)*(?:report|dossier)'
                literal = r'(?:"[^"\n]+"|\'[^\'\n]+\'|[\w./\\-]+)'
                selected_report = re.fullmatch(head + r'\s+from\s+(' + literal + r')\s+(?:to|into|at|as|named|in)\s+(.+)', clause, re.I)
                report = re.fullmatch(head + r'(?:\s+about\s+(?:this|the)\s+(?:folder|workspace))?(?:\s+(?:to|into|at|as|named|in)\s+(.+))?', clause, re.I)
                if not selected_report and not report: raise ValueError('State the exact report source and output path and any complete supported condition separately.')
                output = selected_report[2] if selected_report else report[1]
                if output and not re.fullmatch(literal, output.strip()):
                    raise ValueError('Quote the exact report output path and state any other clause separately.')
                action = {'kind': 'report', 'output': _destination(output) if output else 'PROJECTX_REPORT.md'}
                if selected_report:
                    paths = _entities(selected_report[1], workspace)
                    if len(paths) != 1: raise ValueError('Select one exact observed source for this report.')
                    digest = workspace['files'][paths[0]].get('sha256')
                    if type(digest) is not str or re.fullmatch(r'[0-9a-f]{64}', digest) is None:
                        raise ValueError('The report source requires its permitted observed SHA-256 hash.')
                    action.update(paths=paths, source_paths=list(paths), source_hashes={paths[0]: digest})
            elif re.match(r'^(?:analyze|analyse|for each row|how many rows|summarize the columns)', clause, re.I):
                action = _table(clause, workspace, options)
            elif re.match(r'^(?:move|copy|put|place|sort|gather|collect|group|file|relocate)\b', clause, re.I):
                there = re.fullmatch(r'((?:move|put|place|relocate)\s+.+?)\s+there', clause, re.I)
                if there and pending_destination:
                    clause = there[1] + ' into ' + pending_destination; pending_destination = None
                move = _move_parts(clause)
                if not move: raise ValueError('State the selected files and their destination folder.')
                paths, _ = _selection(move[0], workspace, selected_references)
                numeric_reference = re.fullmatch(r'those\s+(\d+|[A-Za-z]+)', move[0], re.I)
                if numeric_reference and numeric_reference[1].casefold() != 'files' and allowed:
                    from xaip.language.workspace_clauses import cardinal
                    if cardinal(numeric_reference[1]) != len(paths):
                        raise ValueError('The stated cardinal reference does not match the actual observed selection.')
                destination = _destination(move[1], workspace); selected_references = paths
                if any(c['kind'] == 'root_level' for c in action_conditions):
                    paths = [p for p in paths if '/' not in p]
                    allowed = allowed and bool(paths)
                    for condition in action_conditions:
                        if condition['kind'] == 'root_level': condition['observed'] = bool(paths)
                paths = [p for p in paths if p not in intent.constraints['exclude']]
                moves = {p: destination.rstrip('/') + '/' + p.rsplit('/', 1)[-1] for p in paths} if allowed else {}
                intent.constraints.setdefault('moves', {}).update(moves)
                action = {'kind': 'organize', 'paths': paths if allowed else [], 'moves': moves}
                if re.match(r'^copy\b', clause, re.I):
                    action['copy_requested'] = True
                    intent.constraints['copy_paths'] = list(dict.fromkeys(intent.constraints.get('copy_paths', []) + list(moves)))
            elif re.fullmatch(r'rename\s+.+', clause, re.I):
                rename = re.fullmatch(r'rename\s+(.+?)\s+to\s+(.+)', clause, re.I)
                if rename is None: raise ValueError('State one exact source and exact renamed output path.')
                paths = _entities(rename[1], workspace)
                if len(paths) != 1: raise ValueError('Select one exact source to rename.')
                destination = _destination(rename[2]); moves = {paths[0]: destination}
                intent.constraints.update(rename_allowed=True, preserve_python_names=False)
                intent.constraints.setdefault('moves', {}).update(moves)
                action = {'kind': 'organize', 'paths': paths, 'moves': moves, 'preserve_contents': True}
            elif re.fullmatch(r'(?:organize|organise|sort)\s+(?:(?:all|the|only)\s+)?(?:(loose|root-level)\s+)?files\s+by\s+(?:file\s+)?type', clause, re.I):
                paths = list(workspace.get('files', {}))
                if re.search(r'\b(?:loose|root-level)\b', clause, re.I): paths = [path for path in paths if '/' not in path]
                action = {'kind': 'organize', 'paths': paths, 'organization': 'file_type'}
            elif re.fullmatch(r'(?:organize|organise|restructure|tidy|sort)\s+(?:this\s+|the\s+)?(?:folder|directory|workspace|files)', clause, re.I):
                action = {'kind': 'organize', 'paths': list(workspace.get('files', {}))}
            elif re.fullmatch(r'make\s+(?:this\s+|the\s+)?folder\s+tidy', clause, re.I):
                raise ValueError('Which files should be organized, and which destination or organization rule should be used?')
            elif re.fullmatch(r'summarize(?:\s+(?:the\s+)?(?:results|changes|workspace|what changed))?', clause, re.I):
                action = {'kind': 'inspect', 'operation': 'changes' if re.search(r'changed|changes', clause, re.I) else 'files', 'paths': list(workspace.get('files', {})), 'request': clause}
                if action['operation'] == 'files': action['scope'] = {'workspace': True}
            elif re.fullmatch(r'(?:show|list)\s+(?:the\s+)?distinct\s+.+?\s+values', clause, re.I):
                action = {'kind': 'query', 'query': _query_text(clause), 'limit': 50}
            elif (re.match(r'^(?:show|list|tell me whether|summarize|retrieve|quote)\b', clause, re.I)
                  and re.search(r'\b(?:claims?|facts?|remembered|evidence|settled|source|cap)\b', _unquoted(clause), re.I)
                  and not _file_inquiry(clause, workspace, selected_references)):
                action = {'kind': 'query', 'query': _query_text(clause), 'limit': 50}
            elif re.match(r'^show\s+any\s+.+\s+conflict$', clause, re.I):
                action = {'kind': 'query', 'query': _query_text(clause), 'limit': 50}
            elif re.match(r'^(?:inspect|list|show|display|(?:give me|provide) an? (?:compact )?inventory|find|read|report|count|compare|identify|tell me whether|which lines?|are the)\b', clause, re.I):
                if re.match(r'^find\b', clause, re.I) and not re.search(r'\b(?:files?|duplicates|byte-identical)\b', clause, re.I):
                    raise ValueError('Provide the exact file, schema columns or business formula to find.')
                action = _table(clause, workspace, options) if re.search(r'\b(?:columns|schema)\b', _unquoted(clause), re.I) else _inspection(clause, workspace, selected_references)
            elif re.match(r'^(?:what|who|which|does|is|retrieve|quote the remembered|summarize .*claims)\b', clause, re.I):
                if re.search(r'\blatest\b', _unquoted(clause), re.I): raise ValueError('Which source is latest, or which ordering should define latest?')
                if re.search(r'\bimportant\b', _unquoted(clause), re.I): raise ValueError('What criterion defines important?')
                action = {'kind': 'query', 'query': clause}
            elif re.fullmatch(r'make\s+.+?\s+smarter', clause, re.I):
                raise ValueError('What concrete calculation or behavior should change?')
            else: raise ValueError('Unsupported material clause: ' + original)
            if action is not None:
                if action['kind'] == 'inspect' and action.get('paths'):
                    outputs = {destination: source for prior in intent.actions
                               if prior['kind'] == 'organize' and prior.get('enabled', True)
                               for source, destination in prior.get('moves', {}).items()}
                    if all(path in outputs for path in action['paths']):
                        bindings = [{'source': outputs[path], 'destination': path,
                                     'sha256': workspace.get('files', {}).get(outputs[path], {}).get('sha256')}
                                    for path in action['paths']]
                        if any(type(binding['sha256']) is not str or re.fullmatch(r'[0-9a-f]{64}', binding['sha256']) is None
                               for binding in bindings):
                            raise ValueError('A post-move reference needs the exact observed original source hash.')
                        action['reference_bindings'] = bindings
                        action['original_paths'] = [binding['source'] for binding in bindings]
                if action['kind'] == 'query' and intent.actions and intent.actions[-1]['kind'] == 'ingest':
                    action['source_paths'] = list(intent.actions[-1]['paths']); action['show_evidence'] = True
                    action['memory_only'] = True
                action['id'] = 'action_' + str(len(intent.actions) + 1)
                action['depends_on'] = [intent.actions[-1]['id']] if intent.actions else []
                action['span'] = [start, end] if text == intent.request else [0, len(intent.request)]
                action['enabled'] = allowed
                if action_conditions: action['conditions'] = copy.deepcopy(action_conditions)
                intent.actions.append(action)
                if action['kind'] in ('inspect', 'ingest') and action.get('paths') is not None:
                    selected_references = [p for p in action['paths'] if not any(p == e or p.startswith(e.rstrip('/') + '/') for e in intent.constraints.get('exclude', []))] if allowed else None
                elif action['kind'] == 'organize':
                    moves = action.get('moves', {})
                    selected_references = list(moves.values()) if allowed and moves else None
                    original_references = list(moves) if allowed and moves else original_references
                intent.entities.extend(action.get('paths', []))
        except ValueError as error:
            intent.unsupported.append(original); intent.clarification = str(error)
    exclusions = intent.constraints.get('exclude', [])
    preserved = intent.constraints.get('preserve_paths', [])
    if any(action.get('no_quarantine') for action in intent.actions) and any(action.get('quarantine') and action['enabled'] for action in intent.actions):
        intent.clarification = 'A requested quarantine conflicts with the explicit instruction to quarantine nothing.'
    for index, action in enumerate(intent.actions):
        if action['kind'] == 'organize' and 'moves' not in action and not action.get('quarantine'):
            action['paths'] = [p for p in action['paths'] if not any(p == e or p.startswith(e.rstrip('/') + '/') for e in preserved)]
        if action.get('operation') == 'planned_files':
            action['paths'] = list(dict.fromkeys(p for future in intent.actions[index + 1:] if future['kind'] == 'organize' for p in future.get('paths', [])))
            if not action['paths']: intent.clarification = 'State the later file action whose selected inputs should be inspected.'
        action['exclusions'] = list(exclusions)
        if action['kind'] == 'report' and any(p == e or p.startswith(e.rstrip('/') + '/')
                                            for p in action.get('source_paths', []) for e in exclusions):
            intent.clarification = 'The explicit report source is excluded; select a permitted source or change the exclusion.'
        if action['kind'] in ('ingest', 'inspect') and action.get('paths'):
            action['paths'] = [p for p in action['paths'] if not any(p == e or p.startswith(e.rstrip('/') + '/') for e in exclusions)]
            if not action['paths'] and action['kind'] == 'ingest': intent.clarification = 'Every selected ingestion source is excluded; choose the intended sources.'
        if action.get('comparison') == 'exact_contents' and len(action['paths']) != 2:
            intent.clarification = 'An exact comparison source is excluded; select two intended files without excluding either.'
    for action in intent.actions:
        for condition in action.get('conditions', []):
            if condition['kind'] == 'observed_count':
                counted = next(item for item in intent.actions if item['id'] == condition['action_id'])
                if counted['paths'] != condition['paths']:
                    intent.clarification = 'A later exclusion changes the earlier counted selection; state that exclusion before counting.'
    changed_paths = False
    for action in intent.actions:
        if not action['enabled']: continue
        if changed_paths and action['kind'] == 'inspect' and action.get('operation') != 'changes':
            scope = action.get('scope', {})
            if not (scope.get('workspace') or scope.get('directory') is not None or action.get('reference_bindings')):
                intent.clarification = 'Observe the selected files in a separate request after file changes; this observation uses earlier path metadata.'
                intent.unsupported.append(action.get('request', intent.request))
        if action['kind'] == 'organize' and action.get('paths'): changed_paths = True
    if not intent.actions and not intent.clarification: intent.clarification = 'State the task to perform on the selected workspace.'
    if pending_destination and not intent.clarification: intent.clarification = 'Select the files to place in the requested new folder.'
    # Known collisions are a choice for the owner, before planning can persist
    # an intent or run the filesystem executor. The executor rechecks races.
    occupied = {p.casefold(): p for p in list(workspace.get('files', {})) + list(workspace.get('directories', []))}
    preserved_targets = [path.replace('\\', '/').rstrip('/').casefold() for path in preserved]
    destinations = {}
    for action in intent.actions:
        if not action['enabled']: continue
        for source, destination in action.get('moves', {}).items():
            changed_targets = [path.replace('\\', '/').casefold() for path in (source, destination)]
            if any(path == protected or path.startswith(protected + '/')
                   for path in changed_targets for protected in preserved_targets):
                intent.clarification = 'A requested file change conflicts with an explicitly preserved path.'
            key = destination.casefold()
            if key == source.casefold(): continue
            if key in occupied:
                if not intent.constraints.get('ordered_partial'):
                    intent.clarification = destination + ' already exists. Which destination or conflict rule should be used?'
            elif key in destinations and destinations[key] != source:
                if not intent.constraints.get('ordered_partial'):
                    intent.clarification = 'Multiple selected files map to ' + destination + '. Which separate destinations should be used?'
            destinations[key] = source
    return intent.to_dict()


def candidate_features(intent, action, workspace):
    """Observable sparse features for optional native ranking, with no answer IDs."""
    paths = action.get('paths', [])
    result = {'task:' + action['kind']: 1.0, 'entity_count': float(len(paths)), 'constraint_count': float(len(intent['constraints'])),
              'excluded_count': float(len(intent['constraints'].get('exclude', []))), 'condition_count': float(len(intent['conditions'])),
              'skill:' + action.get('operation', action['kind']): 1.0,
              'project_count': float(len(workspace.get('project_roots', []))), 'dependency_count': float(len(action.get('depends_on', [])))}
    result.update({'source:' + extension: 1.0 for extension in {p.rsplit('.', 1)[-1].lower() for p in paths}})
    return result
