"""Closed instruction grammar with atomic agent and workspace rollback."""
from __future__ import annotations

import copy
import json
import re

_SEPARATOR = re.compile(r'\s+then(?:\s+|$)', re.IGNORECASE)
_JSON_START = re.compile(r'^invent\s+tool\s+[a-zA-Z_][a-zA-Z0-9_]*\s*\([^()]*\)\s+from\s*$',
                         re.IGNORECASE | re.DOTALL)
_WRAPPER = re.compile(r'^(?:(?:hey\s+)?xaip|please|can\s+you|could\s+you|would\s+you|i\s+want\s+you\s+to)(?:\s*[:,]\s*|\s+|$)',
                      re.IGNORECASE)
_TRAILING_PLEASE = re.compile(r'(?:,\s*|\s+)please(?:\s*[.!?])?\s*$', re.IGNORECASE)


def _outside_quotes(text, position):
    quote, index = None, 0
    while index < position:
        char = text[index]
        if quote:
            if char == '\\':
                index += 2
                continue
            if text.startswith(quote, index):
                index += len(quote)
                quote = None
                continue
        elif char in '\"\'' and not (char == "'" and index > 0 and text[index - 1].isalnum()):
            quote = char * 3 if text.startswith(char * 3, index) else char
            index += len(quote)
            continue
        index += 1
    return quote is None


def normalize_conversational_clause(text):
    """Remove finite politeness wrappers without interpreting payload text."""
    if not isinstance(text, str):
        raise TypeError('conversational clause must be text')
    result = text.strip()
    wrapped = False
    while True:
        match = _WRAPPER.match(result)
        if match is None:
            break
        wrapped = True
        result = result[match.end():].lstrip()
    while True:
        match = _TRAILING_PLEASE.search(result)
        if match is None or not _outside_quotes(result, match.start()):
            break
        source = re.fullmatch(r'learn\s+code\s+from\s+(.+)', result, re.IGNORECASE | re.DOTALL)
        if source and re.match(r'(?:def|async\s+def|import|from)\b', source.group(1), re.IGNORECASE):
            break
        title = re.fullmatch(r'write\s+[a-z_]+\s+titled\s+(.+)', result, re.IGNORECASE | re.DOTALL)
        if title:
            remaining = result[title.start(1):match.start()].strip()
            if not remaining or not wrapped and not title.group(1).startswith(('"', "'")):
                break
        result = result[:match.start()].rstrip()
    return result


def capture_agent(agent):
    """Copy transactional state and live cache owners without reopening disk."""
    owners = [owner for reference in getattr(agent, '_compaction_zones', ())
              if (owner := reference()) is not None and hasattr(owner, '__dict__')]
    memo = {id(agent): agent, id(agent.k): agent.k}
    memo.update((id(owner), owner) for owner in owners)
    # Kernel records, runtime caches and bound owners can share the same
    # mutable values; one memo preserves those aliases across the snapshot.
    return (copy.deepcopy(agent.k.__dict__, memo),
            copy.deepcopy(agent.__dict__, memo),
            [(owner, copy.deepcopy(owner.__dict__, memo)) for owner in owners])


def restore_agent(agent, snapshot):
    kernel, runtime, owners = snapshot
    agent.k.__dict__.clear()
    agent.k.__dict__.update(kernel)
    agent.__dict__.clear()
    agent.__dict__.update(runtime)
    for owner, metadata in owners:
        owner.__dict__.clear()
        owner.__dict__.update(metadata)
    agent.k.store.verify_integrity()


def split_clauses(text):
    """Recognize separators outside quoted strings and JSON containers."""
    clauses, start, index, quote, stack = [], 0, 0, None, []
    while index < len(text):
        char = text[index]
        if quote:
            if char == '\\':
                index += 2
                continue
            if text.startswith(quote, index):
                index += len(quote)
                quote = None
                continue
        elif char in '\"\'' and not (char == "'" and index > 0
                                      and (text[index - 1].isalnum() or text[index - 1] in ')]}')):
            quote = char * 3 if text.startswith(char * 3, index) else char
            index += len(quote)
            continue
        elif char in '[{' and (stack or _JSON_START.fullmatch(normalize_conversational_clause(text[start:index]))):
            stack.append(char)
        elif char in ']}' and stack:
            if stack.pop() != {']': '[', '}': '{'}[char]:
                raise ValueError('unbalanced instruction container')
        elif not stack:
            separator = _SEPARATOR.match(text, index)
            if char == ';' or separator:
                clauses.append(text[start:index].strip())
                index += 1 if char == ';' else len(separator.group())
                start = index
                continue
        index += 1
    clauses.append(text[start:].strip())
    if len(clauses) > 1 and (quote or stack or any(not clause for clause in clauses)):
        raise ValueError('instruction chain contains an empty or unbalanced clause')
    if len(clauses) > 8:
        raise ValueError('instruction chains support at most eight clauses')
    if len(clauses) == 1 and re.match(r'^then\s', text, re.IGNORECASE):
        raise ValueError('instruction chain contains an empty clause')
    return [normalize_conversational_clause(clause) for clause in clauses]


def _unquote(value):
    if len(value) >= 6 and value[:3] in ('\"\"\"', "'''") and value[-3:] == value[:3]:
        return value[3:-3]
    if len(value) >= 2 and value[0] == value[-1] and value[0] in '\"\'':
        return value[1:-1]
    return value


def _batch_directories(text):
    """Split comma-separated paths while retaining quoted commas and spaces."""
    if not _outside_quotes(text, len(text)):
        raise ValueError('batch directory paths contain an unclosed quote')
    positions = [index for index, char in enumerate(text) if char == ',' and _outside_quotes(text, index)]
    starts, ends = [0] + [index + 1 for index in positions], positions + [len(text)]
    paths = [_unquote(text[start:end].strip()) for start, end in zip(starts, ends)]
    if not 1 <= len(paths) <= 8 or any(not path for path in paths):
        raise ValueError('batch requires one to eight nonempty directory paths')
    return paths


def compile_clause(instruction, zone, chained=False):
    """Validate the complete grammar before executing a chain's first step."""
    instruction = normalize_conversational_clause(instruction)
    flags = re.IGNORECASE | re.DOTALL
    if re.match(r'^(?:pursue\s+)?mission\s+\S',instruction,re.I):
        return 'pursue_mission',(instruction,)
    from xaip.language.phrases import parse_teaching
    teaching = parse_teaching(instruction)
    if teaching is not None:
        return 'teach_phrase', teaching
    match = re.fullmatch(r'ingest\s+knowledge\s+from\s+(.+)', instruction, flags)
    if match:
        return 'ingest_knowledge', (_unquote(match.group(1)),)
    match = re.fullmatch(r'(?:ask|query\s+knowledge)\s+(.+)', instruction, flags)
    if match:
        return 'query_knowledge', (_unquote(match.group(1)),)
    match = re.fullmatch(r'learn\s+code\s+from\s+(.+)', instruction, flags)
    if match:
        return 'observe_code', (_unquote(match.group(1)),)
    match = re.fullmatch(r'self\s+train(?:\s+([+-]?\d+)\s+exercises)?', instruction, re.IGNORECASE)
    if match:
        budget = 4 if match.group(1) is None else int(match.group(1))
        if not 1 <= budget <= 16:
            raise ValueError('max_exercises must be between 1 and 16')
        return 'self_train', (budget,)
    match = re.fullmatch(r'invent\s+tool\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(([^()]*)\)\s+from\s+(.+)',
                        instruction, flags)
    if match:
        from xaip.python_tools import normalize_tool_name, validate_tool_examples
        name = normalize_tool_name(match.group(1))
        params = [item.strip() for item in match.group(2).split(',')] if match.group(2).strip() else []
        examples = json.loads(match.group(3))
        validate_tool_examples(examples, params)
        return 'invent_tool', (name, examples, params)
    if re.fullmatch(r'consolidate\s+memory', instruction, re.IGNORECASE):
        return 'consolidate', ()
    if re.fullmatch(r'compact\s+memory', instruction, re.IGNORECASE):
        return 'compact_memory', ()
    match = re.fullmatch(r'audit\s+module\s+(.+)', instruction, re.IGNORECASE)
    if match:
        return 'audit_module', (_unquote(match.group(1).strip()),)
    match = re.fullmatch(r'autopilot\s+batch\s+(.+)\s+as\s+([a-z0-9_-]+)', instruction, re.IGNORECASE)
    if match:
        return 'autopilot_batch', (_batch_directories(match.group(1)), match.group(2))
    match = re.fullmatch(r'(?:run\s+sovereign\s+cycle\s+on|doctor)\s+(.+)\s+as\s+([a-z0-9_-]+)',
                        instruction, re.IGNORECASE)
    if match:
        return 'run_sovereign_cycle', (_batch_directories(match.group(1)), match.group(2))
    match = re.fullmatch(r'write\s+([a-z_]+)\s+titled\s+(.+)', instruction, re.IGNORECASE)
    if match:
        from xaip.language.writer import validate_document_options
        kind, title = match.group(1).lower(), match.group(2).strip()
        if chained:
            title = _unquote(title)
        validate_document_options(kind, title, None)
        return 'compose_document', (kind, title, zone)
    match = re.fullmatch(r'repair\s+workspace\s+([a-z0-9_-]+)', instruction, re.IGNORECASE)
    if match:
        if zone is None:
            raise ValueError('repair workspace requires a containment zone')
        return 'execute_task', (zone, match.group(1))
    match = re.fullmatch(r'auto\s+repair\s+directory\s+(.+)\s+as\s+([a-z0-9_-]+)', instruction, re.IGNORECASE)
    if match:
        return 'auto_repair_directory', (_unquote(match.group(1).strip()), match.group(2))
    match = re.fullmatch(r'autopilot\s+directory\s+(.+)\s+as\s+([a-z0-9_-]+)', instruction, re.IGNORECASE)
    if match:
        return 'autopilot', (_unquote(match.group(1).strip()), match.group(2))
    match = re.fullmatch(r'diagnose\s+directory\s+(.+)', instruction, re.IGNORECASE)
    if match:
        return 'explain_failure', (_unquote(match.group(1).strip()),)
    match = re.fullmatch(r'apply\s+diagnosis\s+to\s+directory\s+(.+)\s+as\s+([a-z0-9_-]+)', instruction, re.IGNORECASE)
    if match:
        return 'apply_repair_plan', (_unquote(match.group(1).strip()), match.group(2))
    if chained:
        raise ValueError('unsupported instruction clause')
    return None


def prepare_clauses(agent, text, zone=None, strict_chain=True):
    """Resolve taught forms before both execution and filesystem preflight."""
    from xaip.language.phrases import match
    clauses = split_clauses(text)
    prepared = []
    for clause in clauses:
        item = compile_clause(clause, zone, False)
        if item is not None and len(clauses) > 1 and strict_chain:
            item = compile_clause(clause, zone, True)
        if item is None:
            learned = match(agent, clause)
            if learned and learned.get('status') == 'ambiguous_phrase':
                return clauses, learned
            if learned:
                item = compile_clause(learned['canonical'], zone, len(clauses) > 1 and strict_chain)
        if item is None and len(clauses) > 1 and strict_chain:
            raise ValueError('unsupported instruction clause')
        prepared.append(item)
    return clauses, prepared


def execute_chain(agent, clauses, prepared, zone):
    if agent._ep is not None or agent._state in ('stepped', 'acted'):
        raise RuntimeError('instruction chains cannot run during an episode or pending action')
    agent.k.store.verify_integrity()
    from xaip.environment import ContainmentZone
    zones = []
    if zone is not None:
        if not isinstance(zone, ContainmentZone):
            raise TypeError('instruction chain requires a containment zone')
        zones.append(zone)
    for operation, args in prepared:
        directories = args[0] if operation in ('autopilot_batch', 'run_sovereign_cycle') else (
            [args[0]] if operation in ('auto_repair_directory', 'autopilot', 'apply_repair_plan') else [])
        for directory in directories:
            candidate = ContainmentZone.from_directory(directory)
            if all(candidate.root != item.root for item in zones):
                zones.append(candidate)
    state = capture_agent(agent)
    snapshots = []
    paused = None
    try:
        for item in zones:
            metadata = copy.deepcopy(item.__dict__)
            snapshots.append((item, metadata, item.snapshot_zone()))
        results = []
        for operation, args in prepared:
            result = getattr(agent, operation)(*args)
            if isinstance(result, dict) and result.get('status') == 'ambiguous' and result.get('pending_inquiry'):
                paused = copy.deepcopy(result)
                if not isinstance(paused['pending_inquiry'], dict):
                    paused['pending_inquiry'] = copy.deepcopy(agent.k.store.get('working', 'PENDING_INQUIRY'))
                raise RuntimeError('instruction paused for a distinguishing input')
            if isinstance(result, dict) and result.get('success') is False:
                raise RuntimeError('instruction step failed')
            results.append(copy.deepcopy(result))
        receipt = {'clauses': list(clauses), 'steps_completed': len(results),
                   'results': copy.deepcopy(results), 'success': True, 'tick': agent.k.clock}
        agent.k.store.write('WORKSPACE', 'working', 'INSTRUCTION|latest', receipt,
                            'instructions_completed', ['instruction:' + str(i + 1) for i in range(len(results))])
        return copy.deepcopy({'chained': True, 'steps_completed': len(results),
                              'results': results, 'state_hash': agent.k.state_hash()})
    except BaseException:
        failures = []
        for item, metadata, snapshot in reversed(snapshots):
            try:
                # A chain owns its preflight snapshot across any intermediate seal.
                item._min_valid_seq = metadata['_min_valid_seq']
                item.restore_zone(snapshot)
                item.__dict__.clear()
                item.__dict__.update(metadata)
            except Exception as exc:
                failures.append(exc)
        restore_agent(agent, state)
        if failures:
            raise RuntimeError('instruction rollback could not restore every workspace') from failures[0]
        if paused is not None:
            from xaip.directory_perception import containment_from_directory
            from xaip.cognition.pending_inquiry import context_hash
            import hashlib
            pending = paused['pending_inquiry']
            workspace = pending.get('workspace')
            if workspace is not None:
                restored = containment_from_directory(workspace['root'], goals=workspace.get('goals'))
                workspace['context_sha256'] = context_hash(restored)
                workspace['source_sha256'] = hashlib.sha256(restored._path(workspace['path']).read_bytes()).hexdigest()
            agent.k.store.write('WORKSPACE', 'working', 'PENDING_INQUIRY', pending,
                                'instruction_inquiry_pending', ['synthesis:' + pending['tool_name']])
            return dict(paused, chained=True, rolled_back=True, steps_completed=0,
                        state_hash=agent.k.state_hash())
        raise
