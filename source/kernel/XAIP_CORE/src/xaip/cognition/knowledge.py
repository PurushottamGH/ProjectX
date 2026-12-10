"""Bounded local corpus ingestion and deterministic evidence-based retrieval.

Files are preflighted before reading, blocks are verified before publication,
and the complete memory update is transactional. Code verification is empirical
on documented examples or bounded syntax-directed probes, never a universal proof.
"""
from __future__ import annotations

import ast
from collections import Counter
from collections.abc import Sequence
import copy
import hashlib
from html.parser import HTMLParser
import json
import math
import os
from pathlib import Path
import re
import stat

from xaip.cognition.keywords import keyword_tokens, valid_keywords
from xaip.kernel.kernel import _check_json, canon, sha

MAX_FILES = 256
MAX_FILE_BYTES = 1_000_000
MAX_TOTAL_BYTES = 4_000_000
MAX_BLOCKS = 128
MAX_FACTS = 512
SUFFIXES = frozenset(('.py', '.md', '.txt', '.html', '.json'))
_FENCE = re.compile(r'(?m)^\s*```(python|py)\s*\n(.*?)^\s*```\s*$', re.DOTALL | re.IGNORECASE)
_ALL_FENCES = re.compile(r'(?m)^\s*```[^\n]*\n.*?^\s*```\s*$', re.DOTALL)


def _paths(sources):
    from xaip.cli import _checked_path
    if isinstance(sources, (str, Path)):
        sources = [sources]
    if not isinstance(sources, Sequence) or isinstance(sources, (bytes, bytearray)):
        raise TypeError('sources must be a path or a sequence of paths')
    if not 1 <= len(sources) <= 16:
        raise ValueError('sources must contain between 1 and 16 paths')
    files, seen, visited = [], set(), 0
    def visit(value):
        nonlocal visited
        if not isinstance(value, (str, Path)) or not str(value).strip():
            raise ValueError('each source must be a nonempty path')
        raw = Path(value).absolute()
        # is_dir alone never authorizes traversal: every lexical component and
        # link is checked by the shared path airlock before any enumeration.
        path = _checked_path(raw, directory=raw.is_dir(), must_exist=True)
        identity = str(path).casefold()
        if identity in seen:
            return
        seen.add(identity)
        visited += 1
        if visited > 2048:
            raise ValueError('corpus directory inventory exceeds bounds')
        if path.is_dir():
            for child in sorted(path.iterdir(), key=lambda item: (item.name.casefold(), item.name)):
                visit(child)
        elif path.suffix.lower() in SUFFIXES:
            info = path.stat()
            if info.st_size > MAX_FILE_BYTES:
                raise ValueError('corpus file exceeds size bound')
            files.append((path, (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)))
            if len(files) > MAX_FILES:
                raise ValueError('corpus contains too many files')
    for value in sources:
        visit(value)
    if not files:
        raise ValueError('corpus contains no supported files')
    if sum(info[2] for _, info in files) > MAX_TOTAL_BYTES:
        raise ValueError('corpus exceeds total size bound')
    return sorted(files, key=lambda pair: str(pair[0]).casefold())


def _read(path, fingerprint):
    from xaip.cli import _checked_path
    _checked_path(path, must_exist=True)
    flags = os.O_RDONLY | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NOFOLLOW', 0)
    with os.fdopen(os.open(path, flags), 'rb') as stream:
        before = os.fstat(stream.fileno())
        identity = lambda info: (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 or identity(before) != fingerprint:
            raise PermissionError('corpus file changed while opening')
        data = stream.read(MAX_FILE_BYTES + 1)
        after = os.fstat(stream.fileno())
    _checked_path(path, must_exist=True)
    if len(data) > MAX_FILE_BYTES or identity(after) != fingerprint or identity(path.stat()) != fingerprint:
        raise PermissionError('corpus file changed while reading')
    return data


class _CleanHTML(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts, self.hidden, self.code = [], [], False

    def handle_starttag(self, tag, attrs):
        if tag in ('script', 'style', 'nav', 'footer', 'iframe', 'template', 'noscript'):
            self.hidden.append(tag)
        if self.hidden:
            return
        if tag in ('h1', 'h2', 'h3', 'h4', 'h5', 'h6'):
            self.parts.append('\n# ')
        elif tag in ('p', 'div', 'section', 'br', 'tr', 'li', 'pre'):
            self.parts.append('\n')
        elif tag == 'code' and any('python' in value.lower() for _, value in attrs if value):
            self.parts.append('\n```python\n')
            self.code = True

    def handle_endtag(self, tag):
        if self.hidden:
            if tag == self.hidden[-1]:
                self.hidden.pop()
            return
        if tag == 'code' and self.code:
            self.parts.append('\n```\n')
            self.code = False
        elif tag in ('p', 'div', 'section', 'li', 'tr', 'pre', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6'):
            self.parts.append('\n')

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def _clean(text):
    parser = _CleanHTML()
    parser.feed(text)
    parser.close()
    return ''.join(parser.parts)


def valid_source_provenance(value):
    return (isinstance(value, list) and 1 <= len(value) <= 64 and all(
        isinstance(item, dict) and set(item) == {'file', 'source_sha256', 'block'}
        and isinstance(item['file'], str) and 1 <= len(item['file']) <= 4096
        and isinstance(item['source_sha256'], str) and re.fullmatch(r'[0-9a-f]{64}', item['source_sha256'])
        and type(item['block']) is int and 0 <= item['block'] < MAX_BLOCKS for item in value))


def valid_fact_record(record, expected_key=None):
    from xaip.cognition.memory_search import _envelope
    if (not isinstance(record, dict) or record.get('type') != 'knowledge_fact'
            or not isinstance(record.get('id'), str) or not record['id'].startswith('FACT|')
            or not _envelope(record, record['id'])
            or expected_key is not None and record['id'] != expected_key):
        return False
    content = record['content']
    if (set(content) - {'epistemic_status', 'row_identity'} != {'text', 'data', 'keywords', 'file', 'source_sha256', 'kind', 'line'}
            or content.get('epistemic_status', 'source_claim') != 'source_claim'
            or not isinstance(content['text'], str) or not 1 <= len(content['text']) <= 10000
            or not valid_keywords(content['keywords'])
            or content['kind'] not in ('heading', 'table', 'json', 'key_value', 'paragraph')
            or type(content['line']) is not int or not 0 <= content['line'] <= 1_000_000
            or not valid_source_provenance([{'file': content['file'], 'source_sha256': content['source_sha256'], 'block': 0}])):
        return False
    try:
        _check_json(content)
        return record['id'] == 'FACT|' + sha(canon(content))[:16]
    except (ValueError, TypeError, RecursionError):
        return False


def _fact(text, data, kind, line, path, digest):
    text = ' '.join(text.split())[:10000]
    return {'text': text, 'data': data, 'kind': kind, 'line': line, 'file': str(path),
            'source_sha256': digest, 'keywords': keyword_tokens(text + ' ' + path.stem),
            'epistemic_status': 'source_claim'}


def _facts(text, path, digest):
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if (i + 1 < len(lines) and '|' in line
                and re.fullmatch(r'\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*', lines[i + 1])):
            cells = lambda row: [part.strip() for part in row.strip().strip('|').split('|')]
            headers = cells(line)
            i += 2
            while i < len(lines) and '|' in lines[i] and lines[i].strip():
                values = cells(lines[i])
                if len(headers) == len(values) and len(headers) == len(set(headers)):
                    data = dict(zip(headers, values))
                    fact = _fact('; '.join(f'{k}: {v}' for k, v in data.items()), data, 'table', i + 1, path, digest)
                    fact['row_identity'] = {'field': headers[0], 'value': values[0]}
                    yield fact
                i += 1
            continue
        if line.startswith('#') and line.lstrip('#').strip():
            yield _fact(line.lstrip('#').strip(), None, 'heading', i + 1, path, digest)
        elif match := re.fullmatch(r'([A-Za-z][A-Za-z0-9 _./-]{1,100})\s*[:=]\s*(\S.{0,1998})', line):
            key, value = match.groups()
            yield _fact(key.strip() + ': ' + value.strip(), {key.strip(): value.strip()}, 'key_value', i + 1, path, digest)
        elif (1 <= len(line) <= 2000 and re.search(r'[.!?]$', line)
                and not line.startswith(('<', '```', '//', '{', '}'))):
            from xaip.cognition.knowledge_identity import _fact_fields
            fact = _fact(line, None, 'paragraph', i + 1, path, digest)
            if (len(line) >= 20 and len(keyword_tokens(line)) >= 3) or _fact_fields(fact):
                yield fact
        i += 1


def _probe_inputs(function):
    params = [arg.arg for arg in function.args.posonlyargs + function.args.args]
    tags = {name: 'any' for name in params}
    keys = set()
    for node in ast.walk(function):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in tags:
            tags[node.value.id] = 'dict' if node.attr in ('get', 'items', 'keys', 'values') else 'str'
        if isinstance(node, (ast.For, ast.comprehension)) and isinstance(node.iter, ast.Name) and node.iter.id in tags:
            tags[node.iter.id] = 'list'
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id in tags:
            if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
                tags[node.value.id] = 'dict'
                keys.add(node.slice.value)
            else:
                tags[node.value.id] = 'list'
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'get' and node.args:
            if isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                keys.add(node.args[0].value)
    domains = {'any': [0, 1, -1, 2, 'abc', [1, 2], {}, 5],
               'str': ['2', '3', ' A B ', '1,2', '', '4;5', 'abc', '7'],
               'list': [[], [1, 2], ['a', 'b'], [-1, 3], ['2', '3'], [0], [{'value': 2}], [4, 5]],
               'dict': [{key: n for key in sorted(keys or {'a', 'b'})} for n in range(8)]}
    return [[copy.deepcopy(domains[tags[name]][i]) for name in params] for i in range(8)]


def _code_concepts(source):
    from xaip import python_tools as ps
    from xaip.directory_perception import infer_python_tests
    tree = ps.safe_python_ast(source)
    allowed = (ast.FunctionDef, ast.Assert)
    if any(not isinstance(node, allowed) and not (isinstance(node, ast.Expr)
           and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)) for node in tree.body):
        if len(tree.body) == 1 and isinstance(tree.body[0], ast.Expr):
            source = 'def snippet(value):\n    return ' + ast.unparse(tree.body[0].value) + '\n'
            tree = ps.safe_python_ast(source)
        else:
            raise ValueError('code blocks require pure functions or a pure expression')
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    if not 1 <= len(functions) <= 32:
        raise ValueError('code block requires between 1 and 32 functions')
    definitions = ast.unparse(ast.Module(body=functions, type_ignores=[]))
    concepts = ps.extract_ast_concepts(definitions, hierarchical=True)
    if not concepts:
        raise ValueError('code block has no reusable pure concepts')
    examples = infer_python_tests(source)
    verified, failures = 0, 0
    for function in functions:
        if function.name in examples:
            cases = examples[function.name]
            if not ps.py_function_tests(source.encode(), function.name, cases):
                raise ValueError('documented code example fails')
            verified += len(cases)
            continue
        successful = 0
        for arguments in _probe_inputs(function):
            try:
                value = ps.py_call_function(source.encode(), function.name, arguments)
                _check_json(value)
                successful += 1
                verified += 1
            except (ValueError, TypeError, OverflowError) as error:
                raise ValueError('code crashes on a verification probe; supply a documented valid domain') from error
            if successful >= 2:
                break
        if successful < 2:
            raise ValueError('code crashes or lacks a verified input domain')
    return concepts, verified, failures


def ingest_knowledge(agent, sources, campaign_name='knowledge_ingest', *, _task_facts=False):
    from xaip.instructions import capture_agent, restore_agent
    from xaip.python_tools import valid_concept_record, concept_core, infer_concept_type_sig
    if agent._ep is not None or agent._state in ('stepped', 'acted'):
        raise RuntimeError('knowledge ingestion cannot run during an episode or pending action')
    agent.k.store.verify_integrity()
    if (getattr(agent, '_projectx_context', None) or {}).get('read_only', False):
        raise PermissionError('read-only brain cannot ingest knowledge')
    if (not isinstance(campaign_name, str) or re.fullmatch(r'[A-Za-z0-9_-]{1,256}', campaign_name) is None
            or campaign_name.casefold() == 'latest'):
        raise ValueError('campaign_name must be a public identifier other than latest')
    for key in agent.k.store.keys('working', 'KNOWLEDGE_INGEST|'):
        name = key.split('|', 1)[1]
        if name.casefold() == campaign_name.casefold() and name != campaign_name:
            raise ValueError('campaign name conflicts with a recorded spelling')
    files = _paths(sources)
    prepared, facts, rejected, sources_receipt, verified_sources = [], [], [], [], []
    accepted = verified = probe_failures = blocks_seen = 0
    for path, fingerprint in files:
        data = _read(path, fingerprint)
        digest = hashlib.sha256(data).hexdigest()
        sources_receipt.append({'file': str(path), 'source_sha256': digest, 'bytes': len(data)})
        try:
            text = data.decode('utf-8-sig')
        except UnicodeError:
            rejected.append({'file': str(path), 'block': 0, 'reason': 'invalid text encoding', 'source_sha256': digest})
            continue
        suffix = path.suffix.lower()
        if suffix == '.json':
            try:
                def pairs(items):
                    result = {}
                    for key, value in items:
                        if key in result:
                            raise ValueError('duplicate JSON fact key')
                        result[key] = value
                    return result
                value = json.loads(text, object_pairs_hook=pairs, parse_constant=lambda value: (_ for _ in ()).throw(ValueError('nonfinite fact')))
                _check_json(value)
                from xaip.python_tools import bounded_python_value
                bounded_python_value(value)
                entries = value.items() if isinstance(value, dict) else [('value', value)]
                for key, item in entries:
                    rendered = item if isinstance(item, str) else json.dumps(item, sort_keys=True, ensure_ascii=True)
                    facts.append(_fact(str(key) + ': ' + rendered, {key: item}, 'json', 0, path, digest))
            except (ValueError, TypeError, RecursionError, RuntimeError):
                rejected.append({'file': str(path), 'block': 0, 'reason': 'invalid JSON facts', 'source_sha256': digest})
            continue
        if suffix == '.py':
            blocks, prose = [text], ''
        else:
            # Remove scripts before extraction so script payload cannot masquerade
            # as a Python fence or a key/value fact in Markdown and plain text.
            text = re.sub(r'<(script|style|iframe|template)\b[^>]*>.*?(?:</\1\s*>|\Z)', '', text, flags=re.I | re.S)
            if suffix == '.html':
                text = _clean(text)
            matches = list(_FENCE.finditer(text))
            blocks = [match.group(2) for match in matches]
            prose = _ALL_FENCES.sub('', text)
            if re.search(r'(?im)^\s*```(?:python|py)\b', prose):
                rejected.append({'file': str(path), 'block': len(blocks), 'reason': 'unclosed code fence', 'source_sha256': digest})
                prose = re.split(r'(?im)^\s*```(?:python|py)\b', prose)[0]
            prose = _clean(prose)
        # A disposable task context can retain explicitly selected factual inputs
        # while experience/procedure learning remains disabled. It never verifies
        # or promotes embedded code as an incidental effect of reading facts.
        for block, code in enumerate([] if _task_facts else blocks):
            blocks_seen += 1
            if blocks_seen > MAX_BLOCKS:
                raise ValueError('corpus contains too many code blocks')
            provenance = {'file': str(path), 'source_sha256': digest, 'block': block}
            try:
                concepts, checks, failed_probes = _code_concepts(code)
            except (ValueError, TypeError, RecursionError, RuntimeError, OverflowError) as error:
                rejected.append(dict(provenance, reason=str(error)[:200]))
                continue
            accepted += 1
            verified += checks
            probe_failures += failed_probes
            prepared.extend((concept, provenance) for concept in concepts)
            verified_sources.append(code)
        facts.extend(_facts(prose, path, digest))
        if len(facts) > MAX_FACTS or len(prepared) > 1024:
            raise ValueError('corpus knowledge records exceed bounds')
    if len(facts) > MAX_FACTS:
        raise ValueError('corpus contains too many facts')
    concept_entries = {}
    for concept, provenance in prepared:
        key = 'CONCEPT|' + sha(canon(concept_core(concept)))[:16]
        from xaip.python_tools import concept_preconditions, concept_postconditions, merge_postconditions
        concept = dict(concept, preconditions=concept_preconditions(concept),
                       postconditions=concept_postconditions(concept),
                       epistemic_status='verified_execution', verification_scope='finite_probes')
        if key not in concept_entries:
            concept_entries[key] = dict(concept, origin=campaign_name, source_sha256=provenance['source_sha256'], uses=0,
                                       type_sig=infer_concept_type_sig(concept), knowledge_provenance=[provenance])
        else:
            entry = concept_entries[key]
            entry['keywords'] = sorted(set(entry['keywords']) | set(concept['keywords']))[:128]
            entry['postconditions'] = merge_postconditions(concept['arity'], entry['postconditions'], concept['postconditions'])
            if provenance not in entry['knowledge_provenance']:
                entry['knowledge_provenance'].append(provenance)
            if not valid_source_provenance(entry['knowledge_provenance']):
                raise ValueError('concept provenance exceeds bounds')
    fact_entries = {'FACT|' + sha(canon(fact))[:16]: fact for fact in facts}
    for entries, validator in ((concept_entries, valid_concept_record), (fact_entries, valid_fact_record)):
        for key in entries:
            previous = agent.k.store.get('semantic', key)
            if previous is not None and (not isinstance(previous, dict)
                    or previous.get('id') != key or not validator(previous)):
                raise ValueError('invalid existing knowledge record')
    snapshot = capture_agent(agent)
    try:
        concept_ids, fact_ids = [], []
        if agent.k.config['learning_enabled']:
            for key, content in sorted(concept_entries.items()):
                previous = agent.k.store.get('semantic', key)
                evidence = ['file:' + item['file'] + '#sha256:' + item['source_sha256'] for item in content['knowledge_provenance']]
                if previous is None:
                    agent.mem.store('LEARNING', 'semantic', 'code_concept', content, source='knowledge_ingest',
                                    provenance=evidence, reason='knowledge_code_verified', key=key)
                    record = dict(agent.k.store.get('semantic', key), kind='code_concept')
                    agent.k.store.write('LEARNING', 'semantic', key, record, 'concept_kind_bound', evidence)
                else:
                    updated = copy.deepcopy(previous['content'])
                    updated.update(epistemic_status='verified_execution', verification_scope='finite_probes',
                                   preconditions=content['preconditions'],
                                   postconditions=merge_postconditions(content['arity'],
                                       concept_postconditions(previous['content']), content['postconditions']))
                    updated['keywords'] = sorted(set(updated.get('keywords', [])) | set(content['keywords']))[:128]
                    provenance = updated.setdefault('knowledge_provenance', [])
                    for item in content['knowledge_provenance']:
                        if item not in provenance:
                            provenance.append(item)
                    if not valid_source_provenance(provenance):
                        raise ValueError('concept provenance exceeds bounds')
                    if updated != previous['content']:
                        agent.mem.update('LEARNING', 'semantic', key, updated, reason='knowledge_source_verified', evidence=evidence)
                concept_ids.append(key)
        if agent.k.config['learning_enabled'] or _task_facts:
            for key, content in sorted(fact_entries.items()):
                if agent.k.store.get('semantic', key) is None:
                    agent.mem.store('LEARNING', 'semantic', 'knowledge_fact', content, source='knowledge_ingest',
                                    provenance=['file:' + content['file'], 'source_sha256:' + content['source_sha256']],
                                    reason='knowledge_fact_observed', key=key)
                fact_ids.append(key)
        from xaip.python_tools import induce_schemas
        schema_ids = induce_schemas(agent, concept_ids)
        from xaip.cognition.workflow_learning import observe_verified_source
        for verified_source in verified_sources:
            observe_verified_source(agent, verified_source, campaign_name)
        receipt = {'schema': 'xaip-knowledge-ingest-v1', 'campaign': campaign_name, 'success': True,
                   'storage_scope': 'task' if _task_facts else 'brain' if agent.k.config['learning_enabled'] else 'none',
                   'schema_ids': schema_ids,
                   'sources': sources_receipt, 'accepted_blocks': accepted, 'rejected_blocks': len(rejected),
                   'rejections': rejected, 'verified_cases': verified, 'probe_failures': probe_failures,
                   'verification': 'documented examples or bounded syntax-directed probes',
                   'concept_ids': concept_ids, 'fact_ids': fact_ids,
                   'evidence': ['semantic/' + key for key in concept_ids + fact_ids]}
        if agent.k.config['learning_enabled'] or _task_facts:
            for key in ('KNOWLEDGE_INGEST|' + campaign_name, 'KNOWLEDGE_INGEST|latest'):
                agent.k.store.write('WORKSPACE', 'working', key, receipt, 'knowledge_ingested',
                                    receipt['evidence'] or ['knowledge_ingest:empty'])
            from xaip.cognition.knowledge_identity import enabled, migrate_knowledge
            if enabled(agent):
                context = getattr(agent, '_projectx_context', None) or {}
                index = agent.k.store.get('working', 'KNOWLEDGE_IDENTITY|v18') or {}
                migrate_knowledge(agent, context.get('brain_root', index.get('brain_root')))
        return copy.deepcopy(dict(receipt, state_hash=agent.k.state_hash()))
    except BaseException:
        restore_agent(agent, snapshot)
        raise


def knowledge_documents(agent):
    """Return validated original documents without logging or changing records."""
    from xaip.cognition.memory_search import _valid
    documents = []
    for kind, namespace in (('FACT', 'semantic'), ('CONCEPT', 'semantic'), ('TOOL', 'procedural'),
                            ('PLAYBOOK', 'procedural'), ('PLAYBOOK', 'working'), ('RELATION', 'semantic')):
        for key in agent.k.store.keys(namespace, kind + '|'):
            record = agent.k.store.get(namespace, key)
            if not (valid_fact_record(record, key) if kind == 'FACT' else _valid(agent, kind, key, record)):
                continue
            reliability = record.get('reliability', 1.0)
            if reliability <= 0:
                continue
            content = record.get('content', record)
            if kind == 'FACT':
                excerpt = content['text']
            elif kind == 'CONCEPT':
                excerpt = content['template']
            elif kind == 'TOOL':
                excerpt = content['source']
            elif kind == 'RELATION':
                excerpt = content['question'] + '\n' + json.dumps(content['rows'], sort_keys=True, ensure_ascii=True)
            else:
                excerpt = canon(content)[:10000]
            tokens = set(keyword_tokens(excerpt + ' ' + content.get('origin', '') + ' ' + content.get('name', '')))
            tokens.update(content.get('keywords', []))
            documents.append((key, namespace, kind, content, excerpt, reliability, tokens))
            if len(documents) > 4096:
                raise ValueError('knowledge query corpus exceeds bounds')
    return documents


def _source_value_inquiry(query, groups):
    """Bind only 'Which source states that <subject> is <literal>?' inquiries."""
    if not re.match(r'^which source states\b', query.strip(), re.I): return None
    result = {'subject': None, 'keys': set(), 'error': None}
    match = re.fullmatch(r'which source states that (.+?) is (.+?)\?', query.strip(), re.I)
    if not match:
        result['error'] = 'Use Which source states that <observed subject> is <literal value>?'
        return result
    from xaip.cognition.knowledge_identity import ground_subject
    try:
        subject = ground_subject(groups, re.sub(r'^(?:the|a|an)\s+', '', match[1].strip(), flags=re.I))
    except ValueError as error:
        result['error'] = str(error); return result
    result['subject'] = subject
    token = match[2].strip()
    explicit = token.startswith('"') or token in ('true', 'false', 'null')
    if explicit:
        try: literal = json.loads(token)
        except ValueError:
            result['error'] = 'Select one supported literal scalar value.'; return result
        if literal is not None and type(literal) not in (str, int, float, bool):
            result['error'] = 'Select one supported literal scalar value.'; return result
    values = {}
    for claim, tokens in groups[subject]:
        value = claim['value']
        if value is not None and type(value) not in (str, int, float, bool): continue
        matches_literal = canon(value) == canon(literal) if explicit else str(value) == token or canon(value) == token
        if matches_literal:
            values[canon(value)] = value
    if len(values) != 1:
        result['error'] = 'Select one exact observed typed value; the literal is missing or ambiguous.'
        return result
    chosen = next(iter(values))
    result['keys'] = {claim['id'] for claim, tokens in groups[subject] if canon(claim['value']) == chosen}
    return result


def _display_answer(matches):
    """Group FACT display only; per-source matches and identities remain intact."""
    lines, seen = [], set()
    for item in matches:
        if item['kind'] == 'FACT':
            content = item['content']
            scope = [{name: part[name] for name in ('subject', 'field', 'value', 'epistemic_status', 'resolution_id') if name in part}
                     for part in item.get('claim_scope', [])]
            group = canon([content['kind'], content.get('data'), content.get('row_identity'), scope,
                           item['text'], item['epistemic_status']])
            if group in seen: continue
            seen.add(group)
        lines.append(item['text'])
    return '\n'.join(lines) if lines else None


def query_knowledge(agent, query, limit=5, *, memory_only=False, source_pins=None):
    agent.k.store.verify_integrity()
    if not isinstance(query, str) or not query.strip() or len(query) > 4096:
        raise ValueError('query must contain between 1 and 4096 characters')
    if type(limit) is not int or not 1 <= limit <= 50:
        raise ValueError('limit must be an integer from 1 to 50')
    if type(memory_only) is not bool: raise ValueError('memory_only must be Boolean')
    if source_pins is not None and (type(source_pins) is not dict or not 1 <= len(source_pins) <= 4096
            or any(type(path) is not str or not path or len(path) > 4096 or type(digest) is not str
                   or re.fullmatch(r'[0-9a-f]{64}', digest) is None for path, digest in source_pins.items())):
        raise ValueError('source_pins require bounded exact source paths and hashes')
    wildcard = query.strip() == '*'
    requested = set() if wildcard else set(keyword_tokens(query))
    documents = knowledge_documents(agent)
    if source_pins is not None:
        documents = [entry for entry in documents if entry[2] == 'FACT'
                     and source_pins.get(entry[3]['file']) == entry[3]['source_sha256']]
    from xaip.cognition.knowledge_identity import (enabled, identity_view, deduplicate_documents,
        decorate_match, resolution_state, normal_subject, requested_subjects, project_fact, fact_source_tokens,
        policy_blocks, policy_text, claim_groups, interpreted_fields)
    view, resolution, authoritative, superseded = None, None, [], []
    subjects, scopes = None, {}
    if enabled(agent):
        view = identity_view(agent, verify_relocation=not memory_only)
        documents = deduplicate_documents(documents, view)
        resolution = resolution_state(agent, documents, view, check_sources=not memory_only)
    inquiry = _source_value_inquiry(query, claim_groups(documents, view))
    if view is not None:
        row_values = {normal_subject(content['row_identity']['value']) for key, namespace, kind, content, text, reliability, tokens
                      in documents if kind == 'FACT' and content.get('row_identity')
                      and set(keyword_tokens(str(content['row_identity']['value']))) & requested}
        if inquiry is None and len(row_values) == 1 and not wildcard:
            documents = [entry for entry in documents if not (entry[2] == 'FACT' and entry[3].get('row_identity'))
                         or normal_subject(entry[3]['row_identity']['value']) in row_values]
        subjects = requested_subjects(documents, None if wildcard else requested)
        if inquiry is not None and inquiry['subject'] is not None: subjects = {inquiry['subject']}
        for subject, choice in resolution[1].items():
            if subject in subjects:
                authoritative.append(copy.deepcopy(choice['winner']))
                superseded.extend(copy.deepcopy(choice['superseded']))
    blocks, consumed = policy_blocks(documents)
    fields = interpreted_fields(documents)[0]
    if view is None and blocks: subjects = requested_subjects(documents, None if wildcard else requested)
    if inquiry is not None and inquiry['subject'] is not None: subjects = {inquiry['subject']}
    # Keep complete applicable policy evidence before narrowing source retrieval.
    from xaip.cognition.epistemics import contradictions, result_status
    conflict_requested = set().union(*(entry[-1] for entry in documents)) if wildcard else requested
    if inquiry is not None and inquiry['error'] is None:
        conflict_requested = set().union(*(tokens for claim, tokens in claim_groups(documents, view)[inquiry['subject']]))
    conflicts = contradictions(documents, conflict_requested,
                               identity=view, resolution=resolution, subjects=subjects)
    policy_groups = claim_groups(documents, view) if blocks else {}
    value_groups, policy_evidence = [], []
    for subject, claims in sorted(policy_groups.items()):
        selected = [block for block in blocks.values() if block['scope'] == subject]
        if not selected or subjects is not None and subject not in subjects: continue
        by_value = {}
        for claim, tokens in claims: by_value.setdefault(canon(claim['value']), []).append(copy.deepcopy(claim))
        for supporting in by_value.values():
            value_groups.append({'subject': subject, 'context': selected[0]['context'], 'field': supporting[0]['field'],
                                 'value': copy.deepcopy(supporting[0]['value']), 'claims': supporting})
        policy_evidence.extend('semantic/' + original for block in selected for original in block['ids'])
    rendered = []
    for key, namespace, kind, content, excerpt, reliability, tokens in documents:
        if view is not None and kind == 'FACT' and (isinstance(content.get('data'), dict) or fields.get(key)):
            projection = project_fact(key, content, resolution[0], {} if inquiry is not None else resolution[1], subjects)
            if projection is None:
                continue
            excerpt, scopes[key] = projection
            tokens = set(keyword_tokens(excerpt)) | fact_source_tokens(content)
        elif key in blocks:
            if subjects is not None and blocks[key]['scope'] not in subjects: continue
            excerpt = policy_text(blocks[key]); tokens = set(keyword_tokens(excerpt)) | fact_source_tokens(content)
        elif key in consumed:
            continue
        if inquiry is not None and (inquiry['error'] or kind != 'FACT' or key not in inquiry['keys']): continue
        rendered.append((key, namespace, kind, content, excerpt, reliability, tokens))
    frequencies = Counter(token for entry in rendered for token in entry[-1])
    count = len(rendered)
    average = sum(len(entry[-1]) for entry in rendered) / max(1, count)
    matches = []
    for key, namespace, kind, content, excerpt, reliability, tokens in rendered:
        overlap = (set(tokens) if wildcard else requested & tokens)
        if not overlap and not (inquiry is not None and inquiry['error'] is None and key in inquiry['keys']):
            continue
        normalizer = 1 + 1.2 * (0.25 + 0.75 * len(tokens) / max(1, average))
        score = sum(math.log(1 + (count - frequencies[token] + 0.5) / (frequencies[token] + 0.5))
                    * 2.2 / normalizer for token in sorted(overlap)) * reliability
        matches.append({'id': key, 'namespace': namespace, 'kind': kind, 'content': copy.deepcopy(content),
                        'text': excerpt, 'score': round(score, 10), 'reliability': reliability,
                        'epistemic_status': content.get('epistemic_status', 'verified_execution' if kind == 'TOOL' else 'source_claim'),
                        'matched_tokens': sorted(overlap)})
        if view is not None:
            decorate_match(matches[-1], view)
            if key in scopes:
                matches[-1]['claim_scope'] = copy.deepcopy(scopes[key])
                matches[-1]['epistemic_status'] = result_status(scopes[key], [])
    matches.sort(key=lambda value: (-value['score'], -value['reliability'], value['namespace'], value['id']))
    matches = matches[:limit]
    evidence = [item['namespace'] + '/' + item['id'] for item in matches]
    evidence.extend(policy_evidence)
    evidence = list(dict.fromkeys(evidence))
    answer = _display_answer(matches)
    result = {'query': query, 'status': 'ok' if matches else 'unknown', 'answer': answer,
            'epistemic_status': result_status(matches, conflicts), 'contradictions': conflicts,
            'text': answer if matches else 'Unknown: no grounded evidence in memory.',
            'matches': matches, 'count': len(matches), 'evidence': evidence, 'state_hash': agent.k.state_hash()}
    if inquiry is not None and inquiry['error']: result['text'] = 'Unknown: ' + inquiry['error']
    if view is not None:
        result.update(authoritative_claim=authoritative[0] if len(authoritative) == 1 else None,
                      authoritative_claims=authoritative, superseded_claims=superseded,
                      resolutions=copy.deepcopy(resolution[2]))
    if value_groups: result['policy_values'] = value_groups
    if memory_only:
        result.update(memory_only=True, current_sources_checked=False,
                      verification_scope='authenticated_retained_claims')
    return result
