"""ProjectX's shared observe/compile/plan/act/verify/reconcile task loop."""
from __future__ import annotations
import copy
import hashlib
import json
import re
import math
import time
import uuid
import hmac
from dataclasses import asdict, is_dataclass
from pathlib import Path

from xaip import computer_tools as COMPUTER
from xaip.instructions import capture_agent, restore_agent
from xaip.kernel.kernel import canon
from xaip.language.native_cortex import compile_task, candidate_features
from xaip.planning.task_types import TaskPlan, TaskEpisode, TaskIntent

IDENTITY = 'ProjectX'
MOTTO = 'Because X means Anything and Everything.'
DEFAULT_LIMITS = {'max_bytes': 1024 ** 3, 'max_files': 10000, 'max_recovery_bytes': 2 * 1024 ** 3}


def _preference_key(scope, rule_text):
    return 'PREF|' + hashlib.sha256(canon({'scope': scope, 'rule_text': rule_text}).encode()).hexdigest()[:24]


def _preference_digest(agent, record):
    context = getattr(agent, '_projectx_context', None) or {}
    key = context.get('_auth_key')
    if key is None:
        return hashlib.sha256(canon(record).encode()).hexdigest()
    return hmac.new(key, canon(record).encode(), hashlib.sha256).hexdigest()


def set_preference(agent, scope, rule_text, *, auth_key=None, active=True):
    if not isinstance(scope, str) or not scope.strip() or len(scope) > 512:
        raise ValueError('preference scope must be nonempty text')
    if not isinstance(rule_text, str) or not rule_text.strip() or len(rule_text) > 4096:
        raise ValueError('preference rule must be nonempty text')
    if type(active) is not bool: raise ValueError('active must be Boolean')
    context = _context(agent, writable=True)
    from xaip.kernel.kernel import normalize_auth_key
    supplied = normalize_auth_key(auth_key) if auth_key is not None else context.get('_auth_key')
    if supplied is None or supplied != context.get('_auth_key'):
        raise PermissionError('authenticated owner preference requires the bound brain key')
    scope, rule_text = scope.strip(), rule_text.strip()
    key = _preference_key(scope, rule_text)
    record = {'scope': scope, 'rule_text': rule_text, 'active': active,
              'created_tick': agent.k.meta.get('tick', 0)}
    record['hmac_sha256'] = hmac.new(supplied, canon(record).encode(), hashlib.sha256).hexdigest()
    snapshot = capture_agent(agent)
    try:
        agent.k.store.write('WORKSPACE', 'working', key, record, 'owner_preference_authenticated', ['preference:' + key])
        from xaip.cognition.brain_workspace import persist_projectx
        persist_projectx(agent)
    except BaseException:
        restore_agent(agent, snapshot)
        raise
    return dict(id=key, **record)


def list_preferences(agent, scope=None, *, auth_key=None):
    context = _context(agent, writable=False)
    from xaip.kernel.kernel import normalize_auth_key
    supplied = normalize_auth_key(auth_key) if auth_key is not None else (context or {}).get('_auth_key')
    if supplied is not None and (context or {}).get('_auth_key') is not None and supplied != context['_auth_key']:
        raise PermissionError('preference authentication key does not match the bound brain')
    result = []
    for key in agent.k.store.keys('working', 'PREF|'):
        record = agent.k.store.get('working', key)
        if not isinstance(record, dict) or (scope is not None and record.get('scope') != scope): continue
        unsigned = {k: v for k, v in record.items() if k != 'hmac_sha256'}
        expected = hmac.new(supplied, canon(unsigned).encode(), hashlib.sha256).hexdigest() if supplied else hashlib.sha256(canon(unsigned).encode()).hexdigest()
        if not hmac.compare_digest(str(record.get('hmac_sha256', '')), expected):
            raise ValueError('preference integrity check failed')
        if record.get('active') is True:
            result.append(dict(id=key, **record))
    return result


def remove_preference(agent, preference_id, *, auth_key=None):
    if not isinstance(preference_id, str) or not preference_id.startswith('PREF|'):
        raise ValueError('invalid preference id')
    context = _context(agent, writable=True)
    from xaip.kernel.kernel import normalize_auth_key
    supplied = normalize_auth_key(auth_key) if auth_key is not None else context.get('_auth_key')
    if supplied is None or supplied != context.get('_auth_key'): raise PermissionError('authenticated owner preference requires the bound brain key')
    current = agent.k.store.get('working', preference_id)
    if current is None or current.get('active') is not True: return {'removed': False, 'id': preference_id}
    unsigned = {key: value for key, value in current.items() if key != 'hmac_sha256'}
    unsigned.update(active=False, revoked_tick=agent.k.meta.get('tick', 0))
    unsigned['hmac_sha256'] = hmac.new(supplied, canon({key: value for key, value in unsigned.items()
                                                         if key != 'hmac_sha256'}).encode(), hashlib.sha256).hexdigest()
    snapshot = capture_agent(agent)
    try:
        agent.k.store.write('WORKSPACE', 'working', preference_id, unsigned,
                            'owner_preference_revoked', ['preference:' + preference_id])
        from xaip.cognition.brain_workspace import persist_projectx
        persist_projectx(agent)
    except BaseException:
        restore_agent(agent, snapshot)
        raise
    return {'removed': True, 'id': preference_id}


def _preference_exclusion(rule_text):
    match = re.search(r'\b(?:exclude|never\s+touch|leave)\s+(?P<path>"[^"]+"|\x27[^\x27]+\x27|[^\s,;]+)', rule_text, re.I)
    if not match: return None, None
    value = match['path'].strip('"\x27').replace('\\', '/')
    if value.startswith('*.') and re.fullmatch(r'\*\.[A-Za-z0-9][A-Za-z0-9_.-]{0,63}', value):
        return None, value[1:].casefold()
    if (not value or value.startswith('/') or any(part in ('', '.', '..') for part in value.rstrip('/').split('/'))
            or any(char in value for char in '<>:"|?*')):
        return None, None
    return value.rstrip('/'), None


def _preference_clauses(rule_text):
    from xaip.instructions import _outside_quotes
    cuts = [m for m in re.finditer(r'\s+and\s+', rule_text, re.I) if _outside_quotes(rule_text, m.start())]
    clauses = []; start = 0
    for cut in cuts: clauses.append(rule_text[start:cut.start()]); start = cut.end()
    return clauses + [rule_text[start:]]


def _preference_exclusions(rule_text):
    return [_preference_exclusion(clause) for clause in _preference_clauses(rule_text)
            if 'exclude' in _preference_support(clause)[0]]


def _turn_inclusions(text):
    from xaip.instructions import _outside_quotes
    selected = []
    for match in re.finditer(r'\b(?:include|allow|use)\s+("[^"\n]+"|\x27[^\x27\n]+\x27|[^\s,;]+)', text, re.I):
        if _outside_quotes(text, match.start()):
            path, _ = _preference_exclusion('exclude ' + match[1])
            if path: selected.append(path)
    return selected


def _preference_scope_matches(scope, root):
    if scope in ('*', 'global', str(root or ''), getattr(root, 'name', '')):
        return True
    # Only explicit path-shaped scopes acquire canonical workspace matching.
    # A plain name remains the existing name scope; global tokens stay literal.
    if root is None or not isinstance(scope, str) or not (
            '/' in scope or '\\' in scope or scope in ('.', '..')):
        return False
    try:
        return COMPUTER.checked_root(scope) == COMPUTER.checked_root(root)
    except (OSError, ValueError, PermissionError):
        return False


def _active_preferences(agent, root, text):
    try:
        preferences = list_preferences(agent)
    except (ValueError, PermissionError):
        raise PermissionError('stored owner preference integrity could not be verified')
    if isinstance(text, str) and re.search(r'\b(?:override|ignore)\s+(?:my\s+|the\s+|stored\s+)?preferences?\b', text, re.I):
        return []
    selected = []
    for item in preferences:
        scope = item.get('scope', '')
        if not _preference_scope_matches(scope, root):
            continue
        rule = item['rule_text'].casefold()
        if isinstance(text, str) and ('backup' in rule and re.search(
                r'\b(?:delete|remove|discard|replace)\s+(?:the\s+)?backups?\b', text, re.I)
                or ('rename' in rule and re.search(r'\brename\s+(?:the\s+)?(?:python\s+)?files?\b', text, re.I))):
            continue
        selected.append(item)
    return selected


def _merge_preferences(agent, text, state, root, preferences=None):
    preferences = _active_preferences(agent, root, text) if preferences is None else preferences
    constraints = state.setdefault('preference_constraints', [])
    for item in preferences:
        supported, unsupported = _preference_support(item['rule_text'])
        if supported: constraints.append(item['rule_text'])
        if unsupported:
            state.setdefault('unsupported_preferences', []).append({'id': item['id'], 'rule_text': item['rule_text'],
                'supported': False, 'unsupported': unsupported})
        if supported:
            state.setdefault('applied_rules', []).append({'id': item['id'], 'scope': item['scope'],
                'rule_text': item['rule_text'], 'supported': not unsupported, 'enforced': supported})
        if 'preserve_backups' in supported:
            state.setdefault('preferences', {})['preserve_backups'] = True
        if 'rename_allowed' in supported:
            state.setdefault('preferences', {})['rename_allowed'] = False
            state.setdefault('preferences', {})['preserve_python_names'] = True
        for excluded, extension in _preference_exclusions(item['rule_text']):
            if excluded:
                state.setdefault('preferences', {}).setdefault('exclude', []).append(excluded)
            if extension:
                state.setdefault('preferences', {}).setdefault('exclude_extensions', []).append(extension)
    return state


def _preference_support(rule_text):
    fields = []; unsupported = []
    for clause in _preference_clauses(rule_text):
        clause = clause.strip().rstrip('.')
        if re.fullmatch(r'keep\s+(?:(?:every|all|the)\s+)?backups?', clause, re.I): fields.append('preserve_backups')
        elif re.fullmatch(r'(?:do\s+not|never|no)\s+rename\s+(?:python\s+)?(?:files|filenames|names)', clause, re.I): fields.append('rename_allowed')
        elif re.fullmatch(r'(?:exclude|never\s+touch|leave)\s+(?:"[^"\n]+"|\x27[^\x27\n]+\x27|[^\s,;]+)', clause, re.I) and any(_preference_exclusion(clause)):
            fields.append('exclude')
        else: unsupported.append(clause)
    return list(dict.fromkeys(fields)), unsupported


def _refresh_workspace_hash(state):
    body = {name: value for name, value in state.items() if name != 'state_hash'}
    state['state_hash'] = hashlib.sha256(canon(body).encode()).hexdigest()


def _apply_preference_constraints(agent, text, state, intent, root, preferences=None, include_paths=()):
    """Apply authenticated owner rules after parsing the current turn.

    Parsing the turn first gives an explicit current-turn constraint priority;
    stored preferences only fill in fields the request did not override.
    """
    _merge_preferences(agent, text, state, root, preferences)
    preferences = state.get('preferences', {})
    constraints = intent.setdefault('constraints', {})
    if preferences.get('preserve_backups') and 'preserve_backups' not in constraints:
        constraints['preserve_backups'] = True
    if preferences.get('preserve_python_names') and 'preserve_python_names' not in constraints:
        constraints['preserve_python_names'] = True
    if preferences.get('rename_allowed') is False and 'rename_allowed' not in constraints:
        constraints['rename_allowed'] = False
    if preferences.get('exclude'):
        explicit_excludes = constraints.get('exclude', [])
        constraints['exclude'] = list(dict.fromkeys(explicit_excludes + preferences['exclude']))
    if preferences.get('exclude_extensions'):
        explicit_excludes = constraints.get('exclude', [])
        extension_excludes = [path for path in state.get('files', {})
                              if any(path.casefold().endswith(extension.casefold())
                                     for extension in preferences['exclude_extensions'])]
        constraints['exclude'] = list(dict.fromkeys(explicit_excludes + extension_excludes))
    includes = list(include_paths) + _turn_inclusions(text)
    if includes and constraints.get('exclude'):
        exclusions = []
        for excluded in constraints['exclude']:
            if any(path.startswith(excluded.rstrip('/') + '/') for path in includes):
                exclusions.extend(path for path in state.get('files', {})
                                  if path == excluded or path.startswith(excluded.rstrip('/') + '/'))
            else: exclusions.append(excluded)
        constraints['exclude'] = list(dict.fromkeys(path for path in exclusions
            if not any(path == allowed or path.startswith(allowed.rstrip('/') + '/') for allowed in includes)))
    rules = [r for r in state.get('preference_constraints', []) if isinstance(r, str)]
    if rules:
        state['owner_preferences'] = list(dict.fromkeys(rules))
        intent['owner_preferences'] = list(dict.fromkeys(rules))
        _refresh_workspace_hash(state)
    exclusions = constraints.get('exclude', [])
    for action in intent.get('actions', []):
        if action.get('kind') == 'inspect':
            action['exclusions'] = list(dict.fromkeys(action.get('exclusions', []) + exclusions))
            if 'paths' in action:
                action['paths'] = [p for p in action['paths'] if not any(p == e or p.startswith(e.rstrip('/') + '/') for e in action['exclusions'])]
        elif action.get('kind') == 'organize' and exclusions:
            permitted = lambda p: not any(p == e or p.startswith(e.rstrip('/') + '/') for e in exclusions)
            if 'paths' in action: action['paths'] = [p for p in action['paths'] if permitted(p)]
            if 'moves' in action: action['moves'] = {p: v for p, v in action['moves'].items() if permitted(p)}
    return intent


class _Clarification(ValueError): pass


def _ground_resolution_subject(agent, subject):
    """Expand a natural subject only when its words select one observed field."""
    from xaip.cognition.knowledge_identity import identity_view, deduplicate_documents, claim_groups, ground_subject
    from xaip.cognition.knowledge import knowledge_documents
    view = identity_view(agent)
    groups = claim_groups(deduplicate_documents(knowledge_documents(agent), view), view)
    try:
        return ground_subject(groups, subject)
    except ValueError as error:
        natural = re.sub(r'^(?:the|a|an)\s+', '', subject.strip(), flags=re.I)
        if natural != subject.strip():
            try:
                return ground_subject(groups, natural)
            except ValueError:
                pass
        raise _Clarification(str(error)) from error


def ground_resolution_value(agent, subject, token, authority=None, *, value_type=None):
    """Ground a bare natural/CLI token without altering stored claim types."""
    from xaip.cognition.knowledge_identity import identity_view, deduplicate_documents, claim_groups, normal_subject
    from xaip.cognition.knowledge import knowledge_documents
    view = identity_view(agent)
    claims = [claim for claim, _ in claim_groups(deduplicate_documents(knowledge_documents(agent), view), view).get(normal_subject(subject), [])]
    if authority:
        claims = [claim for claim in claims if authority in (claim['id'], claim['canonical_id']) or any(
            authority.casefold() in (Path(p['file']).name.casefold(), p['file'].casefold(), p['source_id'].casefold()) for p in claim['provenance'])]
    if value_type is not None:
        if value_type != 'int': raise _Clarification('Select a supported explicit winning-value type.')
        claims = [claim for claim in claims if type(claim['value']) is int]
    matches = {canon(claim['value']): claim['value'] for claim in claims if str(claim['value']) == token or canon(claim['value']) == token}
    if len(matches) != 1: raise _Clarification('Select the exact typed winning value and an unambiguous source authority.')
    return copy.deepcopy(next(iter(matches.values())))


def order_candidates(candidates, intent, workspace, score_hook=None):
    """Rank currently ready typed actions while preserving every dependency."""
    pending = list(candidates); ordered = []; done = set()
    if len({a['id'] for a in pending}) != len(pending): raise ValueError('duplicate task action identity')
    while pending:
        ready = [a for a in pending if set(a.get('depends_on', [])) <= done]
        if not ready: raise ValueError('task dependency cycle or missing dependency')
        if score_hook is None: chosen = ready[0]
        else:
            scores = [float(score_hook(candidate_features(intent, a, workspace))) for a in ready]
            if any(not math.isfinite(s) for s in scores): raise ValueError('candidate score must be finite')
            chosen = ready[max(range(len(ready)), key=lambda i: (scores[i], -i))]
        ordered.append(chosen); done.add(chosen['id']); pending.remove(chosen)
    return ordered


def _context(agent, *, writable=False):
    context = getattr(agent, '_projectx_context', None)
    if writable and (not context or context['read_only']): raise PermissionError('durable tasks require a bound writable brain')
    return context


def compose_with_learning(agent, name, examples, param_names=None, *, max_candidates=64,
                          max_steps=100000, timeout_seconds=5.0, ranking=None, promote=True):
    """Commit a verified tool and learn only real same-search comparisons.

    Direct composition staging remains a nonpersistent environment facade. This
    coordinator adds durable learning only to an owner-authorized promotion on a
    bound writable brain. No mandatory task action is treated as a losing rival.
    """
    started = time.perf_counter()
    from xaip.python_tools import (compose_tool, normalize_tool_name, validate_tool_examples,
                                  resolve_tool, composition_binding)
    from xaip.learning.native_ranker import make_ranker, ranker_from_state
    context = _context(agent)
    if type(promote) is not bool: raise ValueError('composition promotion must be Boolean')
    if promote and context and context['read_only']:
        raise PermissionError('a read-only brain cannot promote composed tools')
    name = normalize_tool_name(name)
    params = validate_tool_examples(examples, param_names)
    request_sha = hashlib.sha256(canon([name, params, examples]).encode()).hexdigest()
    durable = bool(promote and agent.k.config['learning_enabled'] and context)
    request_key = 'COMPOSITION_REQUEST|' + request_sha
    if durable:
        index = agent.k.store.get('working', request_key)
        cached = agent.k.store.get('episodic', index['episode']) if index else None
        record = resolve_tool(agent, name)
        if (cached and record and cached.get('outcome') == 'verified'
                and composition_binding(record) == cached.get('tool_binding')):
            return copy.deepcopy(cached['result'])
    enabled = bool(agent.k.config.get('ranking_enabled'))
    stored = agent.k.store.get('working', 'PROJECTX_RANKER')
    ranker = ranker_from_state(stored) if stored else make_ranker(seed=agent.k.seed)
    if ranking is None and enabled: ranking = ranker.score
    snapshot = capture_agent(agent)
    try:
        search_started = time.perf_counter()
        result = compose_tool(agent, name, examples, params, max_candidates=max_candidates,
                              max_steps=max_steps, timeout_seconds=timeout_seconds,
                              ranking=ranking, promote=promote)
        if not durable or result['status'] != 'verified' or result['tool_id'] is None:
            if durable and result['status'] != 'verified':
                restore_agent(agent, snapshot)
                measurements = {'guest_steps': result['interpreter_steps'], 'candidates': result['candidates_tried'],
                                'search_seconds': result['elapsed_seconds'], 'elapsed_seconds': time.perf_counter() - started,
                                'planning_seconds': search_started - started, 'relational_vm_steps': 0, 'analysis_seconds': 0.0,
                                'observed_files': 0, 'observed_bytes': 0,
                                'search_applicable': True, 'cost_accounting_complete': True}
                trace = [{k: copy.deepcopy(item[k]) for k in ('source_sha256', 'dependencies', 'features', 'status', 'teaching_verified', 'unseen_verified')}
                         for item in result['candidate_trace']]
                intent = TaskIntent('Compose tool ' + name + ' from supplied local examples.').to_dict()
                intent['actions'] = [{'kind': 'tool_composition', 'name': name, 'params': params, 'request_sha256': request_sha,
                                      'id': 'action_1', 'enabled': True, 'depends_on': [], 'span': [0, len(intent['request'])]}]
                failure = {'task_id': uuid.uuid4().hex, 'tx_id': None, 'status': result['status'], 'resources': measurements}
                evidence = ['candidate_sha256:' + item['source_sha256'] for item in trace]
                evidence += ['tool_sha256:' + item['id'] + ':' + item['source_sha256'] for step in trace for item in step['dependencies']]
                _retain_failure(agent, failure, intent, {'files': {}}, request_sha, [result], trace, extra_evidence=evidence)
            return result
        record = resolve_tool(agent, name)
        if record is None: raise ValueError('verified composition binding disappeared before commit')
        binding = composition_binding(record)
        trace = result['candidate_trace']
        split = max(1, (len(examples) + 1) // 2)
        preferred = [item for item in trace if item['status'] == 'verified'
                     and item['source_sha256'] == binding['source_sha256']
                     and item['dependencies'] == record['content']['dependencies']
                     and item['teaching_verified'] == split
                     and item['unseen_verified'] == len(examples) - split]
        if len(preferred) != 1: raise ValueError('composition lacks its independently verified candidate trace')
        preferred = preferred[0]
        # Exceptions, unknown results, unexecuted and exhausted proposals are not
        # labeled as wrong. Only a measured finite-example mismatch is eligible.
        failed = [item for item in trace if (
            item['status'] == 'teaching_failed' and type(item['teaching_verified']) is int
            and 0 <= item['teaching_verified'] < split) or (
            item['status'] == 'unseen_failed' and item['teaching_verified'] == split
            and type(item['unseen_verified']) is int and 0 <= item['unseen_verified'] < len(examples) - split)]
        evidence_sha = hashlib.sha256(canon([request_sha, binding['source_sha256'], binding,
                                            record['content']['dependencies']]).encode()).hexdigest()
        episode_key = 'COMPOSITION_TASK|' + evidence_sha
        pairs = [(preferred['features'], item['features']) for item in failed[:32]] if enabled else []
        training = ranker.train(pairs, max_updates=min(32, len(pairs) * 4), max_seconds=0.25)
        evidence = ['request_sha256:' + request_sha, 'source_sha256:' + binding['source_sha256'],
                    record['id']] + [item['id'] for item in binding.get('dependencies', record['content']['dependencies'])]
        result['ranker_training'] = dict(training, evidence_sha256=evidence_sha)
        episode = {'schema': 'projectx-composition-episode-v1', 'outcome': 'verified',
                   'input_sha256': request_sha, 'tool_binding': binding, 'evidence': evidence,
                   'candidate_trace': copy.deepcopy(trace), 'training': copy.deepcopy(training),
                   'result': copy.deepcopy(result)}
        agent.k.store.write('LEARNING', 'episodic', episode_key, episode, 'composition_verified_commit', evidence)
        if training['updates']:
            agent.k.store.write('WORKSPACE', 'working', 'PROJECTX_RANKER', ranker.state_dict(),
                                'verified_composition_preferences', [episode_key])
        agent.k.store.write('WORKSPACE', 'working', request_key, {'episode': episode_key},
                            'verified_composition_request', [episode_key])
        from xaip.cognition.brain_workspace import persist_projectx
        persist_projectx(agent)
        return result
    except BaseException:
        restore_agent(agent, snapshot)
        raise


def _protected(agent, target=None):
    context = _context(agent)
    engine = Path(__file__).resolve().parents[1]
    roots = [engine]
    if context:
        brain = Path(context['brain_root'])
        roots += [brain / name for name in ('brain.json', '.brain-key', 'BRAIN_STATUS.md', 'inbox_state.json', '.projectx-pending.json', '.projectx-checkpoint-stage')]
        roots.append(Path(context['journal_root']).parent)
        if target is not None:
            target = Path(target)
            if brain == target or brain.is_relative_to(target): raise PermissionError('the brain or its ancestor cannot be a task target')
            project = brain.parent
            if (brain.name.casefold() == 'brain' and (project / 'AGENTS.md').is_file()
                    and (project / 'XAIP_CORE').is_dir() and target.is_relative_to(project)
                    and not target.is_relative_to(brain)):
                raise PermissionError('repository release/code category cannot be a runtime task target; select brain inbox or an external owner workspace')
    return tuple(roots)


def _observation_signature(state):
    return (state.get('root_identity'), state.get('directories'),
            {path: (meta.get('identity'), meta.get('size')) for path, meta in state.get('files', {}).items()})


def _scan(agent, root, *, use_cache=False, **kwargs):
    """Bounded ephemeral reuse; authority and mutation scans always reread bytes."""
    context = _context(agent)
    if context: kwargs.update(auth_key=context['_auth_key'], journal_root=context['journal_root'])
    if not use_cache or kwargs.get('metadata_only'):
        return COMPUTER.scan_directory(root, **kwargs)
    cache = getattr(agent, '_projectx_observation_cache', None)
    if cache is None:
        cache = {'turn': 0, 'entries': {}}
        agent._projectx_observation_cache = cache
    cache['turn'] += 1
    # Never retain the authentication secret in an ephemeral cache identity.
    binding = {name: value for name, value in kwargs.items() if name != 'auth_key'}
    token = hashlib.sha256(canon([str(root), (context or {}).get('brain_id'),
        {name: str(value) if name in ('journal_root', 'protected_roots') else value
         for name, value in binding.items()}]).encode()).hexdigest()
    entries = cache['entries']
    for key in list(entries):
        if cache['turn'] - entries[key]['turn'] >= 32: entries.pop(key)
    previous = entries.get(token)
    if previous is not None:
        metadata = COMPUTER.scan_directory(root, **dict(kwargs, metadata_only=True))
        if _observation_signature(metadata) == previous['signature']:
            previous['turn'] = cache['turn']
            return copy.deepcopy(previous['state'])
    state = COMPUTER.scan_directory(root, **kwargs)
    # Whole unchanged trees avoid streaming every hash. Changed trees are fully
    # reobserved; retaining partial derived dependency state would be unsound.
    if len(state.get('files', {})) <= 256 and len(canon(state).encode()) <= 1024 * 1024:
        entries.pop(token, None)
        while entries and (len(entries) >= 16 or sum(len(e['state']['files']) for e in entries.values())
                           + len(state['files']) > 256
                           or sum(e['bytes'] for e in entries.values()) + len(canon(state).encode()) > 1024 * 1024):
            entries.pop(min(entries, key=lambda key: entries[key]['turn']))
        entries[token] = {'turn': cache['turn'], 'signature': _observation_signature(state),
                          'state': copy.deepcopy(state), 'bytes': len(canon(state).encode())}
    else: entries.pop(token, None)
    return state


def _counterfactual(state, plan):
    from xaip.world_model.model import simulate_workspace_plan
    return simulate_workspace_plan(state, plan, COMPUTER.workspace_source_texts(state) if state.get('root') else {})


def prediction_verification(counterfactual, observed):
    """Compare measured owner paths/bytes and directories against a prediction.

    Only audit files authenticated by the checked observation are excluded.
    Identity and derived organization scores are outside this prediction scope.
    """
    unmeasured = {'structural_match': False, 'prediction_discrepancy': None,
                  'prediction_accuracy': None, 'prediction_measured': False}
    if not counterfactual or counterfactual.get('safe') is not True:
        return unmeasured
    from xaip.python_tools import simulate_workspace_plan_hash
    try:
        body = {key: value for key, value in counterfactual.items() if key != 'prediction_hash'}
        if simulate_workspace_plan_hash(body) != counterfactual.get('prediction_hash'):
            return dict(unmeasured, reason='prediction_hash_mismatch')
    except (TypeError, ValueError):
        return dict(unmeasured, reason='invalid_prediction')
    predicted = counterfactual['predicted_state']
    authenticated = set(observed.get('audit_files', []))
    expected = {name: (meta.get('sha256'), meta.get('size')) for name, meta in predicted['files'].items()
                if name not in authenticated}
    actual = {name: (meta.get('sha256'), meta.get('size')) for name, meta in observed['files'].items()
              if name not in authenticated}
    if any(not isinstance(digest, str) or len(digest) != 64 or type(size) is not int
           for digest, size in list(expected.values()) + list(actual.values())):
        return dict(unmeasured, reason='incomplete_content_observation')
    paths = set(expected) | set(actual)
    discrepancy = sum(expected.get(name) != actual.get(name) for name in paths)
    expected_directories = set(predicted['directories']); actual_directories = set(observed['directories'])
    discrepancy += len(expected_directories ^ actual_directories)
    discrepancy += int(predicted.get('root_identity', {}) != observed.get('root_identity', {}))
    total = len(paths) + len(expected_directories | actual_directories) + 1
    return {'structural_match': discrepancy == 0, 'prediction_discrepancy': discrepancy,
            'prediction_accuracy': 1.0 - discrepancy / total, 'prediction_measured': True,
            'prediction_hash': counterfactual['prediction_hash'],
            'scope': 'checked owner paths, content hashes, byte sizes, directories and root identity'}


def simulate_plan(agent, request_or_plan, root_dir=None, **options):
    """Observe and simulate through the same nonpersistent compiler/plan path."""
    if isinstance(request_or_plan, str):
        response = projectx(agent, request_or_plan, root_dir=root_dir, mode='plan', **options)
        if response.get('counterfactual') is not None:
            return response['counterfactual']
        # A compiler refusal is uncertainty, never a verified zero-effect plan.
        state = {'root': str(root_dir or ''), 'files': {}, 'directories': []}
        from xaip.world_model.model import simulate_workspace_plan
        result = simulate_workspace_plan(state, {'actions': [{'kind': 'unresolved_request'}]})
        result['clarification'] = response.get('clarification', response.get('status'))
        from xaip.python_tools import simulate_workspace_plan_hash
        result['prediction_hash'] = simulate_workspace_plan_hash({key: value for key, value in result.items() if key != 'prediction_hash'})
        return result
    plan = request_or_plan.to_dict() if hasattr(request_or_plan, 'to_dict') else copy.deepcopy(request_or_plan)
    if isinstance(plan, list): plan = {'actions': plan}
    if not isinstance(plan, dict): raise ValueError('a typed plan or request is required')
    root_dir = root_dir if root_dir is not None else plan.get('root')
    if root_dir is None: raise ValueError('select the existing workspace root for simulation')
    allowed = {'limits', 'max_bytes', 'max_files', 'max_recovery_bytes', 'constraints'}
    if set(options) - allowed: raise ValueError('unknown bounded simulation option')
    root = COMPUTER.checked_root(root_dir)
    state = _scan(agent, root, limits=_limits(options), protected_roots=_protected(agent, root))
    if options.get('constraints'):
        plan['constraints'] = dict(plan.get('constraints', {}), **options['constraints'])
    return _counterfactual(state, plan)


def _limits(options):
    result = dict(DEFAULT_LIMITS)
    supplied = options.get('limits') or {}
    if set(supplied) - set(result): raise ValueError('unknown task resource bound')
    result.update(supplied)
    for name in result:
        if name in options: result[name] = options[name]
        if type(result[name]) is not int or not 1 <= result[name] <= DEFAULT_LIMITS[name]: raise ValueError('invalid task resource bound')
    return result


def _file_constraints(intent, files, patches=None):
    constraints = copy.deepcopy(intent['constraints'])
    constraints.pop('no_target_changes', None)
    constraints.pop('ordered_partial', None)
    constraints.pop('stop_on_conflict', None)
    preserved = constraints.pop('preserve_paths', [])
    if preserved:
        constraints['exclude'] = list(dict.fromkeys(constraints.get('exclude', []) + preserved))
    eligible = [a for a in intent['actions'] if a['enabled'] and a['kind'] in ('organize', 'repair')]
    if any('moves' in action for action in intent['actions']):
        constraints['moves'] = {source: destination for action in eligible
                                for source, destination in action.get('moves', {}).items()}
        if 'copy_paths' in constraints:
            constraints['copy_paths'] = [path for path in constraints['copy_paths'] if path in constraints['moves']]
        if intent['constraints'].get('ordered_partial'):
            constraints['move_order'] = list(constraints['moves'])
    selected = list(dict.fromkeys(path for a in eligible if a['kind'] == 'organize' for path in a.get('paths', [])))
    if patches: selected += list(patches)
    if not eligible or not selected and not patches:
        constraints['exclude'] = list(files)
        constraints['selected_paths'] = []
    elif selected:
        constraints['selected_paths'] = selected
        constraints['exclude'] = list(dict.fromkeys(constraints.get('exclude', []) + [p for p in files if p not in selected]))
    return constraints


def _target_guard(intent, mode, state=None):
    """Keep read permissions separate from owner prohibitions on file changes."""
    constraints = intent['constraints']
    if 'no_target_changes' in constraints and type(constraints['no_target_changes']) is not bool:
        raise ValueError('target mutation prohibition must be Boolean')
    if any('preserve_contents' in action and type(action['preserve_contents']) is not bool
           for action in intent['actions']):
        raise ValueError('content preservation must be Boolean')
    preserved = constraints.get('preserve_paths', [])
    if type(preserved) is not list or len(preserved) > 10000 or any(type(path) is not str or not path for path in preserved):
        raise ValueError('preserved target paths must be a list of literal paths')
    if preserved and state and state.get('root'):
        known = {path.casefold(): path for path in list(state['files']) + state['directories']}
        normalized = []
        for path in preserved:
            path = path.replace('\\', '/')
            if path.casefold() not in known:
                return 'Select exact observed files or directories to preserve before planning file changes.'
            path = known.get(path.casefold(), path)
            COMPUTER.contained_path(state['root'], path, exists=False)
            normalized.append(path)
        preserved = list(dict.fromkeys(normalized))
        constraints['preserve_paths'] = preserved
    mutations = [action for action in intent['actions']
                 if action['enabled'] and action['kind'] in ('organize', 'repair', 'report', 'undo')]
    if mode != 'plan' and constraints.get('no_target_changes') and mutations:
        return 'This request prohibits target changes. Use a plan or select the permitted file changes.'
    if mode != 'plan' and any(action['kind'] == 'repair' and action.get('preserve_contents') for action in mutations):
        return 'Repair may change source bytes, conflicting with exact content preservation. Use a plan or select the permitted content changes.'
    for action in mutations:
        paths = [] if action['kind'] == 'report' else list(action.get('paths', []))
        paths.extend(action.get('moves', {}).values())
        if action['kind'] == 'report': paths.append(action['output'])
        if action['kind'] == 'undo' and preserved:
            return 'Undo restores its complete transaction. Select a recovery request consistent with the preserved paths.'
        if any(path.casefold() == protected.casefold() or path.casefold().startswith(protected.rstrip('/').casefold() + '/')
               for path in paths for protected in preserved):
            return 'A requested file change conflicts with an explicitly preserved path.'
    return None


def _knowledge_read_conflict(agent, state):
    """Do not verify or publish stored evidence through an excluded source."""
    withheld = {str(Path(state['root']) / path).casefold()
                for path, meta in state.get('files', {}).items() if meta['sha256'] is None}
    if not withheld: return False
    from xaip.cognition.knowledge_identity import _index, RESOLUTION_PREFIX, valid_resolution
    index = _index(agent)
    brain = Path((_context(agent) or {}).get('brain_root', index['brain_root'] if index else state['root']))
    sources = []
    if index:
        sources.extend(source for entry in index['entries'].values() for source in entry['source_identities'])
    for key in agent.k.store.keys('working', RESOLUTION_PREFIX):
        decision = agent.k.store.get('working', key)
        if not valid_resolution(decision, key): raise ValueError('invalid knowledge resolution overlay')
        sources.extend(decision['source_identities'])
    paths = [source['source_path'] for source in sources]
    paths.extend(str(brain / source['relative_path']) for source in sources if source['relative_path'] is not None)
    from xaip.cognition.knowledge import knowledge_documents
    for key, namespace, kind, content, text, reliability, tokens in knowledge_documents(agent):
        if kind == 'FACT': paths.append(content['file'])
        elif kind == 'RELATION': paths.extend(table['path'] for table in content['tables'])
    return any(str(Path(path).absolute()).casefold() in withheld for path in paths)


def _resolution_authority(action, state):
    authority = action.get('authority')
    if authority is None: return None
    if authority in state.get('files', {}):
        _read_observed(state, authority)
        return str(COMPUTER.contained_path(state['root'], authority))
    if action.get('value_type') is not None:
        raise _Clarification('Select the exact observed authority source for this typed resolution.')
    return authority


def _query_claim_provenance(agent, action, state=None):
    """Verify one requested subject and retain each original claim reference."""
    requirement = action.get('claim_provenance')
    if requirement is None:
        from xaip.cognition.knowledge import query_knowledge
        pins = None
        if action.get('source_paths'):
            if state is None: raise _Clarification('Verify the exact selected ingestion sources before querying them.')
            pins = {}
            for path in action['source_paths']:
                digest = state['files'].get(path, {}).get('sha256')
                if digest is None: raise _Clarification('Select permitted observed sources for this query.')
                pins[str(COMPUTER.contained_path(state['root'], path))] = digest
        return query_knowledge(agent, action['query'], limit=action.get('limit', 5),
                               memory_only=action.get('memory_only', False), source_pins=pins)
    if (type(requirement) is not dict or set(requirement) != {'all_original', 'expected_count'}
            or requirement['all_original'] is not True
            or requirement['expected_count'] is not None and (type(requirement['expected_count']) is not int
                or not 1 <= requirement['expected_count'] <= 4096)):
        raise _Clarification('State a complete bounded requirement for original claim evidence.')
    from xaip.cognition.knowledge import knowledge_documents, query_knowledge
    from xaip.cognition.knowledge_identity import identity_view, deduplicate_documents, claim_groups, requested_subjects
    from xaip.cognition.keywords import keyword_tokens
    view = identity_view(agent, verify_relocation=not action.get('memory_only', False))
    documents = deduplicate_documents(knowledge_documents(agent), view)
    subjects = requested_subjects(documents, set(keyword_tokens(action['query'])))
    if len(subjects) != 1:
        raise _Clarification('Select one exact remembered subject for the original claim evidence.')
    subject = next(iter(subjects))
    claims = [claim for claim, tokens in claim_groups(documents, view).get(subject, [])]
    proofs = {canon(proof): copy.deepcopy(proof) for claim in claims for proof in claim.get('provenance', [])}
    original_ids = sorted({proof['id'] for proof in proofs.values()})
    originals = {}
    for claim in claims:
        for proof in claim.get('provenance', []):
            key = canon([claim['claim_sha256'], proof['source_id']])
            originals[key] = {'claim_id': claim['id'], 'claim_sha256': claim['claim_sha256'],
                              'source_id': proof['source_id'], 'field': claim['field'], 'value': copy.deepcopy(claim['value'])}
    if not originals or requirement['expected_count'] is not None and len(originals) != requirement['expected_count']:
        raise _Clarification('The requested original claim count does not match the grounded subject evidence. Confirm the subject and actual count.')
    result = query_knowledge(agent, action['query'], limit=action.get('limit', 50),
                             memory_only=action.get('memory_only', False))
    values = {canon(claim['value']): copy.deepcopy(claim['value']) for claim in claims}
    result['distinct_values'] = [values[key] for key in sorted(values)]
    result['matches'] = [match for match in result['matches'] if match['id'] in original_ids]
    result['count'] = len(result['matches'])
    result['policy_values'] = [item for item in result.get('policy_values', []) if item['subject'] == subject]
    result['contradictions'] = [item for item in result.get('contradictions', []) if item['subject'] == subject]
    result['claim_provenance'] = {'subject': subject, 'original_claim_count': len(originals),
                                'original_claims': [originals[key] for key in sorted(originals)],
                                'supporting_fact_ids': original_ids, 'provenance': [proofs[key] for key in sorted(proofs)]}
    result['evidence'] = ['semantic/' + key for key in original_ids]
    result['answer'] = 'Distinct stored claim values for ' + subject + ': ' + ', '.join(sorted(values)) + '.'
    result['text'] = result['answer']
    result['status'] = 'ok'
    return result


def _intent_record(agent, task_id, intent, plan, input_fingerprint='', remaining=None, resources=None, prior_results=None, counterfactual=None, task_context=None):
    prior = [{k: copy.deepcopy(result[k]) for k in ('status', 'success', 'verified') if k in result}
             for result in (prior_results or [])]
    record = {'task_id': task_id, 'intent': intent, 'plan_hash': plan['plan_hash'],
              'learning_enabled': agent.k.config['learning_enabled'], 'status': 'prepared',
              'credit_eligible': all(a['enabled'] for a in intent['actions']) and (not prior or _results_verified(prior)),
              'prior_verification': prior,
              'input_fingerprint': input_fingerprint, 'remaining': copy.deepcopy(remaining or []),
              'resources': copy.deepcopy(resources)}
    if counterfactual is not None: record['counterfactual'] = copy.deepcopy(counterfactual)
    if task_context and task_context.get('conversation_key'):
        record['conversation_key'] = task_context['conversation_key']
        record['conversation_id'] = task_context['conversation_id']
    agent.k.store.write('WORKSPACE', 'working', 'TASK_INTENT|' + task_id, record, 'task_prepared', ['plan:' + plan['plan_hash']])


def _receipt_valid(agent, receipt):
    try:
        state = _scan(agent, receipt['root'], protected_roots=_protected(agent, receipt['root']))
        if state['root_identity'] != receipt['root_identity']: return False
        expected = {p: meta['sha256'] for p, meta in receipt['files'].items()}
        actual = {p: meta['sha256'] for p, meta in state['files'].items()}
        return expected == actual and receipt['verification']['passed']
    except (ValueError, PermissionError, FileNotFoundError, OSError): return False


def _episode_resources(resources, *, interrupted=False):
    measurements = copy.deepcopy(resources) if resources is not None else {
        key: None for key in ('elapsed_seconds', 'planning_seconds', 'guest_steps', 'candidates',
                              'search_seconds', 'relational_vm_steps', 'analysis_seconds',
                              'observed_files', 'observed_bytes', 'search_applicable')}
    if resources is None:
        measurements['cost_accounting_complete'] = False
    if interrupted:
        measurements['precommit_elapsed_seconds'] = measurements.get('elapsed_seconds')
        measurements['elapsed_seconds'] = None
        measurements['cost_accounting_complete'] = False
    measurements['measurement_stage'] = 'recovered_after_interruption' if interrupted else 'verified_before_checkpoint'
    return measurements


def _credit(agent, task_id, tx_id, intent, evidence, actions, *, learning_enabled=None, input_fingerprint='', resources=None):
    if not (agent.k.config['learning_enabled'] if learning_enabled is None else learning_enabled): return
    key = 'TASK_EPISODE|' + task_id
    if agent.k.store.get('episodic', key) is not None: return
    measured = _episode_resources(resources) if resources is None else copy.deepcopy(resources)
    measured['input_fingerprint'] = input_fingerprint
    episode = TaskEpisode(task_id, tx_id, intent, 'verified', evidence, resources=measured, actions=actions).to_dict()
    agent.k.store.write('LEARNING', 'episodic', key, episode, 'task_verified_commit', evidence)
    features = intent.get('self_model_features') or _task_features(agent, intent)
    predicted = agent.sm.predict_success(features, domain='projectx')['p']
    control = agent.sm.control_estimate('projectx')['p']
    agent.sm.record_outcome(features, predicted, control, True, True, [key], domain='projectx', source='verified_task', extra={'task_id': task_id, 'tx_id': tx_id})
    signature = [a['kind'] for a in actions]
    sequence_key = 'TASK_SEQUENCE|' + hashlib.sha256(canon(signature).encode()).hexdigest()[:16]
    previous = agent.k.store.get('procedural', sequence_key) or {'schema': 'projectx-typed-subplan-v1', 'actions': signature, 'tasks': [], 'inputs': {}, 'promoted': False}
    previous['tasks'] = list(dict.fromkeys(previous['tasks'] + [task_id]))[-64:]
    previous.setdefault('inputs', {})[input_fingerprint] = task_id
    # Repeated UUIDs or requests over identical inputs are not distinct training.
    if len(previous['inputs']) >= 2:
        replay = [agent.k.store.get('episodic', 'TASK_EPISODE|' + t) for t in previous['inputs'].values()]
        previous['promoted'] = all(ep is not None and ep['outcome'] == 'verified' and [a['kind'] for a in ep['actions']] == signature and ep['evidence']
            and not (ep.get('tx_id') and agent.k.store.get('working', 'TASK_CORRECTION|' + ep['tx_id'])) for ep in replay)
        previous['replayed'] = list(previous['inputs'].values())
        previous['parameter_types'] = ['contained_path' if kind in ('organize', 'repair', 'ingest') else 'json_query' for kind in signature]
    agent.k.store.write('LEARNING', 'procedural', sequence_key, previous, 'verified_task_sequence', [key])


def _retain_failure(agent, response, intent, state, input_fingerprint, results, verification, *, extra_evidence=None):
    """Checkpoint measured negative evidence after restoring speculative state."""
    if not agent.k.config['learning_enabled']: return
    measurements = [response['resources']] + [result.get('resources', {}) for result in results]
    if not any(type(item.get(metric)) is int and item[metric] > 0
               for item in measurements for metric in ('guest_steps', 'candidates', 'relational_vm_steps')):
        return  # Zero-budget/preflight refusal is not an executed failure.
    _context(agent, writable=True)
    evidence = ['input_sha256:' + input_fingerprint] + list(extra_evidence or [])
    for action in intent['actions']:
        paths = [contract['path'] for contract in action.get('contracts', [])]
        if action['kind'] == 'repair' and not paths:
            prefix = action['directory'].rstrip('/') + '/' if action['directory'] else ''
            paths = [path for path in state['files'] if path.startswith(prefix) and path.endswith('.py')][:256]
        evidence += ['source_sha256:' + path + ':' + state['files'][path]['sha256'] for path in paths]
    evidence = list(dict.fromkeys(evidence))
    measured = copy.deepcopy(response['resources'])
    measured.update(input_fingerprint=input_fingerprint, measurement_stage='failed_before_checkpoint')
    episode = TaskEpisode(response['task_id'], response.get('tx_id'), intent, 'failed', evidence,
                          resources=measured, actions=intent['actions']).to_dict()
    episode['failure_status'] = response['status']
    episode['verification'] = copy.deepcopy(verification)
    episode['result_statuses'] = [{k: copy.deepcopy(result[k]) for k in ('status', 'success', 'verified', 'exhaustion') if k in result}
                                  for result in results]
    key = 'TASK_FAILURE|' + response['task_id']
    if agent.k.store.get('episodic', key) is not None: return
    agent.k.store.write('LEARNING', 'episodic', key, episode, 'task_failed_execution', evidence)
    from xaip.cognition.brain_workspace import persist_projectx
    persist_projectx(agent)


def _prediction_failure(agent, request, receipt, prediction):
    """Retain measured negative evidence before returning or reopening."""
    from xaip.cognition.brain_workspace import persist_projectx
    resources = dict(request.get('resources') or {}, **prediction)
    request = dict(request, resources=resources, status='prediction_discrepancy',
                   tx_id=receipt['tx_id'], credit_eligible=False, learning_enabled=False)
    agent.k.store.write('WORKSPACE', 'working', 'TASK_INTENT|' + request['task_id'], request,
                        'counterfactual_mismatch', ['transaction:' + receipt['tx_id']])
    persist_projectx(agent)
    return {'status': 'conflict', 'tx_id': receipt['tx_id'], 'conflicts': ['prediction_discrepancy'], **prediction}


def _commit_receipt(agent, receipt, request=None):
    interrupted = request is None
    context = _context(agent, writable=True); tx_id = receipt['tx_id']; marker = 'TASK_COMMIT|' + tx_id
    previous = agent.k.store.get('working', marker)
    if previous:
        return previous
    if request is None:
        payload = COMPUTER.read_transaction(tx_id, journal_root=context['journal_root'], auth_key=context['_auth_key'])
        candidates = [agent.k.store.get('working', key) for key in agent.k.store.keys('working', 'TASK_INTENT|')]
        candidates = [candidate for candidate in candidates if candidate['plan_hash'] == payload['plan_hash']
                      and candidate['status'] in ('prepared', 'prediction_discrepancy')]
        if len(candidates) != 1: return {'status': 'conflict', 'tx_id': tx_id, 'conflicts': ['task_intent_binding']}
        request = candidates[0]
    if request.get('status') == 'prediction_discrepancy':
        return {'status': 'conflict', 'tx_id': tx_id, 'conflicts': ['prediction_discrepancy']}
    # Owner edits invalidate the committed receipt without authorizing any
    # metadata writes. Directory-only prediction mismatches remain measurable
    # after this byte-integrity gate and retain their authenticated evidence.
    if not _receipt_valid(agent, receipt): return {'status': 'conflict', 'tx_id': tx_id, 'conflicts': ['committed_posthashes']}
    if request.get('counterfactual') is not None:
        post = _scan(agent, receipt['root'], protected_roots=_protected(agent, receipt['root']))
        prediction = prediction_verification(request['counterfactual'], post)
        if not prediction['structural_match']:
            return _prediction_failure(agent, request, receipt, prediction)
        request = dict(request, resources=dict(request.get('resources') or {}, **prediction))
    task_id = request['task_id']; intent = request['intent']
    # Recovery cannot reconstruct earlier unknown/disabled results from a file receipt.
    # Missing eligibility in an older prepared record is conservatively uncredited.
    eligible = request.get('credit_eligible') is True and all(a['enabled'] for a in intent['actions'])
    prior = request.get('prior_verification', [])
    eligible = eligible and (not prior or _results_verified(prior))
    request = dict(request, learning_enabled=request['learning_enabled'] and eligible)
    evidence = ['transaction:' + tx_id, 'path_hash:' + receipt['verification']['path_hash']]
    if (request.get('resources') or {}).get('prediction_measured'):
        evidence += ['prediction_hash:' + request['resources']['prediction_hash']]
    if request.get('remaining'):
        post = _scan(agent, receipt['root'], protected_roots=_protected(agent, receipt['root']))
        post['table_schemas'] = COMPUTER.table_schemas(post['root'], post['files'])
        checks = []
        for action in request['remaining']:
            if not action['enabled']: continue
            if action['kind'] == 'inspect': checks.append(_inspect(action, post, receipt))
            elif action['kind'] == 'query':
                try:
                    checks.append(_query_claim_provenance(agent, action))
                except _Clarification as error:
                    checks.append({'status': 'clarification_required', 'success': False, 'clarification': str(error)})
            else: return {'status': 'verification_required', 'tx_id': tx_id, 'remaining': request['remaining']}
        remaining_verification = {'passed': _results_verified(checks), 'results': [
            {key: copy.deepcopy(check[key]) for key in ('status', 'success', 'verified', 'clarification') if key in check}
            for check in checks]}
        request = dict(request, learning_enabled=request['learning_enabled'] and remaining_verification['passed'],
                       remaining=[], remaining_verification=remaining_verification)
    measured = _episode_resources(request.get('resources'), interrupted=interrupted)
    _credit(agent, task_id, tx_id, intent, evidence, intent['actions'], learning_enabled=request['learning_enabled'], input_fingerprint=request.get('input_fingerprint', ''), resources=measured)
    value = {'status': 'brain_reconciled', 'task_id': task_id, 'tx_id': tx_id, 'path_hash': receipt['verification']['path_hash']}
    for name in ('prediction_hash', 'prediction_discrepancy', 'prediction_accuracy', 'prediction_measured', 'structural_match'):
        if name in measured: value[name] = measured[name]
    if 'remaining_verification' in request:
        value['remaining_verification'] = copy.deepcopy(request['remaining_verification'])
    agent.k.store.write('WORKSPACE', 'working', marker, value, 'task_commit_reconciled', evidence)
    request = dict(request, status='completed', tx_id=tx_id, resources=measured)
    agent.k.store.write('WORKSPACE', 'working', 'TASK_INTENT|' + task_id, request, 'task_completed', evidence)
    if request.get('conversation_key'):
        conversation_key = request['conversation_key']
        conversation_record = agent.k.store.get('working', conversation_key)
        if conversation_record and conversation_record.get('conversation_id') == request.get('conversation_id'):
            _, authenticated = _conversation(agent, request['conversation_id'])
            original = COMPUTER.read_transaction(tx_id, journal_root=context['journal_root'], auth_key=context['_auth_key'])['before']
            _finish_conversation(agent, conversation_key, authenticated, intent['request'],
                {'status': 'completed', 'success': True, 'task_id': task_id, 'tx_id': tx_id, 'intent': intent,
                 'evidence': evidence, 'plan': {'actions': receipt.get('changes', [])}}, original, persist=False)
    from xaip.cognition.brain_workspace import persist_projectx
    context['_active_receipt'] = receipt
    digest = persist_projectx(agent)
    context.pop('_active_receipt', None)
    COMPUTER.finalize_transaction(tx_id, journal_root=context['journal_root'], auth_key=context['_auth_key'], checkpoint_hash=digest, recovery_limits=context.get('recovery_limits'), recovery_root=context.get('recovery_root'))
    return value


def reconcile_transactions(agent):
    context = _context(agent, writable=True)
    receipts = COMPUTER.recover_transactions(journal_root=context['journal_root'], auth_key=context['_auth_key'], protected_roots=_protected(agent), recovery_limits=context.get('recovery_limits'), recovery_root=context.get('recovery_root'))
    results = []
    for receipt in receipts:
        if receipt['status'] == 'files_committed':
            marker = agent.k.store.get('working', 'TASK_COMMIT|' + receipt['tx_id'])
            if marker:
                if not _receipt_valid(agent, receipt):
                    results.append({'status': 'conflict', 'tx_id': receipt['tx_id'], 'conflicts': ['committed_posthashes']})
                    continue
                # The receipt was committed to this authenticated checkpoint before
                # interruption; no second learning update or checkpoint is needed.
                digest = hashlib.sha256((Path(context['brain_root']) / 'brain.json').read_bytes()).hexdigest()
                COMPUTER.finalize_transaction(receipt['tx_id'], journal_root=context['journal_root'], auth_key=context['_auth_key'], checkpoint_hash=receipt.get('checkpoint_hash', digest), recovery_limits=context.get('recovery_limits'), recovery_root=context.get('recovery_root'))
                results.append(marker)
            else: results.append(_commit_receipt(agent, receipt))
        else: results.append(receipt)
    context['recovery'] = results
    return results


def _results_verified(results):
    return bool(results) and all(isinstance(r, dict) and r.get('success') is not False and r.get('verified') is not False
        and r.get('status') not in ('unknown', 'failed', 'abstained', 'clarification_required', 'rejected', 'pending_inquiry') for r in results)


def _input_fingerprint(intent, state, agent):
    actions = [{k: v for k, v in a.items() if k not in ('id', 'span', 'depends_on')} for a in intent['actions']]
    sources = {p: m['sha256'] for p, m in state.get('files', {}).items()}
    memory = {k: hashlib.sha256(canon(agent.k.store.get('semantic', k)).encode()).hexdigest() for k in agent.k.store.keys('semantic', 'FACT|')}
    return hashlib.sha256(canon([actions, sources, memory]).encode()).hexdigest()


def _read_observed(state, path, **limits):
    if state['files'].get(path, {}).get('sha256') is None:
        raise _Clarification('The selected source is excluded from reading. Select a permitted source.')
    try:
        data = COMPUTER.read_file(state['root'], path, **limits)
    except FileNotFoundError as error:
        raise _Clarification('The selected source disappeared after observation. Select a current observed source.') from error
    if hashlib.sha256(data).hexdigest() != state['files'][path]['sha256']:
        raise _Clarification('The selected source changed after observation; inspect the current file before continuing.')
    return data


def _validate_action_conditions(agent, actions, state, intent, limits, protected):
    """Re-observe compiler-bound file conditions before dependent effects."""
    conditions = [(action, condition) for action in actions if action['enabled']
                  for condition in action.get('conditions', [])]
    active = [action for action in actions if action['enabled']]
    attached = [condition for action in intent['actions'] for condition in action.get('conditions', [])]
    if active:
        conditions.extend((active[0], condition) for condition in intent.get('conditions', []) if condition not in attached)
    if not conditions: return
    permissions = state.get('read_exclusions', {})
    current = _scan(agent, state['root'], limits=limits, protected_roots=protected,
                    read_exclude_paths=permissions.get('paths', ()),
                    read_exclude_extensions=permissions.get('extensions', ()))
    if current['root_identity'] != state['root_identity']:
        raise _Clarification('The workspace root changed after observation. Inspect the current workspace.')
    for action, condition in conditions:
        kind = condition['kind']
        if kind == 'byte_comparison':
            paths, pinned = condition['paths'], condition['source_hashes']
            if (type(paths) is not list or len(paths) != 2 or len(set(paths)) != 2
                    or type(pinned) is not list or len(pinned) != 2
                    or any(type(value) is not str or re.fullmatch(r'[0-9a-f]{64}', value) is None for value in pinned)
                    or condition['comparison'] not in ('equal', 'not_equal')):
                raise _Clarification('Select two exact observed sources and one supported byte comparison.')
            actual = [current['files'].get(path, {}).get('sha256') for path in paths]
            if actual != pinned:
                raise _Clarification('A source used by the byte condition changed after observation. Compare the current sources before continuing.')
            observed = (actual[0] == actual[1]) == (condition['comparison'] == 'equal')
        elif kind == 'file_exists': observed = condition['path'] in current['files']
        elif kind in ('file_empty', 'file_content'):
            path = condition['path']
            metadata = current['files'].get(path, {})
            if metadata.get('sha256') is None or metadata.get('sha256') != condition['source_sha256']:
                raise _Clarification('A source used by the file condition changed after observation.')
            if kind == 'file_empty':
                if metadata.get('size') != condition['size']:
                    raise _Clarification('A source used by the empty-file condition changed after observation.')
                observed = metadata['size'] == 0
            else:
                content = _read_observed(current, path).decode('utf-8')
                term = condition['term']
                if condition['match'] == 'word':
                    observed = re.search(r'(?<!\w)' + re.escape(term) + r'(?!\w)', content) is not None
                elif condition['match'] == 'substring': observed = term in content
                else: raise _Clarification('State a supported literal content condition.')
        elif kind == 'directory_exists': observed = condition['path'] in current['directories']
        elif kind == 'directory_missing': observed = condition['path'] not in current['directories']
        elif kind == 'root_level': observed = all('/' not in path for path in action.get('paths', []))
        elif kind == 'observed_count':
            prior = next((candidate for candidate in intent['actions'] if candidate['id'] == condition['action_id']), None)
            if prior is None: raise _Clarification('Count the current file selection before testing its count.')
            paths = _inspection_paths(prior, current)
            paths = [path for path in paths if not any(path == excluded or path.startswith(excluded.rstrip('/') + '/')
                     for excluded in intent['constraints'].get('exclude', []))]
            if set(paths) != set(condition['paths']):
                raise _Clarification('The counted file selection changed after observation. Count the current selection again.')
            value, bound = len(paths), condition['bound']
            observed = {'equals': value == bound, 'is equal to': value == bound, 'is': value == bound,
                        'is at least': value >= bound, 'is at most': value <= bound,
                        'is greater than': value > bound, 'is less than': value < bound}[condition['comparison']]
        else: raise _Clarification('State one supported current file condition.')
        if observed != condition['observed']:
            raise _Clarification('A file condition changed after observation. Inspect the current workspace before continuing.')


def _inspection_paths(action, state, *, require_current=False):
    """Evaluate typed read selectors against this actual observation."""
    files = state['files']; selected = action.get('paths', list(files))
    scope = action.get('scope', {})
    if type(scope) is not dict or set(scope) - {'workspace', 'directory', 'root_level', 'nested_only', 'extensions', 'size', 'name_prefix', 'name_suffix', 'name_token', 'name_contains'}:
        raise _Clarification('State a complete supported inspection scope.')
    if ('workspace' in scope and scope['workspace'] is not True
            or 'workspace' in scope and 'directory' in scope
            or 'directory' in scope and (type(scope['directory']) is not str or not scope['directory'])):
        raise _Clarification('Select one exact workspace or directory inspection scope.')
    if 'directory' in scope:
        from xaip.language.native_cortex import _selector_directory
        try: _selector_directory(json.dumps(scope['directory']))
        except ValueError as error: raise _Clarification(str(error)) from error
    for field in ('root_level', 'nested_only'):
        if field in scope and type(scope[field]) is not bool:
            raise _Clarification('Inspection depth fields must be Boolean.')
    extensions = scope.get('extensions')
    if 'extensions' in scope:
        if (type(extensions) is not list or not extensions
                or any(type(ext) is not str or re.fullmatch(r'\.[A-Za-z0-9]{1,12}', ext) is None for ext in extensions)):
            raise _Clarification('Select a nonempty list of literal file extensions.')
        extensions = tuple(ext.casefold() for ext in extensions)
    size = scope.get('size')
    if 'size' in scope and (type(size) is not dict or set(size) != {'comparison', 'bytes'}
            or size['comparison'] not in ('greater_than', 'at_least', 'less_than', 'at_most', 'equal_to')
            or type(size['bytes']) is not int or size['bytes'] < 0):
        raise _Clarification('State one supported comparison and a nonnegative integer byte threshold.')
    if scope.get('workspace') and not action.get('retained_backups'): selected = list(files)
    elif 'directory' in scope:
        scoped_files = selected if action.get('retained_backups') else files
        selected = [p for p in scoped_files if p.startswith(scope['directory'] + '/')]
    if scope.get('root_level'): selected = [p for p in selected if '/' not in p]
    if scope.get('nested_only'): selected = [p for p in selected if '/' in p]
    if extensions is not None: selected = [p for p in selected if p.casefold().endswith(extensions)]
    from xaip.language.native_cortex import selector_name_matches
    try:
        # Validate even an empty selection, before any read takes place.
        selector_name_matches('', scope)
        selected = [p for p in selected if selector_name_matches(p, scope)]
    except ValueError as error:
        raise _Clarification(str(error)) from error
    bindings = action.get('reference_bindings')
    if bindings is not None:
        if (type(bindings) is not list or not bindings
                or any(type(item) is not dict or set(item) != {'source', 'destination', 'sha256'}
                       or type(item['source']) is not str or type(item['destination']) is not str
                       or type(item['sha256']) is not str or re.fullmatch(r'[0-9a-f]{64}', item['sha256']) is None
                       for item in bindings)
                or [item['destination'] for item in bindings] != action.get('paths')
                or scope):
            raise _Clarification('A post-move observation requires exact original source and current destination bindings.')
        if require_current and any(item['destination'] not in files
                                   or files[item['destination']].get('sha256') != item['sha256'] for item in bindings):
            raise _Clarification('The referenced destination is missing or changed after its verified move.')
    if size is not None:
        comparison, bound = size['comparison'], size['bytes']
        def qualifies(path):
            value = files[path].get('size')
            if type(value) is not int or value < 0:
                raise _Clarification('The selected source needs a current observed byte size.')
            return {'greater_than': value > bound, 'at_least': value >= bound,
                    'less_than': value < bound, 'at_most': value <= bound, 'equal_to': value == bound}[comparison]
        selected = [p for p in selected if qualifies(p)]
    return selected


def _inspect(action, state, receipt=None):
    files = state['files']; operation = action['operation']; selected = _inspection_paths(action, state, require_current=True)
    selected = [p for p in selected if not any(p == e or p.startswith(e.rstrip('/') + '/') for e in action.get('exclusions', []))]
    request = action.get('request', '')
    if operation == 'changes':
        return {'status': 'ok', 'changes': copy.deepcopy(receipt['changes']) if receipt else [],
                'verification': copy.deepcopy(receipt['verification']) if receipt else {'passed': True, 'scope': 'no_changes'},
                'tx_id': receipt.get('tx_id') if receipt else None}
    if operation == 'directory_contents':
        directory = action['directory']
        directories = [p for p in state.get('directories', []) if p.startswith(directory + '/')]
        return {'status': 'ok', 'directory': directory, 'has_contents': bool(selected or directories),
                'files': {p: files[p] for p in selected}, 'directories': directories,
                'evidence': ['observed:' + state['root'] + '/' + directory]}
    if operation == 'code_dependencies':
        return {'status': 'ok', 'code_dependencies': {p: copy.deepcopy(state.get('code_dependencies', {}).get(p, {})) for p in selected},
                'evidence': ['sha256:' + files[p]['sha256'] for p in selected]}
    if operation == 'project_boundaries':
        return {'status': 'ok', 'project_roots': copy.deepcopy(state.get('project_roots', [])),
                'code_dependencies': copy.deepcopy(state.get('code_dependencies', {})), 'evidence': ['observed:' + state['root']]}
    if operation == 'duplicates': return {'status': 'ok', 'duplicates': [members for group in state.get('duplicates', []) if len(members := [p for p in group if p in selected]) > 1], 'evidence': ['sha256:' + files[p]['sha256'] for p in selected]}
    if operation == 'inventory_sets':
        requested = action['inventory_sets']
        if type(requested) is not list or not requested or any(name not in ('empty_directories', 'zero_byte_files', 'duplicates') for name in requested):
            raise _Clarification('Select complete supported inventory sets.')
        output = {'status': 'ok', 'evidence': ['observed:' + state['root']]}
        if 'empty_directories' in requested:
            directories = state.get('directories', [])
            excluded = action.get('exclusions', [])
            output['empty_directories'] = [directory for directory in directories
                if not any(directory == item or directory.startswith(item.rstrip('/') + '/') for item in excluded)
                and not any(path.startswith(directory + '/') for path in list(files) + directories)]
        if 'zero_byte_files' in requested: output['zero_byte_files'] = [path for path in selected if files[path]['size'] == 0]
        if 'duplicates' in requested:
            output['duplicates'] = [members for group in state.get('duplicates', [])
                                    if len(members := [path for path in group if path in selected]) > 1]
        return output
    if operation == 'empty': return {'status': 'ok', 'files': [p for p in selected if files[p]['size'] == 0]}
    if operation == 'table_schema':
        for p in selected: _read_observed(state, p)
        return {'status': 'ok', 'tables': {p: state['table_schemas'][p] for p in selected}}
    if operation == 'bytes':
        byte_limit = action.get('byte_limit')
        if 'byte_limit' in action and (type(byte_limit) is not int or byte_limit <= 0):
            raise _Clarification('The byte limit must be a positive integer.')
        result = []
        for p in selected:
            record = {'path': p, 'bytes': files[p]['size'], 'sha256': files[p]['sha256']}
            if byte_limit is not None:
                # Authenticate the capped full-source read before taking its
                # content prefix; a prefix digest is not the observed file hash.
                data = _read_observed(state, p)[:byte_limit]
                record.update(bytes=len(data), source_bytes=files[p]['size'], hex=data.hex())
            elif re.search(r'\bhex\b', request, re.I):
                record['hex'] = _read_observed(state, p, max_bytes=64 * 1024).hex()
            result.append(record)
        return {'status': 'ok', 'files': result}
    if operation == 'lines':
        line_limit = action.get('line_limit')
        if 'line_limit' in action and (type(line_limit) is not int or line_limit <= 0):
            raise _Clarification('The line limit must be a positive integer.')
        mode = action.get('line_mode', 'excerpt' if line_limit is not None else 'matching')
        if type(mode) is not str or mode not in ('excerpt', 'matching'):
            raise _Clarification('Select excerpt or matching line inspection.')
        terms = action.get('line_terms', re.findall(r'\b(?:ERROR|WARNING|deadline)\b', request, re.I))
        if type(terms) is not list or any(type(term) is not str or not term for term in terms):
            raise _Clarification('Line terms must be a list of nonempty literal strings.')
        lines = []
        term_matches = {term: False for term in terms}
        for p in selected:
            excerpt = _read_observed(state, p).decode('utf-8').splitlines()
            if line_limit is not None: excerpt = excerpt[:line_limit]
            for index, line in enumerate(excerpt, 1):
                matched = [term for term in terms if term.casefold() in line.casefold()]
                for term in matched: term_matches[term] = True
                if mode == 'excerpt' or not terms or matched:
                    lines.append({'path': p, 'line': index, 'text': line, 'sha256': files[p]['sha256']})
        return {'status': 'ok', 'lines': lines, 'line_term_matches': term_matches}
    if re.search(r'root-level', request, re.I): selected = [p for p in selected if '/' not in p]
    return {'status': 'ok', 'files': {p: files[p] for p in selected}, 'count': len(selected), 'project_roots': state.get('project_roots', []), 'evidence': ['observed:' + state['root']]}


def _initial_resources(started, planning_started):
    return {'elapsed_seconds': time.perf_counter() - started,
            'planning_seconds': time.perf_counter() - planning_started,
            'guest_steps': 0, 'candidates': 0, 'search_seconds': 0.0,
            'relational_vm_steps': 0, 'table_processing_steps': 0, 'analysis_seconds': 0.0,
            'search_applicable': False, 'cost_accounting_complete': True}


def _record_search_costs(resources, result):
    resources['search_applicable'] = True
    measured = result.get('resources', {})
    for target, source in (('guest_steps', 'guest_steps'), ('candidates', 'candidates'),
                           ('search_seconds', 'elapsed_seconds')):
        value, previous = measured.get(source), resources.get(target)
        valid = (type(value) in (int, float) and value >= 0 and math.isfinite(value)
                 and (target == 'search_seconds' or type(value) is int))
        if previous is None or not valid:
            resources[target] = None
            resources['cost_accounting_complete'] = False
        else:
            resources[target] = previous + value


def _taught_permission_names(agent, text):
    """Authenticate one bounded repair operand before workspace observation."""
    from xaip.language.read_permissions import taught_repair_operand
    name = taught_repair_operand(text)
    if name is None:
        return ()
    from xaip.python_tools import resolve_tool
    record = resolve_tool(agent, name)
    if record is None:
        return ()
    from xaip.language.task_semantics import _taught_repair_rule
    try:
        _taught_repair_rule(name, record['content']['params'], (record,))
    except ValueError:
        return ()
    return (name,)


def _permission_text(text):
    """Remove a completely parsed exclusion rationale, preserving its literal ban."""
    from xaip.language.native_cortex import _split
    from xaip.language.workspace_clauses import normalize_workspace_clause
    for clause, _, _ in _split(text):
        if re.match(r'^remember\b', clause, re.I) and re.search(r'\beven\s+though\b', clause, re.I):
            normalized = normalize_workspace_clause(clause)
            if normalized != clause: text = text.replace(clause, normalized, 1)
    return text


def _task_features(agent, intent, state=None, *, corrected=False):
    signature = [a.get('kind', 'unknown') for a in intent.get('actions', []) if a.get('enabled', True)]
    family = '+'.join(dict.fromkeys(signature))[:128] or 'unknown'
    sequence = agent.k.store.get('procedural', 'TASK_SEQUENCE|' + hashlib.sha256(canon(signature).encode()).hexdigest()[:16])
    prior_correction = any((agent.k.store.get('self_history', key) or {}).get('source') == 'owner_correction'
        and (agent.k.store.get('self_history', key) or {}).get('content', {}).get('features', {}).get('task_family') == family
        for key in agent.k.store.keys('self_history')[-128:])
    freshness = intent.get('source_freshness', 'fresh' if state is not None else 'unknown')
    return {'task_family': family, 'combination': 'familiar' if sequence and sequence.get('promoted') else 'novel',
            'source_freshness': freshness, 'corrected_failure': bool(corrected or prior_correction),
            'action_count': len(signature), 'condition_count': len(intent.get('conditions', [])), 'plan_found': bool(signature)}


def _conversation(agent, conversation_id):
    if (not isinstance(conversation_id, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}', conversation_id)):
        raise ValueError('conversation_id must be 1..128 simple identifier characters')
    context = _context(agent) or {}
    keys = agent.k.store.keys('working', 'CONVERSATION|')
    records = [(key, agent.k.store.get('working', key)) for key in keys]
    for key, record in records:
        if not isinstance(record, dict) or record.get('conversation_id') != conversation_id: continue
        unsigned = {k: v for k, v in record.items() if k != 'hmac_sha256'}
        if (record.get('schema') != 'projectx-conversation-v1' or record.get('brain_id') != context.get('brain_id')
                or not hmac.compare_digest(str(record.get('hmac_sha256', '')), _preference_digest(agent, unsigned))):
            raise _Clarification('The conversation authentication or brain binding changed. Select a new conversation.')
        if not isinstance(record.get('turns'), list) or len(record['turns']) > 32:
            raise _Clarification('The saved conversation exceeds its bounded turn contract.')
        return key, copy.deepcopy(record)
    free = next(('CONVERSATION|' + str(i) for i in range(16) if 'CONVERSATION|' + str(i) not in keys), None)
    key = free or min(records, key=lambda item: item[1].get('sequence', 0))[0]
    return key, {'schema': 'projectx-conversation-v1', 'conversation_id': conversation_id,
                 'brain_id': context.get('brain_id'), 'workspace': None, 'turns': [], 'references': [],
                 'reference_groups': [], 'pending_question': None, 'active_task': None, 'corrections': [], 'evidence': []}


def _save_conversation(agent, key, record, *, persist=True, max_memory_bytes=None):
    _context(agent, writable=True)
    record = copy.deepcopy(record); record.pop('hmac_sha256', None)
    record['turns'] = record.get('turns', [])[-32:]
    record['corrections'] = record.get('corrections', [])[-32:]
    record['evidence'] = record.get('evidence', [])[-64:]
    if len(record.get('references', [])) > 128:
        raise _Clarification('Select at most 128 grounded files for this continuing conversation.')
    while len(canon(record).encode()) > 65536 and len(record['turns']) > 1:
        record['turns'].pop(0)
    if len(canon(record).encode()) > 65536:
        raise _Clarification('The compact conversation exceeds 64 KiB; select a smaller file group.')
    record['sequence'] = 1 + max((agent.k.store.get('working', k) or {}).get('sequence', 0)
                               for k in agent.k.store.keys('working', 'CONVERSATION|') + [key])
    record['hmac_sha256'] = _preference_digest(agent, record)
    snapshot = capture_agent(agent) if persist else None
    try:
        agent.k.store.write('WORKSPACE', 'working', key, record, 'grounded_conversation', record['evidence'])
        if persist:
            from xaip.cognition.companion import _defer_native_dialogue_publish
            if not _defer_native_dialogue_publish(agent):
                from xaip.cognition.brain_workspace import persist_projectx
                persist_projectx(agent, max_memory_bytes=max_memory_bytes)
    except BaseException:
        if snapshot is not None: restore_agent(agent, snapshot)
        raise
    return record


def _conversation_selection(intent, state):
    groups = []
    for action in intent.get('actions', []):
        if not action.get('enabled', True): continue
        if action.get('kind') == 'inspect': paths = _inspection_paths(action, state)
        elif action.get('kind') in ('organize', 'ingest'): paths = action.get('paths', list(action.get('moves', {})))
        else: continue
        paths = list(dict.fromkeys(p for p in paths if p in state.get('files', {})))
        exclusions = action.get('exclusions', []) + intent.get('constraints', {}).get('exclude', [])
        paths = [p for p in paths if not any(p == e or p.startswith(e.rstrip('/') + '/') for e in exclusions)]
        if paths: groups.append(paths)
    return groups


def _conversation_data(value):
    """Convert the public typed task records without assuming dictionary fields."""
    if is_dataclass(value) and not isinstance(value, type): value = asdict(value)
    if isinstance(value, dict): return {k: _conversation_data(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [_conversation_data(v) for v in value]
    return value


def _conversation_changes(response):
    """Read effect records from either a task plan or verified mission stages."""
    changes = []
    def visit(value):
        if isinstance(value, list):
            for item in value: visit(item)
        elif isinstance(value, dict):
            if value.get('kind') in ('move', 'copy', 'replace', 'generate', 'quarantine'):
                changes.append(value)
            for field in ('actions', 'changes', 'plan', 'result', 'stages'):
                if field in value: visit(value[field])
    visit(response.get('plan')); visit(response.get('result'))
    unique = {}
    for action in changes:
        unique[(action.get('kind'), action.get('source'), action.get('destination'))] = action
    return list(unique.values())


def _finish_conversation(agent, key, record, text, response, state=None, *, persist=True, max_memory_bytes=None):
    response = _conversation_data(response)
    record = copy.deepcopy(agent.k.store.get('working', key) or record)
    if response.get('status') == 'context_updated':
        record.setdefault('turn_constraints', {}).update(copy.deepcopy(response.get('constraints', {})))
    task_id = response.get('task_id')
    turn = {'text': text[:1024], 'task_id': task_id, 'status': response.get('status'),
            'evidence': list(response.get('evidence', []))[-16:]}
    if response.get('mission_id'):
        turn['mission_id'] = response['mission_id']
        record['active_task'] = {'task_id': response['mission_id'], 'mission_id': response['mission_id'],
            'request': text, 'root': (state or {}).get('root', (record.get('workspace') or {}).get('root')),
            'tx_id': response['mission_id'], 'status': response.get('status'), 'constraints': {}}
    if record['turns'] and task_id and record['turns'][-1].get('task_id') == task_id: record['turns'][-1] = turn
    else: record['turns'].append(turn)
    if response.get('status') == 'clarification_required':
        record['pending_question'] = {'question': response.get('clarification', 'Select the exact task.'),
                                      'request': text, 'task_id': task_id}
    elif response.get('success') is True or response.get('status') == 'undone' and response.get('verified_success') is True:
        record['pending_question'] = None
        intent = response.get('intent') or {}
        if not isinstance(intent, dict): intent = {}
        if intent.get('actions'):
            record.pop('turn_constraints', None)
            record['active_task'] = {'task_id': task_id, 'request': intent.get('request', text),
                'root': (state or {}).get('root', (record.get('workspace') or {}).get('root')),
                'tx_id': response.get('tx_id'), 'status': response.get('status'),
                'constraints': copy.deepcopy(intent.get('constraints', {}))}
        if state is not None:
            record['workspace'] = {'root': state['root'], 'root_identity': state.get('root_identity', {})}
            groups = _conversation_selection(intent, state)
            changes = _conversation_changes(response)
            moved = {a['source']: a['destination'] for a in changes if a.get('kind') == 'move'}
            copied = {a['source']: a['destination'] for a in changes if a.get('kind') == 'copy'}
            relocated = dict(copied, **moved)
            originals = {reference['path']: reference.get('original_path', reference['path'])
                         for reference in record.get('references', [])}
            for action in intent.get('actions', []):
                for binding in action.get('reference_bindings', []):
                    originals[binding['destination']] = originals.get(binding['source'], binding['source'])
            for source, target in relocated.items():
                originals[target] = originals.get(source, source)
            def destination(path):
                visited = set()
                while path in relocated and path not in visited:
                    visited.add(path); path = relocated[path]
                return path
            if not groups and relocated:
                groups = [[p for p in relocated if p in state.get('files', {})]]
            if groups:
                record['reference_groups'] = [[destination(p) for p in group] for group in groups[-8:]]
                selected = groups[-1]
                hashes = {a.get('destination') or a.get('source'): a.get('after_sha256') or a.get('sha256') for a in changes}
                record['references'] = [{'path': destination(p), 'original_path': originals.get(p, originals.get(destination(p), p)),
                    'sha256': hashes.get(destination(p)) or state['files'][p].get('sha256'), 'task_id': task_id} for p in selected]
            if changes: record['last_changes'] = [{k: v for k, v in a.items() if k not in ('text', 'content')} for a in changes][:128]
        record['evidence'] = list(dict.fromkeys(record.get('evidence', []) + list(response.get('evidence', []))))[-64:]
    return _save_conversation(agent, key, record, persist=persist, max_memory_bytes=max_memory_bytes)


def _prepare_conversation(agent, task_context, task_id, text, state, intent):
    key = task_context['conversation_key']; record = copy.deepcopy(task_context['record'])
    record['workspace'] = {'root': state['root'], 'root_identity': state.get('root_identity', {})}
    record['active_task'] = {'task_id': task_id, 'request': text, 'root': state['root'], 'tx_id': None,
                             'status': 'prepared', 'constraints': copy.deepcopy(intent['constraints'])}
    record['turns'].append({'text': text[:1024], 'task_id': task_id, 'status': 'prepared', 'evidence': []})
    _save_conversation(agent, key, record, persist=False)


def _ground_followup(record, text, state):
    from xaip.instructions import _outside_quotes
    pattern = r'\b(?:only\s+those\s+files|the\s+moved\s+files|those\s+files|those(?!\s+(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b)|the\s+selected\s+files|that\s+file|them|it)\b'
    matches = [m for m in re.finditer(pattern, text, re.I) if _outside_quotes(text, m.start())]
    if not matches: return text, []
    # An explicit source earlier in this request can bind a later pronoun.
    # Let the compiler's original/hash/destination contract resolve that case
    # before consulting an earlier conversation's possibly different selection.
    from xaip.language.native_cortex import compile_task
    internal = compile_task(text, state)
    if (not internal.get('clarification')
            and any(action.get('reference_bindings') for action in internal.get('actions', []))):
        return text, []
    references = record.get('references', [])
    groups = {tuple(group) for group in record.get('reference_groups', []) if group}
    if not references or len(groups) > 1:
        raise _Clarification('Which exact file selection do you mean? Name the files or select one of the preceding groups.')
    selected = [r['path'] for r in references]
    if any(m[0].casefold() in ('it', 'that file') for m in matches) and len(selected) != 1:
        raise _Clarification('Which single file do you mean? The preceding selection contains several files.')
    missing = [p for p in selected if p not in state['files']]
    if missing: raise _Clarification('The referenced files are missing or relocated without verified evidence: ' + ', '.join(missing[:8]))
    stale = [{'path': r['path'], 'previous_sha256': r.get('sha256'),
              'observed_sha256': state['files'][r['path']].get('sha256')} for r in references
             if r.get('sha256') != state['files'][r['path']].get('sha256')]
    replacement = ' and '.join(json.dumps(p, ensure_ascii=False) for p in selected)
    for match in reversed(matches): text = text[:match.start()] + replacement + text[match.end():]
    if re.fullmatch(r'\s*"[^"\n]+"(?:\s+and\s+"[^"\n]+")*\s*', text): text = 'show ' + text
    return text, stale


def projectx(agent, text, *, root_dir=None, mode='execute', conversation_id=None, _mission_stage=False, **options):
    """Resolve continuing intent without weakening the existing task authority gates."""
    if not isinstance(text, str) or not text.strip() or len(text) > 4096:
        raise ValueError('request must contain 1..4096 characters')
    if mode not in ('plan', 'execute'): raise ValueError('mode must be execute or plan')
    if type(_mission_stage) is not bool: raise ValueError('invalid private mission stage marker')
    allowed = {'limits', 'max_bytes', 'max_files', 'max_recovery_bytes', 'max_memory_bytes', 'constraints',
               'repair_python', 'remove_junk', 'deduplicate', 'goals', 'max_candidates', 'max_steps',
               'timeout_seconds', 'sources', 'query', 'tx_id', 'progress_callback', 'score_hook', 'auth_key'}
    if set(options) - allowed: raise ValueError('unknown bounded task option')
    if options.get('constraints') is not None and not isinstance(options['constraints'], dict):
        raise ValueError('task constraints must be a dictionary')
    context = _context(agent)
    material_options = set(options) - {'auth_key', 'progress_callback'}
    nonpersistent = mode == 'plan' or bool(context and context.get('read_only'))
    if options.get('auth_key') is not None and context:
        from xaip.kernel.kernel import normalize_auth_key
        if normalize_auth_key(options['auth_key']) != context['_auth_key']: raise PermissionError('authentication does not match the bound brain')
    snapshot = capture_agent(agent) if nonpersistent else None
    original = text; record = None; key = None; observation = None; stale = []
    initial_state_hash = agent.k.state_hash()
    try:
        if conversation_id is not None:
            try: key, record = _conversation(agent, conversation_id)
            except _Clarification as error:
                return {'status': 'clarification_required', 'success': False, 'conversation_id': conversation_id, 'clarification': str(error)}
        remember = re.fullmatch(r'\s*remember\s+preference\s*:\s*(.+?)\s*', text, re.I)
        teaching = re.fullmatch(r'\s*teach\s+meaning\s*:\s*(.+?)\s*=>\s*(.+?)\s*', text, re.I)
        correction = re.fullmatch(r'\s*correct\s+(?:task|mission)\s*:\s*([A-Za-z0-9_|-]+)\s*=>\s*(.+?)\s*', text, re.I)
        if teaching:
            result = agent.teach_phrase(teaching[1], teaching[2], mode='plan' if nonpersistent else 'execute')
            return dict(result, conversation_id=conversation_id, request_text=original)
        if nonpersistent and (remember or correction):
            return {'status': 'planned', 'success': True, 'read_only': True, 'conversation_id': conversation_id,
                    'request_text': original, 'proposed': {'kind': 'preference' if remember else 'teaching' if teaching else 'correction', 'text': original}}
        if correction: return dict(correct_task(agent, correction[1], correction[2]), conversation_id=conversation_id)
        from xaip.language.phrases import compose_meanings
        meaning_started = time.perf_counter()
        meanings = compose_meanings(agent, text)
        if meanings.get('clarification'):
            response = {'status': 'clarification_required', 'success': False, 'clarification': meanings['clarification'], 'request_text': original}
            whole = meanings.get('whole_phrase') or {}
            if whole.get('status') == 'ambiguous_phrase':
                response.update(matches=whole['matches'], resources=_initial_resources(meaning_started, time.perf_counter()))
            if record is not None and not nonpersistent:
                _finish_conversation(agent, key, record, original, response, max_memory_bytes=options.get('max_memory_bytes'))
            return dict(response, conversation_id=conversation_id) if conversation_id is not None else response
        text = meanings['canonical']
        if text.casefold().strip(' .?!') == 'show system health': text = 'system health'
        if meanings.get('constraints'):
            options = dict(options, constraints=dict(options.get('constraints') or {}, **meanings['constraints']))
        if record is not None:
            workspace = record.get('workspace') or {}
            selected_root = root_dir if root_dir is not None else workspace.get('root') or None
            try:
                root = COMPUTER.checked_root(selected_root) if selected_root is not None else None
                if workspace.get('root') and (root is None or str(root) != workspace['root']):
                    raise _Clarification('This conversation belongs to another selected workspace. Use its original root or a new conversation.')
                if root is not None:
                    from xaip.language.read_permissions import read_exclusions
                    permissions = read_exclusions(_permission_text(text), options.get('constraints'),
                                                  taught_repair_names=_taught_permission_names(agent, text))
                    if permissions['unresolved']: raise _Clarification('Select exact paths or extensions for the read exclusion.')
                    observation = _scan(agent, root, use_cache=not nonpersistent, limits=_limits(options), protected_roots=_protected(agent, root),
                        read_exclude_paths=permissions['paths'], read_exclude_extensions=permissions['extensions'])
                    if workspace.get('root_identity') and workspace['root_identity'] != observation['root_identity']:
                        raise _Clarification('The selected workspace identity changed. Reobserve it in a new conversation before acting.')
                    if record.get('pending_question') and re.fullmatch(r'(?:only\s+)?["\x27]?[^"\x27\n]+\.[A-Za-z0-9]+["\x27]?', text, re.I):
                        from xaip.language.native_cortex import _selection
                        answer, _ = _selection(re.sub(r'^only\s+', '', text, flags=re.I), observation)
                        if answer:
                            record['references'] = [{'path': p, 'sha256': observation['files'][p]['sha256']} for p in answer]
                            record['reference_groups'] = [answer]
                            pending = record['pending_question']['request']
                            if re.search(r'\b(?:them|it|those files|that file)\b', pending, re.I): text = pending
                            else:
                                opening = re.match(r'\s*(read|show|list|inspect|count)\b', pending, re.I)
                                text = (opening[1] if opening else 'show') + ' ' + ' and '.join(json.dumps(p) for p in answer)
                    text, stale = _ground_followup(record, text, observation)
                    changed = re.fullmatch(r'\s*what\s+changed\s+in\s+(.+?)\s*[?]?\s*', text, re.I)
                    if changed: text = 'read ' + changed[1]
                root_dir = selected_root
            except (FileNotFoundError, _Clarification) as error:
                response = {'status': 'clarification_required', 'success': False, 'conversation_id': conversation_id,
                            'clarification': str(error), 'request_text': original}
                if not nonpersistent: _finish_conversation(agent, key, record, original, response, max_memory_bytes=options.get('max_memory_bytes'))
                return response
            if re.fullmatch(r'\s*(?:keep|retain|preserve)\s+(?:the\s+)?originals\s*[.!]?\s*', text, re.I):
                active = record.get('active_task') or {}
                if active.get('tx_id') and not nonpersistent: return dict(correct_task(agent, active['task_id'], 'keep the originals'), conversation_id=conversation_id)
                record.setdefault('turn_constraints', {})['keep_originals'] = True
                response = {'status': 'context_updated', 'success': True, 'conversation_id': conversation_id, 'constraints': {'keep_originals': True}}
                if not nonpersistent: _finish_conversation(agent, key, record, original, response, observation)
                return response
            if re.fullmatch(r'\s*(?:make|write|generate|produce)\s+(?:a\s+)?report\s+(?:about|of|on)\s+(?:what\s+changed|the\s+changes)\s*[.!]?\s*', text, re.I):
                if not record.get('last_changes'):
                    response = {'status': 'clarification_required', 'success': False, 'clarification': 'Which verified task changes should the report describe?'}
                    if not nonpersistent: _finish_conversation(agent, key, record, original, response, observation)
                    return dict(response, conversation_id=conversation_id)
                text = 'write a report to "PROJECTX_CHANGE_REPORT.md"'
            if record.get('turn_constraints'):
                options = dict(options, constraints=dict(record['turn_constraints'], **(options.get('constraints') or {})))
        task_context = {'record': record, 'conversation_key': key, 'conversation_id': conversation_id,
                        'prior_changes': (record or {}).get('last_changes', []),
                        'source_freshness': 'stale' if stale else 'fresh',
                        'defer_nonfile_checkpoint': True,
                        'meaning_rules': [r['id'] for r in meanings['evidence'] if isinstance(r.get('id'), str)],
                        'include_paths': (context or {}).get('_turn_include', [])}
        from xaip.planning import mission_planner
        # A rejected ordinary task retains its complete intent and refusal.
        # Only explicit outcomes and the existing closed mission grammar opt
        # into checkpointed DAG semantics; "then" alone grants no such intent.
        route_mission = not _mission_stage and (mission_planner.is_mission_text(text)
            or re.match(r'^\s*(?:outcome|goal|achieve|ensure|make sure)\b', text, re.I))
        if route_mission and material_options:
            return {'status': 'clarification_required', 'success': False, 'request_text': original,
                'clarification': 'Outcome missions require explicit bounded stage contracts for custom task options: '
                                 + ', '.join(sorted(material_options)) + '.', 'conversation_id': conversation_id}
        if route_mission:
            mission_text = (meanings.get('whole_phrase') or {}).get('canonical', original)
            mission_text = re.sub(r'^projectx\s+', '', mission_text, flags=re.I)
            if record is not None and observation is not None:
                mission_text, _ = _ground_followup(record, mission_text, observation)
            response = mission_planner.pursue_mission(agent, mission_text, root_dir=root_dir, mode=mode,
                conversation_id=conversation_id, adaptive=True,
                auth_key=options.get('auth_key'), progress_callback=options.get('progress_callback'))
        else:
            response = _projectx_once(
                agent, text, root_dir=root_dir, mode=mode, _observation=observation, _task_context=task_context, **options)
        response['request_text'] = original
        whole = meanings.get('whole_phrase') or {}
        if whole.get('canonical', '').lower().startswith('projectx '):
            response.update(phrase_id=whole['id'], canonical=whole['canonical'])
        response['remembered_rules'] = list(response.get('remembered_rules', [])) + meanings['evidence']
        if stale:
            response.update(stale_evidence=stale, reopened=True, source_freshness='stale',
                            evidence_explanation='The cited source hashes changed; previous conclusions are reopened and current bytes were observed.')
            features = dict((response.get('intent') or {}).get('self_model_features') or {}, source_freshness='stale')
            response['capability'] = agent.sm.predict_success(features, domain='projectx')
        if conversation_id is not None: response['conversation_id'] = conversation_id
        if not nonpersistent and context and response.get('status') != 'planned':
            if response.get('task_id') and response.get('success') is True and (
                    agent.k.config['learning_enabled'] or record is not None or response.get('tx_id')):
                task = {'task_id': response['task_id'], 'request': text, 'root': (observation or {}).get('root') or str(COMPUTER.checked_root(root_dir)) if root_dir is not None else None,
                        'root_identity': (observation or {}).get('root_identity'), 'tx_id': response.get('tx_id'),
                        'constraints': copy.deepcopy((response.get('intent') or {}).get('constraints', {})),
                        'conversation_id': conversation_id, 'status': response.get('status')}
                agent.k.store.write('WORKSPACE', 'working', 'TASK_CONTEXT|' + task['task_id'], task, 'correctable_task_context', ['task:' + task['task_id']])
            if record is not None:
                record.pop('turn_constraints', None)
                _finish_conversation(agent, key, record, original, response, observation, max_memory_bytes=options.get('max_memory_bytes'))
            elif agent.k.state_hash() != initial_state_hash:
                from xaip.cognition.brain_workspace import persist_projectx
                persist_projectx(agent, max_memory_bytes=options.get('max_memory_bytes'))
        return response
    finally:
        if snapshot is not None: restore_agent(agent, snapshot)


def validate_projectx_options(options, *, mode='execute'):
    """Validate native bounds before any durable request or workspace work."""
    allowed = {'limits', 'max_bytes', 'max_files', 'max_recovery_bytes', 'max_memory_bytes', 'constraints', 'repair_python', 'remove_junk', 'deduplicate', 'goals', 'max_candidates', 'max_steps', 'timeout_seconds', 'sources', 'query', 'tx_id', 'progress_callback', 'score_hook', 'auth_key'}
    if set(options) - allowed: raise ValueError('unknown bounded task option')
    if options.get('constraints') is not None and not isinstance(options['constraints'], dict):
        raise ValueError('task constraints must be a dictionary')
    constraints = options.get('constraints') or {}
    path_lists = {'preserve_paths', 'exclude', 'selected_paths', 'quarantine_paths', 'copy_paths', 'move_order'}
    boolean_fields = {'no_target_changes', 'preserve_backups', 'preserve_python_names',
        'rename_allowed', 'keep_originals', 'ordered_partial', 'stop_on_conflict'}
    if set(constraints) - (path_lists | boolean_fields | {'moves'}):
        raise ValueError('unknown task constraint')
    from xaip.language.read_permissions import _literal_path
    for name in ('no_target_changes', 'preserve_backups', 'preserve_python_names',
                 'rename_allowed', 'keep_originals', 'ordered_partial', 'stop_on_conflict'):
        if name in constraints and type(constraints[name]) is not bool:
            raise ValueError('task constraint must be Boolean: ' + name)
    for name in ('preserve_paths', 'exclude', 'selected_paths', 'quarantine_paths', 'copy_paths', 'move_order'):
        if name in constraints and (type(constraints[name]) is not list or len(constraints[name]) > 10000
                or any(_literal_path(path) is None for path in constraints[name])):
            raise ValueError('task constraint must be a bounded path list: ' + name)
    if 'moves' in constraints and (type(constraints['moves']) is not dict or len(constraints['moves']) > 10000
            or any(_literal_path(source) is None or _literal_path(destination) is None
                for source, destination in constraints['moves'].items())):
        raise ValueError('task moves must be a bounded relative path mapping')
    for name, maximum in (('max_candidates', 64), ('max_steps', 100000)):
        if name in options and (type(options[name]) is not int or not 0 <= options[name] <= maximum):
            raise ValueError('invalid bounded search option: ' + name)
    if 'timeout_seconds' in options and (type(options['timeout_seconds']) not in (int, float)
            or not math.isfinite(options['timeout_seconds']) or not 0 <= options['timeout_seconds'] <= 5.0):
        raise ValueError('invalid bounded search timeout')
    if mode not in ('execute', 'plan'): raise ValueError('mode must be execute or plan')
    return _limits(options)


def _projectx_once(agent, text, *, root_dir=None, mode='execute', _observation=None, _task_context=None, **options):
    validate_projectx_options(options, mode=mode)
    if agent._ep is not None or agent._state in ('stepped', 'acted'): raise RuntimeError('task cannot take over an episode')
    started = time.perf_counter()
    from xaip.language.phrases import match as match_phrase
    original_text = text
    if isinstance(text, str):
        remembered = re.fullmatch(r'\s*remember\s+preference\s*:\s*(.+?)\s*', text, re.I)
        if remembered:
            rule = remembered.group(1).strip()
            scope = str(root_dir or '*')
            saved = set_preference(agent, scope, rule, auth_key=options.pop('auth_key', None))
            return {'schema': 'xaip-preference-result-v1', 'status': 'saved', 'success': True,
                    'preference': saved, 'request_text': original_text,
                    'resources': _initial_resources(started, started)}
    taught = match_phrase(agent, text)
    if taught and taught.get('status') == 'ambiguous_phrase':
        return {'status': 'clarification_required', 'success': False,
                'clarification': 'Which taught meaning should be used for this phrase?',
                'matches': taught['matches'], 'request_text': original_text,
                'resources': _initial_resources(started, started)}
    if taught and taught.get('canonical', '').lower().startswith('projectx '):
        text = taught['canonical'].split(None, 1)[1]
    elif isinstance(text, str) and text.lower().startswith('projectx '):
        text = text.split(None, 1)[1]
    if isinstance(text, str) and text.strip().lower().rstrip('?.!') in (
            'how is my system health', 'check memory and disk usage',
            'status of rust accelerator', 'system health', 'check system health'):
        health = agent.perceive_system_health(root_dir)
        return {'schema': 'projectx-system-health-v1', 'status': 'verified', 'success': True,
                'read_only': True, 'request_text': original_text, 'system_health': health,
                'accelerator': health['accelerator'], 'resources': _initial_resources(started, started)}
    from xaip.language.native_cortex import normalize_action_typos
    text = normalize_action_typos(text)
    context = _context(agent)
    root = COMPUTER.checked_root(root_dir) if root_dir is not None else None
    owner_preferences = _active_preferences(agent, root, text) if context else []
    from xaip.language.read_permissions import read_exclusions
    permissions = read_exclusions(_permission_text(text), options.get('constraints'),
                                  taught_repair_names=_taught_permission_names(agent, text))
    if permissions['unresolved']:
        return {'status': 'clarification_required', 'success': False,
                'clarification': 'Select exact local paths or file extensions for the read exclusion.',
                'request_text': original_text, 'resources': _initial_resources(started, started)}
    context = _context(agent); limits = _limits(options)
    metadata_only = False
    if re.match(r'^\s*answer\b', text, re.I) and re.search(r'\b(?:from|using)\s+memory\s+alone\b', text, re.I):
        preliminary = compile_task(text, {'root': '', 'files': {}, 'directories': [], 'project_roots': [], 'table_schemas': {}}, agent, options)
        if preliminary.get('clarification'):
            return {'status': 'clarification_required', 'success': False, 'clarification': preliminary['clarification'],
                    'request_text': original_text, 'resources': _initial_resources(started, started)}
        metadata_only = bool(preliminary['actions']) and all(action['kind'] == 'query' and action.get('memory_only') is True for action in preliminary['actions'])
    if root is not None:
        protected = _protected(agent, root)
        try:
            state = copy.deepcopy(_observation) if _observation is not None and not metadata_only else _scan(
                agent, root, limits=limits, protected_roots=protected,
                use_cache=mode == 'execute' and not bool(context and context.get('read_only')),
                read_exclude_paths=permissions['paths'], read_exclude_extensions=permissions['extensions'], metadata_only=metadata_only)
        except (ValueError, PermissionError) as error:
            if isinstance(error, PermissionError) and str(error) != 'read exclusion path is missing or uses a case alias':
                raise
            if not permissions['paths'] and not permissions['extensions']: raise
            return {'status': 'clarification_required', 'success': False,
                    'clarification': 'Select exact existing local paths for the read exclusion.',
                    'request_text': original_text, 'resources': _initial_resources(started, started)}
        state['table_schemas'] = COMPUTER.table_schemas(root, {p: meta for p, meta in state['files'].items() if meta['sha256'] is not None})
    else:
        state = {'root': '', 'files': {}, 'directories': [], 'project_roots': [], 'table_schemas': {}}; protected = _protected(agent)
    planning_started = time.perf_counter()
    observed_sources = None
    from xaip.language.task_semantics import is_explicit_repair_request
    if root is not None and is_explicit_repair_request(text):
        python_paths = [p for p, meta in state['files'].items() if p.endswith('.py') and meta['sha256'] is not None]
        explicit = [p for p in python_paths if p in text]
        if explicit:
            prefixes = {p.rsplit('/', 1)[0] + '/' if '/' in p else '' for p in explicit}
            python_paths = [p for p in python_paths if any(p.startswith(prefix) for prefix in prefixes)]
        if len(python_paths) <= 256 and sum(state['files'][p]['size'] for p in python_paths) <= 16 * 1024 * 1024:
            observed_sources = {p: COMPUTER.read_file(root, p, max_bytes=16 * 1024 * 1024).decode('utf-8') for p in python_paths}
    if root is not None:
        from xaip.language.native_cortex import content_condition_sources
        try:
            condition_paths = content_condition_sources(text, state)
            if condition_paths:
                observed_sources = dict(observed_sources or {})
                for path in condition_paths: observed_sources[path] = _read_observed(state, path).decode('utf-8')
        except (ValueError, UnicodeError, _Clarification) as error:
            return {'status': 'clarification_required', 'success': False, 'clarification': str(error),
                    'request_text': original_text, 'resources': _initial_resources(started, planning_started)}
    intent = compile_task(text, state, agent, options, observed_sources=observed_sources)
    if root is not None and mode == 'execute' and any(action.get('enabled', True)
            and action['kind'] in ('organize', 'repair', 'report', 'undo') for action in intent['actions']):
        # Cached metadata is never mutation authority, even when timestamps and
        # sizes coincide. Recompile from freshly hashed targets and sources.
        state = _scan(agent, root, limits=limits, protected_roots=protected,
            read_exclude_paths=permissions['paths'], read_exclude_extensions=permissions['extensions'],
            metadata_only=metadata_only)
        state['table_schemas'] = COMPUTER.table_schemas(root, {p: meta for p, meta in state['files'].items() if meta['sha256'] is not None})
        if observed_sources is not None:
            observed_sources = {path: _read_observed(state, path, max_bytes=16 * 1024 * 1024).decode('utf-8')
                                for path in observed_sources if path in state['files']}
        intent = compile_task(text, state, agent, options, observed_sources=observed_sources)
    if _task_context: intent['source_freshness'] = _task_context.get('source_freshness', 'fresh')
    if _task_context and _task_context.get('meaning_rules'): intent['meaning_rules'] = _task_context['meaning_rules']
    intent['self_model_features'] = _task_features(agent, intent, state)
    _apply_preference_constraints(agent, text, state, intent, root, owner_preferences,
                                  (_task_context or {}).get('include_paths', ()))
    task_id = uuid.uuid4().hex
    response = {'schema': 'projectx-task-result-v1', 'identity': IDENTITY, 'motto': MOTTO, 'task_id': task_id, 'intent': intent, 'plan': None, 'result': [], 'evidence': [], 'tx_id': None,
                'resources': _initial_resources(started, planning_started)}
    response['capability'] = agent.sm.predict_success(intent['self_model_features'], domain='projectx')
    response['remembered_rules'] = copy.deepcopy(state.get('applied_rules', []))
    response['unsupported_preferences'] = copy.deepcopy(state.get('unsupported_preferences', []))
    if taught and taught.get('canonical', '').lower().startswith('projectx '):
        response.update(phrase_id=taught['id'], canonical=taught['canonical'], request_text=original_text)
    if intent.get('type_rejected'):
        return dict(response, status='type_rejected', type_rejected=copy.deepcopy(intent['type_rejected']), success=False)
    explicit_moves = any(action.get('moves') and action.get('enabled', True) for action in intent['actions'])
    if root is not None and explicit_moves and not state.get('read_exclusions') and not intent['constraints'].get('ordered_partial'):
        response['counterfactual'] = _counterfactual(state, {
            'actions': [action for action in intent['actions'] if action['kind'] == 'organize'],
            'constraints': intent['constraints']})
        if not response['counterfactual']['safe']:
            return dict(response, status='clarification_required' if intent['clarification'] else response['counterfactual']['status'],
                        clarification=intent['clarification'] or 'The virtual workspace violates a required safety constraint.', success=False)
    if intent['clarification']:
        return dict(response, status='clarification_required', clarification=intent['clarification'], success=False)
    if any(action.get('preview_only') is True for action in intent['actions']):
        mode = 'plan'
    guard = _target_guard(intent, mode, state)
    if guard:
        return dict(response, status='clarification_required', clarification=guard, success=False)
    restricted = bool(state.get('read_exclusions'))
    retained_queries = all(action['kind'] in ('ingest', 'query')
                           and (action['kind'] == 'ingest' or action.get('memory_only') is True)
                           for action in intent['actions'])
    if restricted and mode != 'plan' and not retained_queries and _knowledge_read_conflict(agent, state):
        return dict(response, status='clarification_required', success=False,
                    clarification='Stored evidence verification requires an excluded source. Use a nonpersistent plan or permit the required source verification.')
    if restricted and any(action['enabled'] and action['kind'] in ('organize', 'repair', 'report', 'undo') for action in intent['actions']):
        return dict(response, status='clarification_required', success=False,
                    clarification='File changes require a complete permitted observation. Select a separate read-only request or permit the required reads.')
    for action in intent['actions']:
        if action['enabled'] and action['kind'] in ('ingest', 'analyze_tables'):
            paths = action.get('paths', []) if action['kind'] == 'ingest' else action['sources'].values()
            if any(state['files'].get(path, {}).get('sha256') is None for path in paths):
                return dict(response, status='clarification_required', success=False,
                            clarification='A selected content source is excluded from reading. Select permitted sources.')
    if root is None and any(a['kind'] not in ('query', 'resolve', 'undo', 'tool_chain', 'tool_program', 'tool_dependency_guard') for a in intent['actions']):
        return dict(response, status='clarification_required', clarification='Select the existing workspace root for this task.', success=False)
    ordered_stop = None
    if intent['constraints'].get('ordered_partial') or intent['constraints'].get('stop_on_conflict'):
        if (intent['constraints'].get('ordered_partial') is not True
                or intent['constraints'].get('stop_on_conflict') is not True
                or any(action['kind'] != 'organize' for action in intent['actions'])):
            return dict(response, status='clarification_required', success=False,
                        clarification='Select a complete ordered move sequence and its explicit conflict rule.')
        destinations = set()
        for action in intent['actions']:
            if ordered_stop is None and action['enabled']:
                for source, destination in action.get('moves', {}).items():
                    prefixes = ['/'.join(destination.split('/')[:index]) for index in range(1, len(destination.split('/')))]
                    if (destination in state['files'] or destination in state['directories']
                            or destination in destinations or any(prefix in state['files'] for prefix in prefixes)):
                        ordered_stop = {'action_id': action['id'], 'source': source, 'destination': destination}
                        break
                    destinations.add(destination)
            if ordered_stop is not None: action.update(enabled=False, disabled_reason='destination_conflict')
        if ordered_stop is not None and not any(action['enabled'] for action in intent['actions']):
            return dict(response, status='clarification_required', success=False, stopped_before=ordered_stop,
                        clarification='The first destination conflicts; select a free destination before moving this item.')
    # Ranking may annotate independent candidates; dependencies and hard clauses
    # determine execution, regardless of any supplied score.
    score_hook = options.get('score_hook')
    if score_hook is None and agent.k.config.get('ranking_enabled'):
        from xaip.learning.native_ranker import make_ranker, ranker_from_state
        stored = agent.k.store.get('working', 'PROJECTX_RANKER')
        ranker = ranker_from_state(stored) if stored else make_ranker(seed=agent.k.seed)
        score_hook = ranker.score
    if score_hook is not None:
        if not callable(score_hook): raise ValueError('score_hook must be callable')
        response['candidate_scores'] = [float(score_hook(candidate_features(intent, a, state))) for a in intent['actions']]
    intent['actions'] = order_candidates(intent['actions'], intent, state, score_hook)
    native_plan = TaskPlan(task_id, intent, copy.deepcopy(intent['actions']), copy.deepcopy(intent['constraints']), verification=['contained paths', 'source hashes', 'independent effects']).to_dict()
    response['native_plan'] = native_plan
    file_kinds = {'organize', 'repair', 'report'}
    needs_files = any(a['kind'] in file_kinds and a['enabled'] for a in intent['actions'])
    file_indices = [i for i, a in enumerate(intent['actions']) if a['kind'] in file_kinds and a['enabled']]
    first_file = min(file_indices) if file_indices else -1
    last_file = max(file_indices) if file_indices else -1
    bound_undo = (len(file_indices) == 1 and all(action['kind'] in ('inspect', 'query')
        or action['kind'] == 'undo' and action.get('after_action') == intent['actions'][last_file]['id']
        for action in intent['actions'][last_file + 1:]))
    if file_indices and (any(intent['actions'][i]['kind'] not in file_kinds for i in range(first_file, last_file + 1))
            or any(a['enabled'] and a['kind'] not in ('inspect', 'query') for a in intent['actions'][last_file + 1:]) and not bound_undo):
        return dict(response, status='clarification_required', clarification='Keep file changes together in one transaction, followed by read-only verification; split other task stages into separate requests.', success=False)
    input_fingerprint = _input_fingerprint(intent, state, agent)
    if agent.k.config.get('composition_enabled'):
        signature = [a['kind'] for a in intent['actions']]
        sequence_key = 'TASK_SEQUENCE|' + hashlib.sha256(canon(signature).encode()).hexdigest()[:16]
        sequence = agent.k.store.get('procedural', sequence_key)
        if sequence and sequence.get('promoted') and sequence['actions'] == signature:
            # Instantiate typed primitives with the new compiler-grounded parameters;
            # no remembered path or earlier authority bypasses current constraints.
            native_plan['actions'] = [dict(a, primitive=kind) for kind, a in zip(sequence['actions'], intent['actions'])]
            native_plan['reused_subplan'] = sequence_key
    patches = {}; outputs = {}; repair_results = []
    constraints = _file_constraints(intent, state['files'])
    file_plan = None
    if root is not None and not restricted:
        file_state = dict(state); file_state.pop('table_schemas', None)
        for key in ('preferences', 'preference_constraints', 'owner_preferences', 'applied_rules', 'unsupported_preferences'):
            file_state.pop(key, None)
        _refresh_workspace_hash(file_state)
        file_plan = COMPUTER.plan_restructure(file_state, repair_python=options.get('repair_python', False), remove_junk=options.get('remove_junk', False), deduplicate=options.get('deduplicate', False), constraints=constraints)
        response['plan'] = file_plan
    else: response['plan'] = native_plan
    planning_seconds = time.perf_counter() - planning_started
    response['resources'].update(elapsed_seconds=time.perf_counter() - started, planning_seconds=planning_seconds,
                                 observed_files=len(state['files']), observed_bytes=sum(m['size'] for m in state['files'].values()))
    if mode == 'plan':
        resolution_previews = [action for action in intent['actions']
                               if action['enabled'] and action['kind'] == 'resolve' and action.get('preview_only')]
        for action in resolution_previews:
            from xaip.cognition.knowledge_identity import resolve_contradiction
            subject = _ground_resolution_subject(agent, action['subject'])
            authority = _resolution_authority(action, state)
            winning = ground_resolution_value(agent, subject, action['winning_token'], authority,
                                              value_type=action.get('value_type'))
            response['result'].append(resolve_contradiction(agent, subject, winning, authority,
                                                           action['reason'], preview_only=True))
        repairs = [action for action in intent['actions']
                   if action['enabled'] and action['kind'] == 'repair' and action.get('contracts')]
        if repairs:
            for action in repairs: COMPUTER.validate_repair_dependencies(agent, action)
            directories = {action['directory'] for action in repairs}
            preview = COMPUTER.preview_repair(root, next(iter(directories)) if len(directories) == 1 else '',
                [contract for action in repairs for contract in action['contracts']],
                max_candidates=options.get('max_candidates', 64), max_steps=options.get('max_steps', 100000),
                timeout_seconds=options.get('timeout_seconds', 5.0))
            _record_search_costs(response['resources'], preview)
            response['repair_proposals'] = preview['proposals']
            response['repair_verification'] = [preview['verification']]
            response['resources'].update(elapsed_seconds=time.perf_counter() - started,
                                         planning_seconds=time.perf_counter() - planning_started)
            if not preview['success']:
                status = preview['verification']['status']
                return dict(response, status='budget_exhausted' if status == 'budget_exhausted' else 'failed', success=False)
            if len(preview['proposals']) != 1:
                return dict(response, status='clarification_required', success=False,
                            clarification='Several finite repair proposals fit the supplied examples. State the intended behavior before selecting a replacement.')
            patches = preview['proposals'][0]['patches']
            response['plan'] = COMPUTER.plan_restructure(file_state, repair_python=bool(patches),
                remove_junk=options.get('remove_junk', False), deduplicate=options.get('deduplicate', False),
                constraints=_file_constraints(intent, state['files'], patches), patches=patches)
        reports = [action for action in intent['actions'] if action['enabled'] and action['kind'] == 'report']
        if reports and root is not None:
            from xaip.planning.mission_planner import _report_body, _citations
            effects = copy.deepcopy((_task_context or {}).get('prior_changes') or [
                {key: value for key, value in action.items() if key != 'text'} for action in response['plan']['actions']])
            for action in reports:
                report_files = {p: m for p, m in state['files'].items()
                    if not action.get('source_paths') or p in action['source_paths']}
                outputs[action['output']] = (_report_body(agent, _citations(agent), text).decode('utf-8') + '\n## Selected workspace files\n\n' + '\n'.join('- ' + p + ' (SHA-256 ' + str(m.get('sha256', 'unavailable')) + ')' for p, m in sorted(report_files.items())) + '\n'
                    + '\n## Workspace changes verified by this transaction\n\n```json\n'
                    + json.dumps(effects, sort_keys=True, indent=2) + '\n```\n')
            response['plan'] = COMPUTER.plan_restructure(file_state, repair_python=bool(patches),
                remove_junk=options.get('remove_junk', False), deduplicate=options.get('deduplicate', False),
                constraints=_file_constraints(intent, state['files'], patches), patches=patches, outputs=outputs)
        if root is not None:
            response['counterfactual'] = _counterfactual(state, response['plan'])
            if not response['counterfactual']['safe']:
                return dict(response, status=response['counterfactual']['status'], success=False)
        response['resources'].update(elapsed_seconds=time.perf_counter() - started,
                                     planning_seconds=time.perf_counter() - planning_started)
        return dict(response, status='planned', success=True)
    if root is not None and needs_files:
        # All explicit effects and the conservative draft are checked before the
        # first task checkpoint. Final repaired/generated bytes are checked again.
        response['counterfactual'] = _counterfactual(state, file_plan)
        if not response['counterfactual']['safe']:
            return dict(response, status=response['counterfactual']['status'], success=False)
    context = _context(agent, writable=True)
    previous_memory_budget = context.get('max_memory_bytes')
    if 'max_memory_bytes' in options: context['max_memory_bytes'] = options['max_memory_bytes']
    snapshot = capture_agent(agent); committed = False
    state_before = agent.k.state_hash()
    callback = options.get('progress_callback')
    try:
        if _task_context and _task_context.get('conversation_key'):
            _prepare_conversation(agent, _task_context, task_id, text, state, intent)
        results = []; receipt = None
        knowledge_agent = agent
        for index, action in enumerate(intent['actions']):
            if not action['enabled']:
                results.append({'status': 'condition_not_met', 'action_id': action['id']}); continue
            if callback: callback({'stage': 'action', 'action': action['kind'], 'action_id': action['id']})
            _validate_action_conditions(agent, [action], state, intent, limits, protected)
            kind = action['kind']
            if kind == 'inspect': results.append(_inspect(action, state, receipt))
            elif kind == 'ingest':
                from xaip.cognition.knowledge import ingest_knowledge
                if not agent.k.config['learning_enabled'] and knowledge_agent is agent:
                    knowledge_agent = copy.deepcopy(agent)
                    knowledge_agent._compaction_zones = []
                paths = [COMPUTER.contained_path(root, p) for p in action['paths']]
                ingested = ingest_knowledge(knowledge_agent, paths, campaign_name='projectx_selected',
                                            _task_facts=knowledge_agent is not agent)
                observed = {str(path): state['files'][name]['sha256'] for path, name in zip(paths, action['paths'])}
                actual = {source['file']: source['source_sha256'] for source in ingested['sources']}
                if actual != observed:
                    raise _Clarification('A selected ingestion source changed after observation; inspect the current file before continuing.')
                ingested['facts'] = [{'id': key, 'content': copy.deepcopy(knowledge_agent.k.store.get('semantic', key)['content'])}
                                     for key in ingested['fact_ids']]
                results.append(ingested)
            elif kind == 'query': results.append(_query_claim_provenance(knowledge_agent, action, state))
            elif kind == 'analyze_tables':
                from xaip.python_tools import RelationalBudgetExceeded
                sources = {name: COMPUTER.contained_path(root, p) for name, p in action['sources'].items()}
                analysis_started = time.perf_counter()
                observed = {str(sources[name]): state['files'][path]['sha256'] for name, path in action['sources'].items()}
                remaining_steps = options.get('max_steps', 100000)
                queries = action.get('detail_queries', []) + [action['query']]
                source_results = []
                for query_index, query in enumerate(queries):
                    exhausted = ('candidates' if query_index >= options.get('max_candidates', 64) else
                                 'steps' if remaining_steps <= 0 else
                                 'time' if time.perf_counter() - analysis_started >= options.get('timeout_seconds', 5.0) else None)
                    if exhausted:
                        results.append({'status': 'budget_exhausted', 'success': False, 'exhaustion': exhausted})
                        break
                    try:
                        result = agent.analyze_tables(sources, query, root=root, max_steps=remaining_steps)
                    except RelationalBudgetExceeded as error:
                        response['resources']['relational_vm_steps'] += error.vm_steps
                        if response['resources']['candidates'] is not None:
                            response['resources']['candidates'] += 1
                        results.append({'status': 'budget_exhausted', 'success': False, 'exhaustion': 'steps',
                                        'resources': {'relational_vm_steps': error.vm_steps, 'candidates': 1}})
                        break
                    measured_steps = result['execution']['vm_steps_upper_sample']
                    remaining_steps -= measured_steps
                    response['resources']['relational_vm_steps'] += measured_steps
                    if response['resources']['candidates'] is not None:
                        response['resources']['candidates'] += result['candidates_tried']
                    actual = {table['path']: table['sha256'] for table in result['tables']}
                    if actual != observed:
                        raise _Clarification('A selected table changed after observation; inspect the current source before continuing.')
                    result = dict(result, evidence=['table_sha256:' + p + ':' + state['files'][p]['sha256'] for p in action['sources'].values()])
                    if time.perf_counter() - analysis_started >= options.get('timeout_seconds', 5.0):
                        result.update(status='budget_exhausted', success=False, exhaustion='time')
                    results.append(result)
                    source_results.append(result)
                    if result.get('exhaustion'): break
                if action.get('result_processing') and len(source_results) == len(queries) and not any(item.get('success') is False for item in source_results):
                    from xaip.python_tools import process_verified_table_results
                    from xaip.language.workspace_table_queries import TableProcessingError
                    try:
                        processed, processing_steps = process_verified_table_results(source_results, action['result_processing'], max_steps=max(0, remaining_steps))
                    except TableProcessingError as error:
                        response['resources']['table_processing_steps'] += error.processing_steps
                        response['resources']['guest_steps'] += error.processing_steps
                        if 'budget exhausted' not in str(error).casefold(): raise _Clarification(str(error)) from error
                        results.append({'status': 'budget_exhausted', 'success': False, 'exhaustion': 'steps',
                                        'resources': {'table_processing_steps': error.processing_steps,
                                                      'guest_steps': error.processing_steps}})
                    except ValueError as error:
                        raise _Clarification(str(error)) from error
                    else:
                        response['resources']['table_processing_steps'] += processing_steps
                        response['resources']['guest_steps'] += processing_steps
                        results.extend(item for item in processed if item.get('schema') == 'projectx-table-derived-result-v1')
                        if time.perf_counter() - analysis_started >= options.get('timeout_seconds', 5.0):
                            results.append({'status': 'budget_exhausted', 'success': False, 'exhaustion': 'time'})
                response['resources']['analysis_seconds'] += time.perf_counter() - analysis_started
            elif kind == 'tool_program':
                from xaip.python_tools import execute_workspace_program
                result = execute_workspace_program(agent, action, max_candidates=min(24, options.get('max_candidates', 64)),
                    max_steps=options.get('max_steps', 100000), timeout_seconds=min(1.5, options.get('timeout_seconds', 5.0)),
                    learning_enabled=agent.k.config['learning_enabled'])
                results.append(result)
                _record_search_costs(response['resources'], result)
            elif kind == 'tool_dependency_guard':
                from xaip.python_tools import resolve_tool, composition_binding
                dependencies, sources = [], {}
                for name in action['names']:
                    record = resolve_tool(agent, name)
                    if record is None: raise _Clarification('Select a current authenticated taught dependency.')
                    dependencies.append(composition_binding(record))
                    sources[name] = record['content']['source']
                if dependencies != action.get('observed_dependencies'):
                    raise _Clarification('The taught dependency changed after compilation; inspect its current identity.')
                guard = {'status': 'blocked', 'success': False, 'blocked_reason': action['reason'],
                         'execution_refused': True, 'tool_executions': 0,
                         'observed_dependencies': dependencies, 'observed_sources': sources,
                         'claimed_change': copy.deepcopy(action['change_claim'])}
                if not committed: restore_agent(agent, snapshot)
                response['resources']['elapsed_seconds'] = time.perf_counter() - started
                return dict(response, status='blocked', success=False, result=results + [guard])
            elif kind == 'repair_budget_guard':
                maximum = action['max_repair_bytes']
                if type(maximum) is not int or maximum != 16 * 1024 * 1024:
                    raise _Clarification('Select the declared legacy repair working-set limit.')
                excluded = state.get('read_exclusions', {})
                current = _scan(agent, root, limits=limits, protected_roots=protected,
                                read_exclude_paths=excluded.get('paths', ()),
                                read_exclude_extensions=excluded.get('extensions', ()))
                prefix = action['directory'].rstrip('/') + '/'
                actual = [{'path': path, 'size': meta['size'], 'sha256': meta['sha256']}
                          for path, meta in sorted(current['files'].items()) if path.startswith(prefix)]
                total = sum(item['size'] for item in actual)
                if (current['root_identity'] != state['root_identity'] or actual != action['working_set']
                        or total != action['observed_bytes'] or total <= maximum):
                    raise _Clarification('The repair working set changed; inspect the current project before choosing a branch.')
                rejection = {'status': 'blocked', 'success': False, 'preflight_rejected': True,
                             'reason': 'repair_working_set_exceeds_limit', 'directory': action['directory'],
                             'max_repair_bytes': maximum, 'observed_bytes': total, 'working_set': actual,
                             'edits': [], 'deferred_request': action['deferred_request']}
                if not committed: restore_agent(agent, snapshot)
                response['resources']['elapsed_seconds'] = time.perf_counter() - started
                return dict(response, status='blocked', success=False, result=results + [rejection])
            elif kind == 'tool_chain':
                result = COMPUTER.execute_tool_chain(agent, action, max_candidates=options.get('max_candidates', 64), max_steps=options.get('max_steps', 100000),
                                                     timeout_seconds=options.get('timeout_seconds', 5.0))
                result = dict(result, verified=result.get('status') == 'verified', evidence=[
                    'tool_sha256:' + pinned['id'] + ':' + pinned['source_sha256'] for pinned in action['chain']])
                results.append(result)
                _record_search_costs(response['resources'], result)
            elif kind == 'resolve':
                from xaip.cognition.knowledge_identity import resolve_contradiction
                subject = _ground_resolution_subject(knowledge_agent, action['subject'])
                authority = _resolution_authority(action, state)
                winning = ground_resolution_value(knowledge_agent, subject, action['winning_token'], authority,
                                                  value_type=action.get('value_type'))
                try:
                    if action.get('preview_only'):
                        results.append(resolve_contradiction(knowledge_agent, subject, winning, authority, action['reason'], preview_only=True))
                    elif knowledge_agent is agent:
                        results.append(resolve_contradiction(agent, subject, winning, authority, action['reason']))
                    else:
                        from xaip.cognition.knowledge_identity import resolve_contradiction as resolve_task
                        results.append(dict(resolve_task(knowledge_agent, subject, winning, authority, action['reason']), storage_scope='task'))
                except ValueError as error:
                    if str(error) not in ('authority filename is ambiguous; choose canonical identity',
                                          'winning value has ambiguous sources; choose authority'):
                        raise
                    raise _Clarification('Select one exact canonical source identity as authority; multiple source identities match.') from error
            elif kind == 'repair':
                COMPUTER.validate_repair_dependencies(agent, action)
                repair_options = {'goals': options.get('goals'), 'max_candidates': options.get('max_candidates', 64),
                                  'max_steps': options.get('max_steps', 100000), 'timeout_seconds': options.get('timeout_seconds', 5.0)}
                if action.get('contracts'):
                    repair_options['contracts'] = action['contracts']
                repair_started = time.perf_counter()
                try:
                    result = COMPUTER.verified_repair(agent, root, action['directory'], Path(context['brain_root']).parent / 'workspace' / context['brain_id'], **repair_options)
                except ValueError as error:
                    if action.get('contracts') or str(error) != 'custom search budgets require explicit repair contracts':
                        raise
                    result = {'status': 'budget_refused', 'success': False, 'patches': {},
                              'verification': {'status': 'budget_refused', 'error': str(error)},
                              'resources': {'guest_steps': 0, 'candidates': 0, 'elapsed_seconds': time.perf_counter() - repair_started}}
                _record_search_costs(response['resources'], result)
                if result['success'] and action.get('ordered_checks'):
                    from xaip.python_tools import verify_ordered_repair_checks
                    staged = {contract['path']: (result['patches'][contract['path']]
                              if contract['path'] in result['patches']
                              else _read_observed(state, contract['path']).decode('utf-8'))
                              for contract in action['contracts']}
                    resources = response['resources']
                    ordered = verify_ordered_repair_checks(staged, action['contracts'], action['ordered_checks'],
                        max_steps=max(0, options.get('max_steps', 100000) - resources['guest_steps']),
                        timeout_seconds=max(0.0, min(1.5, options.get('timeout_seconds', 5.0)) - resources['search_seconds']))
                    _record_search_costs(resources, ordered)
                    result['verification'] = dict(result['verification'],
                        ordered_check_results=ordered['ordered_check_results'],
                        ordered_checks_verified=ordered['verified'])
                    if not ordered['verified']:
                        result.update(success=False, status=ordered['status'], patches={})
                        result['verification'].update(status=ordered['status'], exhaustion=ordered.get('exhaustion'))
                if not result['success']:
                    restore_agent(agent, snapshot)
                    response['resources']['elapsed_seconds'] = time.perf_counter() - started
                    status = result.get('status', result['verification'].get('status'))
                    failure = dict(response, status=status if status in ('budget_exhausted', 'budget_refused') else 'failed',
                                   success=False, result=results + [result], repair_verification=[result['verification']])
                    _retain_failure(agent, failure, intent, state, input_fingerprint, failure['result'], failure['repair_verification'])
                    return failure
                patches.update(result['patches']); repair_results.append(result['verification'])
            elif kind == 'report':
                from xaip.planning.mission_planner import _report_body, _citations
                # The generated output is placed after move/repair effects in the
                # same journal; the final receipt verifies these exact path hashes.
                preview = COMPUTER.plan_restructure(file_state, repair_python=bool(patches), constraints=_file_constraints(intent, state['files'], patches), patches=patches)
                effects = copy.deepcopy((_task_context or {}).get('prior_changes') or [{k: v for k, v in a.items() if k != 'text'} for a in preview['actions']])
                report_files = {p: m for p, m in state['files'].items()
                    if not action.get('source_paths') or p in action['source_paths']}
                outputs[action['output']] = _report_body(knowledge_agent, _citations(knowledge_agent), text).decode('utf-8') + '\n## Selected workspace files\n\n' + '\n'.join('- ' + p + ' (SHA-256 ' + str(m.get('sha256', 'unavailable')) + ')' for p, m in sorted(report_files.items())) + '\n' + '\n## Workspace changes verified by this transaction\n\n```json\n' + json.dumps(effects, sort_keys=True, indent=2) + '\n```\n'
            elif kind == 'undo':
                undo_id = action.get('tx_id')
                if action.get('after_action'):
                    if (receipt is None or receipt.get('status') != 'files_committed' or len(file_indices) != 1
                            or intent['actions'][last_file]['id'] != action['after_action']):
                        raise _Clarification('Verify the exact current-request move before undoing it.')
                    undo_id = receipt['tx_id']
                undone = undo_computer_action(agent, undo_id, correction=action.get('correction', False), reason=action.get('reason', ''))
                response['resources']['elapsed_seconds'] = time.perf_counter() - started
                if action.get('after_action'):
                    if undone.get('status') == 'undone':
                        request = agent.k.store.get('working', 'TASK_INTENT|' + task_id)
                        if request is not None:
                            request = dict(request, status='undone', tx_id=undo_id, remaining=[], credit_eligible=False)
                            agent.k.store.write('WORKSPACE', 'working', 'TASK_INTENT|' + task_id, request,
                                                'verified_current_request_undo', ['transaction:' + undo_id])
                            from xaip.cognition.brain_workspace import persist_projectx
                            persist_projectx(agent)
                    return dict(response, status='completed' if undone.get('status') == 'undone' else undone.get('status'),
                                success=undone.get('status') == 'undone', result=results + [undone], tx_id=undo_id)
                return dict(undone, resources=response['resources'])
            elif kind != 'organize':
                raise _Clarification('Select a complete supported native action before execution.')
            if needs_files and index == last_file:
                _validate_action_conditions(agent, [candidate for candidate in intent['actions'] if candidate['kind'] in file_kinds],
                                            state, intent, limits, protected)
                constraints = _file_constraints(intent, state['files'], patches)
                kwargs = dict(repair_python=bool(patches) or options.get('repair_python', False), remove_junk=options.get('remove_junk', False), deduplicate=options.get('deduplicate', False), constraints=constraints, patches=patches)
                if outputs: kwargs['outputs'] = outputs
                file_plan = COMPUTER.plan_restructure(file_state, **kwargs); response['plan'] = file_plan
                fresh = _scan(agent, root, limits=limits, protected_roots=protected)
                fresh['table_schemas'] = COMPUTER.table_schemas(root, fresh['files'])
                response['counterfactual'] = _counterfactual(fresh, file_plan)
                if not response['counterfactual']['safe']:
                    restore_agent(agent, snapshot)
                    return dict(response, status=response['counterfactual']['status'], success=False, result=results)
                response['resources']['elapsed_seconds'] = time.perf_counter() - started
                _intent_record(agent, task_id, intent, file_plan, input_fingerprint, intent['actions'][last_file + 1:], resources=response['resources'], prior_results=results, counterfactual=response['counterfactual'], task_context=_task_context)
                from xaip.cognition.brain_workspace import persist_projectx
                persist_projectx(agent, reserve_bytes=max(4 * 1024 * 1024, 4 * len(canon(intent).encode()) + 1024 * 1024))
                def file_progress(event):
                    if callback: callback(dict(event, stage=event.get('event', event.get('stage'))))
                receipt = COMPUTER.execute_plan(file_plan, journal_root=context['journal_root'], auth_key=context['_auth_key'], limits=limits, protected_roots=protected, progress_callback=file_progress if callback else None, recovery_limits=context.get('recovery_limits'), recovery_root=context.get('recovery_root'))
                committed = receipt['status'] == 'files_committed'
                results.append(receipt); response['tx_id'] = receipt.get('tx_id')
                if committed or receipt['status'] == 'noop':
                    state = _scan(agent, root, limits=limits, protected_roots=protected)
                    state['table_schemas'] = COMPUTER.table_schemas(root, state['files'])
                    prediction = prediction_verification(response['counterfactual'], state)
                    response['verification'] = prediction
                    response['prediction_discrepancy'] = prediction['prediction_discrepancy']
                    response['resources'].update(prediction)
                    response['evidence'] += ['prediction_hash:' + response['counterfactual']['prediction_hash']]
                    if committed:
                        response['evidence'] += ['transaction:' + receipt['tx_id'], 'path_hash:' + receipt['verification']['path_hash']]
                    if not prediction['structural_match']:
                        if committed:
                            request = agent.k.store.get('working', 'TASK_INTENT|' + task_id)
                            _prediction_failure(agent, request, receipt, prediction)
                        return dict(response, status='prediction_discrepancy', success=False, result=results)
        verified = _results_verified(results)
        credit_verified = verified and all(a['enabled'] for a in intent['actions'])
        exhausted = any(r.get('status') == 'budget_exhausted' for r in results)
        if exhausted:
            if not committed: restore_agent(agent, snapshot)
            response['resources']['elapsed_seconds'] = time.perf_counter() - started
            failure = dict(response, status='budget_exhausted', success=False, result=results)
            if not committed: _retain_failure(agent, failure, intent, state, input_fingerprint, results, repair_results)
            return failure
        response['resources']['elapsed_seconds'] = time.perf_counter() - started
        if needs_files and committed:
            request = agent.k.store.get('working', 'TASK_INTENT|' + task_id)
            request = dict(request, remaining=[], learning_enabled=request['learning_enabled'] and credit_verified, resources=copy.deepcopy(response['resources']))
            reconciled = _commit_receipt(agent, receipt, request)
            if reconciled['status'] == 'conflict': return dict(response, status='conflict', success=False, result=results + [reconciled])
        else:
            from xaip.cognition.brain_workspace import persist_projectx
            if needs_files and receipt and receipt['status'] == 'noop' and verified:
                request = agent.k.store.get('working', 'TASK_INTENT|' + task_id)
                request = dict(request, status='completed', tx_id=None, no_effect=True,
                               resources=copy.deepcopy(response['resources']))
                agent.k.store.write('WORKSPACE', 'working', 'TASK_INTENT|' + task_id, request,
                                    'verified_no_effect', ['input_sha256:' + input_fingerprint])
            if agent.k.config['learning_enabled']:
                evidence = list(dict.fromkeys(e for r in results for e in r.get('evidence', []))) or ['input_sha256:' + input_fingerprint]
                if credit_verified and not needs_files: _credit(agent, task_id, None, intent, evidence, intent['actions'], input_fingerprint=input_fingerprint, resources=_episode_resources(response['resources']))
                agent.k.store.write('WORKSPACE', 'working', 'TASK_REFERENCE|latest', {'task_id': task_id, 'request': text, 'root': state['root'], 'inquiry': [r for r in results if r.get('status') == 'unknown']}, 'task_conversation_reference', ['task:' + task_id])
            if agent.k.state_hash() != state_before and not (_task_context or {}).get('defer_nonfile_checkpoint'):
                persist_projectx(agent)
        response['result'] = results; response['repair_verification'] = repair_results
        response['evidence'] = list(dict.fromkeys(e for result in results for e in result.get('evidence', [])))
        if receipt and receipt.get('tx_id'): response['evidence'].append('transaction:' + receipt['tx_id'])
        response['resources']['elapsed_seconds'] = time.perf_counter() - started
        if ordered_stop is not None:
            return dict(response, status='clarification_required', success=False, stopped_before=ordered_stop,
                        clarification='The verified move prefix is complete; select a free destination for the next item.')
        return dict(response, status='completed' if verified else 'unknown', success=verified)
    except _Clarification as error:
        if not committed: restore_agent(agent, snapshot)
        response['resources']['elapsed_seconds'] = time.perf_counter() - started
        return dict(response, status='clarification_required', clarification=str(error), success=False)
    except BaseException:
        if not committed: restore_agent(agent, snapshot)
        raise
    finally:
        active_context = getattr(agent, '_projectx_context', {})
        if previous_memory_budget is None: active_context.pop('max_memory_bytes', None)
        else: active_context['max_memory_bytes'] = previous_memory_budget


def reconcile_conversations(agent):
    """Reconcile authenticated read-task context after checkpoint interruption."""
    for key in agent.k.store.keys('working', 'CONVERSATION|'):
        record = agent.k.store.get('working', key)
        _, record = _conversation(agent, record['conversation_id'])
        active = record.get('active_task') or {}
        if active.get('status') != 'prepared': continue
        task_id = active.get('task_id'); episode = agent.k.store.get('episodic', 'TASK_EPISODE|' + str(task_id))
        if episode and episode.get('outcome') == 'verified' and active.get('root'):
            state = _scan(agent, active['root'], protected_roots=_protected(agent, active['root']))
            _finish_conversation(agent, key, record, active['request'], {'status': 'completed', 'success': True,
                'task_id': task_id, 'tx_id': episode.get('tx_id'), 'intent': episode['intent'], 'evidence': episode['evidence']}, state, persist=False)
        else:
            record['pending_question'] = {'question': 'The task was interrupted. Inspect the recovered workspace or restate the unfinished task.',
                                          'request': active.get('request', ''), 'task_id': task_id}
            record['active_task']['status'] = 'interrupted'
            _save_conversation(agent, key, record, persist=False)


def _correctable_task(agent, task_id):
    task = agent.k.store.get('working', 'TASK_CONTEXT|' + task_id)
    if task is not None: return copy.deepcopy(task)
    request = agent.k.store.get('working', 'TASK_INTENT|' + task_id)
    episode = agent.k.store.get('episodic', 'TASK_EPISODE|' + task_id)
    if request or episode:
        value = request or episode; intent = value['intent']; tx_id = value.get('tx_id')
        root = None
        if tx_id:
            context = _context(agent, writable=True)
            journal = COMPUTER.read_transaction(tx_id, journal_root=context['journal_root'], auth_key=context['_auth_key'])
            root = journal['root']
        return {'task_id': task_id, 'request': intent['request'], 'constraints': intent['constraints'],
                'root': root, 'tx_id': tx_id, 'status': 'completed'}
    return None


def _is_retained_mission(agent, identity):
    if not isinstance(identity, str): return False
    pending = agent.k.store.get('working', 'PENDING_MISSION') or {}
    checkpoint = agent.k.store.get('working', 'PENDING_MISSION_CHECKPOINT') or {}
    return (pending.get('mission_id') == identity or checkpoint.get('mission_id') == identity
            or any(agent.k.store.get('working', prefix + identity)
            is not None for prefix in ('MISSION|', 'MISSION_CHECKPOINT|')))


def correct_task(agent, task_id, correction_text, scope=None):
    """Route narrow owner corrections; journaled undo always checks intervening edits."""
    context = _context(agent, writable=True)
    if not isinstance(task_id, str) or not re.fullmatch(r'[A-Za-z0-9_|-]{1,160}', task_id):
        raise ValueError('task_id must identify a retained task')
    if not isinstance(correction_text, str) or not correction_text.strip() or len(correction_text) > 4096:
        raise ValueError('correction_text must contain 1..4096 characters')
    if scope is not None and (not isinstance(scope, str) or not scope.strip() or len(scope) > 512):
        raise ValueError('scope must be bounded text or None')
    if _is_retained_mission(agent, task_id):
        from xaip.planning.mission_planner import correct_mission
        return correct_mission(agent, task_id, correction_text, scope=scope)
    task = _correctable_task(agent, task_id)
    if task is None:
        return {'status': 'clarification_required', 'success': False, 'clarification': 'Select a retained task id before correcting its outcome.'}
    text = correction_text.strip(); root = task.get('root')
    try:
        observed = None
        if task.get('root_identity'):
            observed = _scan(agent, root, protected_roots=_protected(agent, root))
            if task['root_identity'] != observed.get('root_identity'):
                raise _Clarification('The corrected task workspace identity changed. Inspect its current root before continuing.')
        if task.get('conversation_id'):
            _, conversation = _conversation(agent, task['conversation_id'])
            workspace = conversation.get('workspace') or {}
            if workspace.get('root'):
                if root is None or str(COMPUTER.checked_root(root)) != workspace['root']:
                    raise _Clarification('The correction belongs to another selected workspace. Select its original grounded task.')
                if observed is None: observed = _scan(agent, root, protected_roots=_protected(agent, root))
                if workspace.get('root_identity') != observed.get('root_identity'):
                    raise _Clarification('The selected workspace identity changed. Inspect it in a new conversation before correcting a task.')
    except (FileNotFoundError, _Clarification) as error:
        return {'status': 'clarification_required', 'success': False, 'task_id': task_id, 'clarification': str(error)}
    revoke = re.fullmatch(r'(?:revoke|remove|forget)\s+(?:preference\s*:?\s*)?(PREF\|[A-Za-z0-9]+)', text, re.I)
    if revoke:
        result = remove_preference(agent, revoke[1])
        return {'status': 'revoked', 'success': True, 'task_id': task_id, 'preference': result, 'persistent': True}
    teaching = re.fullmatch(r'teach\s+meaning\s*:\s*(.+?)\s*=>\s*(.+)', text, re.I)
    if teaching:
        return dict(agent.teach_phrase(teaching[1], teaching[2]), task_id=task_id, persistent=True)
    resolution = re.fullmatch(r'resolve\s*:\s*(.+?)\s*=>\s*(.+)', text, re.I)
    if resolution:
        try: winning = json.loads(resolution[2])
        except ValueError: winning = resolution[2]
        return dict(resolve_contradiction(agent, resolution[1], winning, reason='owner task correction'), task_id=task_id)
    remembered = re.fullmatch(r'remember\s+(?:preference\s*:\s*|permanently\s*:\s*)(.+)', text, re.I)
    rule = remembered[1] if remembered else text
    undo_only = bool(re.fullmatch(r'undo\s+(?:(?:that|this|the)\s+)?(?:task|change)|undo', rule, re.I))
    keep = bool(re.fullmatch(r'(?:keep|retain|preserve)\s+(?:the\s+)?originals\s*[.!]?', rule, re.I))
    included = re.fullmatch(r'(?:this\s+time[, ]+)?include\s+("[^"\n]+"|\x27[^\x27\n]+\x27|[^\s,;]+)', rule, re.I)
    supported, unsupported = _preference_support(rule)
    if not (undo_only or keep or included or supported) or unsupported and not (undo_only or keep or included):
        return {'status': 'unsupported_correction', 'success': False, 'supported': False, 'task_id': task_id,
                'correction_text': text, 'unsupported': unsupported or [rule],
                'clarification': 'Use a supported exclusion, a one-turn include, keep originals, undo that task, an explicit remembered preference, typed teaching, or source resolution.'}
    persistent = bool(scope not in (None, 'task') or remembered)
    if persistent and (undo_only or included or keep):
        return {'status': 'unsupported_correction', 'success': False, 'supported': False,
                'clarification': 'This constraint is supported for the current task; it is not an enforced standing preference.'}
    constraints = copy.deepcopy(task.get('constraints') or {})
    override = []
    if keep: constraints['keep_originals'] = True
    if 'exclude' in supported:
        excluded_paths = []
        for excluded, extension in _preference_exclusions(rule):
            if extension and root:
                state = _scan(agent, root, protected_roots=_protected(agent, root))
                excluded_paths.extend(p for p in state['files'] if p.casefold().endswith(extension))
            elif excluded: excluded_paths.append(excluded)
        constraints['exclude'] = list(dict.fromkeys(constraints.get('exclude', []) + excluded_paths))
    if 'preserve_backups' in supported: constraints['preserve_backups'] = True
    if 'rename_allowed' in supported: constraints.update(rename_allowed=False, preserve_python_names=True)
    if included:
        path = included[1].strip('"\x27').replace('\\', '/')
        if root is None or path not in _scan(agent, root, protected_roots=_protected(agent, root))['files']:
            return {'status': 'clarification_required', 'success': False, 'clarification': 'Select the exact currently observed file for this one-turn exception.'}
        constraints['exclude'] = [e for e in constraints.get('exclude', []) if not (path == e or path.startswith(e.rstrip('/') + '/'))]
        override = [path]
    correction_id = 'TASK_ADJUSTMENT|' + hashlib.sha256(canon([task_id, text, scope]).encode()).hexdigest()[:32]
    previous = agent.k.store.get('working', correction_id)
    if previous and previous.get('completed'):
        return dict(copy.deepcopy(previous['receipt']), replayed=True)
    # Validate the replacement request before undoing any completed work.
    if not undo_only:
        _context(agent)['_turn_include'] = override
        try: preview = projectx(agent, task['request'], root_dir=root, mode='plan', constraints=constraints,
                                conversation_id=task.get('conversation_id'))
        finally: _context(agent).pop('_turn_include', None)
        if preview.get('status') not in ('planned',) or preview.get('success') is not True:
            # A destination may be occupied solely by the task being corrected.
            if not task.get('tx_id') or preview.get('status') not in ('blocked', 'clarification_required'):
                return {'status': 'clarification_required', 'success': False, 'task_id': task_id, 'task_result': preview,
                        'clarification': 'The corrected task still needs a supported complete plan.'}
    undo = None
    if task.get('tx_id'):
        undo = undo_computer_action(agent, task['tx_id'], correction=True, reason=text)
        if undo.get('status') != 'undone':
            return dict(undo, success=False, task_id=task_id, correction_text=text,
                        owner_edits_preserved=undo.get('owner_edits_preserved', False),
                        verified_success=undo.get('verified_success', False),
                        explanation='Corrective undo detected intervening owner edits or changed workspace evidence; those bytes were preserved.')
    elif undo_only:
        return {'status': 'unsupported_correction', 'success': False, 'supported': False, 'task_id': task_id,
                'clarification': 'This task has no journaled filesystem change to undo.'}
    preference = None
    if persistent:
        preference_scope = str(root) if scope in (None, 'workspace', 'task') else '*' if scope in ('global', '*') else scope
        preference = set_preference(agent, preference_scope, rule)
    correction = {'task_id': task_id, 'text': text, 'scope': scope or 'task', 'persistent': persistent,
                  'provenance': ['owner_correction:' + task_id], 'constraints': constraints}
    if undo_only:
        receipt = dict(undo, success=True, task_id=task_id, correction=correction, undo=undo)
    else:
        _context(agent)['_turn_include'] = override
        try:
            task_result = projectx(agent, task['request'], root_dir=root, constraints=constraints,
                                   conversation_id=task.get('conversation_id'))
        finally: _context(agent).pop('_turn_include', None)
        receipt = {'status': 'corrected' if task_result.get('success') else 'clarification_required',
                   'success': task_result.get('success') is True, 'task_id': task_id, 'correction': correction,
                   'task_result': task_result, 'undo': undo, 'preference': preference, 'persistent': persistent}
    if receipt.get('success'):
        receipt['verified_success'] = True
        features = _task_features(agent, {'actions': [{'kind': 'inspect'}]})
        episode = agent.k.store.get('episodic', 'TASK_EPISODE|' + task_id)
        if episode: features = dict(episode['intent'].get('self_model_features') or _task_features(agent, episode['intent']), corrected_failure=True)
        if agent.k.config['learning_enabled']:
            agent.sm.record_outcome(features, agent.sm.predict_success(features, 'projectx')['p'],
                agent.sm.control_estimate('projectx')['p'], False, True, correction['provenance'], domain='projectx',
                source='owner_correction', extra={'task_id': task_id, 'tx_id': task.get('tx_id'), 'verified_success': True})
        compact = copy.deepcopy(receipt)
        if compact.get('task_result'):
            compact['task_result'] = {k: compact['task_result'][k] for k in ('status', 'success', 'task_id', 'intent', 'result', 'evidence', 'tx_id') if k in compact['task_result']}
        agent.k.store.write('WORKSPACE', 'working', correction_id, {'completed': True, 'correction': correction, 'receipt': compact}, 'owner_task_adjustment', correction['provenance'])
        if task.get('conversation_id'):
            key, record = _conversation(agent, task['conversation_id']); record['corrections'].append(correction)
            _save_conversation(agent, key, record, persist=False)
        from xaip.cognition.brain_workspace import persist_projectx
        persist_projectx(agent)
    return receipt


def restructure_directory(agent, root_dir, *, repair_python=False, remove_junk=False, deduplicate=False, **options):
    if options.get('mode', 'execute') == 'execute': _context(agent, writable=True)
    options.update(repair_python=repair_python, remove_junk=remove_junk, deduplicate=deduplicate)
    return projectx(agent, 'Repair this project then organize this folder.' if repair_python else 'Organize this folder.', root_dir=root_dir, **options)


def undo_computer_action(agent, tx_id, *, correction=False, reason=''):
    context = _context(agent, writable=True)
    if type(correction) is not bool or not isinstance(reason, str) or len(reason) > 4096: raise ValueError('invalid bounded undo correction')
    if _is_retained_mission(agent, tx_id):
        from xaip.planning.mission_planner import undo_mission
        return undo_mission(agent, tx_id)
    if not tx_id:
        transactions = COMPUTER.list_transactions(journal_root=context['journal_root'], auth_key=context['_auth_key'])
        candidates = [p['tx_id'] for p in transactions if p['status'] in ('files_committed', 'finalized', 'brain_reconciled')]
        if len(candidates) != 1: return {'status': 'clarification_required', 'clarification': 'Select the exact transaction to undo.', 'success': False}
        tx_id = candidates[0]
    original_journal = COMPUTER.read_transaction(tx_id, journal_root=context['journal_root'], auth_key=context['_auth_key'])
    before = _scan(agent, original_journal['root'], protected_roots=_protected(agent))
    result = COMPUTER.undo_action(tx_id, journal_root=context['journal_root'], auth_key=context['_auth_key'], protected_roots=_protected(agent), recovery_limits=context.get('recovery_limits'), recovery_root=context.get('recovery_root'))
    if result['status'] == 'undone':
        result = dict(result, verified_success=result.get('verification', {}).get('passed') is True)
    elif result['status'] == 'conflict':
        try:
            after = _scan(agent, original_journal['root'], protected_roots=_protected(agent))
            preserved = (before['root_identity'] == after['root_identity'] and before['files'] == after['files']
                         and before['directories'] == after['directories'])
        except (OSError, ValueError, PermissionError): preserved = False
        result = dict(result, verified_success=preserved, owner_edits_preserved=preserved)
    if result['status'] == 'undone' or result['status'] == 'conflict' and result.get('verified_success'):
        correction_key = 'TASK_CORRECTION|' + tx_id
        if correction and result['status'] == 'undone' and agent.k.config['learning_enabled'] and agent.k.store.get('working', correction_key) is None:
            original = agent.k.store.get('working', 'TASK_COMMIT|' + tx_id) or {}
            episode = agent.k.store.get('episodic', 'TASK_EPISODE|' + original.get('task_id', ''))
            if episode is not None:
                features = dict(episode['intent'].get('self_model_features') or _task_features(agent, episode['intent']), corrected_failure=True)
                agent.sm.record_outcome(features, agent.sm.predict_success(features, 'projectx')['p'], agent.sm.control_estimate('projectx')['p'], False, True,
                    ['transaction:' + tx_id], domain='projectx', source='owner_correction',
                    extra={'reason': reason, 'task_id': original['task_id'], 'tx_id': tx_id, 'verified_success': result.get('verified_success', False)})
                agent.k.store.write('WORKSPACE', 'working', correction_key, {'task_id': original['task_id'], 'tx_id': tx_id, 'reason': reason}, 'incorrect_task_outcome', ['transaction:' + tx_id])
                for key in agent.k.store.keys('procedural', 'TASK_SEQUENCE|'):
                    sequence = agent.k.store.get('procedural', key)
                    if original['task_id'] in sequence['tasks']:
                        sequence['promoted'] = False
                        agent.k.store.write('LEARNING', 'procedural', key, sequence, 'subplan_owner_correction', [correction_key])
        if correction: result = dict(result, correction_recorded=agent.k.store.get('working', correction_key) is not None)
        agent.k.store.write('WORKSPACE', 'working', 'TASK_UNDO|' + tx_id, result, 'corrected_task_undo' if correction else 'voluntary_task_undo', ['transaction:' + tx_id])
        from xaip.cognition.brain_workspace import persist_projectx
        persist_projectx(agent)
    return result


def resolve_contradiction(agent, subject, winning_value, authority=None, reason=''):
    _context(agent, writable=True)
    from xaip.cognition.knowledge_identity import resolve_contradiction as resolve
    result = resolve(agent, subject, winning_value, authority, reason)
    from xaip.cognition.brain_workspace import persist_projectx
    persist_projectx(agent)
    return result
