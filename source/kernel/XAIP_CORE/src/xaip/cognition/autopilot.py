"""Five-stage local engineering with a complete agent/filesystem transaction."""
from __future__ import annotations

import ast
import copy
from pathlib import Path
import re
import threading

from xaip.directory_perception import containment_from_directory, checked_python_source
from xaip.instructions import capture_agent, restore_agent
from xaip.kernel.kernel import normalize_auth_key, _check_json, canon, sha
from xaip.language.writer import seal_document, document_slug, _text, _provenance
from xaip.python_tools import known_concepts, known_tools, valid_concept_record, resolve_tool, extract_ast_concepts


_WATCH_LOCK = threading.Lock()
_WATCH_LIMITS = {'max_files': 256, 'max_bytes': 4 * 1024 * 1024,
                 'max_recovery_bytes': 16 * 1024 * 1024}


def _supervisor_read(root, key):
    import hashlib, hmac, json
    from xaip.cli import _checked_path
    path = _checked_path(root / '.companion-supervisor.json', must_exist=False)
    if not path.exists():
        return {'schema': 'projectx-supervisor-v1', 'status': 'stopped', 'pid': None,
                'revision': 0, 'queue': [], 'seen': [], 'metadata': {}, 'decisions': [],
                'last_result': {}, 'last_scan': 0, 'ready': False, 'targets': {}, 'pause_requested': False}
    if path.stat().st_size > 65536: raise ValueError('supervisor state exceeds 64KiB')
    envelope = json.loads(path.read_text(encoding='utf-8'))
    state = envelope.get('payload')
    expected = hmac.new(key, canon(state).encode(), hashlib.sha256).hexdigest()
    if (not isinstance(state, dict) or state.get('schema') != 'projectx-supervisor-v1'
            or not hmac.compare_digest(expected, envelope.get('hmac_sha256', ''))):
        raise PermissionError('supervisor state authentication changed')
    if len(state.get('queue', [])) > 32 or len(state.get('seen', [])) > 64:
        raise ValueError('supervisor queue bounds changed')
    return state


def _supervisor_write(root, key, state):
    import hashlib, hmac
    from xaip.cognition.brain_workspace import check_brain_capacity
    from xaip.python_tools import atomic_bytes
    state['revision'] += 1
    encoded = canon({'payload': state, 'hmac_sha256': hmac.new(
        key, canon(state).encode(), hashlib.sha256).hexdigest()}).encode()
    if len(encoded) > 65536: raise ValueError('supervisor state exceeds 64KiB')
    check_brain_capacity(root, {'.companion-supervisor.json': encoded}, temporary_files=1)
    atomic_bytes(root / '.companion-supervisor.json', encoded)


def companion_supervisor(agent, action, **options):
    """Authenticated resident lifecycle; personal goals never grant task authority."""
    import os
    from xaip import computer_tools
    if action not in ('start', 'status', 'pause', 'resume', 'stop', 'step'):
        raise ValueError('companion action must be start, status, pause, resume, stop or step')
    unknown = set(options) - {'brain_dir', 'resident', 'event_id'}
    if unknown: raise ValueError('unknown supervisor option: ' + ', '.join(sorted(unknown)))
    context, root = _watch_context(agent, writable=action != 'status')
    if 'brain_dir' in options and Path(options['brain_dir']).resolve() != root:
        raise ValueError('supervisor brain binding changed')
    if 'resident' in options and type(options['resident']) is not bool:
        raise ValueError('resident must be Boolean')
    if action == 'status':
        state = _supervisor_read(root, context['_auth_key'])
        alive = bool(state['pid'] and computer_tools.process_alive(state['pid']))
        return dict(state, success=True, running=alive,
                    recovery_required=state['status'] in ('running', 'paused') and not alive,
                    poll_seconds=5, reconcile_seconds=60, queue_limit=32, standing_goal_limit=8)
    with computer_tools.brain_writer_lock(root):
        state = _supervisor_read(root, context['_auth_key'])
        alive = bool(state['pid'] and computer_tools.process_alive(state['pid']))
        if action == 'start':
            if alive and state['status'] in ('running', 'paused'):
                return dict(state, success=True, running=True)
            state['status'] = 'paused' if state['status'] == 'paused' or state.get('pause_requested', False) else 'running'
            state['pid'] = None; state['ready'] = False
            state['targets'] = {g['name']: str(_goal_target(agent, g)) for g in agent.list_standing_goals() if g['enabled']}
            _supervisor_write(root, context['_auth_key'], state)
            if options.get('resident', True):
                spawned = computer_tools.spawn_companion_process(root)
                state['pid'] = spawned['pid']
            _supervisor_write(root, context['_auth_key'], state)
        elif action in ('pause', 'resume', 'stop'):
            if action in ('pause', 'resume'):
                state['pause_requested'] = action == 'pause'
            elif state['status'] == 'paused':
                state['pause_requested'] = True
            state['status'] = {'pause': 'paused', 'resume': 'running', 'stop': 'stopped'}[action]
            _supervisor_write(root, context['_auth_key'], state)
        elif action == 'step':
            from xaip.cognition.brain_workspace import validate_brain_writer
            validate_brain_writer(agent)
            if state['status'] != 'running':
                return dict(state, success=True, paused=True, executed=False)
            event = options.get('event_id', 'manual')
            if not isinstance(event, str) or not 1 <= len(event) <= 128:
                raise ValueError('event_id must be bounded text')
            if event in state['seen']: return dict(state, success=True, duplicate=True, executed=False)
            if len(state['queue']) >= 32: raise ValueError('supervisor event queue is full')
            state['queue'].append({'id': event})
            _supervisor_write(root, context['_auth_key'], state)
            result = run_watch_cycle(agent, root)
            state['queue'] = [e for e in state['queue'] if e['id'] != event]
            state['seen'] = (state['seen'] + [event])[-64:]; state['last_result'] = result
            _supervisor_write(root, context['_auth_key'], state)
            return dict(state, success=result.get('success', True), executed=True)
    if action == 'start' and state['pid']:
        import time
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            ready = _supervisor_read(root, context['_auth_key'])
            if ready.get('ready'): return dict(ready, success=True, running=True)
            if not computer_tools.process_alive(state['pid']): break
            time.sleep(0.05)
        return dict(state, success=False, running=False, message='Resident startup did not become ready')
    return dict(state, success=True, running=bool(state['pid']))


def run_companion_process(brain_dir):
    """Run the cached resident through the established lifecycle entry point."""
    from xaip.cognition.companion import run_companion_process as resident
    return resident(brain_dir)


def _watch_context(agent, *, writable=False):
    from xaip.cognition.brain_workspace import _root, _key
    import hmac
    context = getattr(agent, '_projectx_context', None)
    if not context or writable and context['read_only']:
        raise PermissionError('standing goals require an authenticated writable brain' if writable
                              else 'standing goals require an authenticated brain')
    agent.k.store.verify_integrity()
    root = _root(context['brain_root'])
    if not hmac.compare_digest(_key(root), context['_auth_key']):
        raise PermissionError('bound brain authentication changed')
    return context, root


def _goal_fields(name, instruction, target_subdir, enabled):
    if not isinstance(name, str) or re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]{0,63}', name) is None:
        raise ValueError('goal name must be 1..64 letters, digits, underscores or hyphens')
    if not isinstance(instruction, str) or not instruction.strip() or len(instruction) > 4096:
        raise ValueError('goal instruction must be non-empty text up to 4096 characters')
    if type(enabled) is not bool: raise ValueError('enabled must be Boolean')
    if (not isinstance(target_subdir, str) or '\\' in target_subdir
            or not target_subdir.startswith('inbox/') or len(target_subdir) > 1024
            or any(not p or p in ('.', '..') or p.startswith('.') for p in target_subdir.split('/'))):
        raise ValueError('goal target must be a strict relative inbox folder')


def _goal_target(agent, goal):
    from xaip import computer_tools as computer
    _, root = _watch_context(agent)
    _goal_fields(goal['name'], goal['instruction'], goal['target_subdir'], goal['enabled'])
    target = computer.checked_root(computer.contained_path(root, goal['target_subdir']))
    if not target.is_relative_to(root / 'inbox'):
        raise PermissionError('standing goal target escapes the selected inbox')
    return target


def list_standing_goals(agent):
    """Read authenticated inert goal records without changing their cursors."""
    _watch_context(agent)
    keys = agent.k.store.keys('working', 'STANDING_GOAL|')
    if len(keys) > 8: raise ValueError('standing goal bound exceeded')
    goals = []
    for key in keys:
        goal = copy.deepcopy(agent.k.store.get('working', key))
        if (not isinstance(goal, dict) or set(goal) != {'schema', 'name', 'instruction', 'target_subdir', 'enabled'}
                or goal['schema'] != 'projectx-standing-goal-v1' or key != 'STANDING_GOAL|' + goal['name']):
            raise ValueError('invalid authenticated standing goal')
        _goal_fields(goal['name'], goal['instruction'], goal['target_subdir'], goal['enabled'])
        goals.append(goal)
    return goals


def _watch_write(agent, key, value, reason, evidence):
    if agent.k.store.get('working', key) != value:
        agent.k.store.write('WORKSPACE', 'working', key, value, reason, evidence)


def add_standing_goal(agent, name, instruction, *, target_subdir, enabled=True):
    """Register an owner-selected folder rule in the signed brain checkpoint."""
    from xaip.cognition.brain_workspace import persist_projectx
    _watch_context(agent, writable=True)
    _goal_fields(name, instruction, target_subdir, enabled)
    goal = {'schema': 'projectx-standing-goal-v1', 'name': name, 'instruction': instruction.strip(),
            'target_subdir': target_subdir, 'enabled': enabled}
    _goal_target(agent, goal)
    goals = list_standing_goals(agent)
    if len(goals) >= 8 and not any(g['name'] == name for g in goals):
        raise ValueError('at most 8 standing goals are supported')
    with _WATCH_LOCK:
        before = agent.k.state_hash()
        _watch_write(agent, 'STANDING_GOAL|' + name, goal, 'owner_standing_goal', ['inbox:' + target_subdir])
        if agent.k.state_hash() != before: persist_projectx(agent)
    return copy.deepcopy(goal)


def _watch_snapshot(agent, target):
    from xaip.cognition.projectx_runtime import _scan, _protected
    state = _scan(agent, target, limits=_WATCH_LIMITS, protected_roots=_protected(agent, target))
    files = {p: m['sha256'] for p, m in state['files'].items()}
    return {'files': files, 'fingerprint': sha(canon(files)), 'root_identity': state['root_identity']}


def _watch_card(agent, goal, snapshot, status, message):
    card = {'schema': 'projectx-standing-goal-card-v1', 'name': goal['name'], 'status': status,
            'message': message, 'fingerprint': snapshot.get('fingerprint'),
            'target_subdir': goal['target_subdir']}
    _watch_write(agent, 'WATCH_CARD|' + goal['name'], card, 'standing_goal_needs_owner',
                 ['standing_goal:' + goal['name']])
    return card


def _watch_complete(agent, goal, pending, after, result):
    from xaip.cognition.brain_workspace import persist_projectx
    receipt = {'schema': 'projectx-watch-receipt-v1', 'name': goal['name'], 'success': True,
               'status': 'completed', 'target_subdir': goal['target_subdir'],
               'original_fingerprint': pending['before']['fingerprint'],
               'resulting_fingerprint': after['fingerprint'], 'original_files': pending['before']['files'],
               'resulting_files': after['files'], 'tx_id': result['tx_id'],
               'counterfactual': copy.deepcopy(result.get('counterfactual') or pending['counterfactual']),
               'prediction_discrepancy': result.get('prediction_discrepancy'),
               'verification': copy.deepcopy(result.get('verification', {}))}
    evidence = ['standing_goal:' + goal['name'], 'input_sha256:' + pending['before']['fingerprint']]
    if result['tx_id']: evidence.append('transaction:' + result['tx_id'])
    key = 'WATCH_RECEIPT|' + goal['name'] + '|' + pending['id']
    _watch_write(agent, key, receipt, 'standing_goal_verified', evidence)
    _watch_write(agent, 'WATCH_CURSOR|' + goal['name'], dict(after, receipt_key=key), 'standing_goal_cursor', evidence)
    _watch_write(agent, 'WATCH_PENDING|' + goal['name'], dict(pending, status='completed', tx_id=result['tx_id']),
                 'standing_goal_finished', evidence)
    _watch_write(agent, 'WATCH_CARD|' + goal['name'], {}, 'standing_goal_resolved', evidence)
    persist_projectx(agent)
    return receipt


def _watch_recover(agent, goal, pending, current):
    """Resolve a persisted intent only from a unique authenticated task journal."""
    from xaip import computer_tools as computer
    from xaip.cognition.projectx_runtime import _scan, _protected, prediction_verification
    context, _ = _watch_context(agent, writable=True)
    candidates = [agent.k.store.get('working', k) for k in agent.k.store.keys('working', 'TASK_INTENT|')
                  if k not in pending['prior_tasks']]
    candidates = [c for c in candidates if c.get('status') == 'completed'
                  and c.get('intent', {}).get('request') == goal['instruction']]
    no_effect = [c for c in candidates if c.get('no_effect') is True and c.get('tx_id') is None
                 and c.get('counterfactual') == pending['counterfactual']
                 and c.get('resources', {}).get('structural_match') is True
                 and c.get('resources', {}).get('prediction_discrepancy') == 0]
    if len(no_effect) == 1 and current == pending['before']:
        observed = _scan(agent, pending['root'], limits=_WATCH_LIMITS,
                         protected_roots=_protected(agent, pending['root']))
        verification = prediction_verification(pending['counterfactual'], observed)
        if verification['structural_match']:
            return _watch_complete(agent, goal, pending, current, {'tx_id': None,
                'prediction_discrepancy': 0, 'verification': dict(verification, recovered=True)})
    candidates = [c for c in candidates if c.get('tx_id')]
    matches = []
    for request in candidates:
        journal = computer.read_transaction(request['tx_id'], journal_root=context['journal_root'], auth_key=context['_auth_key'])
        original = {p: m['sha256'] for p, m in journal.get('before', {}).get('files', {}).items()}
        if journal.get('root') == pending['root'] and original == pending['before']['files']:
            matches.append((request, journal))
    if len(matches) != 1: return None
    request, journal = matches[0]
    expected = {p: m['sha256'] for p, m in journal.get('expected_files', {}).items()}
    if (journal.get('status') not in ('finalized', 'brain_reconciled', 'files_committed')
            or journal.get('root') != pending['root'] or journal.get('root_identity') != current['root_identity']
            or expected != current['files']): return None
    observed = _scan(agent, pending['root'], limits=_WATCH_LIMITS,
                     protected_roots=_protected(agent, pending['root']))
    verification = prediction_verification(pending['counterfactual'], observed)
    match = verification['structural_match']
    return _watch_complete(agent, goal, pending, current, {'tx_id': request['tx_id'],
        'prediction_discrepancy': verification['prediction_discrepancy'],
        'verification': dict(verification, recovered=True)}) if match else None


def run_watch_cycle(agent, brain_dir):
    """Perform one bounded owner-authenticated watch pass; never start a daemon."""
    from xaip import computer_tools as computer
    from xaip.cognition.brain_workspace import open_projectx_brain, persist_projectx
    context, root = _watch_context(agent, writable=True)
    if computer.checked_root(brain_dir) != root: raise PermissionError('watch must use its bound brain')
    if computer.companion_file_stamp(root, '.companion-supervisor.json') is not None:
        supervisor = _supervisor_read(root, context['_auth_key'])
        if supervisor['status'] in ('paused', 'stopped'):
            return {'status': supervisor['status'], 'success': True, 'executed': False,
                    'receipts': [], 'cards': [], 'statuses': [], 'evidence': []}
    if not _WATCH_LOCK.acquire(blocking=False): raise RuntimeError('a standing goal writer is already active')
    try:
        open_projectx_brain(root, auth_key=context['_auth_key'], agent=agent)
        goals = list_standing_goals(agent); receipts = []; cards = []; statuses = []
        initial = agent.k.state_hash()
        active = [g for g in goals if g['enabled']]
        overlaps = {g['name'] for g in active for other in active if g != other and
                    (g['target_subdir'] == other['target_subdir'] or
                     g['target_subdir'].startswith(other['target_subdir'] + '/') or
                     other['target_subdir'].startswith(g['target_subdir'] + '/'))}
        for goal in goals:
            name = goal['name']
            if not goal['enabled']:
                statuses.append({'name': name, 'status': 'disabled'}); continue
            try:
                target = _goal_target(agent, goal); current = _watch_snapshot(agent, target)
                cursor = agent.k.store.get('working', 'WATCH_CURSOR|' + name) or {}
                pending = agent.k.store.get('working', 'WATCH_PENDING|' + name) or {}
                if pending.get('status') == 'prepared':
                    recovered = _watch_recover(agent, goal, pending, current)
                    if recovered:
                        receipts.append(recovered); statuses.append({'name': name, 'status': 'completed'}); continue
                    card = _watch_card(agent, goal, current, 'clarification_required',
                                       'A previous attempt needs owner review before another change.')
                elif current['fingerprint'] == cursor.get('fingerprint'):
                    statuses.append({'name': name, 'status': 'noop'}); continue
                elif cursor.get('receipt_key') and agent.k.store.get('working', cursor['receipt_key']):
                    previous = agent.k.store.get('working', cursor['receipt_key'])
                    if (previous.get('tx_id') and agent.k.store.get('working', 'TASK_UNDO|' + previous['tx_id'])
                            and current['files'] == previous['original_files']):
                        statuses.append({'name': name, 'status': 'noop', 'reason': 'owner_undo_preserved'}); continue
                    card = None
                else: card = None
                if pending.get('status') != 'prepared':
                    prior_files = cursor.get('files', {})
                    fresh = [p for p in set(current['files']) | set(prior_files)
                             if current['files'].get(p) != prior_files.get(p)]
                    if not fresh and cursor:
                        statuses.append({'name': name, 'status': 'noop'}); continue
                    if name in overlaps:
                        card = _watch_card(agent, goal, current, 'contested', 'Enabled goals select overlapping folders. Choose one goal.')
                    else:
                        preview = agent.simulate_plan(goal['instruction'], root_dir=target, limits=_WATCH_LIMITS)
                        if preview.get('safe') is not True:
                            card = _watch_card(agent, goal, current, 'clarification_required',
                                'The dry-run preview could not verify this goal safely. Review its instruction.')
                        else:
                            pending = {'status': 'prepared', 'id': sha(canon([goal, current])), 'root': str(target),
                                       'before': current, 'counterfactual': preview,
                                       'prior_tasks': agent.k.store.keys('working', 'TASK_INTENT|')}
                            _watch_write(agent, 'WATCH_PENDING|' + name, pending, 'standing_goal_prepared', ['standing_goal:' + name])
                            persist_projectx(agent)
                            if _watch_snapshot(agent, target) != current:
                                raise RuntimeError('selected input changed after its dry-run preview')
                            result = agent.projectx(goal['instruction'], root_dir=target, limits=_WATCH_LIMITS)
                            after = _watch_snapshot(agent, target)
                            if result.get('success') is True and not result.get('tx_id') and after == current:
                                from xaip.cognition.projectx_runtime import _scan, _protected, prediction_verification
                                observed = _scan(agent, target, limits=_WATCH_LIMITS, protected_roots=_protected(agent, target))
                                verification = prediction_verification(preview, observed)
                                if verification['structural_match']:
                                    receipt = _watch_complete(agent, goal, pending, after,
                                        dict(result, tx_id=None, counterfactual=preview,
                                             prediction_discrepancy=verification['prediction_discrepancy'], verification=verification))
                                    receipts.append(receipt); statuses.append({'name': name, 'status': 'completed'}); continue
                            if (result.get('success') is True and result.get('tx_id')
                                    and result.get('counterfactual', {}).get('safe') is True
                                    and result.get('verification', {}).get('structural_match') is True
                                    and result.get('prediction_discrepancy') == 0):
                                bound, _ = _watch_context(agent, writable=True)
                                journal = computer.read_transaction(result['tx_id'], journal_root=bound['journal_root'], auth_key=bound['_auth_key'])
                                original = {p: m['sha256'] for p, m in journal['before']['files'].items()}
                                if original != current['files'] or journal['root_identity'] != current['root_identity']:
                                    raise RuntimeError('task committed against a changed input; review the receipt')
                                receipt = _watch_complete(agent, goal, pending, after, result)
                                receipts.append(receipt); statuses.append({'name': name, 'status': 'completed'}); continue
                            card = _watch_card(agent, goal, after, 'clarification_required',
                                               'The attempted goal lacks a verified matching result. Review before retrying.')
                cards.append(card); statuses.append({'name': name, 'status': card['status']})
            except (ValueError, PermissionError, OSError, RuntimeError) as error:
                card = _watch_card(agent, goal, {}, 'clarification_required', 'The selected folder or bounded task needs owner review: ' + str(error))
                cards.append(card); statuses.append({'name': name, 'status': card['status']})
        if agent.k.state_hash() != initial: persist_projectx(agent)
        status = 'contested' if any(c['status'] == 'contested' for c in cards) else 'clarification_required' if cards else 'completed' if receipts else 'noop'
        return {'schema': 'projectx-watch-cycle-v1', 'status': status, 'success': not cards,
                'processed': len(receipts), 'receipts': receipts, 'cards': cards, 'goals': statuses}
    finally: _WATCH_LOCK.release()


def valid_autopilot_receipt(receipt):
    """Validate the typed, finite direct WORKSPACE receipt without execution."""
    fields = {'project', 'success', 'concepts_mined', 'tools_invented', 'repair',
              'consolidation', 'report_path', 'report_sha256', 'tick', 'evidence'}
    try:
        if isinstance(receipt, dict) and 'relational_analysis' in receipt:
            from xaip.cognition.relational_analysis import valid_analysis_result
            results = receipt['relational_analysis']
            if not isinstance(results, list) or len(results) > 8 or any(not valid_analysis_result(r) for r in results):
                return False
            receipt = {key: value for key, value in receipt.items() if key != 'relational_analysis'}
        if isinstance(receipt, dict) and 'workflow_evidence' in receipt:
            from xaip.cognition.workflow_learning import valid_evidence
            if not valid_evidence(receipt['workflow_evidence']):
                return False
            receipt = {key: value for key, value in receipt.items() if key != 'workflow_evidence'}
        if not isinstance(receipt, dict) or set(receipt) != fields:
            return False
        if not isinstance(receipt['project'], str) or re.fullmatch(r'[a-zA-Z0-9_-]+', receipt['project']) is None:
            return False
        if type(receipt['success']) is not bool or type(receipt['tick']) is not int or receipt['tick'] < 0:
            return False
        if not isinstance(receipt['repair'], dict) or receipt['repair'].get('success') is not receipt['success']:
            return False
        if not isinstance(receipt['consolidation'], dict):
            return False
        for field, pattern in [('concepts_mined', r'CONCEPT\|[0-9a-f]{16}'),
                               ('tools_invented', r'TOOL\|[a-zA-Z][a-zA-Z0-9_]*'), ('evidence', None)]:
            values = receipt[field]
            if (not isinstance(values, list) or len(values) > 4096
                    or any(not isinstance(value, str) or not value for value in values)
                    or values != sorted(set(values))
                    or pattern is not None and any(re.fullmatch(pattern, value) is None for value in values)):
                return False
        path, digest = receipt['report_path'], receipt['report_sha256']
        if path is None:
            if digest is not None:
                return False
        elif (not isinstance(path, str) or Path(path).is_absolute() or '\\' in path
              or '..' in path.split('/') or Path(path).suffix.lower() != '.md'
              or not isinstance(digest, str) or re.fullmatch(r'[0-9a-f]{64}', digest) is None):
            return False
        _check_json(receipt)
        return True
    except (ValueError, TypeError, RecursionError):
        return False


def valid_autopilot_references(agent, receipt):
    """Require live concept/tool and task/document evidence for status responses."""
    if not valid_autopilot_receipt(receipt) or not receipt['success']:
        return False
    if 'workflow_evidence' in receipt:
        from xaip.cognition.workflow_learning import valid_references
        if not valid_references(agent, receipt['workflow_evidence']):
            return False
    if 'relational_analysis' in receipt:
        from xaip.cognition.relational_analysis import valid_analysis_receipts
        if not valid_analysis_receipts(agent, receipt['relational_analysis']):
            return False
    task = agent.k.store.get('working', 'TASK|' + receipt['project'].lower())
    if (not isinstance(task, dict) or not task.get('success')
            or any(receipt['repair'].get(key) != value for key, value in task.items())):
        return False
    if any(not valid_concept_record(agent.k.store.get('semantic', key)) for key in receipt['concepts_mined']):
        return False
    if any(resolve_tool(agent, key[5:]) is None for key in receipt['tools_invented']):
        return False
    from xaip.language.interface import _valid_consolidation_receipt, _valid_consolidation_references
    consolidation = {key: value for key, value in receipt['consolidation'].items() if key != 'state_hash'}
    latest = agent.k.store.get('working', 'CONSOLIDATION|latest')
    if (not _valid_consolidation_receipt(consolidation)
            or not _valid_consolidation_references(agent, consolidation)
            or agent.k.config['learning_enabled'] and latest != consolidation):
        return False
    expected = receipt['concepts_mined'] + receipt['tools_invented'] + ['working/TASK|' + receipt['project'].lower()]
    if agent.k.config['learning_enabled']:
        expected.append('working/CONSOLIDATION|latest')
    if receipt['report_path'] is not None:
        doc = agent.k.store.get('working', 'DOC|' + document_slug('Autopilot ' + receipt['project']))
        if (not isinstance(doc, dict) or doc.get('sha256') != receipt['report_sha256']
                or doc.get('output_path') != receipt['report_path']):
            return False
        expected.append('working/DOC|' + document_slug('Autopilot ' + receipt['project']))
    if receipt['evidence'] != sorted(set(expected)):
        return False
    return True


def _report(agent, zone, receipt, changed):
    """Seal only recorded outcomes, validated memory and checked changed paths."""
    project = receipt['project']
    evidence = receipt['evidence']
    lines = ['# Autopilot ' + _text(project), '', '## Project Repair', '',
             'Repair succeeded: ' + str(receipt['success']).lower() + '.',
             'Task: ' + _text(receipt['repair']['task']) + '.',
             'Physical repair steps: ' + str(receipt['repair']['steps']) + '.', _provenance(evidence), '',
             '## Concepts Mined', '']
    lines.extend('- ' + _text(key) for key in receipt['concepts_mined'])
    if not receipt['concepts_mined']:
        lines.append('No new concepts were mined.')
    lines.extend([_provenance(evidence), '', '## Tools Invented', ''])
    lines.extend('- ' + _text(key) for key in receipt['tools_invented'])
    if not receipt['tools_invented']:
        lines.append('No new tools were invented.')
    lines.extend([_provenance(evidence), '', '## Files Modified', ''])
    lines.extend('- ' + _text(name) for name in changed)
    if not changed:
        lines.append('All checked project files already satisfied their contracts.')
    workflow = agent.workflow_evidence()
    lines.extend([_provenance(evidence), '', '## Workflow Evidence', '',
                  'Epistemic status: ' + _text(workflow.get('epistemic_status')), 
                  'Contested claims: ' + _text(str(workflow.get('contested', []))),
                  'Postconditions: ' + _text(str(workflow.get('postconditions', []))),
                  'Relational results: ' + _text(str([m['content']['rows'] for m in workflow['matches'] if m['kind'] == 'RELATION'])),
                  'Extracted preconditions: ' + _text(str(workflow.get('preconditions', []))),
                  _provenance(workflow['evidence']), '', '## Memory Consolidation', '',
                  _text(str({key: value for key, value in receipt['consolidation'].items() if key != 'state_hash'})),
                  _provenance(evidence), ''])
    result = seal_document('\n'.join(lines))
    zone._write(receipt['report_path'], result['content'].encode('utf-8'))
    doc = {'title': 'Autopilot ' + project, 'doc_type': 'executive_report', 'sha256': result['sha256'],
           'evidence': list(evidence), 'output_path': receipt['report_path']}
    key = 'DOC|' + document_slug(doc['title'])
    agent.k.store.write('WORKSPACE', 'working', key, doc, 'autopilot_report_composed', evidence)
    receipt['report_sha256'] = result['sha256']
    receipt['evidence'] = sorted(set(evidence + ['working/' + key]))


def run_autopilot(agent, root_dir, project_name, goals=None, max_exercises=4, step_limit=25,
                  report_path='AUTOPILOT_REPORT.md', auth_key=None, rollback_on_failure=True, max_candidates=None,
                  oracle_fn=None, table_analysis=None):
    """Mine, practice, repair, consolidate and report entirely on local hardware."""
    from xaip.directory_perception import validate_directory_max_candidates
    validate_directory_max_candidates(max_candidates)
    agent._validate_task_invocation(project_name, 'adaptive', step_limit, True, 1, True, rollback_on_failure)
    agent.k.store.verify_integrity()
    normalize_auth_key(auth_key)
    if type(max_exercises) is not int:
        raise TypeError('max_exercises must be int')
    if not 0 <= max_exercises <= 16:
        raise ValueError('max_exercises must be between 0 and 16')
    zone = containment_from_directory(root_dir, goals=goals, auth_key=auth_key, agent=agent,
                                      max_candidates=max_candidates)
    from xaip.cognition.relational_analysis import workflow_requests, run_workflow_analysis
    analyses = workflow_requests(table_analysis, zone.root)
    if report_path is not None:
        if not isinstance(report_path, str) or Path(report_path).suffix.lower() != '.md':
            raise ValueError('report_path must be a relative Markdown path')
        report_path = zone._path(report_path).relative_to(zone.root).as_posix()
        destination = zone._path(report_path)
        if destination.exists() and not destination.is_file():
            raise PermissionError('report destination must be a regular file')
    agent._enforce_zone_epoch(zone, auth_key)
    state = capture_agent(agent)
    metadata = copy.deepcopy(zone.__dict__)
    initial = zone.snapshot_zone(auth_key=auth_key)
    before_concepts = {record['id'] for record in known_concepts(agent)}
    before_tools = {record['id'] for record in known_tools(agent)}
    receipt = {'project': project_name, 'success': False, 'concepts_mined': [], 'tools_invented': [],
               'repair': {'success': False}, 'consolidation': {}, 'report_path': None,
               'report_sha256': None, 'tick': agent.k.clock, 'evidence': []}

    def restore():
        zone.__dict__.clear()
        zone.__dict__.update(copy.deepcopy(metadata))
        try:
            zone.restore_zone(initial, auth_key=auth_key)
        finally:
            restore_agent(agent, state)

    try:
        from xaip.cognition.workflow_learning import observe_workspace
        observe_workspace(agent, zone, project_name)
        receipt['concepts_mined'] = sorted({record['id'] for record in known_concepts(agent)} - before_concepts)
        if max_exercises > 0 and known_concepts(agent):
            agent.self_train(max_exercises=max_exercises)
        receipt['tools_invented'] = sorted({record['id'] for record in known_tools(agent)} - before_tools)
        receipt['repair'] = agent.auto_repair_directory(root_dir, project_name, goals=goals,
            step_limit=step_limit, rollback_on_failure=True, auth_key=auth_key,
            **({} if max_candidates is None else {"max_candidates": max_candidates}),
            **({} if oracle_fn is None else {'oracle_fn': oracle_fn}))
        receipt['success'] = bool(receipt['repair']['success'])
        if not receipt['success']:
            pending = receipt['repair'].get('pending_inquiry')
            if rollback_on_failure:
                restore()
            if pending is not None:
                agent.k.store.write('WORKSPACE', 'working', 'PENDING_INQUIRY', pending,
                                    'inquiry_pending', ['synthesis:' + pending['tool_name']])
                receipt.update(status='ambiguous', pending_inquiry=pending)
            return copy.deepcopy(dict(receipt, state_hash=agent.k.state_hash()))
        receipt['concepts_mined'] = sorted({record['id'] for record in known_concepts(agent)} - before_concepts)
        if analyses:
            receipt['relational_analysis'] = run_workflow_analysis(agent, analyses)
        receipt['consolidation'] = agent.consolidate()
        receipt['evidence'] = sorted(set(receipt['concepts_mined'] + receipt['tools_invented']
                                   + ['working/TASK|' + project_name.lower()]))
        if agent.k.config['learning_enabled']:
            receipt['evidence'].append('working/CONSOLIDATION|latest')
            receipt['evidence'].sort()
        if report_path is not None:
            receipt['report_path'] = report_path
            after = zone.snapshot_zone(auth_key=auth_key)
            diff = zone.diff_snapshots(initial, after)
            _report(agent, zone, receipt, sorted(set(diff['added'] + diff['removed'] + diff['modified'])))
        receipt['workflow_evidence'] = agent.workflow_evidence()
        receipt['tick'] = agent.k.clock
        if not valid_autopilot_receipt(receipt):
            raise RuntimeError('invalid autopilot receipt')
        agent.k.store.write('WORKSPACE', 'working', 'AUTOPILOT|' + project_name,
                            receipt, 'autopilot_completed', receipt['evidence'])
        return copy.deepcopy(dict(receipt, state_hash=agent.k.state_hash()))
    except BaseException:
        if rollback_on_failure:
            restore()
        raise


def _batch_hash(value):
    return isinstance(value, str) and re.fullmatch(r'[a-f0-9]{64}', value) is not None


def _batch_strings(values, pattern=None, *, nonempty=False):
    return (isinstance(values, list) and (bool(values) or not nonempty) and len(values) <= 65536
            and all(isinstance(value, str) and value
                    and (pattern is None or re.fullmatch(pattern, value) is not None) for value in values)
            and values == sorted(set(values)))


def _batch_root(value):
    """Validate the canonical historical path spelling without reopening it."""
    if not isinstance(value, str) or not value:
        return False
    path = Path(value)
    if not path.is_absolute() or str(path) != value or not path.name:
        return False
    protected = {'xaip_core', 'project_x', 'archive'}
    devices = {'con', 'prn', 'aux', 'nul', 'conin$', 'conout$'}
    devices.update(prefix + number for prefix in ('com', 'lpt') for number in '123456789¹²³')
    return all(part not in ('.', '..') and part.rstrip(' .') == part
               and part.casefold() not in protected and part.split('.')[0].casefold() not in devices
               and not any(ord(char) < 32 or char in '<>:"|?*' for char in part)
               for part in path.parts[1:])


def _batch_consolidation(value):
    from xaip.language.interface import _valid_consolidation_receipt
    if not isinstance(value, dict) or not _batch_hash(value.get('state_hash')):
        return False
    direct = {key: item for key, item in value.items() if key != 'state_hash'}
    if not _valid_consolidation_receipt(direct):
        return False
    return (all(re.fullmatch(r'TOOL\|[a-zA-Z][a-zA-Z0-9_]*', key) for key in direct['active_tools'])
            and all(re.fullmatch(r'R_SKILL\|[a-f0-9]+(?:\|v[0-9]+)?', key)
                    for key in direct['active_rskills'] + direct['compiled_macro_schemas'])
            and all(key.startswith('S|') for key in direct['invalidated_skills']))


def _batch_distillation(value, project, root):
    from xaip.cognition.diagnosis import _diagnosis_path, _target_name
    from xaip.python_tools import validate_function_tests
    fields = {'schema', 'task', 'root', 'concept_ids', 'concept_ids_used', 'tool_ids_used',
              'functions', 'evidence', 'state_hash'}
    if (not isinstance(value, dict) or set(value) != fields
            or value['schema'] != 'xaip-workspace-distillation-v1'
            or value['task'] != project.lower() or value['root'] != root
            or not _batch_hash(value['state_hash'])
            or not _batch_strings(value['concept_ids'], r'CONCEPT\|[a-f0-9]{16}', nonempty=True)
            or not _batch_strings(value['concept_ids_used'], r'CONCEPT\|[a-f0-9]{16}')
            or not _batch_strings(value['tool_ids_used'], r'TOOL\|[a-zA-Z][a-zA-Z0-9_]*')
            or not _batch_strings(value['evidence'], nonempty=True)
            or not isinstance(value['functions'], list) or not 1 <= len(value['functions']) <= 4096):
        return False
    identities = set()
    for proof in value['functions']:
        if (not isinstance(proof, dict) or set(proof) != {'path', 'function', 'tests', 'source_sha256', 'concept_ids'}
                or not _diagnosis_path(proof['path']) or not proof['path'].lower().endswith('.py')
                or not _target_name(proof['function']) or not _batch_hash(proof['source_sha256'])
                or not _batch_strings(proof['concept_ids'], r'CONCEPT\|[a-f0-9]{16}', nonempty=True)):
            return False
        identity = (proof['path'], proof['function'])
        if identity in identities:
            return False
        identities.add(identity)
        validate_function_tests(proof['tests'])
    return value['concept_ids'] == sorted({key for proof in value['functions'] for key in proof['concept_ids']})


def _batch_consolidation_snapshot(report):
    body = {'schema': 'xaip-batch-consolidation-v1', 'project': report['project'], 'root': report['root'],
            'autopilot': copy.deepcopy(report['autopilot']['consolidation']),
            'consolidation': copy.deepcopy(report['consolidation'])}
    return dict(body, sha256=sha(canon(body)))


def batch_valid_receipt(receipt):
    """Validate a complete campaign receipt as bounded inert JSON."""
    fields = {'campaign', 'success', 'projects_completed', 'project_reports',
              'transferred_concepts_used', 'tick', 'evidence'}
    report_fields = {'project', 'root', 'autopilot', 'distillation', 'consolidation',
                     'transferred_concepts_used'}
    try:
        if not isinstance(receipt, dict) or set(receipt) != fields:
            return False
        campaign = receipt['campaign']
        if (not isinstance(campaign, str) or re.fullmatch(r'[a-zA-Z0-9_-]+', campaign) is None
                or campaign.casefold() == 'latest'):
            return False
        reports = receipt['project_reports']
        if (receipt['success'] is not True or type(receipt['projects_completed']) is not int
                or not isinstance(reports, list) or not 1 <= len(reports) <= 8
                or receipt['projects_completed'] != len(reports)
                or type(receipt['tick']) is not int or not 0 <= receipt['tick'] <= 2**63 - 1):
            return False
        earlier, transferred, roots = set(), set(), []
        for index, report in enumerate(reports, 1):
            if (not isinstance(report, dict) or set(report) != report_fields
                    or report['project'] != campaign + '_' + str(index)
                    or not _batch_root(report['root'])):
                return False
            root = Path(report['root'])
            if any(root == other or root in other.parents or other in root.parents for other in roots):
                return False
            roots.append(root)
            autopilot = report['autopilot']
            if not isinstance(autopilot, dict) or not _batch_hash(autopilot.get('state_hash')):
                return False
            direct = {key: value for key, value in autopilot.items() if key != 'state_hash'}
            if (not valid_autopilot_receipt(direct) or not direct['success']
                    or direct['project'] != report['project'] or direct['tick'] > receipt['tick']
                    or not _batch_consolidation(direct['consolidation'])
                    or not _batch_consolidation(report['consolidation'])
                    or report['consolidation']['tick'] > receipt['tick']):
                return False
            used = report['transferred_concepts_used']
            credited = {key for execution in direct['repair'].get('repair_executions', [])
                        if execution.get('success') for key in execution.get('credited_concept_ids', [])}
            if not isinstance(used, list) or used != sorted(credited & earlier):
                return False
            transferred.update(used)
            earlier.update(direct['concepts_mined'])
            distillation = report['distillation']
            if distillation is not None:
                if not _batch_distillation(distillation, report['project'], report['root']):
                    return False
                earlier.update(distillation['concept_ids'])
        if receipt['transferred_concepts_used'] != sorted(transferred):
            return False
        if not _batch_strings(receipt['evidence'], nonempty=True):
            return False
        _check_json(receipt)
        return True
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
        return False


def batch_valid_references(agent, receipt):
    """Ground historical project results without assuming their consolidation is latest."""
    if not batch_valid_receipt(receipt):
        return False
    expected = set()
    for report in receipt['project_reports']:
        project = report['project']
        autopilot = {key: value for key, value in report['autopilot'].items() if key != 'state_hash'}
        if agent.k.store.get('working', 'AUTOPILOT|' + project) != autopilot:
            return False
        task = agent.k.store.get('working', 'TASK|' + project.lower())
        if (not isinstance(task, dict) or not task.get('success')
                or any(autopilot['repair'].get(key) != value for key, value in task.items())):
            return False
        if any(not valid_concept_record(agent.k.store.get('semantic', key)) for key in autopilot['concepts_mined']):
            return False
        if any(resolve_tool(agent, key[5:]) is None for key in autopilot['tools_invented']):
            return False
        expected.update(key for key in autopilot['evidence'] if key != 'working/CONSOLIDATION|latest')
        expected.add('working/AUTOPILOT|' + project)
        snapshot_key = 'BATCH_CONSOLIDATION|' + project
        if agent.k.store.get('working', snapshot_key) != _batch_consolidation_snapshot(report):
            return False
        expected.add('working/' + snapshot_key)
        if autopilot['report_path'] is not None:
            doc = agent.k.store.get('working', 'DOC|' + document_slug('Autopilot ' + project))
            if (not isinstance(doc, dict) or doc.get('sha256') != autopilot['report_sha256']
                    or doc.get('output_path') != autopilot['report_path']):
                return False
        distillation = report['distillation']
        if distillation is not None:
            from xaip.cognition.memory_search import _distillation
            direct = {key: value for key, value in distillation.items() if key != 'state_hash'}
            if (agent.k.store.get('working', 'DISTILLATION|' + project.lower()) != direct
                    or not _distillation(agent, direct, project.lower())
                    or any(not valid_concept_record(agent.k.store.get('semantic', key))
                           for key in direct['concept_ids'])):
                return False
            expected.add('working/DISTILLATION|' + project.lower())
            expected.update(direct['concept_ids'])
    book_key = 'BATCH_PLAYBOOK|' + receipt['campaign']
    snapshot = agent.k.store.get('working', book_key)
    if (not isinstance(snapshot, dict) or set(snapshot) != {'schema', 'campaign', 'playbook', 'sha256'}
            or snapshot['schema'] != 'xaip-batch-playbook-v1' or snapshot['campaign'] != receipt['campaign']
            or snapshot['sha256'] != sha(canon({key: value for key, value in snapshot.items() if key != 'sha256'}))):
        return False
    if snapshot['playbook'] is not None:
        from xaip.cognition.memory_search import _playbook
        if not _playbook(agent, snapshot['playbook']):
            return False
    expected.add('working/' + book_key)
    return receipt['evidence'] == sorted(expected)


def batch_restore(agent, state, snapshots, auth_key):
    """Attempt every owned filesystem restore and always restore the full organism."""
    errors = []
    for zone, metadata, snapshot in reversed(snapshots):
        try:
            # This transaction owns the historical snapshot across inner seals.
            zone.__dict__.clear()
            zone.__dict__.update(copy.deepcopy(metadata))
            zone.restore_zone(snapshot, auth_key=auth_key)
        except Exception as exc:
            errors.append({'root': str(zone.root), 'type': type(exc).__name__, 'message': str(exc)})
    try:
        restore_agent(agent, state)
    except Exception as exc:
        errors.append({'root': None, 'type': type(exc).__name__, 'message': str(exc)})
    return errors


def run_autopilot_batch(agent, project_dirs, campaign_name='batch_campaign', max_exercises=2,
                        rollback_all_on_failure=True, auth_key=None, max_candidates=None):
    """Run one bounded local campaign with verified reuse and complete preflight."""
    from xaip.directory_perception import validate_directory_max_candidates
    validate_directory_max_candidates(max_candidates)
    agent._validate_task_invocation(campaign_name, 'adaptive', 25, True, 1, True, rollback_all_on_failure)
    agent.k.store.verify_integrity()
    if campaign_name.casefold() == 'latest':
        raise ValueError('latest is reserved for the latest batch receipt')
    recorded_names = [key.removeprefix('BATCH_AUTOPILOT|')
                      for key in agent.k.store.keys('working', 'BATCH_AUTOPILOT|')]
    if any(name != campaign_name and name.casefold() == campaign_name.casefold()
           for name in recorded_names):
        raise ValueError('campaign name conflicts with the spelling of a recorded campaign')
    normalize_auth_key(auth_key)
    if not isinstance(project_dirs, list):
        raise TypeError('project_dirs must be a list of checked directories')
    if not 1 <= len(project_dirs) <= 8:
        raise ValueError('project_dirs must contain between 1 and 8 directories')
    if type(max_exercises) is not int:
        raise TypeError('max_exercises must be int')
    if not 0 <= max_exercises <= 16:
        raise ValueError('max_exercises must be between 0 and 16')
    if any(not isinstance(root, (str, Path)) or isinstance(root, str) and not root.strip()
           for root in project_dirs):
        raise TypeError('each project directory must be a nonempty string or Path')
    zones = []
    for root in project_dirs:
        zone = containment_from_directory(root, auth_key=auth_key, agent=agent,
                                          max_candidates=max_candidates)
        if any(zone.root == prior.root or zone.root in prior.root.parents or prior.root in zone.root.parents
               for prior in zones):
            raise ValueError('project directories must be distinct and must not overlap')
        agent._enforce_zone_epoch(zone, auth_key)
        zones.append(zone)
    state = capture_agent(agent)
    snapshots = []
    for zone in zones:
        metadata = copy.deepcopy(zone.__dict__)
        snapshots.append((zone, metadata, zone.snapshot_zone(auth_key=auth_key)))
    reports, earlier, transferred, evidence = [], set(), set(), set()
    failure = None
    try:
        for index, zone in enumerate(zones, 1):
            project = campaign_name + '_' + str(index)
            result = agent.autopilot(zone.root, project, max_exercises=max_exercises,
                                     auth_key=auth_key, rollback_on_failure=True,
                                     **({} if max_candidates is None else {"max_candidates": max_candidates}))
            if not isinstance(result, dict) or result.get('success') is not True:
                failure = {'type': 'BatchProjectFailure', 'message': 'project repair did not succeed',
                           'project': project}
                break
            direct = {key: value for key, value in result.items() if key != 'state_hash'}
            if not valid_autopilot_receipt(direct):
                raise RuntimeError('invalid completed project receipt')
            distillation = None
            # Clean, CSV-only and learning-disabled repairs have no distillation.
            if result['repair'].get('distillation') is not None:
                distillation = agent.distill_experience(zone.root, project, auth_key=auth_key)
            consolidation = agent.consolidate()
            used = sorted({key for execution in result['repair'].get('repair_executions', [])
                           if execution.get('success') for key in execution.get('credited_concept_ids', [])} & earlier)
            reports.append({'project': project, 'root': str(zone.root), 'autopilot': copy.deepcopy(result),
                            'distillation': copy.deepcopy(distillation), 'consolidation': consolidation,
                            'transferred_concepts_used': used})
            transferred.update(used)
            earlier.update(result['concepts_mined'])
            evidence.update(key for key in result['evidence'] if key != 'working/CONSOLIDATION|latest')
            evidence.add('working/AUTOPILOT|' + project)
            evidence.add('working/BATCH_CONSOLIDATION|' + project)
            if distillation is not None:
                earlier.update(distillation['concept_ids'])
                evidence.update(distillation['concept_ids'])
                evidence.add('working/DISTILLATION|' + project.lower())
        if failure is None:
            book_key = 'BATCH_PLAYBOOK|' + campaign_name
            evidence.add('working/' + book_key)
            receipt = {'campaign': campaign_name, 'success': True, 'projects_completed': len(reports),
                       'project_reports': reports, 'transferred_concepts_used': sorted(transferred),
                       'tick': agent.k.clock, 'evidence': sorted(evidence)}
            if not batch_valid_receipt(receipt):
                raise RuntimeError('invalid batch campaign receipt')
            # Preserve completed projects in partial mode while atomically publishing
            # both receipt pointers in memory, including audit, clock and caches.
            receipt_state = capture_agent(agent)
            try:
                for report in reports:
                    key = 'BATCH_CONSOLIDATION|' + report['project']
                    agent.k.store.write('WORKSPACE', 'working', key, _batch_consolidation_snapshot(report),
                                        'batch_consolidation_retained', ['working/AUTOPILOT|' + report['project']])
                body = {'schema': 'xaip-batch-playbook-v1', 'campaign': campaign_name,
                        'playbook': copy.deepcopy(agent.k.store.get('working', 'PLAYBOOK|workspace_repair'))}
                agent.k.store.write('WORKSPACE', 'working', book_key, dict(body, sha256=sha(canon(body))),
                                    'batch_playbook_retained', ['working/PLAYBOOK|workspace_repair'])
                if not batch_valid_references(agent, receipt):
                    raise RuntimeError('invalid batch campaign references')
                for key in ('BATCH_AUTOPILOT|' + campaign_name, 'BATCH_AUTOPILOT|latest'):
                    agent.k.store.write('WORKSPACE', 'working', key, receipt,
                                        'batch_autopilot_completed', receipt['evidence'])
            except BaseException:
                restore_agent(agent, receipt_state)
                raise
            return copy.deepcopy(dict(receipt, state_hash=agent.k.state_hash()))
    except Exception as exc:
        failure = {'type': type(exc).__name__, 'message': str(exc),
                   'project': campaign_name + '_' + str(min(len(reports) + 1, len(zones)))}
    except BaseException:
        if rollback_all_on_failure:
            batch_restore(agent, state, snapshots, auth_key)
        raise
    rollback_errors = batch_restore(agent, state, snapshots, auth_key) if rollback_all_on_failure else []
    rolled_back = rollback_all_on_failure and not rollback_errors
    return copy.deepcopy({'campaign': campaign_name, 'success': False,
        'projects_completed': 0 if rollback_all_on_failure else len(reports),
        'project_reports': reports, 'transferred_concepts_used': [] if rollback_all_on_failure else sorted(transferred),
        'tick': agent.k.clock, 'evidence': [] if rollback_all_on_failure else sorted(evidence),
        'rolled_back': rolled_back, 'rollback_errors': rollback_errors, 'error': failure,
        'state_hash': agent.k.state_hash()})
