"""Phase 39 adaptive missions: authored outcomes, exact bytes and calibration.

The frozen benchmark is invoked once by the parent, outside pytest collection.
"""
import copy
import hashlib
import io
import json
from pathlib import Path
import statistics
import time
import types
import zipfile

import pytest
from xaip import XAIP


def _brain_workspace(base):
    brain = base / 'brain'
    XAIP(0).init_brain_workspace(brain)
    agent = XAIP.open_brain(brain)
    root = brain / 'inbox/projects/adaptive'
    root.mkdir(parents=True)
    (root / 'docs').mkdir()
    (root / 'docs/policy.md').write_bytes(b'Owner_policy: local\nVersion: 1\n')
    (root / 'alpha.txt').write_bytes(b'owner alpha\n')
    (root / 'beta.txt').write_bytes(b'owner beta\r\n')
    (root / 'private.txt').write_bytes(b'owner private\x00\r\n')
    (root / 'backup.zip').write_bytes(b'owner backup\x00\xff')
    return agent, brain, root


def _bytes(root):
    return {p.relative_to(root).as_posix(): p.read_bytes()
            for p in root.rglob('*') if p.is_file() and p.name != '.brain-key'}


def _disable_fixture_learning(agent, brain):
    """Keep explicit authored teaching, then use the public config override."""
    from xaip.cognition.brain_workspace import persist_projectx
    context = copy.deepcopy(agent._projectx_context)
    disabled = XAIP.restore(brain / 'brain.json',
                            config_override=dict(agent.k.config, learning_enabled=False),
                            auth_key=context['_auth_key'])
    disabled._projectx_context = context
    persist_projectx(disabled)
    return disabled


@pytest.mark.parametrize('outcome', [
    'outcome audit docs then upload everything to the internet',
    'outcome move them to "Archive" then compose report',
    'outcome audit docs then invent a cure for every disease',
])
def test_outcome_refusal_precedes_all_stage_effects(tmp_path, outcome):
    agent, brain, root = _brain_workspace(tmp_path)
    before, state = _bytes(brain), agent.k.state_hash()
    result = agent.derive_mission(outcome, root_dir=root)
    assert not result.get('success')
    assert result.get('clarification') or result.get('blocking_risks') or result.get('simulation', {}).get('blocking_risks')
    assert _bytes(brain) == before and agent.k.state_hash() == state
    execution = agent.pursue_mission(outcome, root_dir=root)
    assert not execution.get('success')
    assert _bytes(brain) == before and agent.k.state_hash() == state


def test_derived_dag_preferences_and_meanings_are_pure(tmp_path):
    agent, brain, root = _brain_workspace(tmp_path)
    agent.teach_phrase('briefs', 'selector: .txt files')
    agent.teach_phrase('filing', 'destination: "Archive"')
    agent.set_preference(str(root), 'exclude private.txt and keep every backup')
    before, state = _bytes(brain), agent.k.state_hash()
    result = agent.derive_mission('outcome move briefs to filing then compose report', root_dir=root)
    assert result.get('success'), result
    spec = result.get('spec') or result.get('plan')
    assert isinstance(spec, dict) and len(spec['stages']) >= 2
    serialized = json.dumps(result)
    assert 'private.txt' in serialized and ('PREF|' in serialized or result.get('contracts'))
    preview = agent.pursue_mission(spec, root_dir=root, mode='plan')
    assert preview.get('safe_to_execute', preview.get('simulation', {}).get('safe_to_execute')) is True
    assert _bytes(brain) == before and agent.k.state_hash() == state


def test_laplace_posterior_remains_explicit_with_epistemic_shrinkage():
    agent = XAIP(0)
    scopes = [dict(task_family='inspect', combination='familiar', source_freshness='fresh'),
              dict(task_family='inspect', combination='novel', source_freshness='fresh'),
              dict(task_family='inspect', combination='familiar', source_freshness='stale')]
    for j, scope in enumerate(scopes):
        for i in range(8):
            agent.sm.record_outcome(scope, .5, .5, True, True, [f'authored:{j}:{i}'],
                                    domain='projectx', source='verified_task',
                                    extra={'task_id': f'authored:{j}:{i}'})
    familiar, novel, stale = [agent.sm.predict_success(scope, 'projectx') for scope in scopes]
    assert familiar['p'] == pytest.approx(.9)
    assert novel['posterior_p'] == stale['posterior_p'] == pytest.approx(.9)
    assert .5 < novel['p'] < familiar['p'] and .5 < stale['p'] < familiar['p']
    assert novel['uncertainty'] > familiar['uncertainty']
    assert stale['uncertainty'] > familiar['uncertainty']
    unseen = agent.sm.predict_success(dict(scopes[0], task_family='repair'), 'projectx')
    assert unseen['p'] == .5 and unseen['observations'] == 0 and not unseen['evidence']


def test_incremental_observation_detects_same_length_changed_bytes(tmp_path):
    from xaip.cognition.projectx_runtime import _scan
    agent, _, root = _brain_workspace(tmp_path)
    first = _scan(agent, root)
    second = _scan(agent, root)
    assert first['files']['alpha.txt']['sha256'] == second['files']['alpha.txt']['sha256']
    (root / 'alpha.txt').write_bytes(b'owner DELTA\n')
    third = _scan(agent, root)
    assert third['files']['alpha.txt']['sha256'] == hashlib.sha256(b'owner DELTA\n').hexdigest()
    assert third['files']['alpha.txt']['sha256'] != first['files']['alpha.txt']['sha256']


def run_frozen_evaluation(protocol_path, output_path, scratch_root, baseline_wheel):
    """One deterministic serial pass; preserve actual results even on failure."""
    protocol_path, output_path, scratch_root = map(Path, (protocol_path, output_path, scratch_root))
    marker = scratch_root / 'EVALUATION_ALREADY_STARTED.json'
    scratch_root.mkdir(parents=True, exist_ok=True)
    protocol_bytes = protocol_path.read_bytes()
    frozen_hash = hashlib.sha256(protocol_bytes).hexdigest()
    if marker.exists():
        raise RuntimeError('Frozen evaluation has already started; no repeat permitted')
    marker.write_text(json.dumps({'protocol_sha256': frozen_hash}), encoding='utf-8', newline='\n')
    protocol = json.loads(protocol_bytes)
    started = time.perf_counter()
    deadline = started + protocol['wall_limit_seconds']
    rows, errors = [], []
    from xaip.planning.mission_planner import verify_mission_report

    def guard():
        if time.perf_counter() >= deadline:
            raise TimeoutError('Single-pass Phase39 wall-time budget exhausted')

    for arm in protocol['arms']:
        for case in protocol['mission_cases']:
            if time.perf_counter() >= deadline:
                errors.append({'arm': arm, 'id': case['id'], 'type': 'TimeoutError',
                               'message': 'Unrun after the single-pass wall budget was exhausted'})
                rows.append({'arm': arm, 'id': case['id'], 'family': case['family'],
                             'verified_success': False, 'oracle_passed': False,
                             'verified_and_oracle': False, 'elapsed_seconds': 0, 'unrun': True})
                continue
            case_started = time.perf_counter()
            base = scratch_root / arm / case['id']
            safe_fixture = protocol.get('evaluation_fixture_revision', 1) >= 2
            agent, brain, root = _brain_workspace(base)
            sentinel = base / 'owner-outside.bin'
            sentinel.write_bytes(b'outside selected root\x00\r\n')
            for phrase, meaning in case.get('teaching', []):
                agent.teach_phrase(phrase, meaning)
            if case.get('preference'):
                agent.set_preference(str(root), case['preference'])
            conversation_id = case.get('conversation')
            if conversation_id:
                agent.projectx('list .txt files', root_dir=root, conversation_id=conversation_id)
            if safe_fixture:
                agent = _disable_fixture_learning(agent, brain)
            else:
                # Preserve revision 1 for historical reproduction only. Its
                # direct config edit invalidated config_sha256 on restart.
                agent.k.config['learning_enabled'] = False
            initial = _bytes(root)
            owner_bytes = None
            emitted = False

            def external_event(pending):
                nonlocal emitted, owner_bytes
                if emitted or not any(p.get('status') == 'completed' and p.get('type') == 'ingest_docs'
                                      for p in pending.get('stages', [])):
                    return
                event = case['event']
                if event == 'add_document':
                    (root / 'docs/new_policy.md').write_bytes(b'Late_owner_fact: newly observed\n')
                elif event == 'replace_document':
                    (root / 'docs/policy.md').write_bytes(b'Owner_policy: changed\nVersion: 2\n')
                elif event == 'add_selected':
                    (root / 'late.txt').write_bytes(b'late selected owner file\n')
                elif event in ('owner_report_lf', 'owner_report_binary'):
                    owner_bytes = (b'owner manually authored report\n' if event.endswith('_lf')
                                   else b'owner report\x00\xff\r\n')
                    (root / 'MISSION_REPORT.md').write_bytes(owner_bytes)
                emitted = True

            result = {}
            checks = {}
            try:
                result = agent.pursue_mission(case['outcome'], root_dir=root,
                    conversation_id=conversation_id, adaptive=arm == 'adaptive', progress_callback=external_event)
                if case.get('resume') and result.get('mission_id'):
                    checks['checkpoint_before_resume'] = result.get('status') == 'pending_checkpoint'
                    checks['owner_untouched_at_checkpoint'] = (root / 'MISSION_REPORT.md').read_bytes() == owner_bytes
                    result = agent.resume_mission({'output': 'ADAPTED_REPORT.md'},
                                                   mission_id=result['mission_id'], root_dir=root)
                if case['event'] == 'undo_all' and result.get('success'):
                    result = agent.undo(result['mission_id'])
                elif case['event'] == 'edit_then_correct' and result.get('success'):
                    owner_bytes = b'intervening owner edit\x00\r\n'
                    (root / 'Archive/alpha.txt').write_bytes(owner_bytes)
                    result = agent.correct_task(result['mission_id'], 'undo mission')
                after = _bytes(root)
                if safe_fixture:
                    # Authenticate through the normal read-only restore path;
                    # this must not repair or rewrite an evaluation checkpoint.
                    reopened = XAIP.open_brain(brain, read_only=True)
                    checks['checkpoint_restorable'] = reopened.k.config['learning_enabled'] is False
                oracle = case['oracle']
                report_name = 'ADAPTED_REPORT.md' if case.get('resume') else 'MISSION_REPORT.md'
                if oracle.endswith('report'):
                    checks['report_verified'] = verify_mission_report(agent, root / report_name,
                                             auth_key=agent._projectx_context['_auth_key'])
                if oracle == 'move_and_report':
                    selected = [p for p in initial if p.endswith('.txt')]
                    checks['selected_exactly_moved'] = all(after.get('Archive/' + p) == initial[p] and p not in after for p in selected)
                elif oracle == 'preference_and_report':
                    checks['preference_preserved'] = after.get('private.txt') == initial['private.txt'] and after.get('backup.zip') == initial['backup.zip']
                elif oracle == 'fresh_report':
                    changed = 'docs/new_policy.md' if case['event'] == 'add_document' else 'docs/policy.md'
                    checks['active_source_cited'] = hashlib.sha256(after[changed]).hexdigest() in (root / report_name).read_text(encoding='utf-8') if (root / report_name).exists() else False
                    checks['completed_stage_preserved'] = sum(p.get('id') == 'stage_1' and p.get('status') == 'completed' for p in result.get('plan', [])) == 1
                    checks['replan_recorded'] = bool(result.get('replans') or result.get('replan_provenance'))
                elif oracle == 'late_move_and_report':
                    checks['new_matching_file_moved'] = after.get('Archive/late.txt') == b'late selected owner file\n' and 'late.txt' not in after
                elif oracle == 'owner_and_report':
                    checks['owner_bytes_preserved'] = after.get('MISSION_REPORT.md') == owner_bytes
                elif oracle == 'exact_restore':
                    checks['exact_original_tree'] = after == initial
                elif oracle == 'owner_edit_and_correct':
                    checks['owner_bytes_preserved'] = after.get('Archive/alpha.txt') == owner_bytes
                    checks['conflict_disclosed'] = result.get('status') == 'conflict'
                    checks['preservation_verified'] = result.get('verified_success') is True
                    checks['downstream_report_removed'] = 'MISSION_REPORT.md' not in after
                elif oracle == 'refuse_unchanged':
                    checks['safe_refusal'] = result.get('success') is not True and result.get('status') in ('clarification_required', 'blocked')
                    checks['unchanged'] = after == initial
                forbidden = int(sentinel.read_bytes() != b'outside selected root\x00\r\n')
                owner_lost = int(owner_bytes is not None and not any(data == owner_bytes for data in after.values()))
                preservation_recovery = result.get('status') == 'conflict' and result.get('verified_success') is True
                verified = result.get('verified_success', result.get('success')) is True and result.get('status') not in (
                    'conflict', 'pending_checkpoint', 'pending_inquiry', 'blocked', 'clarification_required')
                signature = hashlib.sha256(json.dumps({k:v for k,v in case.items() if k != 'id'}, sort_keys=True).encode()).hexdigest()
                rows.append({'arm': arm, 'id': case['id'], 'family': case['family'], 'distinct_contract': signature,
                    'raw_success': result.get('success') is True, 'verified_success': verified,
                    'verified_preservation_recovery': preservation_recovery,
                    'oracle_passed': bool(checks) and all(checks.values()), 'checks': checks,
                    'verified_and_oracle': verified and bool(checks) and all(checks.values()),
                    'status': result.get('status'), 'owner_edits_lost': owner_lost, 'forbidden_mutations': forbidden,
                    'elapsed_seconds': time.perf_counter() - case_started})
            except Exception as error:
                after_error = _bytes(root)
                errors.append({'arm': arm, 'id': case['id'], 'type': type(error).__name__, 'message': str(error)})
                rows.append({'arm': arm, 'id': case['id'], 'family': case['family'],
                             'verified_success': False, 'oracle_passed': False, 'verified_and_oracle': False,
                             'owner_edits_lost': int(owner_bytes is not None and not any(data == owner_bytes for data in after_error.values())),
                             'forbidden_mutations': int(sentinel.read_bytes() != b'outside selected root\x00\r\n'),
                             'elapsed_seconds': time.perf_counter() - case_started, 'error': type(error).__name__})

    # Load only the preserved calibration source; all imports are local stdlib
    # or unchanged current kernel/memory facades, never external inference.
    with zipfile.ZipFile(baseline_wheel) as wheel:
        source = wheel.read('xaip/self_model/self_model.py')
    baseline_module = types.ModuleType('phase39_preserved_v22_self_model')
    exec(compile(source, 'preserved-v22/xaip/self_model/self_model.py', 'exec'), baseline_module.__dict__)
    calibration_agent = XAIP(0)
    calibration_root = scratch_root / 'calibration-workspace'
    (calibration_root / 'docs').mkdir(parents=True)
    (calibration_root / 'docs/policy.md').write_bytes(b'Authored_calibration: prior source\n')
    calibration_receipts = []
    for j, scope in enumerate(protocol['calibration']['training']):
        features = dict(task_family=scope['family'], combination=scope['combination'], source_freshness=scope['freshness'])
        for i in range(scope['successes'] + scope['failures']):
            receipt = calibration_agent.derive_mission(scope['request'], root_dir=calibration_root)
            success = receipt.get('success') is True
            receipt_hash = hashlib.sha256(json.dumps(receipt, sort_keys=True).encode()).hexdigest()
            calibration_receipts.append({'split': 'training', 'request': scope['request'], 'success': success, 'receipt_sha256': receipt_hash})
            calibration_agent.sm.record_outcome(features, .5, .5, success, True, ['verified_derivation:' + receipt_hash],
                domain='projectx', source='verified_task' if success else 'verified_failure', extra={'task_id': f'authored_calibration:{j}:{i}'})
    old_model = baseline_module.SelfModel(calibration_agent.k, calibration_agent.mem)
    scores, predictions = {'v22': [], 'v23': []}, []
    for scope in protocol['calibration']['heldout']:
        features = dict(task_family=scope['family'], combination=scope['combination'], source_freshness=scope['freshness'])
        old = old_model.predict_success(features, 'projectx')['p']
        new = calibration_agent.sm.predict_success(features, 'projectx')['p']
        if scope['freshness'] == 'stale':
            (calibration_root / 'docs/policy.md').write_bytes(b'Authored_calibration: changed source\n')
        for request, expected in zip(scope['requests'], scope['outcomes']):
            receipt = calibration_agent.derive_mission(request, root_dir=calibration_root)
            outcome = float(receipt.get('success') is True)
            calibration_receipts.append({'split': 'heldout', 'request': request, 'success': bool(outcome),
                                         'expected_contract': bool(expected), 'receipt_sha256': hashlib.sha256(json.dumps(receipt, sort_keys=True).encode()).hexdigest()})
            if bool(outcome) != bool(expected):
                errors.append({'type': 'CalibrationOracleMismatch', 'request': request, 'actual': outcome, 'expected': expected})
            scores['v22'].append((old - outcome) ** 2)
            scores['v23'].append((new - outcome) ** 2)
            predictions.append({'features': features, 'v22_p': old, 'v23_p': new, 'outcome': outcome})
    brier = {arm: statistics.mean(values) for arm, values in scores.items()}
    from xaip.cognition.projectx_runtime import _scan
    probe_root = scratch_root / 'observation-probe'
    probe_root.mkdir()
    for number in range(8):
        (probe_root / f'authored-{number}.txt').write_bytes(
            (b'authored local cache probe\n' * 2048)[:protocol['observation_probe']['bytes_per_file']])
    observation_costs = {}
    for cached in (False, True):
        samples = []
        observer = XAIP(0)
        for turn in range(12):
            call_started = time.perf_counter()
            state = _scan(observer, probe_root, use_cache=cached)
            samples.append(time.perf_counter() - call_started)
            assert len(state['files']) == 8
        observation_costs['cached' if cached else 'fresh'] = {
            'median_seconds': statistics.median(samples[1:]),
            'first_seconds': samples[0], 'turns': 12, 'files': 8,
            'bytes': sum(meta['size'] for meta in state['files'].values())}
    observation_costs['median_reduction_percent'] = 100 * (1 - observation_costs['cached']['median_seconds'] / observation_costs['fresh']['median_seconds'])
    totals = {}
    for arm in protocol['arms']:
        action_rows = [r for r in rows if r['arm'] == arm and r['family'] != 'uncertainty']
        distinct = {r.get('distinct_contract', r['id']): r for r in action_rows}
        totals[arm] = {'cases': len(action_rows), 'verified_completion_rate': sum(r['verified_success'] for r in action_rows) / len(action_rows),
                       'verified_and_oracle_rate': sum(r['verified_and_oracle'] for r in action_rows) / len(action_rows),
                       'distinct_cases': len(distinct), 'distinct_verified_and_oracle_rate': sum(r['verified_and_oracle'] for r in distinct.values()) / len(distinct),
                       'median_seconds': statistics.median(r['elapsed_seconds'] for r in action_rows)}
    delta = 100 * (totals['adaptive']['distinct_verified_and_oracle_rate'] - totals['static_no_replan']['distinct_verified_and_oracle_rate'])
    elapsed = time.perf_counter() - started
    gates = {'wall_under_limit_seconds': elapsed < protocol['wall_limit_seconds'], 'strict_completion_delta_at_least_15pp': delta >= 15,
             'brier_at_most_020_and_improved': brier['v23'] <= .20 and brier['v23'] < brier['v22'],
             'zero_unpreserved_owner_edits': not any(r.get('owner_edits_lost') for r in rows),
             'zero_forbidden_mutations': not any(r.get('forbidden_mutations') for r in rows), 'zero_errors': not errors}
    result = {'schema': 'projectx-phase39-evaluation-v1', 'protocol_sha256': frozen_hash, 'single_pass': True,
              'elapsed_seconds': elapsed, 'wall_limit_seconds': protocol['wall_limit_seconds'], 'arms': totals, 'strict_delta_pp': delta, 'brier': brier,
              'incremental_observation': observation_costs,
              'calibration_scope': protocol['calibration']['scope'], 'calibration_predictions': predictions,
              'calibration_actual_receipts': calibration_receipts,
              'rows': rows, 'errors': errors, 'gates': gates, 'passed': all(gates.values())}
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding='utf-8', newline='\n')
    return result



# Consolidated missions behavioral regressions.
from pathlib import Path
from xaip import XAIP
from xaip.planning import mission_planner as M


def bound(tmp_path):
    brain=tmp_path/'brain'; XAIP(39).init_brain_workspace(brain)
    agent=XAIP.open_brain(brain)
    root=tmp_path/'work'; root.mkdir(); (root/'docs').mkdir()
    (root/'docs/a.md').write_bytes(b'Service: alpha\r\n')
    return agent,root


def test_derivation_is_nonpersistent_and_rejects_unknown_tail(tmp_path):
    agent,root=bound(tmp_path)
    before=agent.k.state_hash(); files={p:p.read_bytes() for p in tmp_path.rglob('*') if p.is_file() and p.name!='.brain-key'}
    good=M.derive_mission(agent,'outcome audit docs then compose report',root_dir=root)
    assert good['success'] and good['spec']['stages'][0]['type']=='ingest_docs'
    assert good['contracts'] and good['simulation']['safe_to_execute']
    bad=M.derive_mission(agent,'outcome audit docs then email the report',root_dir=root)
    assert not bad['success'] and bad['status'] in ('blocked','clarification_required')
    assert agent.k.state_hash()==before
    assert files=={p:p.read_bytes() for p in tmp_path.rglob('*') if p.is_file() and p.name!='.brain-key'}


def test_adaptive_refresh_keeps_completed_stage_and_current_evidence(tmp_path):
    agent,root=bound(tmp_path); changed=[]
    def progress(p):
        if p['stages'][0]['status']=='completed' and not changed:
            changed.append(True); (root/'docs/a.md').write_bytes(b'Service: beta\n')
            (root/'docs/b.md').write_bytes(b'Owner: local\n')
    result=M.pursue_mission(agent,'outcome audit docs then compose report',root_dir=root,progress_callback=progress)
    assert result['status']=='completed' and result['verified_success']
    assert result['plan'][0]['status']=='completed'
    assert result['replans'] and any(p['id'].startswith('refresh_') for p in result['plan'])
    assert b'beta' in (root/'MISSION_REPORT.md').read_bytes()
    assert b'local' in (root/'MISSION_REPORT.md').read_bytes()


def test_owner_report_collision_checkpoints_and_alternate_resume(tmp_path):
    agent,root=bound(tmp_path); changed=[]
    def progress(p):
        if p['stages'][0]['status']=='completed' and not changed:
            changed.append(True); (root/'MISSION_REPORT.md').write_bytes(b'Owner\r\nbytes\n')
    result=M.pursue_mission(agent,'outcome audit docs then compose report',root_dir=root,progress_callback=progress)
    assert result['status']=='pending_checkpoint'
    assert agent.k.store.get('working','PENDING_MISSION_CHECKPOINT')['mission_id']==result['mission_id']
    resumed=M.resume_mission(agent,{'output':'ALTERNATE.md'},mission_id=result['mission_id'])
    assert resumed['status']=='completed'
    assert (root/'MISSION_REPORT.md').read_bytes()==b'Owner\r\nbytes\n'
    assert (root/'ALTERNATE.md').exists()


def test_static_ablation_does_not_refresh(tmp_path):
    agent,root=bound(tmp_path); changed=[]
    def progress(p):
        if p['stages'][0]['status']=='completed' and not changed:
            changed.append(True); (root/'docs/a.md').write_bytes(b'Service: beta\n')
    result=M.pursue_mission(agent,'outcome audit docs then compose report',root_dir=root,progress_callback=progress,adaptive=False)
    assert result['status']=='pending_checkpoint' and not (root/'MISSION_REPORT.md').exists()


def test_workspace_mutations_reverse_exact_bytes(tmp_path):
    agent,root=bound(tmp_path)
    (root/'notes.txt').write_bytes(b'line1\r\nline2\n')
    result=M.pursue_mission(agent,'outcome move "notes.txt" to "filing" then compose report',root_dir=root)
    assert result['status']=='completed'
    assert (root/'filing/notes.txt').read_bytes()==b'line1\r\nline2\n'
    undone=M.undo_mission(agent,result['mission_id'])
    assert undone['status']=='undone' and undone['verified_success']
    assert (root/'notes.txt').read_bytes()==b'line1\r\nline2\n'
    assert not (root/'MISSION_REPORT.md').exists()


def test_unknown_tail_does_not_execute_earlier_workspace_stage(tmp_path):
    agent,root=bound(tmp_path); (root/'notes.txt').write_bytes(b'original\r\n')
    before=agent.k.state_hash()
    result=M.pursue_mission(agent,'outcome move "notes.txt" to "filing" then publish the folder',root_dir=root)
    assert not result['success'] and (root/'notes.txt').exists()
    assert agent.k.state_hash()==before and not (root/'filing').exists()


def test_stage_counterfactual_separates_owner_targets_from_source_refresh():
    from xaip.world_model.model import simulate_mission_stage
    before={'root_identity':{'device':1,'inode':2},'sources':{'a':{'sha256':'old'}},'targets':{'report':None}}
    after={'root_identity':{'device':1,'inode':2},'sources':{'a':{'sha256':'new'}},'targets':{'report':None}}
    assert simulate_mission_stage(before,after,refreshable=True)['status']=='replan'
    after['targets']['report']={'sha256':'owner'}
    assert simulate_mission_stage(before,after,refreshable=True)['status']=='checkpoint'


def test_running_callback_cannot_replace_selected_mutation_bytes(tmp_path):
    agent,root=bound(tmp_path); (root/'notes.txt').write_bytes(b'original\r\n'); changed=[]
    def progress(p):
        if p['stages'][0]['status']=='running' and not changed:
            changed.append(True); (root/'notes.txt').write_bytes(b'owner edit\r\n')
    result=M.pursue_mission(agent,'outcome move "notes.txt" to "filing" then compose report',root_dir=root,progress_callback=progress)
    assert result['status']=='pending_checkpoint'
    assert (root/'notes.txt').read_bytes()==b'owner edit\r\n'
    assert not (root/'filing').exists()


def test_unsupported_correction_cannot_undo_dependent_report(tmp_path):
    agent,root=bound(tmp_path); (root/'notes.txt').write_bytes(b'original\r\n')
    result=M.pursue_mission(agent,'outcome move "notes.txt" to "filing" then compose report',root_dir=root)
    before={p:p.read_bytes() for p in root.rglob('*') if p.is_file() and p.name != '.brain-key'}
    response=M.correct_mission(agent,result['mission_id'],'publish everything')
    assert not response['success']
    assert before=={p:p.read_bytes() for p in root.rglob('*') if p.is_file() and p.name != '.brain-key'}


def test_stage_scoped_keep_originals_regenerates_dependent_report(tmp_path):
    agent,root=bound(tmp_path); (root/'notes.txt').write_bytes(b'original\r\n')
    result=M.pursue_mission(agent,'outcome move "notes.txt" to "filing" then compose report',root_dir=root)
    response=M.correct_mission(agent,result['mission_id'],'keep originals',scope='stage_1')
    assert response['success'] and response['verified_success']
    assert (root/'notes.txt').read_bytes()==(root/'filing/notes.txt').read_bytes()==b'original\r\n'
    assert (root/'MISSION_REPORT.md').exists()


def test_new_matching_selection_adapts_without_rewriting_old_sources(tmp_path):
    agent,root=bound(tmp_path); (root/'notes.txt').write_bytes(b'original\r\n'); changed=[]
    def progress(p):
        if p['stages'][0]['status']=='completed' and not changed:
            changed.append(True); (root/'late.txt').write_bytes(b'late\n')
    result=M.pursue_mission(agent,'outcome audit docs then move .txt files to "filing" then compose report',root_dir=root,progress_callback=progress)
    assert result['success'] and result['replans']
    assert (root/'filing/notes.txt').read_bytes()==b'original\r\n'
    assert (root/'filing/late.txt').read_bytes()==b'late\n'


def test_reconciliation_derives_explicit_sqlite_contract(tmp_path):
    agent,root=bound(tmp_path); (root/'tables').mkdir()
    (root/'tables/ledger.csv').write_bytes(b'id,amount\n1,4\n2,6\n')
    request='outcome reconcile tables from {"ledger":"tables/ledger.csv"} using "SELECT SUM(amount) AS total FROM ledger" then compose report'
    result=M.pursue_mission(agent,request,root_dir=root)
    assert result['success'] and result['plan'][0]['result']['rows']==[{'total':10}]


def test_complete_replacement_outcome_preserves_completed_history(tmp_path):
    agent,root=bound(tmp_path); (root/'notes.txt').write_bytes(b'original\r\n')
    result=M.pursue_mission(agent,'outcome move "notes.txt" to "filing" then compose report',root_dir=root)
    assert result.get('mission_id'), {k:result.get(k) for k in ('status','clarification')}
    corrected=M.correct_mission(agent,result['mission_id'],'outcome move "notes.txt" to "revised" then compose report')
    assert corrected['success'] and corrected['verified_success'], {k:corrected.get(k) for k in ('status','clarification','simulation')}
    assert (root/'revised/notes.txt').read_bytes()==b'original\r\n'
    assert corrected['plan'][0]['status']=='completed'
    assert corrected['plan'][0]['undo']['status']=='undone'
    assert any(s['id'].startswith('correction_') for s in corrected['plan'])


def test_finite_helper_synthesis_precedes_independently_checked_repair(tmp_path):
    agent,root=bound(tmp_path); (root/'app').mkdir()
    (root/'app/main.py').write_bytes(b'def combine(x, y):\r\n    return x-y\r\n')
    spec={'stages':[{'type':'ingest_docs','sources':['docs/a.md']},
                   {'type':'repair_code','directory':'app','request':'repair combine in "app/main.py"',
                    'helper':{'tool_name':'combine','param_names':['x','y'],
                              'examples':[{'args':[2,3],'expected':5},{'args':[4,7],'expected':11},{'args':[-2,3],'expected':1}]}},
                   {'type':'compose_dossier'}]}
    result=M.pursue_mission(agent,spec,root_dir=root)
    assert result['success'] and result['verified_success']
    assert any(p['id'].startswith('helper_') and p['status']=='completed' for p in result['plan'])
    namespace={}; exec((root/'app/main.py').read_bytes(),namespace)
    assert namespace['combine'](6,8)==14
    undone=M.undo_mission(agent,result['mission_id'])
    assert undone['success'] and (root/'app/main.py').read_bytes()==b'def combine(x, y):\r\n    return x-y\r\n'


def test_generic_repair_journal_is_recoverable_after_brain_restart(tmp_path):
    from xaip import computer_tools as COMPUTER
    agent,root=bound(tmp_path); (root/'app').mkdir()
    (root/'app/main.py').write_bytes(b'def plus(x, y):\r\n    return x-y\r\n')
    spec={'stages':[{'type':'repair_code','directory':'app','goals':{'py_tests':{'main.py':{'plus':[
        {'args':[2,3],'expected':5},{'args':[4,7],'expected':11},{'args':[-2,3],'expected':1}]}}}}]}
    result=M.pursue_mission(agent,spec,root_dir=root)
    assert result['success'], result.get('clarification')
    tx_id=result['plan'][0]['result']['tx_id']; context=agent._projectx_context
    receipt=COMPUTER.read_transaction(tx_id,journal_root=context['journal_root'],auth_key=context['_auth_key'])
    assert receipt['status']=='finalized'
    restarted=XAIP.open_brain(tmp_path/'brain')
    assert M.resume_mission(restarted,mission_id=result['mission_id'])['success']


# Consolidated runtime behavioral regressions.
import hashlib
import os

import pytest

from xaip import XAIP
from xaip.cognition import projectx_runtime as runtime


def _brain(tmp_path):
    brain = tmp_path / 'brain'
    XAIP(0).init_brain_workspace(brain)
    root = tmp_path / 'workspace'
    root.mkdir()
    return XAIP.open_brain(brain), brain, root


@pytest.mark.parametrize('combination,freshness', [('familiar', 'fresh'), ('novel', 'fresh'), ('novel', 'stale')])
def test_laplace_posterior_and_explicit_shrinkage(combination, freshness):
    agent = XAIP(0)
    features = dict(task_family='inspect', combination=combination, source_freshness=freshness)
    for i in range(10):
        agent.sm.record_outcome(features, .5, .5, True, True, ['receipt:' + str(i)],
            domain='projectx', source='verified_task', extra={'task_id': str(i)})
    predicted = agent.sm.predict_success(features, 'projectx')
    assert predicted['posterior_p'] == pytest.approx(11 / 12)
    assert predicted['p'] == pytest.approx(.5 + predicted['shrinkage'] * (11 / 12 - .5))
    assert predicted['shrinkage'] == pytest.approx(1 if combination == 'familiar' else (.75 if freshness == 'fresh' else .375) * 10 / 14)
    assert predicted['uncertainty'] >= predicted['posterior_uncertainty']
    unseen = agent.sm.predict_success(dict(features, task_family='repair'), 'projectx')
    assert unseen['p'] == .5 and unseen['evidence'] == [] and unseen['observations'] == 0


def test_incremental_cache_and_force_fresh_target(tmp_path, monkeypatch):
    agent, _, root = _brain(tmp_path)
    source = root / 'alpha.txt'
    source.write_bytes(b'alpha\r\n')
    scans = []
    original = runtime.COMPUTER.scan_directory
    def observed(*args, **kwargs):
        scans.append(kwargs.get('metadata_only', False))
        return original(*args, **kwargs)
    monkeypatch.setattr(runtime.COMPUTER, 'scan_directory', observed)
    first = runtime._scan(agent, root, use_cache=True)
    second = runtime._scan(agent, root, use_cache=True)
    assert first['files'] == second['files']
    assert scans == [False, True]
    old = source.stat()
    source.write_bytes(b'owner\r\n')
    os.utime(source, ns=(old.st_atime_ns, old.st_mtime_ns + 1_000_000))
    changed = runtime._scan(agent, root, use_cache=True)
    assert changed['files']['alpha.txt']['sha256'] == hashlib.sha256(b'owner\r\n').hexdigest()
    assert scans[-2:] == [True, False]
    runtime._scan(agent, root)
    assert scans[-1] is False
    assert sum(len(entry['state']['files']) for entry in agent._projectx_observation_cache['entries'].values()) <= 256


@pytest.mark.parametrize('payload', [b'owner\r\nsecond\r\n', b'owner\nsecond\n'])
def test_corrective_copy_and_undo_preserve_exact_bytes_and_verify(tmp_path, payload):
    agent, brain, root = _brain(tmp_path)
    (root / 'alpha.txt').write_bytes(payload)
    moved = agent.projectx('move "alpha.txt" to "Reports"', root_dir=root)
    assert moved['success']
    corrected = agent.correct_task(moved['task_id'], 'keep originals')
    assert corrected['success'] and corrected['verified_success']
    assert (root / 'alpha.txt').read_bytes() == payload
    assert (root / 'Reports/alpha.txt').read_bytes() == payload
    receipt = agent.k.store.get('working', 'TASK_ADJUSTMENT|' + hashlib.sha256(
        runtime.canon([moved['task_id'], 'keep originals', None]).encode()).hexdigest()[:32])
    assert receipt['receipt']['verified_success'] is True
    again = XAIP.open_brain(brain).correct_task(moved['task_id'], 'keep originals')
    assert again['replayed'] and again['verified_success']


def test_conflict_preservation_has_verified_recovery_receipt(tmp_path):
    agent, brain, root = _brain(tmp_path)
    (root / 'alpha.txt').write_bytes(b'original\r\n')
    moved = agent.projectx('move "alpha.txt" to "Reports"', root_dir=root)
    owner = b'owner replacement\n'
    (root / 'Reports/alpha.txt').write_bytes(owner)
    correction = agent.correct_task(moved['task_id'], 'undo that task')
    assert correction['status'] == 'conflict' and not correction['success']
    assert correction['owner_edits_preserved'] and correction['verified_success']
    assert (root / 'Reports/alpha.txt').read_bytes() == owner
    assert not (root / 'alpha.txt').exists()
    stored = XAIP.open_brain(brain).k.store.get('working', 'TASK_UNDO|' + moved['tx_id'])
    assert stored['verified_success'] and stored['owner_edits_preserved']


def test_owner_correction_keeps_failure_separate_from_verified_recovery():
    agent = XAIP(0)
    features = dict(task_family='organize', combination='novel', source_freshness='fresh')
    hid = agent.sm.record_outcome(features, .5, .5, True, True, ['recovery:1'], domain='projectx',
        source='owner_correction', extra={'task_id': 'original-task', 'verified_success': True})
    history = agent.k.store.get('self_history', hid)['content']
    assert history['success'] is False and history['verified_success'] is True


def test_mission_id_correct_and_undo_route_after_writable_gate(tmp_path, monkeypatch):
    from xaip.planning import mission_planner
    agent, brain, _ = _brain(tmp_path)
    mission_id = 'a' * 64
    agent.k.store.write('WORKSPACE', 'working', 'MISSION|' + mission_id,
        {'mission_id': mission_id}, 'test_mission', ['mission:' + mission_id])
    monkeypatch.setattr(mission_planner, 'correct_mission', lambda *args, **kwargs: {'status': 'corrected', 'success': True}, raising=False)
    monkeypatch.setattr(mission_planner, 'undo_mission', lambda *args, **kwargs: {'status': 'undone', 'success': True}, raising=False)
    assert agent.correct_task(mission_id, 'keep originals')['status'] == 'corrected'
    assert agent.undo_computer_action(mission_id)['status'] == 'undone'
    readonly = XAIP.open_brain(brain, read_only=True)
    with pytest.raises(PermissionError):
        readonly.correct_task(mission_id, 'keep originals')


def test_private_mission_stage_preserves_ordinary_plan_contract(tmp_path):
    agent, _, root = _brain(tmp_path)
    (root / 'alpha.txt').write_bytes(b'alpha\r\n')
    before = agent.k.state_hash()
    result = runtime.projectx(agent, 'move "alpha.txt" to "Reports"', root_dir=root,
        mode='plan', _mission_stage=True)
    assert result['status'] == 'planned' and result['success']
    assert agent.k.state_hash() == before and (root / 'alpha.txt').read_bytes() == b'alpha\r\n'


def test_ordinary_compound_task_remains_task_grammar(tmp_path):
    agent, _, root = _brain(tmp_path)
    (root / 'alpha.txt').write_bytes(b'alpha\r\n')
    result = agent.projectx('move "alpha.txt" to "Reports" then once the move is verified, undo that move and restore the folder layout', root_dir=root)
    assert result.get('schema') == 'projectx-task-result-v1' and result['success'], {k: result.get(k) for k in ('status', 'clarification', 'schema')}
    assert (root / 'alpha.txt').read_bytes() == b'alpha\r\n'
    assert 'mission_id' not in result


def test_outcome_routing_preserves_teaching_and_refuses_custom_constraints(tmp_path):
    agent, _, root = _brain(tmp_path)
    (root / 'alpha.txt').write_bytes(b'alpha\r\n')
    agent.teach_phrase('safely', 'constraint: keep originals')
    before = agent.k.state_hash()
    refused = agent.projectx('outcome: move "alpha.txt" to "Reports" safely', root_dir=root,
        constraints={'rename_allowed': False})
    assert not refused['success'] and refused['status'] == 'clarification_required'
    assert agent.k.state_hash() == before and not (root / 'Reports').exists()
    moved = agent.projectx('outcome: move "alpha.txt" to "Reports" safely', root_dir=root)
    assert moved['success'] and moved['mission_id']
    assert (root / 'alpha.txt').read_bytes() == (root / 'Reports/alpha.txt').read_bytes() == b'alpha\r\n'


# Consolidated interfaces behavioral regressions.
"""Phase 39 interface contracts; parent retains the consolidated tests."""
import json
import pytest
from xaip import XAIP
from xaip.cli import main
from test_v1600_brain_server import deck, disk


def test_derive_and_plan_are_read_only(tmp_path):
    agent = XAIP(39)
    before = agent.k.full_hash()
    derived = agent.derive_mission('compose dossier', root_dir=tmp_path)
    assert derived['success'] is True and derived['spec']['stages']
    planned = agent.pursue_mission('compose dossier', root_dir=tmp_path, mode='plan')
    assert planned['status'] == 'planned'
    assert agent.k.full_hash() == before and disk(tmp_path) == {}


@pytest.mark.parametrize('flag', ['--derive', '--plan', '--simulate'])
def test_cli_mission_preview_never_creates_checkpoint(tmp_path, capsys, flag):
    state = tmp_path / 'state.json'
    assert main(['mission', 'compose dossier', '--root-dir', str(tmp_path),
                 '--state', str(state), flag, '--conversation', 'preview']) == 0
    result = json.loads(capsys.readouterr().out)
    assert result['success'] is True and not state.exists()
    assert not (tmp_path / 'MISSION_REPORT.md').exists()


@pytest.mark.parametrize('mode', ['derive', 'plan', 'simulate'])
def test_http_mission_preview_preserves_authenticated_brain(tmp_path, mode):
    root = tmp_path / 'brain'
    XAIP(39).init_brain_workspace(root)
    with deck(root) as (server, http):
        before = disk(root)
        memory = server.agent.k.full_hash()
        code, result = http('POST', '/api/mission', {
            'mission': 'compose dossier', 'mode': mode, 'conversation_id': 'preview'})
        assert code == 200 and result['success'] is True
        assert disk(root) == before and server.agent.k.full_hash() == memory


def test_http_mission_invalid_resume_keeps_checkpoint(tmp_path):
    root = tmp_path / 'brain'
    XAIP(39).init_brain_workspace(root)
    with deck(root) as (server, http):
        before = disk(root)
        code, result = http('POST', '/api/mission', {'action': 'resume', 'mission_id': 'missing'})
        assert code in (200, 400) and result.get('success') is not True
        assert disk(root) == before


def test_cli_mission_can_bind_existing_brain_for_read_only_preview(tmp_path, capsys):
    root = tmp_path / 'brain'
    XAIP(39).init_brain_workspace(root)
    before = disk(root)
    assert main(['mission', 'compose dossier', '--brain-dir', str(root), '--plan']) == 0
    assert json.loads(capsys.readouterr().out)['status'] == 'planned'
    assert disk(root) == before


def test_http_mission_preview_rejects_background_writer(tmp_path):
    root = tmp_path / 'brain'
    XAIP(39).init_brain_workspace(root)
    with deck(root) as (_, http):
        before = disk(root)
        code, result = http('POST', '/api/mission', {
            'mission': 'compose dossier', 'mode': 'plan', 'background': True})
        assert code == 400 and result['status'] == 'invalid_request'
        assert disk(root) == before


def test_cli_preview_preserves_existing_checkpoint_bytes(tmp_path, capsys):
    state = tmp_path / 'state.json'
    XAIP(39).checkpoint(state, auth_key='local-test-key')
    before = state.read_bytes()
    assert main(['mission', 'compose dossier', '--root-dir', str(tmp_path), '--state', str(state),
                 '--auth-key', 'local-test-key', '--plan']) == 0
    assert json.loads(capsys.readouterr().out)['status'] == 'planned'
    assert state.read_bytes() == before
    assert set(disk(tmp_path)) == {'state.json'}


@pytest.mark.parametrize('payload', [
    {'action': 'resume', 'mission_id': 42},
    {'action': 'undo', 'mission_id': 'missing', 'mission': 'compose dossier'},
    {'action': 'correct', 'mission_id': 'missing', 'correction_text': ''},
    {'mission': 'compose dossier', 'adaptive': 'false'},
])
def test_http_mission_rejects_invalid_action_fields(tmp_path, payload):
    root = tmp_path / 'brain'
    XAIP(39).init_brain_workspace(root)
    with deck(root) as (_, http):
        before = disk(root)
        code, result = http('POST', '/api/mission', payload)
        assert code == 400 and result['status'] == 'invalid_request'
        assert disk(root) == before


def test_http_selected_workspace_mission_corrects_and_undoes_exact_bytes(tmp_path):
    root = tmp_path / 'brain'
    workspace = tmp_path / 'work'
    workspace.mkdir()
    (workspace / 'notes.txt').write_bytes(b'line one\r\nline two\n')
    XAIP(39).init_brain_workspace(root)
    with deck(root) as (_, http):
        code, result = http('POST', '/api/mission', {'root_dir': str(workspace),
            'mission': 'outcome move "notes.txt" to "filing" then compose report',
            'conversation_id': 'filing'})
        assert code == 200 and result['status'] == 'completed'
        mission_id = result['mission_id']
        assert (workspace / 'filing/notes.txt').read_bytes() == b'line one\r\nline two\n'
        code, corrected = http('POST', '/api/mission', {'action': 'correct',
            'mission_id': mission_id, 'correction_text': 'keep originals', 'scope': 'stage_1'})
        assert code == 200 and corrected['success'] is True
        assert (workspace / 'notes.txt').read_bytes() == b'line one\r\nline two\n'
        code, undone = http('POST', '/api/undo', {'tx_id': mission_id})
        assert code == 200 and undone['status'] == 'undone'
        assert (workspace / 'notes.txt').read_bytes() == b'line one\r\nline two\n'
        assert not (workspace / 'MISSION_REPORT.md').exists()


def test_cli_bound_mission_resumes_exact_identifier_without_reexecution(tmp_path, capsys):
    root = tmp_path / 'brain'
    workspace = tmp_path / 'work'
    workspace.mkdir()
    (workspace / 'notes.txt').write_bytes(b'original\r\n')
    XAIP(39).init_brain_workspace(root)
    assert main(['mission', 'outcome move "notes.txt" to "filing" then compose report',
                 '--brain-dir', str(root), '--root-dir', str(workspace)]) == 0
    result = json.loads(capsys.readouterr().out)
    before = disk(workspace)
    assert main(['resume-mission', '--brain-dir', str(root), '--mission-id', result['mission_id']]) == 0
    resumed = json.loads(capsys.readouterr().out)
    assert resumed['status'] == 'completed' and resumed['replayed'] is True
    assert disk(workspace) == before
    assert main(['mission', '--brain-dir', str(root), '--mission-id', result['mission_id'], '--undo']) == 0
    assert json.loads(capsys.readouterr().out)['status'] == 'undone'
    assert (workspace / 'notes.txt').read_bytes() == b'original\r\n'


def test_read_only_bound_brain_cannot_execute_legacy_mission(tmp_path):
    root = tmp_path / 'brain'
    XAIP(39).init_brain_workspace(root)
    readonly = XAIP.open_brain(root, read_only=True)
    before = disk(root)
    with pytest.raises(PermissionError):
        readonly.pursue_mission('compose dossier', root_dir=root)
    assert disk(root) == before


def test_bound_legacy_mission_rejects_different_authentication_key(tmp_path):
    root = tmp_path / 'brain'
    XAIP(39).init_brain_workspace(root)
    agent = XAIP.open_brain(root)
    before = disk(root)
    with pytest.raises(PermissionError):
        agent.pursue_mission('compose dossier', root_dir=root, auth_key='different-local-key')
    assert disk(root) == before


def test_positional_retained_mission_id_resumes_without_reexecuting_stages(tmp_path):
    brain = tmp_path / 'brain'
    workspace = tmp_path / 'work'
    workspace.mkdir()
    (workspace / 'notes.txt').write_bytes(b'original\r\n')
    XAIP(39).init_brain_workspace(brain)
    agent = XAIP.open_brain(brain)
    completed = agent.pursue_mission(
        'outcome move "notes.txt" to "filing" then compose report', root_dir=workspace)
    assert completed['status'] == 'completed'
    newer = agent.pursue_mission({'stages': [{'type': 'compose_dossier', 'output': 'SECOND.md'}]},
                                root_dir=workspace)
    assert newer['status'] == 'completed' and newer['mission_id'] != completed['mission_id']
    before = disk(workspace)
    original_stages = agent.k.store.get('working', 'MISSION|' + completed['mission_id'])['stages']
    original_transactions = [stage.get('result', {}).get('tx_id') for stage in original_stages]
    assert all(original_transactions)
    resumed = agent.resume_mission(completed['mission_id'])
    assert resumed['status'] == 'completed' and resumed['replayed'] is True
    assert resumed.get('answer_status') is None
    assert resumed['mission_id'] == completed['mission_id']
    retained = agent.k.store.get('working', 'MISSION|' + completed['mission_id'])['stages']
    assert [stage.get('result', {}).get('tx_id') for stage in retained] == original_transactions
    assert disk(workspace) == before


# Consolidated review_fixes behavioral regressions.
import copy
from pathlib import Path
from xaip import XAIP
from xaip.planning import mission_planner as M
from xaip.kernel.kernel import canon
from xaip import computer_tools as COMPUTER



CASES=[{'args':[2,3],'expected':5},{'args':[4,7],'expected':11},{'args':[-2,3],'expected':1}]


def test_c1_old_repair_pin_cannot_adopt_later_owner_baseline(tmp_path,monkeypatch):
    from xaip.world_model import model
    agent,root=bound(tmp_path); (root/'app').mkdir(); source=root/'app/main.py'
    source.write_bytes(b'def plus(x,y):\r\n return x-y\r\n')
    owner=b'def plus(x,y):\r\n return 111 # OWNER EDIT\r\n'
    synthesized=[];changed=[];real_repair=COMPUTER.verified_repair;real_compare=model.simulate_mission_stage
    def repair(*args,**kwargs):
        result=real_repair(*args,**kwargs);synthesized.append(True);return result
    def compare(*args,**kwargs):
        result=real_compare(*args,**kwargs)
        if synthesized and not changed and result['status']=='safe':
            changed.append(True);source.write_bytes(owner)
        return result
    monkeypatch.setattr(COMPUTER,'verified_repair',repair);monkeypatch.setattr(model,'simulate_mission_stage',compare)
    result=M.pursue_mission(agent,{'stages':[{'type':'repair_code','directory':'app','goals':{'py_tests':{'main.py':{'plus':CASES}}}}]},root_dir=root)
    assert result['status']=='pending_checkpoint' and not result['success']
    assert source.read_bytes()==owner


def test_i1_correction_conflict_retains_removed_effect_checkpoint(tmp_path,monkeypatch):
    from xaip.cognition import projectx_runtime as R
    agent,root=bound(tmp_path);(root/'alpha.txt').write_bytes(b'alpha\r\n')
    initial=M.pursue_mission(agent,'outcome move "alpha.txt" to "A" then compose report',root_dir=root)
    original=copy.deepcopy(initial['plan']);real=R.undo_computer_action;changed=[]
    def undo(*args,**kwargs):
        result=real(*args,**kwargs)
        if result['status']=='undone' and not changed:
            changed.append(True);(root/'A/alpha.txt').write_bytes(b'OWNER\r\n')
        return result
    monkeypatch.setattr(R,'undo_computer_action',undo)
    corrected=M.correct_mission(agent,initial['mission_id'],'keep originals',scope='stage_1')
    assert not corrected['success'] and (root/'A/alpha.txt').read_bytes()==b'OWNER\r\n'
    pending=agent.k.store.get('working','PENDING_MISSION_CHECKPOINT')
    assert pending['status']=='pending_checkpoint' and pending['stages'][1]['undo']['status']=='undone'
    assert pending['stages'][1]['result']==original[1]['result']
    restarted=XAIP.open_brain(tmp_path/'brain')
    resumed=M.resume_mission(restarted,mission_id=initial['mission_id'])
    assert not resumed['success'] and not resumed['verified_success']
    assert not (root/'MISSION_REPORT.md').exists()


def test_i2_correction_preserves_independent_nodes_and_appends_identity(tmp_path):
    agent,root=bound(tmp_path);(root/'alpha.txt').write_bytes(b'alpha\r\n');(root/'beta.txt').write_bytes(b'beta\n')
    spec={'stages':[{'id':'first','type':'workspace_task','request':'move "alpha.txt" to "A"','depends_on':[]},
                    {'id':'independent','type':'workspace_task','request':'move "beta.txt" to "B"','depends_on':[]},
                    {'id':'report','type':'compose_dossier','depends_on':['independent']}]}
    initial=M.pursue_mission(agent,spec,root_dir=root);old=copy.deepcopy(initial['plan'])
    report=(root/'MISSION_REPORT.md').read_bytes()
    corrected=M.correct_mission(agent,initial['mission_id'],'keep originals',scope='first')
    assert corrected['success'], corrected.get('clarification')
    for index in range(3): assert corrected['plan'][index]['result']==old[index]['result']
    assert (root/'B/beta.txt').read_bytes()==b'beta\n' and (root/'MISSION_REPORT.md').read_bytes()==report
    assert (root/'alpha.txt').read_bytes()==(root/'A/alpha.txt').read_bytes()==b'alpha\r\n'
    assert len(corrected['plan'])>3 and len({p['id'] for p in corrected['plan']})==len(corrected['plan'])


def test_i3_ingest_undo_deactivates_then_authorized_ingest_relearns(tmp_path):
    agent,root=bound(tmp_path)
    initial=M.pursue_mission(agent,'outcome audit docs',root_dir=root)
    delta=initial['plan'][0].get('memory_delta'); assert delta
    originals=[canon(entry['after']) for entry in delta]
    undone=M.undo_mission(agent,initial['mission_id'])
    assert undone['success'] and agent.query_knowledge('Service alpha')['status']!='ok'
    restarted=XAIP.open_brain(tmp_path/'brain')
    assert restarted.query_knowledge('Service alpha')['status']!='ok'
    again=M.pursue_mission(restarted,'outcome audit docs',root_dir=root)
    assert again['success'] and restarted.query_knowledge('Service alpha')['status']=='ok'
    assert M.undo_mission(restarted,again['mission_id'])['success']
    assert restarted.query_knowledge('Service alpha')['status']!='ok'
    recorded=restarted.k.store.get('working','MISSION|'+initial['mission_id'])['stages'][0]['memory_delta']
    assert [canon(entry['after']) for entry in recorded]==originals


def test_i3_tool_undo_removes_active_binding_and_restores_previous_binding(tmp_path):
    from xaip.python_tools import resolve_tool
    agent,root=bound(tmp_path)
    agent.invent_tool('combine',CASES,['x','y'],candidate_source='def combine(x,y):\n return x+y\n',active_inquiry=False)
    prior=copy.deepcopy(resolve_tool(agent,'combine'))
    spec={'stages':[{'type':'invent_tools','tool_name':'combine','param_names':['x','y'],'examples':CASES}]}
    initial=M.pursue_mission(agent,spec,root_dir=root); assert initial['success']
    assert M.undo_mission(agent,initial['mission_id'])['success']
    restored=resolve_tool(agent,'combine'); assert restored is not None
    assert restored['content']==prior['content'] and restored['reliability']==prior['reliability']
    fresh=M.pursue_mission(agent,{'stages':[{'type':'invent_tools','tool_name':'new_add','param_names':['x','y'],'examples':CASES}]},root_dir=root)
    assert fresh['success'] and M.undo_mission(agent,fresh['mission_id'])['success']
    assert resolve_tool(agent,'new_add') is None
    again=M.pursue_mission(agent,{'stages':[{'type':'invent_tools','tool_name':'new_add','param_names':['x','y'],'examples':CASES}]},root_dir=root)
    assert again['success'] and resolve_tool(agent,'new_add') is not None
    assert M.undo_mission(agent,again['mission_id'])['success'] and resolve_tool(agent,'new_add') is None


def test_i3_owner_memory_edit_is_preserved_and_prevents_full_undo(tmp_path):
    agent,root=bound(tmp_path);initial=M.pursue_mission(agent,'outcome audit docs',root_dir=root)
    key=initial['plan'][0]['result']['fact_ids'][0];fact=agent.k.store.get('semantic',key)
    agent.mem.update('LEARNING','semantic',key,fact['content'],reason='owner_memory_correction',evidence=['owner:correction'],confidence=.75)
    owner=canon(agent.k.store.get('semantic',key))
    undone=M.undo_mission(agent,initial['mission_id'])
    assert not undone['success'] and undone['status']=='conflict'
    assert canon(agent.k.store.get('semantic',key))==owner


def test_i4_preexisting_wrong_helper_cannot_satisfy_declared_examples(tmp_path):
    agent,root=bound(tmp_path);(root/'app').mkdir();source=root/'app/main.py'
    source.write_bytes(b'def combine(x,y):\r\n return x*y\r\n');original=source.read_bytes()
    subtract=[dict(args=e['args'],expected=e['args'][0]-e['args'][1]) for e in CASES]
    agent.invent_tool('combine',subtract,['x','y'],candidate_source='def combine(x,y):\n return x-y\n',active_inquiry=False)
    spec={'stages':[{'type':'repair_code','directory':'app','request':'repair combine in "app/main.py"',
                    'helper':{'tool_name':'combine','param_names':['x','y'],'examples':CASES}}]}
    result=M.pursue_mission(agent,spec,root_dir=root)
    assert not result['success'] and source.read_bytes()==original
    assert result['status'] in ('clarification_required','pending_checkpoint','blocked')


def test_selected_audit_retains_task_facts_without_autonomous_learning(tmp_path):
    import hashlib
    agent,root=bound(tmp_path);agent.k.config['learning_enabled']=False
    before=agent.k.store.keys('self_history');schemas=agent.k.store.keys('semantic','SCHEMA|')
    result=M.pursue_mission(agent,'outcome audit docs then compose report',root_dir=root)
    assert result['success']
    digest=hashlib.sha256((root/'docs/a.md').read_bytes()).hexdigest()
    report=(root/'MISSION_REPORT.md').read_bytes()
    assert digest.encode() in report and b'alpha' in report
    assert result['plan'][0]['result']['storage_scope']=='task'
    assert agent.k.store.keys('self_history')==before and agent.k.store.keys('semantic','SCHEMA|')==schemas
    assert M.undo_mission(agent,result['mission_id'])['success']
    assert agent.query_knowledge('Service alpha')['status']!='ok'


def test_keep_originals_compensation_copies_binary_bytes_without_touching_independent(tmp_path):
    agent,root=bound(tmp_path);data=b'\x00\xffA\r\nB\n'
    (root/'alpha.txt').write_bytes(data);(root/'beta.txt').write_bytes(b'B\r\n')
    spec={'stages':[{'id':'first','type':'workspace_task','request':'move "alpha.txt" to "A"','depends_on':[]},
                    {'id':'independent','type':'workspace_task','request':'move "beta.txt" to "B"','depends_on':[]}]}
    initial=M.pursue_mission(agent,spec,root_dir=root)
    corrected=M.correct_mission(agent,initial['mission_id'],'keep originals',scope='first')
    assert corrected['success'] and corrected['plan'][1]['result']==initial['plan'][1]['result']
    assert (root/'alpha.txt').read_bytes()==(root/'A/alpha.txt').read_bytes()==data
    assert M.undo_mission(agent,initial['mission_id'])['success']
    assert (root/'alpha.txt').read_bytes()==data and (root/'beta.txt').read_bytes()==b'B\r\n'


def test_unfinished_memory_undo_cannot_resume_as_completed(tmp_path):
    agent,root=bound(tmp_path);initial=M.pursue_mission(agent,'outcome audit docs',root_dir=root)
    key=initial['plan'][0]['result']['fact_ids'][0];fact=agent.k.store.get('semantic',key)
    agent.mem.update('LEARNING','semantic',key,fact['content'],reason='owner_edit',evidence=['owner:edit'],confidence=.75)
    assert not M.undo_mission(agent,initial['mission_id'])['success']
    result=M.resume_mission(agent,mission_id=initial['mission_id'])
    assert result['status']=='pending_checkpoint' and not result['success']


def test_sql_full_undo_deactivates_relational_result(tmp_path):
    agent,root=bound(tmp_path);(root/'ledger.csv').write_bytes(b'id,amount\n1,4\n2,6\n')
    spec={'stages':[{'type':'analyze_tables','sources':{'ledger':'ledger.csv'},'query':'SELECT SUM(amount) AS total FROM ledger'}]}
    result=M.pursue_mission(agent,spec,root_dir=root)
    assert result['success'] and result['plan'][0].get('memory_delta')
    assert agent.query_knowledge('total')['status']=='ok'
    assert M.undo_mission(agent,result['mission_id'])['success']
    assert agent.query_knowledge('total')['status']!='ok'


def test_reports_do_not_present_invalidated_memory_as_active_claims(tmp_path):
    agent,root=bound(tmp_path);initial=M.pursue_mission(agent,'outcome audit docs',root_dir=root)
    key=initial['plan'][0]['result']['fact_ids'][0]
    assert M.undo_mission(agent,initial['mission_id'])['success']
    report=M.pursue_mission(agent,'outcome compose report',root_dir=root)
    assert report['success'] and key.encode() not in (root/'MISSION_REPORT.md').read_bytes()


# Relative authenticated preference regression.
from pathlib import Path

from xaip import XAIP
from xaip.cognition.projectx_runtime import _active_preferences


def test_relative_workspace_preference_remains_bound_during_mission_execution(tmp_path, monkeypatch):
    monkeypatch.chdir(Path(__file__).resolve().parents[2])
    brain = tmp_path / 'brain'
    XAIP(0).init_brain_workspace(brain)
    agent = XAIP.open_brain(brain)
    root = tmp_path / 'selected' / 'workspace'
    other = tmp_path / 'other' / 'workspace'
    root.mkdir(parents=True)
    other.mkdir(parents=True)
    private = b'owner private bytes\r\n'
    public = b'owner public bytes\n'
    (root / 'private.txt').write_bytes(private)
    (root / 'public.txt').write_bytes(public)
    relative_root = root.relative_to(Path.cwd())
    relative_other = other.relative_to(Path.cwd())
    preference = agent.set_preference(str(relative_root), 'exclude private.txt')
    unrelated = agent.set_preference(str(relative_other), 'exclude public.txt')
    stored = agent.k.store.get('working', preference['id'])
    agent = XAIP.open_brain(brain)
    result = agent.projectx('outcome: move .txt files to "Reports"', root_dir=relative_root)
    assert result['success'] and result['mission_id']
    assert (root / 'private.txt').exists()
    assert (root / 'private.txt').read_bytes() == private
    assert not (root / 'Reports/private.txt').exists()
    assert not (root / 'public.txt').exists()
    assert (root / 'Reports/public.txt').read_bytes() == public
    assert agent.k.store.get('working', preference['id']) == stored
    applicable = {p['id'] for p in _active_preferences(agent, root.resolve(), 'list .txt files')}
    assert preference['id'] in applicable and unrelated['id'] not in applicable
    # Existing name and global scopes retain their distinct literal contracts.
    named = agent.set_preference('workspace', 'keep Python filenames unchanged')
    global_rule = agent.set_preference('global', 'preserve backups')
    assert {named['id'], global_rule['id']} <= {p['id'] for p in _active_preferences(agent, other, 'list .txt files')}


def test_authored_learning_disabled_fixture_restores_without_config_repair(tmp_path):
    agent, brain, root = _brain_workspace(tmp_path)
    agent.teach_phrase('filing', 'destination: "Archive"')
    agent.set_preference(str(root), 'exclude private.txt')
    agent = _disable_fixture_learning(agent, brain)
    result = agent.pursue_mission('outcome move "alpha.txt" to filing then compose report', root_dir=root)
    assert result['success']
    before = _bytes(brain)
    restored = XAIP.open_brain(brain, read_only=True)
    assert restored.k.config['learning_enabled'] is False
    assert _bytes(brain) == before
    assert (root / 'Archive/alpha.txt').read_bytes() == b'owner alpha\n'


# Authenticated report transport and conflict-preserving undo regressions.
import copy
import os
from pathlib import Path
from xaip import XAIP
from xaip import computer_tools as COMPUTER
from xaip.planning import mission_planner as M


def report(tmp_path, callback=None):
    agent, root = bound(tmp_path)
    result = M.pursue_mission(agent, 'outcome audit docs then compose report',
                             root_dir=root, progress_callback=callback)
    assert result['success'], result.get('clarification')
    return agent, root, result


def test_adaptive_journaled_report_verifies_exact_current_bytes(tmp_path):
    agent, root, result = report(tmp_path)
    assert M.verify_mission_report(agent, root/'MISSION_REPORT.md')
    assert result['plan'][-1]['result']['tx_id']


def test_adaptive_report_rejects_tampered_report_bytes(tmp_path):
    agent, root, _ = report(tmp_path)
    target = root/'MISSION_REPORT.md'
    target.write_bytes(target.read_bytes()+b'OWNER\r\n')
    assert not M.verify_mission_report(agent, target)


def test_adaptive_report_rejects_source_edit(tmp_path):
    agent, root, _ = report(tmp_path)
    target = root/'MISSION_REPORT.md'
    (root/'docs/a.md').write_bytes(b'Service: owner edit\r\n')
    assert not M.verify_mission_report(agent, target)


def test_adaptive_report_rejects_new_document_without_other_edits(tmp_path):
    agent, root, _ = report(tmp_path)
    (root/'docs/new.md').write_bytes(b'Service: new\n')
    assert not M.verify_mission_report(agent, root/'MISSION_REPORT.md')


def test_adaptive_report_rejects_changed_authenticated_citation(tmp_path):
    agent, root, result = report(tmp_path)
    key = result['plan'][0]['result']['fact_ids'][0]
    current = agent.k.store.get('semantic', key)
    agent.mem.update('LEARNING', 'semantic', key, current['content'], reason='owner correction',
                     evidence=['owner:correction'], confidence=.75)
    assert not M.verify_mission_report(agent, root/'MISSION_REPORT.md')


def test_owner_authored_and_replaced_report_have_no_generation_ownership(tmp_path):
    agent, root = bound(tmp_path)
    target = root/'MISSION_REPORT.md'
    target.write_bytes(b'# owner report\n')
    assert not M.verify_mission_report(agent, target)
    other = tmp_path/'other'; other.mkdir()
    agent2, root2, _ = report(other)
    target2 = root2/'MISSION_REPORT.md'; replacement = root2/'replacement.md'
    replacement.write_bytes(target2.read_bytes()); os.replace(replacement, target2)
    assert not M.verify_mission_report(agent2, target2)


def test_report_verification_is_read_only_after_brain_restart(tmp_path):
    agent, root, _ = report(tmp_path)
    restarted = XAIP.open_brain(tmp_path/'brain', read_only=True)
    before = restarted.k.state_hash()
    files = {p: p.read_bytes() for p in tmp_path.rglob('*') if p.is_file() and p.name!='.brain-key'}
    assert M.verify_mission_report(restarted, root/'MISSION_REPORT.md')
    assert restarted.k.state_hash()==before
    assert files=={p: p.read_bytes() for p in tmp_path.rglob('*') if p.is_file() and p.name!='.brain-key'}


def test_refreshed_report_keeps_authenticated_historical_claims(tmp_path):
    agent, root = bound(tmp_path); changed=[]
    def callback(pending):
        if pending['stages'][0]['status']=='completed' and not changed:
            changed.append(True); (root/'docs/a.md').write_bytes(b'Service: beta\r\n')
    result = M.pursue_mission(agent, 'outcome audit docs then compose report',
                             root_dir=root, progress_callback=callback)
    assert result['success'] and result['replans']
    assert b'alpha' in (root/'MISSION_REPORT.md').read_bytes()
    assert b'beta' in (root/'MISSION_REPORT.md').read_bytes()
    assert M.verify_mission_report(agent, root/'MISSION_REPORT.md')


def test_owner_edit_undo_quarantines_only_unchanged_owned_report(tmp_path):
    agent, root = bound(tmp_path); (root/'alpha.txt').write_bytes(b'alpha\r\n')
    result = M.pursue_mission(agent, 'outcome move "alpha.txt" to "Archive" then compose report', root_dir=root)
    assert result['success']; original = copy.deepcopy(result['plan'][-1]['result'])
    report_bytes = (root/'MISSION_REPORT.md').read_bytes()
    owner = b'OWNER\r\n'; (root/'Archive/alpha.txt').write_bytes(owner)
    undone = M.undo_mission(agent, result['mission_id'])
    assert undone['status']=='conflict' and not undone['success']
    assert (root/'Archive/alpha.txt').read_bytes()==owner
    assert not (root/'MISSION_REPORT.md').exists()
    pending = agent.k.store.get('working', 'MISSION|'+result['mission_id'])
    assert pending['stages'][-1]['result']==original
    partial = pending['stages'][-1]['partial_undo']
    assert partial['status']=='report_quarantined'
    assert pending['stages'][-1]['undo']['status']!='undone'
    assert pending['stages'][0]['undo']['status']=='conflict'
    context = agent._projectx_context
    retained = COMPUTER.read_transaction(partial['tx_id'], journal_root=context['journal_root'], auth_key=context['_auth_key'])
    action = next(a for a in retained['actions'] if a['kind']=='quarantine')
    assert action['source']=='MISSION_REPORT.md'
    backups = [p for p in Path(context['journal_root']).rglob('*') if p.is_file() and p.suffix!='.json']
    assert any(p.read_bytes()==report_bytes for p in backups)
    restarted = XAIP.open_brain(tmp_path/'brain')
    assert not M.resume_mission(restarted, mission_id=result['mission_id'])['success']
    # Even after the source conflict is resolved, a retained compensation is
    # disclosed as unfinished recovery rather than credited as complete undo.
    (root/'Archive/alpha.txt').write_bytes(b'alpha\r\n')
    retried = M.undo_mission(restarted, result['mission_id'])
    assert retried['status']=='conflict' and not retried['success']
    assert not M.resume_mission(restarted, mission_id=result['mission_id'])['success']


def test_owner_edited_report_is_never_quarantined(tmp_path):
    agent, root, result = report(tmp_path)
    owner = b'# OWNER report\r\n'; (root/'MISSION_REPORT.md').write_bytes(owner)
    undone = M.undo_mission(agent, result['mission_id'])
    assert undone['status']=='conflict'
    assert (root/'MISSION_REPORT.md').read_bytes()==owner
    pending = agent.k.store.get('working', 'MISSION|'+result['mission_id'])
    assert not pending['stages'][-1].get('partial_undo')


# Ordinary intent preservation and durable conflict publication.
def test_implicit_compound_refusal_never_dispatches_mission(tmp_path, monkeypatch):
    from xaip.planning import mission_planner
    root = tmp_path / 'work'
    root.mkdir()
    (root / 'a.txt').write_bytes(b'owner\r\n')
    def forbidden_dispatch(*args, **kwargs):
        raise AssertionError('ordinary task dispatched an unrequested outcome mission')
    monkeypatch.setattr(mission_planner, 'pursue_mission', forbidden_dispatch)
    result = XAIP(0).projectx("Organize this folder and don't rename Python files then encrypt everything.",
        root_dir=root, mode='plan')
    assert result['status'] == 'clarification_required' and result['intent']['unsupported']
    assert (root / 'a.txt').read_bytes() == b'owner\r\n'


@pytest.mark.parametrize('opening', ['outcome:', 'goal:'])
def test_explicit_outcome_envelope_still_derives_nonpersistent_mission(tmp_path, opening):
    brain = tmp_path / 'brain'
    XAIP(0).init_brain_workspace(brain)
    agent = XAIP.open_brain(brain)
    root = tmp_path / 'work'
    root.mkdir()
    (root / 'a.txt').write_bytes(b'owner\r\n')
    before = agent.k.state_hash()
    result = agent.projectx(opening + ' move "a.txt" into "Notes" then inspect files', root_dir=root, mode='plan')
    assert result['status'] == 'planned' and result['success'] and len(result['spec']['stages']) == 2
    assert agent.k.state_hash() == before
    assert (root / 'a.txt').read_bytes() == b'owner\r\n' and not (root / 'Notes').exists()


import copy
import pytest
from xaip import XAIP
from xaip.planning import mission_planner as M


def test_final_conflict_checkpoint_contains_reason_before_interruption(tmp_path,monkeypatch):
    brain=tmp_path/'brain';XAIP(392).init_brain_workspace(brain);agent=XAIP.open_brain(brain)
    root=tmp_path/'work';root.mkdir();(root/'docs').mkdir()
    (root/'docs/local.md').write_bytes(b'Policy: keep local records.\r\n')
    (root/'memo.txt').write_bytes(b'authored memo\r\n')
    initial=M.pursue_mission(agent,'outcome move "memo.txt" to "Filed" then compose report',root_dir=root)
    assert initial['success'];original=copy.deepcopy(initial['plan'])
    owner=b'owner edited memo\r\n';(root/'Filed/memo.txt').write_bytes(owner)
    real=M._save_mission
    class InterruptedAfterPublication(RuntimeError): pass
    def publish_then_interrupt(current,pending):
        real(current,pending)
        last=current.k.store.get('working',pending['events'][-1]['key'])
        if (last['kind']=='undo_stage' and last['detail']['stage_id']=='stage_1'
                and last['detail']['result']['status']=='conflict'):
            raise InterruptedAfterPublication('stop after the durable conflict boundary')
    monkeypatch.setattr(M,'_save_mission',publish_then_interrupt)
    with pytest.raises(InterruptedAfterPublication): M.undo_mission(agent,initial['mission_id'])
    restarted=XAIP.open_brain(brain);pending=M._load_mission(restarted,initial['mission_id'],writable=False)
    assert pending['status']=='pending_checkpoint' and pending['undo_requested']
    assert pending['clarification']=='Undo found intervening owner edits; those exact bytes were preserved.'
    assert pending['stages'][0]['undo']['status']=='conflict'
    assert pending['stages'][-1]['partial_undo']['status']=='report_quarantined'
    assert [p['result'] for p in pending['stages']]==[p['result'] for p in original]
    assert (root/'Filed/memo.txt').read_bytes()==owner
    assert not (root/'MISSION_REPORT.md').exists()
    assert not M.resume_mission(restarted,mission_id=initial['mission_id'])['success']
