"""Transactional local lifecycle with retained, independently grounded campaigns.

Filesystem restoration uses the existing checked containment transaction. As
with other workspace operations, callers must exclusively own their roots.
"""
from __future__ import annotations

from collections.abc import Sequence
import copy
from pathlib import Path
import re

from xaip.cognition.autopilot import batch_restore, valid_autopilot_receipt, _batch_root
from xaip.cognition.compaction import compaction_threshold
from xaip.cognition.diagnosis import valid_diagnosis_receipt
from xaip.directory_perception import (containment_from_directory, function_name,
    checked_python_source, checked_python_function_tests)
from xaip.instructions import capture_agent, restore_agent
from xaip.kernel.kernel import canon, sha, normalize_auth_key, _check_json
from xaip.language.writer import seal_document, _text, _provenance
from xaip.module_audit import valid_audit_receipt
from xaip.python_tools import known_concepts, known_tools


SCHEMA = 'xaip-sovereign-cycle-v1'
_FIELDS = {'schema', 'campaign', 'success', 'projects_completed', 'project_reports',
           'compaction', 'triage', 'verification', 'hazards_before', 'hazards_after',
           'contracts_satisfied', 'transferred_concepts_used', 'report_path',
           'report_sha256', 'tick', 'evidence', 'retained_sha256', 'run_id', 'sha256'}

_PROTECTED = {'xaip_core', 'project_x', 'archive'}
_DEVICES = {'con', 'prn', 'aux', 'nul', 'conin$', 'conout$'}
_DEVICES.update(f'{prefix}{index}' for prefix in ('com', 'lpt')
                for index in '123456789¹²³')


def _relative(value):
    """Validate a report path without importing the environment implementation."""
    if not isinstance(value, str) or not value:
        raise PermissionError('file paths must be nonempty relative strings')
    value = value.replace('\\\\', '/')
    parts = value.split('/')
    for part in parts:
        if (not part or part in ('.', '..') or part.rstrip(' .') != part
                or any(ord(char) < 32 or char in '<>:"|?*\\\\/' for char in part)
                or part.casefold() in _PROTECTED
                or part.split('.')[0].casefold() in _DEVICES):
            raise PermissionError(f'unsafe sandbox path component: {part!r}')
    return '/'.join(parts)


def _direct(value):
    return {key: item for key, item in value.items() if key != 'state_hash'}


def _hash(value):
    return isinstance(value, str) and re.fullmatch('[a-f0-9]{64}', value) is not None


def _strings(value):
    return (isinstance(value, list) and all(isinstance(item, str) and item for item in value)
            and value == sorted(set(value)))


def _report_path(value):
    if value is None:
        return None
    if isinstance(value, Path):
        value = value.as_posix()
    if (not isinstance(value, str) or '\\' in value or value != value.strip()
            or Path(value).suffix.lower() != '.md'):
        raise ValueError('report_path must be a safe relative Markdown path')
    value = _relative(value)
    if Path(value).name.casefold() == 'readme.md':
        raise ValueError('report cannot replace a read-only contract source')
    return value


def _valid_compaction(value):
    if not isinstance(value, dict) or value.get('schema') != 'xaip-memory-compaction-v1':
        return False
    compaction_threshold(value['min_reliability'])
    if type(value['learning_enabled']) is not bool or type(value['tick']) is not int:
        return False
    for key in ('invalidated_tools', 'invalidated_rskills', 'updated_playbooks',
                'would_invalidate_tools', 'would_invalidate_rskills', 'would_update_playbooks'):
        if not _strings(value.get(key)):
            return False
    if value['learning_enabled']:
        return value.get('sha256') == sha(canon({k: v for k, v in value.items() if k != 'sha256'}))
    return not any(value[key] for key in ('invalidated_tools', 'invalidated_rskills', 'updated_playbooks'))


def valid_sovereign_receipt(receipt):
    """Check finite receipt structure and all measured success claims."""
    try:
        if not isinstance(receipt, dict) or set(receipt) not in (_FIELDS, _FIELDS | {'workflow_evidence'}):
            return False
        if 'workflow_evidence' in receipt:
            from xaip.cognition.workflow_learning import valid_evidence
            if not valid_evidence(receipt['workflow_evidence']):
                return False
        _check_json(receipt)
        if (receipt['schema'] != SCHEMA or receipt['success'] is not True
                or receipt['contracts_satisfied'] is not True
                or not isinstance(receipt['campaign'], str)
                or re.fullmatch('[a-zA-Z0-9_-]+', receipt['campaign']) is None
                or receipt['campaign'].casefold() == 'latest'
                or not _hash(receipt['run_id']) or type(receipt['tick']) is not int
                or not 0 <= receipt['tick'] <= 2**63 - 1
                or receipt['sha256'] != sha(canon({k: v for k, v in receipt.items() if k != 'sha256'}))):
            return False
        reports = receipt['project_reports']
        if (not isinstance(reports, list) or not 1 <= len(reports) <= 8
                or type(receipt['projects_completed']) is not int
                or receipt['projects_completed'] != len(reports)
                or len(receipt['triage']) != len(reports) or len(receipt['verification']) != len(reports)
                or not _valid_compaction(receipt['compaction'])):
            return False
        roots, earlier, transferred = [], set(), set()
        for index, report in enumerate(reports):
            if not _batch_root(report['root']):
                return False
            root = Path(report['root'])
            if any(root == old or root in old.parents or old in root.parents for old in roots):
                return False
            roots.append(root)
            autopilot = _direct(report['autopilot'])
            if not valid_autopilot_receipt(autopilot) or autopilot['success'] is not True:
                return False
            if autopilot['project'] != report['project'] or autopilot['report_path'] is not None:
                return False
            used = sorted({key for event in autopilot['repair'].get('repair_executions', [])
                           if event.get('success') for key in event.get('credited_concept_ids', [])} & earlier)
            if used != report['transferred_concepts_used']:
                return False
            transferred.update(used)
            earlier.update(autopilot['concepts_mined'])
            if report['distillation'] is not None:
                earlier.update(report['distillation']['concept_ids'])
            for field in ('triage', 'verification'):
                stage = receipt[field][index]
                if (stage['root'] != str(root) or not valid_diagnosis_receipt(stage['diagnosis'])
                        or stage['diagnosis']['root'] != str(root)
                        or not all(valid_audit_receipt(audit) for audit in stage['audits'])):
                    return False
            verified = receipt['verification'][index]
            if verified['unsatisfied_predicates'] != [] or verified['diagnosis']['unsatisfied_predicates'] != []:
                return False
        if receipt['transferred_concepts_used'] != sorted(transferred):
            return False
        for field, stage in [('hazards_before', 'triage'), ('hazards_after', 'verification')]:
            if (type(receipt[field]) is not int or receipt[field] != sum(len(a['hazards'])
                    for project in receipt[stage] for a in project['audits'])):
                return False
        if _report_path(receipt['report_path']) != receipt['report_path']:
            return False
        if (receipt['report_sha256'] is not None if receipt['report_path'] is None
                else not _hash(receipt['report_sha256'])):
            return False
        hashes = receipt['retained_sha256']
        if not isinstance(hashes, dict) or not hashes or not _strings(receipt['evidence']):
            return False
        prefix = 'working/SOVEREIGN_EVIDENCE|' + receipt['run_id'] + '|'
        if any(not key.startswith(prefix) or not _hash(digest) for key, digest in hashes.items()):
            return False
        return receipt['evidence'] == sorted(hashes)
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError, PermissionError):
        return False


def valid_sovereign_references(agent, receipt):
    """Require the exact retained records; latest pointers are never evidence."""
    if not valid_sovereign_receipt(receipt):
        return False
    prefix = 'SOVEREIGN_EVIDENCE|' + receipt['run_id'] + '|'
    expected = {'compaction': receipt['compaction'], 'triage': receipt['triage'],
                'verification': receipt['verification'], 'projects': receipt['project_reports']}
    if 'workflow_evidence' in receipt:
        from xaip.cognition.workflow_learning import valid_references
        records = agent.k.store.get('working', prefix + 'workflow_records')
        if not isinstance(records, dict) or not valid_references(agent, receipt['workflow_evidence'], records):
            return False
        expected['workflow_evidence'] = receipt['workflow_evidence']
    for label, value in expected.items():
        location = 'working/' + prefix + label
        if (location not in receipt['retained_sha256']
                or agent.k.store.get('working', prefix + label) != value):
            return False
    for location, digest in receipt['retained_sha256'].items():
        namespace, key = location.split('/', 1)
        value = agent.k.store.get(namespace, key)
        if value is None or sha(canon(value)) != digest:
            return False
    if receipt['report_path'] is not None:
        doc = agent.k.store.get('working', prefix + 'document')
        if (not isinstance(doc, dict) or doc.get('sha256') != receipt['report_sha256']
                or doc.get('output_path') != receipt['report_path']
                or doc.get('root') != receipt['project_reports'][-1]['root']):
            return False
    return True


def _verified_predicate(zone, check, files):
    """Bind each Python contract to that source file's checked sibling directory."""
    if check['check'] not in ('py_syntax_valid', 'py_function_tests'):
        return zone._predicate(check)
    data = files.get(check['path'])
    if data is None:
        return False
    parent = Path(check['path']).parent
    resolver = {}
    for name, content in sorted(files.items()):
        path = Path(name)
        if (path.parent != parent or path.suffix != '.py' or not function_name(path.stem)
                or path.name.casefold().startswith('test_')):
            continue
        try:
            source = content.decode('utf-8-sig')
        except UnicodeError:
            continue
        if len(source) <= 1_000_000:
            resolver[path.stem] = source
    try:
        if check['check'] == 'py_function_tests':
            return checked_python_function_tests(data, check['function'], check['tests'], resolver)
        checked_python_source(data.decode('utf-8-sig'), resolver)
        return True
    except (ValueError, UnicodeError, TypeError, RecursionError):
        return False


def _audit(agent, zone, auth_key, *, verify=False):
    before = zone.snapshot_zone(auth_key=auth_key)
    diagnosis = _direct(agent.explain_failure(zone.root, auth_key=auth_key))
    audits = []
    for name in sorted(before['files']):
        path = Path(name)
        if (path.suffix.lower() != '.py' or path.name.lower().startswith('test_')
                or path.name.lower().endswith('_test.py')
                or any(part.startswith('_') for part in path.parts)):
            continue
        audits.append(_direct(agent.audit_module(zone.root / name, root_dir=zone.root)))
    after = zone.snapshot_zone(auth_key=auth_key)
    if before['zone_sha256'] != after['zone_sha256']:
        raise RuntimeError('sovereign triage or audit changed project files')
    result = {'root': str(zone.root), 'diagnosis': diagnosis, 'audits': audits}
    if verify:
        result['predicates_verified'] = sorted(zone._spec['predicates'])
        result['unsatisfied_predicates'] = sorted(name for name, check in zone._spec['predicates'].items()
                                                if not _verified_predicate(zone, check, after['files']))
    return result


def _dossier(receipt):
    evidence = receipt['evidence']
    lines = ['# Sovereign cycle ' + _text(receipt['campaign']), '',
             'Projects completed: ' + str(receipt['projects_completed']) + '.',
             'All checked contracts satisfied: true.',
             'Boundary hazards before: ' + str(receipt['hazards_before']) + '.',
             'Boundary hazards after: ' + str(receipt['hazards_after']) + '.',
             'Boundary audits cover the finite probes recorded below.', _provenance(evidence), '',
             '## Memory hygiene', '', _text(canon(receipt['compaction'])), _provenance(evidence), '',
             '## Triage, repair and verification', '']
    for before, report, after in zip(receipt['triage'], receipt['project_reports'], receipt['verification']):
        lines.extend(['### ' + _text(report['project']), '', 'Project: ' + _text(report['root']),
            'Initial unsatisfied predicates: ' + _text(canon(before['diagnosis']['unsatisfied_predicates'])),
            'Repair steps: ' + str(report['autopilot']['repair']['steps']),
            'Transferred concepts: ' + _text(canon(report['transferred_concepts_used'])),
            'Verified predicates: ' + _text(canon(after['predicates_verified'])), _provenance(evidence), ''])
    workflow = receipt.get('workflow_evidence')
    if workflow is not None:
        lines.extend(['## Workflow Evidence', '',
            'Epistemic status: ' + _text(workflow['epistemic_status']),
            'Contested claims: ' + _text(canon(workflow['contested'])),
            'Postconditions: ' + _text(canon(workflow.get('postconditions', []))),
            'Relational results: ' + _text(canon([m['content']['rows'] for m in workflow['matches'] if m['kind'] == 'RELATION'])),
            'Extracted preconditions: ' + _text(canon(workflow['preconditions'])),
            _provenance(workflow['evidence']), ''])
    return seal_document('\n'.join(lines))


def run_sovereign_cycle(agent, project_dirs, campaign_name='sovereign_cycle', max_exercises=2,
                        min_reliability=0.5, report_path='SOVEREIGN_REPORT.md',
                        rollback_on_failure=True, auth_key=None, max_candidates=None, oracle_fn=None, table_analysis=None):
    """Compact, diagnose, engineer, verify, and retain one bounded campaign."""
    from xaip.directory_perception import validate_directory_max_candidates
    validate_directory_max_candidates(max_candidates)
    agent.k.store.verify_integrity()
    agent._validate_task_invocation(campaign_name, 'adaptive', 25, True, 1, True, rollback_on_failure)
    if campaign_name.casefold() == 'latest':
        raise ValueError('latest is reserved for the latest sovereign cycle')
    names = [key.removeprefix('SOVEREIGN_CYCLE|') for key in agent.k.store.keys('working', 'SOVEREIGN_CYCLE|')]
    if any(name != campaign_name and name.casefold() == campaign_name.casefold() for name in names):
        raise ValueError('campaign name conflicts with a recorded spelling')
    normalize_auth_key(auth_key)
    compaction_threshold(min_reliability)
    if type(max_exercises) is not int:
        raise TypeError('max_exercises must be an integer')
    if not 0 <= max_exercises <= 16:
        raise ValueError('max_exercises must be between 0 and 16')
    report_path = _report_path(report_path)
    if isinstance(project_dirs, (Path, str)):
        project_dirs = [project_dirs]
    if not isinstance(project_dirs, Sequence) or isinstance(project_dirs, (bytes, bytearray)):
        raise TypeError('project_dirs must be a path or a sequence of paths')
    if not 1 <= len(project_dirs) <= 8:
        raise ValueError('project_dirs must contain between 1 and 8 projects')
    if table_analysis is not None and len(project_dirs) != 1:
        raise ValueError('explicit table_analysis is scoped to one project; analyze each project with autopilot')
    zones = []
    for root in project_dirs:
        if not isinstance(root, (Path, str)) or isinstance(root, str) and not root.strip():
            raise TypeError('each project must be a nonempty path')
        zone = containment_from_directory(root, auth_key=auth_key, agent=agent,
                                          max_candidates=max_candidates)
        if any(zone.root == old.root or zone.root in old.root.parents or old.root in zone.root.parents for old in zones):
            raise ValueError('projects must be distinct and non-overlapping')
        agent._enforce_zone_epoch(zone, auth_key)
        if report_path is not None:
            target = zone._path(report_path)
            if target.exists() and not target.is_file():
                raise PermissionError('report destination must be a regular file')
            if any(parent.exists() and not parent.is_dir() for parent in target.parents
                   if parent != zone.root and parent.is_relative_to(zone.root)):
                raise PermissionError('report parent must be a directory')
            # Reserve both contract targets and their read-only upstream inputs.
            # Checked workspaces reserve case variants on every host.
            checks = list(zone._spec['predicates'].values())
            checks.extend(operation for operations in zone._spec['actions'].values()
                          for operation in operations)
            path_fields = ('path', 'source_json', 'input_path', 'output_path',
                           'py_path', 'csv_path', 'json_path', 'src', 'dst')
            if any(isinstance(check.get(field), str)
                   and check[field].casefold() == report_path.casefold()
                   for check in checks for field in path_fields):
                raise ValueError('report collides with a contract target or input')
        zones.append(zone)
    state = capture_agent(agent)
    snapshots = [(zone, copy.deepcopy(zone.__dict__), zone.snapshot_zone(auth_key=auth_key)) for zone in zones]
    run_id = sha(canon([campaign_name, agent.k.full_hash(), [str(z.root) for z in zones]]))
    prefix = 'SOVEREIGN_EVIDENCE|' + run_id + '|'
    reports, triage, verification, retained, earlier, transferred = [], [], [], {}, set(), set()
    pending_inquiry = None

    def retain(label, value):
        key = prefix + label
        value = copy.deepcopy(value)
        agent.k.store.write('WORKSPACE', 'working', key, value, 'sovereign_evidence_retained',
                            ['sovereign_cycle:' + campaign_name])
        retained['working/' + key] = sha(canon(value))

    try:
        compaction = _direct(agent.compact_memory(min_reliability=min_reliability))
        retain('compaction', compaction)
        for index, location in enumerate(compaction.get('record_hashes', {})):
            namespace, key = location.split('/', 1)
            retain('compacted_' + str(index), agent.k.store.get(namespace, key))
        triage = [_audit(agent, zone, auth_key) for zone in zones]
        retain('triage', triage)
        for index, zone in enumerate(zones, 1):
            project_name = campaign_name + '_' + run_id[:12] + '_' + str(index)
            result = agent.autopilot(zone.root, project_name, max_exercises=max_exercises,
                                     report_path=None, rollback_on_failure=True, auth_key=auth_key,
                                     **({} if max_candidates is None else {"max_candidates": max_candidates}),
                                     **({} if table_analysis is None else {'table_analysis': table_analysis}),
                                     **({} if oracle_fn is None else {'oracle_fn': oracle_fn}))
            if result.get('status') == 'ambiguous':
                pending_inquiry = result.get('pending_inquiry')
            if not isinstance(result, dict) or result.get('success') is not True:
                raise RuntimeError('sovereign project repair did not succeed: ' + str(zone.root))
            distillation = None
            if result['repair'].get('distillation') is not None:
                distillation = agent.distill_experience(zone.root, project_name, auth_key=auth_key)
            consolidation = agent.consolidate()
            used = sorted({key for event in result['repair'].get('repair_executions', []) if event.get('success')
                           for key in event.get('credited_concept_ids', [])} & earlier)
            reports.append({'root': str(zone.root), 'project': project_name, 'autopilot': result,
                            'distillation': distillation, 'consolidation': consolidation,
                            'transferred_concepts_used': used})
            earlier.update(result['concepts_mined'])
            if distillation is not None:
                earlier.update(distillation['concept_ids'])
            transferred.update(used)
            retain('task_' + str(index), agent.k.store.get('working', 'TASK|' + project_name.lower()))
        retain('projects', reports)
        retain('memory', {'concepts': known_concepts(agent), 'tools': known_tools(agent)})
        verification = [_audit(agent, zone, auth_key, verify=True) for zone in zones]
        if any(value['unsatisfied_predicates'] or value['diagnosis']['unsatisfied_predicates'] for value in verification):
            raise RuntimeError('post-repair verification found unsatisfied contracts')
        retain('verification', verification)
        receipt = {'schema': SCHEMA, 'campaign': campaign_name, 'run_id': run_id, 'success': True,
            'projects_completed': len(reports), 'project_reports': reports, 'compaction': compaction,
            'triage': triage, 'verification': verification,
            'hazards_before': sum(len(a['hazards']) for v in triage for a in v['audits']),
            'hazards_after': sum(len(a['hazards']) for v in verification for a in v['audits']),
            'contracts_satisfied': True, 'transferred_concepts_used': sorted(transferred),
            'report_path': report_path, 'report_sha256': None, 'tick': agent.k.clock,
            'evidence': sorted(retained), 'retained_sha256': dict(retained)}
        receipt['workflow_evidence'] = agent.workflow_evidence()
        from xaip.cognition.workflow_learning import valid_references
        if not valid_references(agent, receipt['workflow_evidence']):
            raise RuntimeError('invalid workflow evidence')
        retain('workflow_evidence', receipt['workflow_evidence'])
        retain('workflow_records', {location: agent.k.store.get(*location.split('/', 1))
                                   for location in receipt['workflow_evidence']['evidence']})
        if report_path is not None:
            document = _dossier(receipt)
            zones[-1]._write(report_path, document['content'].encode('utf-8'))
            receipt['report_sha256'] = document['sha256']
            retain('document', {'title': 'Sovereign cycle ' + campaign_name, 'sha256': document['sha256'],
                'output_path': report_path, 'root': str(zones[-1].root), 'evidence': list(receipt['evidence'])})
        receipt['evidence'], receipt['retained_sha256'] = sorted(retained), dict(retained)
        receipt['tick'] = agent.k.clock
        receipt['sha256'] = sha(canon(receipt))
        if not valid_sovereign_references(agent, receipt):
            raise RuntimeError('invalid sovereign cycle evidence')
        publish_state = capture_agent(agent)
        try:
            for key in ('SOVEREIGN_CYCLE|' + campaign_name, 'SOVEREIGN_CYCLE|latest'):
                agent.k.store.write('WORKSPACE', 'working', key, receipt, 'sovereign_cycle_completed', receipt['evidence'])
        except BaseException:
            restore_agent(agent, publish_state)
            raise
        return copy.deepcopy(dict(receipt, state_hash=agent.k.state_hash()))
    except BaseException as exc:
        errors = batch_restore(agent, state, snapshots, auth_key) if rollback_on_failure else []
        if not isinstance(exc, Exception):
            raise
        if pending_inquiry is not None and not errors:
            agent.k.store.write('WORKSPACE', 'working', 'PENDING_INQUIRY', pending_inquiry,
                                'inquiry_pending', ['synthesis:' + pending_inquiry['tool_name']])
            return {'schema': SCHEMA, 'campaign': campaign_name, 'success': False, 'status': 'ambiguous',
                    'pending_inquiry': pending_inquiry, 'rolled_back': rollback_on_failure,
                    'state_hash': agent.k.state_hash()}
        return {'schema': SCHEMA, 'campaign': campaign_name, 'success': False,
            'projects_completed': 0 if rollback_on_failure else len(reports), 'project_reports': copy.deepcopy(reports),
            'contracts_satisfied': False, 'transferred_concepts_used': [] if rollback_on_failure else sorted(transferred),
            'rolled_back': rollback_on_failure and not errors, 'rollback_errors': errors,
            'error': {'type': type(exc).__name__, 'message': str(exc)},
            'evidence': [], 'tick': agent.k.clock, 'state_hash': agent.k.state_hash()}
