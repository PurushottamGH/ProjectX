"""Reproducible migration-copy and owner-authorized live Cycle 6 verification.

This development utility preserves an untouched source-brain copy before any
candidate migration. It never includes the integrity key or its digest in reports.
The live mode is scheduled by the release controller only after the other gates.
"""
import argparse
import hashlib
import hmac
import json
from pathlib import Path
import shutil
import sys

CORE = Path(__file__).resolve().parents[2]
PROJECT = CORE.parent
if '--installed' not in sys.argv:
    sys.path.insert(0, str(CORE / 'src'))

from xaip import XAIP, __version__
from xaip.cognition import brain_workspace
from xaip.cognition.knowledge_identity import migrate_knowledge
from xaip.kernel.kernel import Kernel, canon


def inside(path):
    path = Path(path).resolve()
    if not path.is_relative_to(PROJECT) or path == PROJECT:
        raise ValueError('verification artifacts must remain inside ProjectX')
    return path


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def tree(root):
    files, directories = {}, []
    for path in sorted(root.rglob('*')):
        if path.is_symlink() or path.stat().st_file_attributes & 0x400:
            raise ValueError('verification input contains a link or reparse point')
        relative = path.relative_to(root).as_posix()
        if path.is_dir():
            directories.append(relative)
        elif path.name != '.brain-key':
            files[relative] = digest(path)
    return {'files': files, 'directories': directories}


def preserved_records(agent):
    return {namespace + '/' + key: hashlib.sha256(canon(agent.k.store.get(namespace, key)).encode()).hexdigest()
            for namespace, prefix in [('semantic', 'FACT|'), ('semantic', 'RELATION|'),
                                      ('working', 'KNOWLEDGE_INGEST|')]
            for key in agent.k.store.keys(namespace, prefix)}


def runtime_fingerprint():
    root = Path(sys.modules['xaip'].__file__).resolve().parent
    files = {path.relative_to(root).as_posix(): digest(path) for path in sorted(root.rglob('*'))
             if path.is_file() and path.suffix in ('.py', '.json')}
    return {'root': str(root), 'version': __version__,
            'sha256': hashlib.sha256(canon(files).encode()).hexdigest(), 'files': len(files)}


def claim_summary(answer):
    return {'status': answer.get('status'), 'epistemic_status': answer.get('epistemic_status'),
            'contradictions': [{'subject': group.get('subject'),
                                'values': [claim.get('value') for claim in group.get('claims', [])]}
                               for group in answer.get('contradictions', [])],
            'authoritative_value': (answer.get('authoritative_claim') or {}).get('value'),
            'superseded_values': [claim.get('value') for claim in answer.get('superseded_claims', [])]}


def verify_source(source):
    key = brain_workspace._key(source)
    metadata = Kernel.read_checkpoint(source / 'brain.json', auth_key=key)['extra']
    if metadata.get('brain_root') != str(source):
        raise ValueError('source brain has an unexpected authenticated root binding')
    if not brain_workspace.verify_dossier(source / 'BRAIN_STATUS.md', key):
        raise ValueError('source dossier authentication failed')
    for field, name in [('status_sha256', 'BRAIN_STATUS.md'), ('inbox_sha256', 'inbox_state.json')]:
        if metadata.get(field) != digest(source / name):
            raise ValueError('source checkpoint does not bind its actual metadata')
    return metadata


def run_cycle(brain, report):
    before_open = tree(brain)
    readonly = XAIP.open_brain(brain, read_only=True)
    preview = migrate_knowledge(readonly, brain, read_only=True)
    if tree(brain) != before_open:
        raise AssertionError('read-only opening changed the brain')
    report['readonly_migration'] = {'unchanged': True, 'active_claims': len(preview['active_claim_ids']),
                                    'aliases': len(preview['aliases'])}
    originals = preserved_records(readonly)
    agent = XAIP.open_brain(brain)
    migration = migrate_knowledge(agent, brain)
    if any(preserved_records(agent).get(key) != value for key, value in originals.items()):
        raise AssertionError('migration rewrote original authenticated records')
    before_policy = agent.query_knowledge('max retry limit')
    groups = [g for g in before_policy.get('contradictions', [])
              if {str(c.get('value')) for c in g.get('claims', [])} == {'3', '7'}]
    if len(groups) != 1 or len(groups[0]['claims']) != 2:
        raise AssertionError('migrated policy must expose exactly two distinct 3/7 claims')
    report['migration'] = {'active_claims': len(migration['active_claim_ids']), 'aliases': len(migration['aliases']),
                           'original_records_preserved': len(originals), 'policy_before_resolution': claim_summary(before_policy)}

    target = brain / 'inbox/projects/cycle6_messy_drop'
    if target.exists():
        raise FileExistsError('Cycle 6 target already exists; preserve it and select an explicit continuation')
    target.mkdir()
    (target / 'empty').mkdir()
    (target / 'safe_project').mkdir()
    authored = {'notes.txt': b'Owner-authored Cycle 6 notes\n', 'agenda.md': b'# Local agenda\n',
                'items.csv': b'item,quantity\npen,2\n', 'backup.zip': b'owner retained backup bytes\n',
                'safe_project/main.py': b'from helper import value\nprint(value)\n',
                'safe_project/helper.py': b'value = 6\n'}
    for relative, value in authored.items():
        (target / relative).write_bytes(value)
    original_tree = tree(target)
    request = "Organize this folder, keep every backup, don't rename Python files, and summarize what changed."
    whole_before_plan = tree(brain)
    state_before_plan = agent.k.state_hash()
    planned = agent.projectx(request, root_dir=target, mode='plan')
    if planned['status'] != 'planned' or tree(brain) != whole_before_plan or agent.k.state_hash() != state_before_plan:
        raise AssertionError('Cycle 6 planning was not a nonpersistent successful plan')
    committed = agent.projectx(request, root_dir=target)
    if committed['status'] != 'completed' or not committed.get('tx_id'):
        raise AssertionError('Cycle 6 conversational task did not commit verified effects')
    if tree(target) == original_tree:
        raise AssertionError('Cycle 6 reported completion without observable effects')
    for relative in ('backup.zip', 'safe_project/main.py', 'safe_project/helper.py'):
        if (target / relative).read_bytes() != authored[relative]:
            raise AssertionError('Cycle 6 changed a preserved backup or project dependency')
    reopened = XAIP.open_brain(brain)
    restarted_hash = reopened.k.state_hash()
    if XAIP.open_brain(brain).k.state_hash() != restarted_hash:
        raise AssertionError('Repeated restart duplicated reconciliation or learning')
    restored = reopened.projectx('Undo the last action.', root_dir=target)
    if restored['status'] != 'undone' or tree(target) != original_tree:
        raise AssertionError('Cycle 6 restart and conversational undo did not restore the exact original tree')
    report['cycle6'] = {'request': request, 'target': str(target), 'transaction_id': committed['tx_id'],
                         'actual_effects': committed.get('plan', {}).get('actions', []),
                         'evidence': committed['evidence'], 'nonpersistent_plan': True,
                         'restart_idempotent': True, 'restart_exact_undo': True,
                         'original_tree': original_tree, 'restored_tree': tree(target)}

    resolved = reopened.resolve_contradiction('max retry limit', '7', authority='policy_v2.md',
                                              reason='Owner approved Phase 34 policy_v2 selection')
    answer = XAIP.open_brain(brain).query_knowledge('max retry limit')
    if (resolved.get('status') != 'resolved' or answer.get('epistemic_status') != 'authoritative_claim'
            or str((answer.get('authoritative_claim') or {}).get('value')) != '7'
            or {str(c.get('value')) for c in answer.get('superseded_claims', [])} != {'3'}
            or answer.get('contradictions')):
        raise AssertionError('Cycle 6 resolution did not preserve the superseded contextual claim')
    final_agent = XAIP.open_brain(brain)
    if any(preserved_records(final_agent).get(key) != value for key, value in originals.items()):
        raise AssertionError('Cycle 6 changed original authenticated provenance records')
    report['policy_resolution'] = claim_summary(answer)
    report['authenticated_restart'] = brain_workspace.verify_dossier(brain / 'BRAIN_STATUS.md', brain_workspace._key(brain))
    if not report['authenticated_restart']:
        raise AssertionError('final brain dossier authentication failed')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('copy', 'live'))
    parser.add_argument('--source', type=Path, default=PROJECT / 'brain')
    parser.add_argument('--artifacts', type=Path, required=True)
    parser.add_argument('--installed', action='store_true', help='Verify the installed package with its own interpreter.')
    args = parser.parse_args(argv)
    source, artifacts = inside(args.source), inside(args.artifacts)
    if args.mode == 'live' and not args.installed:
        raise ValueError('live verification requires the verified installed package')
    if args.installed and __version__ != '18.0.0':
        raise ValueError('the installed runtime is not the Phase 34 version')
    if artifacts.is_relative_to(source) or source.is_relative_to(artifacts):
        raise ValueError('verification artifacts and source brain must be disjoint')
    artifacts.mkdir(parents=True, exist_ok=False)
    report = {'schema': 'projectx-phase34-live-verification-v1', 'mode': args.mode,
              'source': str(source), 'success': False}
    report['runtime'] = runtime_fingerprint()
    original_tree = tree(source)
    report['source_before'] = original_tree
    try:
        metadata = verify_source(source)
        preserved = artifacts / 'original_brain'
        shutil.copytree(source, preserved)
        if tree(preserved) != original_tree or not hmac.compare_digest(brain_workspace._key(preserved), brain_workspace._key(source)):
            raise AssertionError('source brain copy did not preserve original bytes')
        report['preserved_source_copy'] = str(preserved)
        if args.mode == 'copy':
            brain = artifacts / 'candidate_brain'
            shutil.copytree(preserved, brain)
            key = brain_workspace._key(brain)
            candidate = XAIP.restore(brain / 'brain.json', auth_key=key)
            report['original_policy'] = claim_summary(candidate.query_knowledge('max retry limit'))
            originals = preserved_records(candidate)
            # Establish source identities from the authenticated former root
            # before rebinding its byte-identical disposable copy. A plain path
            # rename must never invent authority to equate unrelated sources.
            brain_workspace.bind_projectx(candidate, source, key)
            known_identity = migrate_knowledge(candidate, source)
            if preserved_records(candidate) != originals:
                raise AssertionError('copy source-identity migration rewrote original records')
            report['authenticated_copy_mapping'] = {'former_root': str(source),
                'aliases': len(known_identity['aliases']), 'source_bytes_verified': True}
            # Rebind only the disposable, already authenticated copy. Preserve
            # the original root-bound checkpoint and signed receipts separately.
            candidate.checkpoint(brain / 'brain.json', auth_key=key, extra=dict(metadata, brain_root=str(brain)))
        else:
            brain = source
        run_cycle(brain, report)
        if args.mode == 'copy' and (tree(source) != original_tree or not hmac.compare_digest(
                brain_workspace._key(source), brain_workspace._key(preserved))):
            raise AssertionError('migration-copy verification changed the live source')
        report['source_unchanged'] = tree(source) == original_tree
        report['runtime_stable'] = runtime_fingerprint() == report['runtime']
        if not report['runtime_stable']:
            raise AssertionError('runtime files changed during verification')
        report['success'] = True
    except Exception as error:
        report['error'] = type(error).__name__ + ': ' + str(error)
        raise
    finally:
        (artifacts / 'verification.json').write_text(json.dumps(report, indent=2, sort_keys=True), encoding='utf-8')
    print(json.dumps({key: report[key] for key in ('mode', 'success', 'source_unchanged', 'authenticated_restart')}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
