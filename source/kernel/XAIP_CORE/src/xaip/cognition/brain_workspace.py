"""Persistent local inbox maintenance with a single disk/memory transaction.

Workspace owners keep the local authentication key private and exclusively own
the directory. Transactions roll back exceptions; they are not crash journals.
"""
import copy
import hashlib
import hmac
import json
import os
import base64
from pathlib import Path

from xaip.instructions import capture_agent, restore_agent
from xaip.python_tools import atomic_bytes, proposal_containment_zone
from xaip.kernel.kernel import canon, normalize_auth_key

STAGES = ('documents','proposals','tables','projects','consolidation','status','checkpoint')


def _root(path, exists=True):
    from xaip.cli import _checked_path
    return _checked_path(path,writing=True,directory=True,must_exist=exists)


def _key(root, auth_key=None):
    from xaip.cli import _checked_path
    if auth_key is not None: return normalize_auth_key(auth_key)
    path=_checked_path(root/'.brain-key',must_exist=True)
    key=path.read_bytes()
    if len(key)!=32: raise ValueError('invalid local brain authentication key')
    return key


def _zone(root):
    from xaip.cli import _checked_path
    from xaip import computer_tools
    pending=[(root,0)];entries=files=inbox_bytes=generated_bytes=0
    generated={'brain.json':16000000,'BRAIN_STATUS.md':8000000,'inbox_state.json':1000000,'.brain-key':32}
    while pending:
        directory,depth=pending.pop()
        if depth>16: raise ValueError('brain inventory depth bound exceeded')
        for child in directory.iterdir():
            if directory == root and child.name == 'recovery': continue
            entries+=1
            if entries>2048: raise ValueError('brain inventory entry bound exceeded')
            checked=(_checked_path(child, must_exist=True) if child.name == '.brain-key' and directory == root
                     else computer_tools.contained_path(root, child.relative_to(root).as_posix()))
            if checked.is_dir(): pending.append((checked,depth+1));continue
            files+=1;size=checked.stat().st_size
            relative=checked.relative_to(root).as_posix()
            if size>generated.get(relative,1000000) or files>60:
                raise ValueError('brain inventory file/byte bound exceeded')
            if relative in generated: generated_bytes+=size
            else: inbox_bytes+=size
            if generated_bytes>32000000 or inbox_bytes>4000000:
                raise ValueError('brain inventory total byte bound exceeded')
    check_brain_capacity(root)
    return proposal_containment_zone(root,{'predicates':{'status':{'check':'file_exists','path':'BRAIN_STATUS.md'}},
                                 'actions':{'snapshot':[{'op':'raise'}]}})


def check_brain_capacity(root, replacements=None, *, temporary_files=0, reserve_bytes=0):
    """Check real memory entries and replacement peaks without reading key contents."""
    from xaip import computer_tools
    root = _root(root); replacements = replacements or {}
    inventory = computer_tools.inventory_category(root)
    files = inventory['files']; total = inventory['bytes']
    lengths = inventory['lengths']
    projected = total + reserve_bytes
    for name, value in replacements.items():
        if '/' in name or '\\' in name or name in ('.brain-key', '.', '..'):
            raise ValueError('invalid brain capacity replacement')
        projected += value if type(value) is int else len(value)
        if name not in lengths: files += 1
    # Existing originals and all staging/pending replacements coexist at the
    # high-water point. The budget is intentionally stricter than final size.
    if files + temporary_files > 60 or projected >= 32 * 1024 * 1024:
        raise ValueError('authenticated memory category capacity exceeded before write')
    computer_tools.check_projectx_capacity(root,
        extra_files=files + temporary_files - inventory['files'],
        extra_bytes=projected - total)
    return {'files': files, 'bytes': total, 'peak_bytes': projected}


def validate_brain_writer(agent):
    """Reject stale authenticated writers before any task or undo operation."""
    context = getattr(agent, '_projectx_context', None)
    if not context or context.get('read_only'): raise PermissionError('a writable authenticated brain is required')
    root = _root(context['brain_root'])
    if not hmac.compare_digest(_key(root), context['_auth_key']): raise PermissionError('bound brain key changed')
    if context.get('_checkpoint_hash') and context['_checkpoint_hash'] != hashlib.sha256((root / 'brain.json').read_bytes()).hexdigest():
        raise PermissionError('another brain writer published newer state; reopen before writing')


def _dossier(agent, root, cycle, key):
    inventory={prefix:agent.k.store.keys(namespace,prefix) for namespace,prefix in [
        ('semantic','CONCEPT|'),('semantic','SCHEMA|'),('procedural','TOOL|'),('semantic','PHRASE|'),
        ('semantic','FACT|'),('semantic','RELATION|')]}
    evidence=agent.workflow_evidence()
    lines=['# XAIP Persistent Brain Status','', 'Local evidence and finite execution verification.', '',
        'Workspace: '+str(root), '', 'Cycle: '+str(cycle), '', '## Memory inventory']
    for prefix,keys in inventory.items():
        lines += ['',prefix+' '+str(len(keys))] + ['- '+k for k in keys]
    for title,value in [('Contested contradictions',evidence['contested']),('Preconditions',evidence['preconditions']),
                        ('Output contracts',evidence.get('postconditions',[])),
                        ('System-1 acceptance and rejection',agent.k.store.get('working','SYSTEM1|statistics') or {}),
                        ('Pending inquiry',agent.k.store.get('working','PENDING_INQUIRY') or {})]:
        lines += ['', '## '+title, '', '```json',json.dumps(value,sort_keys=True,indent=2),'```']
    lines += ['', '## Relational receipts', '']
    for key_id in inventory['RELATION|']:
        content=agent.k.store.get('semantic',key_id)['content']
        lines += [key_id+' — '+content['epistemic_status'],json.dumps({'sql':content['sql'],'tables':content['tables']},sort_keys=True)]
    body=('\n'.join(lines)+'\n').encode('utf-8')
    signature=hmac.new(key,body,hashlib.sha256).hexdigest()
    return body+('\n<!-- HMAC-SHA256: '+signature+' -->\n').encode('ascii')


def verify_dossier(path, auth_key):
    data=Path(path).read_bytes()
    body,marker=data.rsplit(b'\n<!-- HMAC-SHA256: ',1)
    digest=marker.removesuffix(b' -->\n').decode('ascii')
    return hmac.compare_digest(digest,hmac.new(normalize_auth_key(auth_key),body,hashlib.sha256).hexdigest())


def init_brain_workspace(agent,path, *, auth_key=None):
    if agent._ep is not None or agent._state in ('stepped','acted'): raise RuntimeError('brain init cannot take over an episode')
    normalize_auth_key(auth_key)
    root=_root(path,False)
    if root.exists() and any(root.iterdir()): raise ValueError('brain initialization requires an empty directory')
    # Reserve checkpoint/dossier/metadata staging before creating any file.
    from xaip import computer_tools
    reservation = 4 * len(canon(agent.k._payload()).encode('utf-8')) + len(canon(agent.k.lifecycle).encode('utf-8')) + 65536
    if reservation >= 32 * 1024 * 1024:
        raise ValueError('brain initialization exceeds bounded memory capacity')
    computer_tools.check_projectx_capacity(root, extra_files=6, extra_bytes=reservation)
    snapshot=capture_agent(agent)
    existed=root.exists()
    missing=[]
    parent=root.parent
    while not parent.exists():
        missing.append(_root(parent,False))
        parent=parent.parent
    try:
        root.mkdir(parents=True,exist_ok=True)
        for directory in ['inbox/docs','inbox/tables','inbox/projects']:
            (root/directory).mkdir(parents=True,exist_ok=True)
        atomic_bytes(root/'inbox/proposals.jsonl',b'')
        if auth_key is None: atomic_bytes(root/'.brain-key',os.urandom(32))
        key=_key(root,auth_key)
        atomic_bytes(root/'BRAIN_STATUS.md',_dossier(agent,root,0,key))
        atomic_bytes(root/'inbox_state.json',b'{"cycle": 0, "processed": {}}\n')
        agent.checkpoint(root/'brain.json',auth_key=key,extra={'brain_root':str(root),'cycle':0,
            'status_sha256':hashlib.sha256((root/'BRAIN_STATUS.md').read_bytes()).hexdigest(),
            'inbox_sha256':hashlib.sha256((root/'inbox_state.json').read_bytes()).hexdigest()})
        _zone(root)
        return {'status':'initialized','success':True,'path':str(root),'checkpoint':str(root/'brain.json'),
                'authentication':'HMAC-SHA256','runtime_dependencies':[]}
    except BaseException:
        # Only the checked, originally empty target is removed, bottom-up.
        for child in sorted(root.rglob('*'),key=lambda p:len(p.parts),reverse=True) if root.exists() else []:
            if child.is_dir(): child.rmdir()
            else: child.unlink()
        if not existed and root.exists(): root.rmdir()
        for parent in missing:
            if parent.exists(): _root(parent).rmdir()
        restore_agent(agent,snapshot)
        raise


def _restore_workspace(root,key):
    from xaip import XAIP
    from xaip.cli import _checked_path
    for name in ('brain.json', 'BRAIN_STATUS.md', 'inbox_state.json'):
        _checked_path(root / name, must_exist=True)
    if not verify_dossier(root/'BRAIN_STATUS.md',key): raise ValueError('brain status authentication failed')
    # Restore authenticates this exact checkpoint once. Its verified metadata
    # belongs to the same bytes as the loaded state, avoiding duplicate reads
    # and an intervening checkpoint replacement between metadata and restore.
    loaded=XAIP.restore(root/'brain.json',auth_key=key)
    metadata=loaded.k.restored_extra
    if not isinstance(metadata,dict): raise ValueError('invalid brain checkpoint metadata')
    if metadata.get('brain_root')!=str(root): raise ValueError('brain checkpoint belongs to another root')
    for field,name in [('status_sha256','BRAIN_STATUS.md'),('inbox_sha256','inbox_state.json')]:
        if metadata.get(field)!=hashlib.sha256((root/name).read_bytes()).hexdigest():
            raise ValueError('brain checkpoint workspace binding mismatch')
    loaded.k.store.verify_integrity()
    return loaded, metadata


def _resume(agent,root,key):
    loaded, metadata = _restore_workspace(root,key)
    memo={id(loaded):agent,id(loaded.k):agent.k}
    kernel=copy.deepcopy(loaded.k.__dict__,memo)
    runtime=copy.deepcopy(loaded.__dict__,memo)
    agent.k.__dict__.clear()
    agent.k.__dict__.update(kernel)
    agent.__dict__.clear()
    agent.__dict__.update(runtime)
    agent.k.store.verify_integrity()
    return metadata


def run_brain_cycle(agent,path, *, max_exercises=2,max_candidates=128,auth_key=None,
                    proposer=None,failure_injector=None,use_local_proposer=False):
    from xaip.cli import _checked_path
    from xaip.cognition.system1_bridge import read_proposals, collect
    if type(use_local_proposer) is not bool: raise ValueError('use_local_proposer must be Boolean')
    if agent._ep is not None or agent._state in ('stepped','acted'): raise RuntimeError('brain cycle cannot take over an episode')
    if failure_injector is not None and not callable(failure_injector): raise ValueError('failure_injector must be callable')
    if type(max_exercises) is not int or not 0<=max_exercises<=4: raise ValueError('max_exercises must be 0..4')
    if type(max_candidates) is not int or not 1<=max_candidates<=256: raise ValueError('max_candidates must be 1..256')
    root=_root(path)
    key=_key(root,auth_key)
    zone=_zone(root)
    saved=zone.snapshot_zone()
    snapshot=capture_agent(agent)
    def completed(stage):
        if failure_injector: failure_injector(stage)
    try:
        _resume(agent,root,key)
        state_path=_checked_path(root/'inbox_state.json',must_exist=True)
        state=json.loads(state_path.read_text(encoding='utf-8'))
        if set(state)!={'cycle','processed'} or type(state['cycle']) is not int or not isinstance(state['processed'],dict):
            raise ValueError('invalid brain inbox state')
        processed=copy.deepcopy(state['processed'])
        def fresh(path):
            path=_checked_path(path,must_exist=True)
            relative=path.relative_to(root).as_posix()
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            if processed.get(relative)==digest: return False
            processed[relative]=digest
            return True
        docs=[p for p in sorted((root/'inbox/docs').rglob('*')) if p.is_file() and fresh(p)]
        documents=agent.ingest_knowledge(docs,campaign_name='brain_docs') if docs else {}
        completed('documents')
        table_paths=[p for p in sorted((root/'inbox/tables').iterdir())
                     if p.is_file() and p.suffix.lower() in ('.csv','.json')]
        fresh_tables=[p for p in table_paths if fresh(p)]
        inbox=root/'inbox/proposals.jsonl'
        candidates=read_proposals(inbox) if fresh(inbox) else []
        candidates=collect(proposer,candidates,request={'kind':'brain_cycle','workspace':str(root),
            'fresh_tables':[p.relative_to(root).as_posix() for p in fresh_tables]},
            use_local_proposer=use_local_proposer,local_limit=min(24,max_candidates))
        # Inbox metadata cannot authorize writes/reads outside this brain.
        prepared=[]
        for candidate in candidates:
            candidate=copy.deepcopy(candidate)
            if isinstance(candidate,dict) and candidate.get('kind')=='multifile_patch':
                relative=candidate.get('root_dir')
                if not isinstance(relative,str): raise ValueError('brain patch requires an inbox project root')
                target=_root(root/relative)
                if not target.is_relative_to(root/'inbox/projects'):
                    raise PermissionError('brain patch root escapes inbox projects')
                candidate['root_dir']=str(target)
            if isinstance(candidate,dict) and candidate.get('kind')=='relational_sql':
                sources=candidate.get('sources')
                if not isinstance(sources,dict): raise ValueError('brain SQL requires named inbox table paths')
                routed={}
                for name,value in sources.items():
                    target=_checked_path(root/value,must_exist=True)
                    if not target.is_relative_to(root/'inbox/tables'):
                        raise PermissionError('brain table source escapes its inbox')
                    routed[name]=str(target)
                candidate['sources']=routed
            prepared.append(candidate)
        proposals=agent.propose_batch(prepared,max_candidates=min(24,max_candidates))
        completed('proposals')
        tables=[]
        for path in fresh_tables:
            tables.append(agent.analyze_tables({path.stem:path},'SELECT COUNT(*) AS rows FROM '+path.stem,root=root))
        completed('tables')
        projects=[]
        for path in sorted((root/'inbox/projects').iterdir()):
            _checked_path(path,directory=True,must_exist=True)
            if path.is_dir():
                result=agent.auto_repair_directory(path,'brain_'+path.name,max_candidates=max_candidates,
                    rollback_on_failure=True,use_local_proposer=use_local_proposer)
                if not result.get('success'): raise RuntimeError('brain project repair failed: '+path.name)
                projects.append(result)
        completed('projects')
        consolidation=agent.wake_sleep_cycle({'max_exercises':max_exercises})
        completed('consolidation')
        evidence=agent.workflow_evidence()
        cycle=state['cycle']+1
        atomic_bytes(root/'inbox_state.json',(json.dumps({'cycle':cycle,'processed':processed},sort_keys=True,indent=2)+'\n').encode())
        atomic_bytes(root/'BRAIN_STATUS.md',_dossier(agent,root,cycle,key))
        completed('status')
        agent.checkpoint(root/'brain.json',auth_key=key,extra={'brain_root':str(root),'cycle':cycle,
            'status_sha256':hashlib.sha256((root/'BRAIN_STATUS.md').read_bytes()).hexdigest(),
            'inbox_sha256':hashlib.sha256((root/'inbox_state.json').read_bytes()).hexdigest()})
        _zone(root)
        completed('checkpoint')
        return {'schema':'xaip-brain-cycle-v1','success':True,'status':'completed','cycle':cycle,'path':str(root),
            'documents':documents,'proposals':proposals,'tables':tables,'projects':projects,'consolidation':consolidation,
            'local_proposer':{'enabled':use_local_proposer,'provider':'stdlib' if use_local_proposer and proposer is None else 'custom' if proposer is not None else None},
            'contested':evidence['contested'],'authentication':'HMAC-SHA256','state_hash':agent.k.state_hash()}
    except BaseException:
        try: zone.restore_zone(saved)
        finally: restore_agent(agent,snapshot)
        raise


_PROJECTX_METADATA = ('BRAIN_STATUS.md', 'inbox_state.json', 'brain.json')


def _pending_bundle(root, key, *, read_only=False):
    """Replay only an authenticated, root-bound metadata replacement intent."""
    from xaip.cli import _checked_path
    path = root / '.projectx-pending.json'
    if not path.exists(): return False
    if read_only: raise ValueError('ProjectX metadata recovery required; open a writable brain')
    _checked_path(path, must_exist=True)
    if path.stat().st_size > 64_000_000: raise ValueError('ProjectX pending bundle exceeds bound')
    envelope = json.loads(path.read_text(encoding='utf-8'))
    payload = envelope.get('payload')
    if not isinstance(payload, dict) or not hmac.compare_digest(str(envelope.get('hmac_sha256', '')), hmac.new(key, canon(payload).encode(), hashlib.sha256).hexdigest()):
        raise ValueError('ProjectX pending bundle authentication failed')
    info = root.stat()
    if payload.get('schema') != 'projectx-brain-bundle-v1' or payload.get('root') != str(root) or payload.get('identity') != [info.st_dev, info.st_ino]:
        raise ValueError('ProjectX pending bundle root conflict')
    replacements = payload.get('replacements')
    if not isinstance(replacements, dict) or set(replacements) != set(_PROJECTX_METADATA): raise ValueError('invalid ProjectX pending metadata')
    decoded = {}
    for name, record in replacements.items():
        target = _checked_path(root / name, must_exist=True)
        current = hashlib.sha256(target.read_bytes()).hexdigest()
        data = base64.b64decode(record['data'], validate=True)
        digest = hashlib.sha256(data).hexdigest()
        if digest != record['after'] or current not in (record['before'], digest): raise ValueError('ProjectX pending metadata conflict')
        decoded[name] = data
    receipt = payload.get('file_receipt')
    if receipt is not None:
        from xaip import computer_tools
        try:
            observed = computer_tools.scan_directory(receipt['root'], auth_key=key, journal_root=Path(receipt['journal']).parents[1], protected_roots=(root / 'brain.json', root / '.brain-key', Path(__file__).resolve().parents[1]))
            expected = {p: m['sha256'] for p, m in receipt['files'].items()}
            actual = {p: m['sha256'] for p, m in observed['files'].items()}
            if actual != expected or observed['root_identity'] != receipt['root_identity']: raise ValueError('posthash conflict')
        except (ValueError, PermissionError, FileNotFoundError, OSError) as error:
            raise ValueError('ProjectX pending file receipt conflict; recovery is suspended') from error
    check_brain_capacity(root, decoded, temporary_files=1)
    for name in _PROJECTX_METADATA: atomic_bytes(root / name, decoded[name])
    path.unlink()
    return True


def projectx_brain_id(agent, key):
    record = agent.k.store.get('working', 'KNOWLEDGE_IDENTITY|v18') or {}
    if isinstance(record, dict) and isinstance(record.get('brain_id'), str): return record['brain_id']
    return hashlib.sha256(b'projectx-brain-v1\0' + normalize_auth_key(key)).hexdigest()[:32]


def bind_projectx(agent, root, key, *, read_only=False):
    root = _root(root); brain_id = projectx_brain_id(agent, key)
    journal = root / 'recovery' / brain_id
    legacy = root.parent / 'recovery' / brain_id
    if legacy.exists():
        if not read_only:
            raise PermissionError('legacy recovery requires verified authenticated migration before writable opening')
        journal = legacy
    agent._projectx_context = {'brain_root': str(root), 'brain_id': brain_id, 'read_only': read_only,
                              'journal_root': str(journal), 'recovery_root': str(root / 'recovery'),
                              'recovery_limits': {'max_files': 60, 'max_bytes': 64 * 1024 * 1024},
                              'max_memory_bytes': 32 * 1024 * 1024, '_auth_key': key}
    if (root / 'brain.json').is_file():
        agent._projectx_context['_checkpoint_hash'] = hashlib.sha256((root / 'brain.json').read_bytes()).hexdigest()
    metadata = getattr(agent.k, 'restored_extra', None)
    if isinstance(metadata, dict) and metadata.get('brain_root') == str(root):
        agent._projectx_context['_checkpoint_metadata'] = copy.deepcopy(metadata)
    return agent


def open_projectx_brain(path, *, read_only=False, auth_key=None, agent=None):
    from xaip import computer_tools
    if type(read_only) is not bool: raise ValueError('read_only must be Boolean')
    if read_only: return _open_projectx_brain(path, read_only=True, auth_key=auth_key, agent=agent)
    root = _root(path); _key(root, auth_key)
    with computer_tools.brain_writer_lock(root):
        return _open_projectx_brain(root, read_only=False, auth_key=auth_key, agent=agent)


def _open_projectx_brain(path, *, read_only=False, auth_key=None, agent=None):
    from xaip import XAIP
    if type(read_only) is not bool: raise ValueError('read_only must be Boolean')
    root = _root(path); key = _key(root, auth_key)
    _pending_bundle(root, key, read_only=read_only)
    if agent is None:
        loaded, _ = _restore_workspace(root, key)
    else:
        loaded = agent
        _resume(loaded, root, key)
    bind_projectx(loaded, root, key, read_only=read_only)
    from xaip.cognition.knowledge_identity import migrate_knowledge
    before = loaded.k.state_hash()
    migrate_knowledge(loaded, root, read_only=read_only)
    if not read_only:
        from xaip.cognition.projectx_runtime import reconcile_transactions, reconcile_conversations
        reconcile_transactions(loaded)
        reconcile_conversations(loaded)
        if loaded.k.state_hash() != before: persist_projectx(loaded)
    else:
        from xaip import computer_tools
        receipts = computer_tools.list_transactions(journal_root=loaded._projectx_context['journal_root'], auth_key=key)
        loaded._projectx_context['recovery_required'] = [r['tx_id'] for r in receipts if r['status'] not in ('finalized', 'undone')]
    return loaded


def migrate_projectx_recovery(path, *, auth_key=None):
    """Explicit authenticated handoff, with original signed bytes and restart state."""
    from xaip import XAIP, computer_tools
    from xaip.kernel.permissions import WRITERS
    from xaip.cognition.autopilot import _supervisor_read, _supervisor_write
    root = _root(path); key = _key(root, auth_key)
    progress = root / '.recovery-migration.json'

    def publish(payload):
        encoded = canon({'payload': payload, 'hmac_sha256': hmac.new(key, canon(payload).encode(), hashlib.sha256).hexdigest()}).encode()
        check_brain_capacity(root, {progress.name: encoded}, temporary_files=1)
        atomic_bytes(progress, encoded)

    operational = {'journal', 'journal_root', 'recovery_root', 'journal_path', 'receipt_path', 'transaction_path'}
    authored = {'value', 'source', 'text', 'request', 'example', 'canonical', 'content', 'evidence', 'quotation', 'provenance'}
    def rewrite(value, mapping, field=None):
        if isinstance(value, str): return mapping.get(value, value) if field in operational else value
        if isinstance(value, list): return [rewrite(v, mapping, field) for v in value]
        if not isinstance(value, dict): return value
        changed = {name: item if name in authored else rewrite(item, mapping, name) for name, item in value.items()}
        if changed == value: return value
        if 'hmac_sha256' in value:
            unsigned = {n: v for n, v in value.items() if n != 'hmac_sha256'}
            payload_style = 'payload' in value and hmac.compare_digest(str(value['hmac_sha256']),
                hmac.new(key, canon(value['payload']).encode(), hashlib.sha256).hexdigest())
            if not payload_style and not hmac.compare_digest(str(value['hmac_sha256']),
                hmac.new(key, canon(unsigned).encode(), hashlib.sha256).hexdigest()):
                raise PermissionError('a retained signed receipt failed migration authentication')
            body = changed['payload'] if payload_style else {n: v for n, v in changed.items() if n != 'hmac_sha256'}
            changed['hmac_sha256'] = hmac.new(key, canon(body).encode(), hashlib.sha256).hexdigest()
        return changed

    with computer_tools.brain_writer_lock(root):
        if progress.exists():
            envelope = json.loads(progress.read_text(encoding='utf-8'))
            payload = envelope.get('payload')
            if not isinstance(payload, dict) or not hmac.compare_digest(str(envelope.get('hmac_sha256', '')),
                    hmac.new(key, canon(payload).encode(), hashlib.sha256).hexdigest()):
                raise PermissionError('recovery migration restart state failed authentication')
            if payload['status'] == 'complete': return {'status': 'migrated', 'success': True, 'verified': True, 'archive': payload['migration']['archive_path']}
            if payload['status'] == 'checkpoint_published':
                retired = computer_tools.retire_migrated_recovery(payload['migration'], brain_root=root,
                    auth_key=key, checkpoint_hash=payload['checkpoint_hash'])
                payload['status'] = 'complete'; publish(payload)
                return dict(retired, status='migrated', success=True, verified=True)
        loaded = _open_projectx_brain(root, read_only=True, auth_key=key)
        brain_id = loaded._projectx_context['brain_id']
        legacy = root.parent / 'recovery' / brain_id; destination = root / 'recovery' / brain_id
        if not legacy.exists(): return {'status': 'not_required', 'success': True, 'verified': True}
        originals = {name: (root / name).read_bytes() for name in _PROJECTX_METADATA}
        migration = computer_tools.migrate_recovery(legacy, destination, auth_key=key)
        archive = root / 'recovery' / ('legacy-' + brain_id + '.tar.xz')
        migration = computer_tools.archive_migrated_recovery(migration, brain_root=root, auth_key=key,
            metadata_backup=None if archive.exists() else originals)
        payload = {'schema': 'projectx-recovery-migration-v1', 'status': 'prepared', 'migration': migration}
        publish(payload)
        mapping = dict(migration['journal_mapping'])
        mapping[str(legacy)] = str(destination)
        for namespace, writer in WRITERS.items():
            for name in loaded.k.store.keys(namespace):
                prior = loaded.k.store.get(namespace, name); updated = rewrite(prior, mapping)
                if prior != updated:
                    loaded.k.store.write(writer, namespace, name, updated, 'authenticated_recovery_reference_migration',
                                         ['recovery_archive:' + migration['archive_sha256']])
        if (root / '.companion-supervisor.json').exists():
            before = (root / '.companion-supervisor.json').read_bytes()
            prior = root / '.recovery-supervisor-prior.json'
            if not prior.exists():
                check_brain_capacity(root, {prior.name: before}, temporary_files=1); atomic_bytes(prior, before)
            state = rewrite(_supervisor_read(root, key), mapping)
            _supervisor_write(root, key, state)
        context = loaded._projectx_context
        context.update(read_only=False, journal_root=str(destination), recovery_root=str(root / 'recovery'))
        digest = persist_projectx(loaded)
        payload.update(status='checkpoint_published', checkpoint_hash=digest); publish(payload)
        retired = computer_tools.retire_migrated_recovery(migration, brain_root=root, auth_key=key, checkpoint_hash=digest)
        payload['status'] = 'complete'; publish(payload)
        return dict(retired, status='migrated', success=True, verified=True, archive=migration['archive_path'])


def persist_projectx(agent, *, failure_injector=None, max_memory_bytes=None, reserve_bytes=0):
    return agent._brain_turn(lambda: _persist_projectx(agent, failure_injector=failure_injector,
        max_memory_bytes=max_memory_bytes, reserve_bytes=reserve_bytes))


def _persist_projectx(agent, *, failure_injector=None, max_memory_bytes=None, reserve_bytes=0):
    """Durably commit signed dossier, inbox and checkpoint without tree snapshots.

    The signed pending intent is written before individual replacements. Reopen
    validates every current byte hash before completing that exact bundle.
    """
    context = getattr(agent, '_projectx_context', None)
    if not context or context['read_only']: raise PermissionError('a bound writable brain is required')
    root = _root(context['brain_root']); key = context['_auth_key']
    from xaip.cli import _checked_path
    for name in _PROJECTX_METADATA: _checked_path(root / name, writing=True, must_exist=True)
    if context.get('_checkpoint_hash') and context['_checkpoint_hash'] != hashlib.sha256((root / 'brain.json').read_bytes()).hexdigest():
        raise PermissionError('another brain writer published newer state; reopen before writing')
    if agent.k.store.get('working', 'COMPANION|state') is not None:
        from xaip.cognition.companion import reconcile_companion_goals
        reconcile_companion_goals(agent, persist=False)
    budget = context.get('max_memory_bytes', 32 * 1024 * 1024) if max_memory_bytes is None else min(max_memory_bytes, 32 * 1024 * 1024)
    if type(budget) is not int or not 1 <= budget <= 256 * 1024 * 1024: raise ValueError('invalid ProjectX memory storage budget')
    existing = sum((root / name).stat().st_size for name in _PROJECTX_METADATA)
    estimate = len(canon(agent.k._payload()).encode()) + len(canon(agent.k.lifecycle).encode()) + len(agent.k.store.keys('working')) * 128
    if existing + 4 * estimate + reserve_bytes + 65536 > budget:
        raise ValueError('ProjectX memory storage budget exceeded before persistence')
    check_brain_capacity(root, {'.projectx-checkpoint-stage': 4 * estimate},
                         temporary_files=1, reserve_bytes=reserve_bytes)
    if not hmac.compare_digest(_key(root), key): raise ValueError('bound brain key changed')
    _pending_bundle(root, key)
    state = json.loads((root / 'inbox_state.json').read_text(encoding='utf-8'))
    cycle = state['cycle']; inbox = (root / 'inbox_state.json').read_bytes()
    dossier = _dossier(agent, root, cycle, key)
    staging = _checked_path(root / '.projectx-checkpoint-stage', writing=True)
    checkpoint_metadata = {'brain_root': str(root), 'cycle': cycle,
        'brain_id': context['brain_id'], 'journal_root': context['journal_root'],
        'status_sha256': hashlib.sha256(dossier).hexdigest(), 'inbox_sha256': hashlib.sha256(inbox).hexdigest()}
    agent.checkpoint(staging, auth_key=key, extra=checkpoint_metadata)
    checkpoint = staging.read_bytes(); staging.unlink()
    data = {'BRAIN_STATUS.md': dossier, 'inbox_state.json': inbox, 'brain.json': checkpoint}
    info = root.stat()
    payload = {'schema': 'projectx-brain-bundle-v1', 'root': str(root), 'identity': [info.st_dev, info.st_ino],
               'replacements': {name: {'before': hashlib.sha256((root / name).read_bytes()).hexdigest(),
                   'after': hashlib.sha256(value).hexdigest(), 'data': base64.b64encode(value).decode('ascii')}
                   for name, value in data.items()}}
    if context.get('_active_receipt') is not None: payload['file_receipt'] = context['_active_receipt']
    envelope = {'payload': payload, 'hmac_sha256': hmac.new(key, canon(payload).encode(), hashlib.sha256).hexdigest()}
    encoded = canon(envelope).encode()
    if existing + sum(len(v) for v in data.values()) + len(encoded) + reserve_bytes > budget:
        raise ValueError('ProjectX memory storage budget exceeded before metadata replacements')
    check_brain_capacity(root, dict(data, **{'.projectx-pending.json': encoded}),
                         temporary_files=1, reserve_bytes=reserve_bytes)
    atomic_bytes(root / '.projectx-pending.json', encoded)
    if failure_injector: failure_injector('prepared')
    for name, stage in [('BRAIN_STATUS.md', 'dossier'), ('inbox_state.json', 'inbox'), ('brain.json', 'checkpoint')]:
        atomic_bytes(root / name, data[name])
        if failure_injector: failure_injector(stage)
    (root / '.projectx-pending.json').unlink()
    digest = hashlib.sha256(checkpoint).hexdigest()
    context['_checkpoint_hash'] = digest
    context['_checkpoint_metadata'] = checkpoint_metadata
    return digest
