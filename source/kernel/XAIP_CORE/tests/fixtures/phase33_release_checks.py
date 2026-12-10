"""Stdlib wheel sealing and reproducible retained Phase 29--33 acceptance checks.

No dependencies are installed. The historical standalone gauntlet scripts were
removed during consolidation; the retained equivalent public tests are mapped
explicitly here rather than pretending those deleted scripts were rerun.
"""
import argparse
import base64
import csv
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

CORE=Path(__file__).resolve().parents[2]
WORKSPACE=CORE.parent

CHECKS={
    'phase29':[
        ('test_v1300_real_workflow_upgrade','test_workflow_learns_prior_from_completed_reference',True),
        ('test_v1300_real_workflow_upgrade','test_workflow_reports_global_document_conflicts_and_domains',True),
        ('test_v1300_real_workflow_upgrade','test_structural_ingestion_updates_verified_search_prior',True),
        ('test_v1300_real_workflow_upgrade','test_directory_inquiry_pauses_and_resolves_after_checkpoint',True),
        ('test_v1300_wake_sleep','test_saved_tool_examples_replayed_without_changing_record',False),
        ('test_v1300_wake_sleep','test_wake_repairs_and_ingests_nested_ops_atomically',True)],
    'phase30':[
        ('test_v1400_imperative_schemas_relational_sql_and_dataflow','test_imperative_schema_transfers_different_record_slots_under_24_candidates',False),
        ('test_v1400_imperative_schemas_relational_sql_and_dataflow','test_relational_direct_select_joins_filters_and_groups',True),
        ('test_v1400_imperative_schemas_relational_sql_and_dataflow','test_intermediate_pipeline_constraints_are_abduced_without_helper_examples',True),
        ('test_v1400_imperative_schemas_relational_sql_and_dataflow','test_declared_output_contracts_survive_knowledge_ingestion',True)],
    'phase31':[
        ('test_v1500_system1_airlock_distillation_and_brain_cycle','test_adversarial_batches_distill_then_system2_transfers_with_new_slots',False),
        ('test_v1500_system1_airlock_distillation_and_brain_cycle','test_multi_file_overlay_rejects_sibling_and_postcondition_then_commits',True),
        ('test_v1500_system1_airlock_distillation_and_brain_cycle','test_relational_heldout_and_sha_bound_receipt',True),
        ('test_v1500_system1_airlock_distillation_and_brain_cycle','test_pending_inquiry_durable_and_atomic_resolution',True),
        ('test_v1500_system1_airlock_distillation_and_brain_cycle','test_brain_persistence_hmac_idempotence_and_contested_docs',True)],
    'phase32':[
        ('test_v1600_schema_transfer','test_only_alpha_beta_autonomously_repair_regional_fee_within_24',True),
        ('test_v1600_local_proposer','test_default_local_proposer_is_deterministic_and_airlock_verified',False),
        ('test_v1600_local_proposer','test_three_table_join_summary_passes_heldout_airlock',True),
        ('test_v1600_brain_server','test_self_test_exercises_real_http_without_modifying_existing_history',True)]}


def historical_checks():
    sys.path.insert(0,str(CORE/'tests'))
    result={}
    for phase,checks in CHECKS.items():
        receipts=[]
        for module,name,uses_path in checks:
            with tempfile.TemporaryDirectory(prefix=phase+'-') as directory:
                try:
                    function=getattr(importlib.import_module(module),name)
                    if phase=='phase32' and module=='test_v1600_brain_server':
                        from xaip import XAIP
                        root=Path(directory)/'brain';XAIP(33).init_brain_workspace(root)
                        (root/'inbox/docs/evidence.md').write_text('Evidence: historical verification\n',encoding='utf-8')
                        function(root)
                    elif uses_path: function(Path(directory))
                    else: function()
                    receipts.append({'test':module+'::'+name,'passed':True})
                except Exception as error: receipts.append({'test':module+'::'+name,'passed':False,'error':str(error)})
        result[phase]={'passed':sum(r['passed'] for r in receipts),'total':len(receipts),'checks':receipts,'method':'retained public regression equivalents'}
    return result


def build_wheel():
    from xaip import __version__
    destination=WORKSPACE/'releases/v17.0.0-phase33';destination.mkdir(exist_ok=True)
    wheel=destination/f'xaip_core-{__version__}-py3-none-any.whl'
    entries={p.relative_to(CORE/'src').as_posix():p.read_bytes() for p in sorted((CORE/'src/xaip').rglob('*')) if p.is_file() and p.suffix in {'.py','.json'}}
    info='xaip_core-'+__version__+'.dist-info/'
    entries[info+'METADATA']=(f'Metadata-Version: 2.1\nName: xaip-core\nVersion: {__version__}\nSummary: Deterministic evidence-grounded cognitive engine\nRequires-Python: >=3.11\nDescription-Content-Type: text/markdown\n\n'+(CORE/'README.md').read_text(encoding='utf-8')).encode()
    entries[info+'WHEEL']=b'Wheel-Version: 1.0\nGenerator: ProjectX stdlib release seal\nRoot-Is-Purelib: true\nTag: py3-none-any\n'
    entries[info+'entry_points.txt']=b'[console_scripts]\nxaip = xaip.cli:main\n'
    entries[info+'top_level.txt']=b'xaip\n'
    record=io.StringIO(newline='');writer=csv.writer(record,lineterminator='\n')
    for name,data in sorted(entries.items()): writer.writerow([name,'sha256='+base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b'=').decode(),len(data)])
    writer.writerow([info+'RECORD','','']);entries[info+'RECORD']=record.getvalue().encode()
    with zipfile.ZipFile(wheel,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
        for name,data in sorted(entries.items()):
            meta=zipfile.ZipInfo(name,(2026,11,4,0,0,0));meta.compress_type=zipfile.ZIP_DEFLATED;meta.external_attr=0o644<<16
            archive.writestr(meta,data)
    return verify_wheel(wheel)


def verify_wheel(wheel):
    with zipfile.ZipFile(wheel) as archive:
        names=archive.namelist();record_name=next(n for n in names if n.endswith('.dist-info/RECORD'))
        rows=list(csv.reader(io.StringIO(archive.read(record_name).decode())))
        assert len(names)==len(set(names)) and {r[0] for r in rows}==set(names)
        for name,digest,size in rows:
            if name==record_name: assert digest==size=='';continue
            data=archive.read(name)
            assert len(data)==int(size)
            assert digest=='sha256='+base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b'=').decode()
        assert b'Requires-Dist:' not in archive.read(next(n for n in names if n.endswith('/METADATA')))
        for path in (CORE/'src/xaip').rglob('*'):
            if path.is_file() and path.suffix in {'.py','.json'}: assert archive.read(path.relative_to(CORE/'src').as_posix())==path.read_bytes()
    with tempfile.TemporaryDirectory(prefix='wheel-smoke-') as directory:
        code='import sys,json;sys.path.insert(0,sys.argv[1]);from pathlib import Path;from xaip import XAIP,__version__;from xaip.cognition.local_proposer import LocalEndpointProposer;from xaip.planning.mission_planner import verify_mission_report;a=XAIP(33);r=a.pursue_mission("compose dossier",root_dir=sys.argv[2],auth_key="smoke");assert r["status"]=="completed";assert verify_mission_report(a,Path(sys.argv[2])/"MISSION_REPORT.md",auth_key="smoke");assert LocalEndpointProposer("http://127.0.0.1:1",timeout=.1)({"kind":"unsupported"})==[];print(json.dumps({"version":__version__,"runtime_dependencies":[],"isolated_no_site":True,"mission":True}))'
        completed=subprocess.run([sys.executable,'-I','-S','-B','-c',code,str(wheel),directory],capture_output=True,text=True,check=True,env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED='0',PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'))
        smoke=json.loads(completed.stdout)
    return {'path':str(wheel),'sha256':hashlib.sha256(wheel.read_bytes()).hexdigest(),'bytes':wheel.stat().st_size,'record_entries':len(rows),'source_resource_files':sum(n.startswith('xaip/') for n in names),'runtime_dependencies':[],'record_verified':True,'standalone':smoke}


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['historical','wheel']);options=parser.parse_args()
    print(json.dumps(historical_checks() if options.mode=='historical' else build_wheel(),sort_keys=True,indent=2))
