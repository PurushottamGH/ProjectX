"""Real loopback HTTP, workspace authentication and durable airlock boundaries."""
import importlib
import json
import re
import socket
import threading
from contextlib import contextmanager
from http.client import HTTPConnection

import pytest
from xaip import XAIP
from xaip.cognition.brain_workspace import verify_dossier
from xaip.kernel.kernel import CheckpointError, Kernel


def module():
    try:
        return importlib.import_module('xaip.cognition.brain_server')
    except ModuleNotFoundError:
        pytest.fail('Phase32 loopback brain server is missing')


def disk(root):
    return {p.relative_to(root).as_posix():p.read_bytes() for p in root.rglob('*') if p.is_file()}


def proposal(name='deck_triple'):
    return {'kind':'code','source':'def '+name+'(x):\n    return x * 3\n',
            'tool_name':name,'param_names':['x'],
            'examples':[{'args':[2],'expected':6},{'args':[4],'expected':12}]}


@contextmanager
def deck(root, **options):
    server=module().create_brain_server(root,port=0,**options)
    worker=threading.Thread(target=server.serve_forever,kwargs={'poll_interval':0.01})
    worker.start()
    port=server.server_address[1]
    def request(method,path,body=None,headers=None,raw=None):
        connection=HTTPConnection('127.0.0.1',port,timeout=10)
        values={'X-XAIP-Token':server.capability,'Content-Type':'application/json'}
        values.update(headers or {})
        payload=raw if raw is not None else json.dumps(body).encode() if body is not None else None
        connection.request(method,path,payload,values)
        response=connection.getresponse();data=response.read();status=response.status
        content_type=response.getheader('Content-Type','')
        connection.close()
        return status,json.loads(data) if 'json' in content_type else data.decode()
    try:
        yield server,request
    finally:
        server.shutdown();worker.join(5);server.server_close()
        assert not worker.is_alive()
        with socket.socket() as probe:
            probe.bind(('127.0.0.1',port))


@pytest.fixture
def brain(tmp_path):
    root=tmp_path/'brain';agent=XAIP(32);agent.init_brain_workspace(root)
    (root/'inbox/docs/retries.md').write_text('Retries: 3\n',encoding='utf-8')
    agent.run_brain_cycle(root,max_exercises=0)
    return root


def test_real_http_status_and_ui_are_authenticated_and_do_not_leak_brain_key(brain):
    before=disk(brain)
    with deck(brain) as (server,http):
        code,html=http('GET','/')
        assert code==200 and 'Command Deck' in html and 'BRAIN_STATUS' in html
        assert re.search(r'name="xaip-capability" content="[a-f0-9]{64}"',html)
        code,status=http('GET','/api/status')
        assert code==200 and status['authentication']=={'checkpoint':True,'dossier':True,'workspace_binding':True,'algorithm':'HMAC-SHA256'}
        assert status['memory_counts']['facts']>=1 and status['cycle']==1
        assert status['dossier']==(brain/'BRAIN_STATUS.md').read_text(encoding='utf-8')
        assert 'FACT|' in status['dossier']
        assert 'contested' in status and 'preconditions' in status
        assert (brain/'.brain-key').read_bytes().hex() not in json.dumps(status)+html
    assert disk(brain)==before


def test_http_grounded_ask_unknown_and_taught_phrase_persist(brain):
    with deck(brain) as (_,http):
        code,answer=http('POST','/api/ask',{'text':'Retries','mode':'query_knowledge'})
        assert code==200 and answer['status']=='ok' and answer['evidence']
        assert 'Retries: 3' in answer['answer']
        code,unknown=http('POST','/api/ask',{'text':'zz_unseen_fact_32','mode':'say'})
        assert code==200 and unknown['status'] in ('unknown','unparsed') and not unknown.get('evidence')
        code,taught=http('POST','/api/ask',{'text':'find evidence Retries','mode':'teach_phrase','canonical_command':'ask Retries'})
        assert code==200 and taught['accepted']==1
        code,learned=http('POST','/api/ask',{'text':'find evidence Retries','mode':'say'})
        assert code==200 and learned['status']=='ok' and learned['phrase_id']
    restored=XAIP.restore(brain/'brain.json',auth_key=(brain/'.brain-key').read_bytes())
    assert restored.say('find evidence Retries')['status']=='ok'
    assert verify_dossier(brain/'BRAIN_STATUS.md',(brain/'.brain-key').read_bytes())


def test_http_proposal_airlock_commits_and_rejected_candidate_never_executes(brain):
    with deck(brain) as (_,http):
        bad=dict(proposal('deck_bad'),source='def deck_bad(x):\n    return __import__("os").getcwd()\n')
        code,result=http('POST','/api/propose',{'candidates':[bad,proposal()]})
        assert code==200 and (result['accepted'],result['rejected'])==(1,1)
        _,status=http('GET','/api/status')
        assert status['memory_counts']['tools']==1 and status['authentication']['checkpoint']
    restored=XAIP.restore(brain/'brain.json',auth_key=(brain/'.brain-key').read_bytes())
    assert restored.execute_tool('deck_triple',[7])['result']==21
    assert not restored.k.store.keys('procedural','TOOL|deck_bad')
    metadata=Kernel.read_checkpoint(brain/'brain.json',auth_key=(brain/'.brain-key').read_bytes())['extra']
    assert metadata['brain_root']==str(brain.resolve()) and metadata['cycle']==1
    with deck(brain) as (_,http):
        assert http('GET','/api/status')[0]==200


def test_http_cycle_has_local_proposer_and_increments_durable_status(brain):
    with deck(brain) as (_,http):
        code,result=http('POST','/api/cycle',{'max_exercises':0})
        assert code==200 and result['success'] and result['cycle']==2
        assert result['local_proposer']['enabled'] is True
        assert http('GET','/api/status')[1]['cycle']==2


@pytest.mark.parametrize('file',['brain.json','BRAIN_STATUS.md','inbox_state.json','.brain-key'])
def test_http_tampered_workspace_fails_closed_without_new_disk_or_memory(brain,file):
    with deck(brain) as (server,http):
        state=server.agent.k.state_hash()
        target=brain/file;target.write_bytes(target.read_bytes()+b'tamper');before=disk(brain)
        for method,path,body in [('GET','/api/status',None),('POST','/api/ask',{'text':'Retries'}),
                                  ('POST','/api/propose',{'candidates':[proposal()]}),
                                  ('POST','/api/cycle',{'max_exercises':0})]:
            code,result=http(method,path,body)
            assert code==409 and result['status']=='authentication_failed'
        assert disk(brain)==before and server.agent.k.state_hash()==state


@pytest.mark.parametrize('headers',[{'Host':'attacker.invalid'},{'Origin':'https://attacker.invalid'},
    {'Origin':'null'},{'X-XAIP-Token':''},{'X-XAIP-Token':'bad'}])
def test_http_local_authority_checks_reject_cross_origin_and_missing_capability(brain,headers):
    before=disk(brain)
    with deck(brain) as (_,http):
        code,_=http('POST','/api/propose',{'candidates':[proposal()]},headers)
        assert code==403
    assert disk(brain)==before


@pytest.mark.parametrize('raw,headers',[(b'{bad',{}),(b'[]',{}),(b'{"text":"a","text":"b"}',{}),
    (b'{}',{'Content-Type':'text/plain'}),(b'{}',{'Content-Length':'1000001'}),
    (b'{}',{'Transfer-Encoding':'chunked'})])
def test_http_bounded_strict_json_rejects_malformed_and_oversized_requests(brain,raw,headers):
    before=disk(brain)
    with deck(brain) as (_,http):
        code,_=http('POST','/api/ask',headers=headers,raw=raw)
        assert code in (400,413,415)
    assert disk(brain)==before


@pytest.mark.parametrize('raw',[b'{"candidates":[1e9999]}',
    b'{"candidates":[NaN]}',b'{"candidates":'+b'['*26+b'0'+b']'*26+b'}',
    b'{"candidates":['+b'0,'*8192+b'0]}'])
def test_http_structural_and_nonfinite_json_fail_before_proposal_statistics_change(brain,raw):
    before=disk(brain)
    with deck(brain) as (server,http):
        state=server.agent.k.state_hash()
        assert http('POST','/api/propose',raw=raw)[0]==400
        assert server.agent.k.state_hash()==state
    assert disk(brain)==before


def test_http_proposal_publication_failure_restores_disk_and_agent(brain,monkeypatch):
    with deck(brain) as (server,http):
        before=disk(brain);state=server.agent.k.state_hash()
        def fail(*args,**kwargs): raise OSError('checkpoint publication failed')
        monkeypatch.setattr(XAIP,'checkpoint',fail)
        code,result=http('POST','/api/propose',{'candidates':[proposal()]})
        assert code==500 and result['status']=='operation_failed'
        assert disk(brain)==before and server.agent.k.state_hash()==state


def test_http_proposal_cannot_escape_brain_with_patch_or_sql_source(brain,tmp_path):
    outside=tmp_path/'outside';outside.mkdir();target=outside/'m.py';target.write_text('def f(x):\n    return x\n')
    proposals=[{'kind':'multifile_patch','root_dir':str(outside),'patches':{'m.py':'def f(x):\n    return x*3\n'}},
               {'kind':'relational_sql','sources':{'t':str(target)},'sql':'SELECT * FROM t'}]
    before=disk(brain);other=disk(outside)
    with deck(brain) as (_,http):
        for item in proposals: assert http('POST','/api/propose',{'candidates':[item]})[0]==400
    assert disk(brain)==before and disk(outside)==other


def test_ask_cannot_run_taught_filesystem_command(brain,tmp_path):
    agent=XAIP.restore(brain/'brain.json',auth_key=(brain/'.brain-key').read_bytes())
    agent.teach_phrase('repair '+str(tmp_path),'auto repair directory '+str(tmp_path)+' as deck')
    from xaip.cognition.brain_workspace import _dossier
    from xaip.python_tools import atomic_bytes
    import hashlib
    key=(brain/'.brain-key').read_bytes()
    atomic_bytes(brain/'BRAIN_STATUS.md',_dossier(agent,brain,1,key))
    agent.checkpoint(brain/'brain.json',auth_key=key,extra={'brain_root':str(brain),'cycle':1,
        'status_sha256':hashlib.sha256((brain/'BRAIN_STATUS.md').read_bytes()).hexdigest(),
        'inbox_sha256':hashlib.sha256((brain/'inbox_state.json').read_bytes()).hexdigest()})
    before=disk(brain)
    with deck(brain) as (_,http):
        assert http('POST','/api/ask',{'text':'repair '+str(tmp_path)})[0]==400
    assert disk(brain)==before


@pytest.mark.parametrize('host',['0.0.0.0','localhost','::1','192.168.1.1'])
def test_serve_refuses_noncanonical_loopback_bind_before_opening_socket(brain,host):
    with pytest.raises(ValueError,match='127.0.0.1'): module().create_brain_server(brain,host=host,port=0)


def test_self_test_exercises_real_http_without_modifying_existing_history(brain):
    before=disk(brain)
    result=module().self_test(brain)
    assert result['success'] and result['schema']=='xaip-brain-server-self-test-v1'
    assert set(result['routes'])=={'status','ask','propose','cycle','memory','inbox','mission','answer'} and all(result['routes'].values())
    assert result['hmac_tamper_rejected'] and result['socket_closed'] and result['worker_stopped']
    assert result['source_unchanged'] and disk(brain)==before
    assert result['runtime_dependencies']==[]


def test_self_test_rejects_tampered_source_without_rebinding_it(brain):
    target=brain/'brain.json';target.write_bytes(target.read_bytes()+b'tamper');before=disk(brain)
    with pytest.raises((ValueError,RuntimeError,CheckpointError)): module().self_test(brain)
    assert disk(brain)==before


def test_self_test_uses_independent_fixture_for_a_healthy_learning_disabled_brain(tmp_path):
    root=tmp_path/'readonly_brain'
    XAIP(32,config={'learning_enabled':False}).init_brain_workspace(root)
    before=disk(root)
    result=module().self_test(root)
    assert result['success'] and all(result['routes'].values()) and result['source_unchanged']
    assert disk(root)==before
