"""Reproducible Phase 33 capability checks; executes against whichever xaip is imported.

Run from XAIP_CORE with PYTHONPATH=src and python -B tests/fixtures/beyond_v16_gauntlet.py.
The fixture never imports production synthesis helpers to construct expected answers.
"""
import hashlib
import http.client
import json
from pathlib import Path
import tempfile
import threading
import warnings

NORMALIZER = '''def normalize(x):
    """>>> normalize(0)
    5
    >>> normalize(1)
    6
    >>> normalize(2)
    13
    >>> normalize(3)
    26
    """
    return x
'''
DISPATCHER = '''from normalizer import normalize
def dispatch(x):
    """>>> dispatch(0)
    13
    >>> dispatch(1)
    15
    >>> dispatch(2)
    29
    >>> dispatch(3)
    55
    """
    return normalize(x)
'''


def workspace(root):
    for name in ('docs', 'tables', 'app'):
        (root / name).mkdir(parents=True, exist_ok=True)
    (root/'docs/sla_v1.md').write_text('Max response minutes: 15\nEscalation tier: P1\n', encoding='utf-8')
    (root/'docs/sla_v2.md').write_text('Max response minutes: 30\nEscalation tier: P1\n', encoding='utf-8')
    (root/'tables/incidents.csv').write_text('team_id,minutes\n1,12\n1,8\n2,30\n', encoding='utf-8')
    (root/'tables/teams.json').write_text('[{"id":1,"region":"East"},{"id":2,"region":"West"}]', encoding='utf-8')
    (root/'app/normalizer.py').write_text(NORMALIZER, encoding='utf-8')
    (root/'app/dispatcher.py').write_text(DISPATCHER, encoding='utf-8')
    examples = [{'args':[1], 'expected':10}, {'args':[2], 'expected':20}]
    candidates = [{'kind':'code', 'tool_name':'priority_score', 'param_names':['x'], 'examples':examples, 'source':source}
                  for source in ('def priority_score(x):\n    return x * 10\n',
                                 'def priority_score(x):\n    return x * 10 + (x - 1) * (x - 2)\n')]
    return {'name':'Regional incident audit', 'stages':[
        {'id':'docs','type':'ingest_docs','sources':['docs/sla_v1.md','docs/sla_v2.md']},
        {'id':'tables','type':'analyze_tables','depends_on':['docs'],
         'sources':{'incidents':'tables/incidents.csv','teams':'tables/teams.json'},
         'query':'SELECT t.region, SUM(i.minutes) AS minutes FROM incidents i JOIN teams t ON i.team_id=t.id GROUP BY t.region ORDER BY t.region'},
        {'id':'tool','type':'invent_tools','depends_on':['tables'],'tool_name':'priority_score',
         'examples':examples,'param_names':['x'],'candidates':candidates,'input_domain':[[3]]},
        {'id':'repair','type':'repair_code','depends_on':['tool'],'directory':'app'},
        {'id':'report','type':'compose_dossier','depends_on':['repair']}]}


def challenge_mission(root):
    from xaip import XAIP
    from xaip.planning.mission_planner import verify_mission_report
    a = XAIP(33)
    spec = workspace(root)
    result = a.pursue_mission(spec, root_dir=root)
    assert result['status'] == 'pending_inquiry'
    assert result['pending_inquiry']['inquiry']['args'] == [3]
    assert a.k.store.get('working','PENDING_MISSION')
    assert a.k.store.keys('semantic','FACT|') and a.k.store.keys('semantic','RELATION|')
    checkpoint = root/'paused.json'
    a.checkpoint(checkpoint, auth_key='phase33-test-key')
    a = XAIP.restore(checkpoint, auth_key='phase33-test-key')
    result = a.resume_mission(30, auth_key='phase33-test-key')
    assert result['status'] == 'completed'
    assert verify_mission_report(a, root/'MISSION_REPORT.md', auth_key='phase33-test-key')
    assert a.execute_tool('priority_score',[7])['result'] == 70
    from xaip.python_tools import py_call_function
    from xaip.directory_perception import containment_from_directory
    zone = containment_from_directory(root/'app')
    assert py_call_function((root/'app/dispatcher.py').read_bytes(),'dispatch',[7],module_resolver=zone.module_resolver()) == 279
    text = (root/'MISSION_REPORT.md').read_text(encoding='utf-8')
    assert 'Max response minutes' in text and 'contested' in text and 'sha256' in text
    assert a.k.store.keys('semantic','SCHEMA|') and a.k.store.keys('semantic','CONCEPT|')


def challenge_http(root):
    from xaip import XAIP
    from xaip.cognition.brain_server import create_brain_server
    a = XAIP(33); a.init_brain_workspace(root)
    spec = workspace(root/'inbox')
    for stage in spec['stages']:
        if 'sources' in stage:
            stage['sources'] = {k:'inbox/'+v for k,v in stage['sources'].items()} if isinstance(stage['sources'],dict) else ['inbox/'+v for v in stage['sources']]
        if 'directory' in stage: stage['directory']='inbox/'+stage['directory']
    server = create_brain_server(root,port=0)
    worker = threading.Thread(target=server.serve_forever,kwargs={'poll_interval':0.01}); worker.start()
    def request(method, path, body=None):
        c = http.client.HTTPConnection('127.0.0.1',server.server_port,timeout=30)
        try:
            c.request(method,path,None if body is None else json.dumps(body),
                      {'Content-Type':'application/json','X-XAIP-Token':server.capability})
            response=c.getresponse();return response.status,json.loads(response.read())
        finally: c.close()
    try:
        code, memory=request('GET','/api/memory');assert code==200
        assert all(k in memory for k in ('CONCEPT|','SCHEMA|','TOOL|','PHRASE|','FACT|','RELATION|','contested','preconditions','output_contracts','pending_mission'))
        code,_=request('POST','/api/inbox',{'path':'docs/upload.md','content':'Upload fact: yes\n'});assert code==200
        code,_=request('POST','/api/inbox',{'path':'../escape.md','content':'bad'});assert code==400
        code,result=request('POST','/api/mission',{'mission':spec});assert code==200 and result['status']=='pending_inquiry'
        code,result=request('POST','/api/answer',{'answer':30});assert code==200 and result['status']=='completed'
        assert request('GET','/api/status')[1]['authentication']['checkpoint']
        from xaip.planning.mission_planner import verify_mission_report
        assert verify_mission_report(server.agent,root/'MISSION_REPORT.md',auth_key=server._auth_key)
    finally: server.shutdown();worker.join(5);server.server_close()


def challenge_endpoint(root):
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from xaip import XAIP
    from xaip.cognition.local_proposer import LocalEndpointProposer, LocalSystem1Proposer
    cases=[{'args':[[{'region':'a','amount':2},{'region':'a','amount':1}]],'expected':{'a':6}},
           {'args':[[{'region':'b','amount':4},{'region':'a','amount':3}]],'expected':{'b':8,'a':6}}]
    request={'kind':'code','tool_name':'double_sum','param_names':['xs'],'examples':cases}
    sources=['import subprocess\ndef double_sum(xs):\n    return 0\n',
             'def double_sum(xs):\n    return '+repr(cases[0]['expected'])+' if xs == '+repr(cases[0]['args'][0])+' else '+repr(cases[1]['expected'])+'\n',
             'def double_sum(xs):\n    acc = {}\n    for row in xs:\n        key = row["region"]\n        acc[key] = acc.get(key, 0) + row["amount"] * 2\n    return acc\n']
    candidates=[dict(request,source=s) for s in sources]
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers['Content-Length']))
            body=json.dumps({'response':json.dumps({'candidates':candidates})}).encode()
            self.send_response(200);self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
        def log_message(self,*args): pass
    server=HTTPServer(('127.0.0.1',0),Handler)
    worker=threading.Thread(target=server.serve_forever,kwargs={'poll_interval':0.01});worker.start()
    port=server.server_port
    try:
        proposer=LocalEndpointProposer(f'http://127.0.0.1:{port}/api/generate')
        a=XAIP(33)
        prior_source=sources[-1].replace('double_sum','prior_sum').replace('* 2','* 3')
        prior_cases=[dict(case,expected={k:v*3//2 for k,v in case['expected'].items()}) for case in cases]
        a.propose_batch([{'kind':'code','source':prior_source,'tool_name':'prior_sum','param_names':['xs'],'examples':prior_cases}])
        result=a.propose_batch(proposer(request))
        assert result['accepted']==1 and result['rejected']==2
        assert a.execute_tool('double_sum',[[{'region':'new','amount':5},{'region':'new','amount':-1}]])['result']=={'new':8}
        assert a.k.store.keys('semantic','SCHEMA|')
    finally: server.shutdown();worker.join(5);server.server_close()
    assert LocalEndpointProposer(f'http://127.0.0.1:{port}',timeout=0.1)(request)==LocalSystem1Proposer()(request)
    try: LocalEndpointProposer('http://example.com/api/generate')
    except ValueError: pass
    else: raise AssertionError('external endpoint accepted')


def challenge_language(root):
    from xaip import XAIP
    (root/'docs').mkdir(exist_ok=True)
    (root/'docs/language.md').write_text('Mission language: finite routing\n',encoding='utf-8')
    a=XAIP(33)
    a.teach_phrase('audit my evidence','mission ingest docs then compose dossier')
    result=a.say('audit my evidence',root_dir=root)
    assert result['status']=='completed' and result.get('phrase_id')
    result=a.instruct('mission ingest docs then compose dossier',root_dir=root)
    assert result['status']=='completed'


def challenge_hygiene(root,benchmark_path=None):
    workspace_root=Path(__file__).resolve().parents[3]
    paths=[p for p in workspace_root.rglob('*') if p.is_file() and '.git' not in p.parts and '.phase33-tmp' not in p.parts]
    assert len(paths)<250 and sum(p.stat().st_size for p in paths)<12000000
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        for path in (workspace_root/'XAIP_CORE/tests').rglob('*.py'):
            compile(path.read_text(encoding='utf-8'),str(path),'exec')
        benchmark=json.loads(Path(benchmark_path or workspace_root/'XAIP_CORE/tests/fixtures/public_benchmark.json').read_text(encoding='utf-8'))
        pending=[benchmark]
        while pending:
            item=pending.pop()
            if isinstance(item,dict):
                if isinstance(item.get('source'),str): compile(item['source'],'public_benchmark source','exec')
                pending.extend(item.values())
            elif isinstance(item,list): pending.extend(item)
    assert not caught, f'{len(caught)} source compilation warnings'


def run(benchmark_path=None):
    import xaip
    checks=[]
    for name, function in [('mission',challenge_mission),('http',challenge_http),('endpoint',challenge_endpoint),('language',challenge_language),('hygiene',challenge_hygiene)]:
        with tempfile.TemporaryDirectory(prefix='phase33-gauntlet-') as directory:
            try:
                if name=='hygiene': function(Path(directory),benchmark_path=benchmark_path)
                else: function(Path(directory))
                checks.append({'challenge':name,'passed':True})
            except Exception as error: checks.append({'challenge':name,'passed':False,'error':type(error).__name__+': '+str(error)})
    package=Path(xaip.__file__).parent
    manifest={p.relative_to(package).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in package.rglob('*') if p.is_file()}
    return {'version':xaip.__version__,'passed':sum(c['passed'] for c in checks),'total':5,'checks':checks,'source_manifest':manifest}


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--benchmark-fixture');options=parser.parse_args()
    print(json.dumps(run(options.benchmark_fixture),sort_keys=True,indent=2))
