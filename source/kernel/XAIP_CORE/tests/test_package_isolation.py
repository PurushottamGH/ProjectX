"""The engine must run in its installed namespace without historical source paths."""
import ast
import json
from importlib.resources import files
from pathlib import Path
import subprocess
import sys

import xaip

def test_package_resource_is_installed_and_contract_paths_exist():
    registry=json.loads(files('xaip.kernel').joinpath('COMPONENT_REGISTRY.json').read_text(encoding='utf-8'))
    assert registry['components']
    root=Path(__file__).resolve().parents[1]
    for component in registry['components']:
        for path in component['tests']:
            assert (root/path).is_file()

def test_engine_has_no_flat_historical_package_imports():
    packages={'kernel','memory','perception','world_model','planning','self_model','action','learning','cognition','language','environment','evaluators','experiments','audit'}
    root=Path(xaip.__file__).resolve().parent
    for source in root.rglob('*.py'):
        for node in ast.walk(ast.parse(source.read_text(encoding='utf-8'))):
            if isinstance(node,ast.ImportFrom) and node.level==0:
                assert (node.module or '').split('.')[0] not in packages
            if isinstance(node,ast.Import):
                assert all(a.name.split('.')[0] not in packages for a in node.names)

def test_installed_engine_executes_in_isolated_python(tmp_path):
    code='from xaip import XAIP; from xaip.environment.xworld import NavWorld; a=XAIP(7); a.start(); w=NavWorld(7,"torus",4,4); a.observe(w.reset()); [(a.step(),a.learn(w.step(a.act()))) for _ in range(8)]; print(a.k.meta["tick"])'
    r=subprocess.run([sys.executable,'-I','-B','-c',code],cwd=tmp_path,capture_output=True,text=True,check=True)
    assert int(r.stdout.strip())>=8
