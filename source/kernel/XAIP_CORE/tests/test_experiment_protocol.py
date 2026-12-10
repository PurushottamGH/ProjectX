"""Process-level oracle/file boundary and hard-budget regressions."""
import json
import os
from pathlib import Path
import subprocess
import sys


def test_worker_file_airlock_denies_external_oracle_file(tmp_path):
    hidden = tmp_path / 'private_answers.json'
    hidden.write_text('{"answer": 17}')
    scripts = Path(__file__).resolve().parents[1] / 'tests'
    code = ('import sys;sys.path.insert(0,sys.argv[1]);from _learner_worker import install_airlock;'
            'install_airlock();open(sys.argv[2]).read()')
    child = subprocess.run([sys.executable, '-B', '-c', code, str(scripts), str(hidden)], capture_output=True, text=True)
    assert child.returncode != 0
    assert 'PermissionError' in child.stderr and 'outside runtime/source airlock' in child.stderr
    assert '"answer": 17' not in child.stdout


def test_worker_cold_never_receives_oracle_without_a_query():
    worker = Path(__file__).resolve().parents[1] / 'tests' / '_learner_worker.py'
    messages = [{'op': 'initialize', 'condition': 'COLD', 'seed': 27, 'training': []},
                {'op': 'solve', 'feedback': 'passive', 'budget': {'candidates': 8, 'steps': 10000},
                 'task': {'name': 'f', 'examples': [{'args': [1], 'expected': 2}, {'args': [3], 'expected': 6}],
                          'intent': 'double', 'domain': [[0], [2], [4]]}}, {'op': 'close'}]
    process = subprocess.run([sys.executable, '-B', str(worker)], input=''.join(json.dumps(m) + '\n' for m in messages),
                             capture_output=True, text=True)
    assert process.returncode == 0, process.stderr
    outputs = [json.loads(line) for line in process.stdout.splitlines()]
    assert [r['event'] for r in outputs] == ['initialized', 'result', 'closed']
    result = outputs[1]
    diagnostics = result.get('result', result.get('diagnostics'))
    assert diagnostics['candidates_tried'] <= 8 and diagnostics['ast_steps'] <= 10000
