"""JSON-lines learner process; never receives reference programs or evaluator paths."""
import copy
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.dont_write_bytecode = True

from xaip import XAIP
from xaip.instructions import capture_agent, restore_agent


CONDITIONS = {
    'COLD': {'controlled_synthesis': True},
    'EXACT_REUSE': {'controlled_synthesis': True},
    'ABSTRACTION_ONLY': {'controlled_synthesis': True, 'structural_learning': True},
    'FULL_LEARNER': {'controlled_synthesis': True, 'structural_learning': True,
                     'search_priors': True, 'active_inquiry': True},
}


def install_airlock():
    allowed = [(ROOT / 'src').resolve(), Path(sys.base_prefix).resolve()]
    script = Path(__file__).resolve()

    def audit(event, args):
        if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
            path = Path(os.fsdecode(args[0])).resolve()
            mode = args[1]
            flags = args[2] if len(args) > 2 else 0
            if (isinstance(mode, str) and any(c in mode for c in 'wax+')) or flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT):
                raise PermissionError('worker filesystem writes denied')
            if path != script and not any(path.is_relative_to(root) for root in allowed):
                raise PermissionError('worker file outside runtime/source airlock')
        elif event in ('os.listdir', 'os.scandir', 'os.system', 'subprocess.Popen', 'socket.connect'):
            raise PermissionError('worker external access denied')
    sys.addaudithook(audit)


def send(value):
    print(json.dumps(value, sort_keys=True, allow_nan=False), flush=True)


def oracle(args):
    send({'event': 'oracle_query', 'args': args})
    answer = json.loads(sys.stdin.readline())
    if set(answer) != {'answer'}:
        raise ValueError('invalid scalar oracle response')
    return answer['answer']


def train(agent, material):
    metrics = {'wall_seconds': 0, 'cpu_seconds': 0, 'candidate_evaluations': 0, 'ast_steps': 0,
               'programs': 0, 'failures': []}
    wall, cpu = time.perf_counter(), time.process_time()
    for task in material:
        agent.observe_code(task['source'], label=task['family'])
        try:
            result = agent.invent_tool(task['name'], task['examples'], candidate_source=task['source'],
                                       max_candidates=128, intent_hint=task['intent'])
            metrics['candidate_evaluations'] += result.get('candidate_evaluations', result['candidates_tried'])
            metrics['ast_steps'] += result.get('ast_steps', 0)
            metrics['programs'] += 1
        except ValueError as error:
            metrics['failures'].append({'name': task['name'], 'error': str(error)})
            d = getattr(error, 'diagnostics', {})
            metrics['candidate_evaluations'] += d.get('candidate_evaluations', d.get('candidates_tried', 0))
            metrics['ast_steps'] += d.get('ast_steps', 0)
    metrics.update(wall_seconds=time.perf_counter() - wall, cpu_seconds=time.process_time() - cpu)
    metrics['schemas'] = len(agent.learned_schemas())
    return metrics


def solve(agent, task, feedback, budget):
    wall, cpu = time.perf_counter(), time.process_time()
    try:
        result = agent.invent_tool(task['name'], task['examples'], max_candidates=budget['candidates'],
                                   max_steps=budget['steps'], input_domain=task['domain'],
                                   intent_hint=task['intent'], oracle=oracle if feedback == 'active' else None)
        result.update(total_cpu_seconds=time.process_time() - cpu, total_wall_seconds=time.perf_counter() - wall)
        return {'completed': True, 'result': result}
    except (ValueError, RuntimeError, TypeError) as error:
        diagnostics = dict(getattr(error, 'diagnostics', {}), total_cpu_seconds=time.process_time() - cpu,
                           total_wall_seconds=time.perf_counter() - wall)
        return {'completed': False, 'error_type': type(error).__name__, 'error': str(error), 'diagnostics': diagnostics}


def main():
    install_airlock()
    agent = snapshot = condition = None
    for line in sys.stdin:
        message = json.loads(line)
        op = message['op']
        if op == 'initialize':
            condition = message['condition']
            agent = XAIP(message['seed'], config=CONDITIONS[condition])
            metrics = train(agent, message['training']) if condition != 'COLD' else {'programs': 0, 'schemas': 0,
                          'wall_seconds': 0, 'cpu_seconds': 0, 'candidate_evaluations': 0, 'ast_steps': 0, 'failures': []}
            snapshot = capture_agent(agent)
            send({'event': 'initialized', 'training': metrics, 'condition': condition,
                  'learned_library': {'schemas': agent.learned_schemas(),
                                      'grammar_prior': agent.k.store.get('semantic', 'GRAMMAR_PRIOR|success')}})
        elif op == 'solve':
            restore_agent(agent, snapshot)
            response = solve(agent, message['task'], message['feedback'], message['budget'])
            send({'event': 'result', **response})
        elif op == 'additional_learning':
            restore_agent(agent, snapshot)
            metrics = train(agent, message['training']) if condition != 'COLD' else {'programs': 0}
            snapshot = capture_agent(agent)
            send({'event': 'learned', 'training': metrics})
        elif op == 'close':
            send({'event': 'closed'})
            return
        else:
            raise ValueError('unknown worker operation')


if __name__ == '__main__':
    main()
