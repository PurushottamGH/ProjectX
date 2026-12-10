"""Approved environment facade for native cognition and planning."""
from __future__ import annotations
import csv
import ast
import copy
import errno
import hashlib
import io
import math
import os
from pathlib import Path
import shutil
import tempfile
import time


def _engine():
    from xaip.environment import computer_control
    return computer_control


def scan_directory(root_dir, **kwargs): return _engine().scan_directory(root_dir, **kwargs)
def plan_restructure(state, **kwargs): return _engine().plan_restructure(state, **kwargs)
def execute_plan(plan, **kwargs): return _engine().execute_plan(plan, **kwargs)
def undo_action(tx_id, **kwargs): return _engine().undo_action(tx_id, **kwargs)
def recover_transactions(**kwargs): return _engine().recover_transactions(**kwargs)
def read_transaction(tx_id, **kwargs): return _engine().read_transaction(tx_id, **kwargs)
def list_transactions(**kwargs): return _engine().list_transactions(**kwargs)
def finalize_transaction(tx_id, **kwargs): return _engine().finalize_transaction(tx_id, **kwargs)


def speech_status(): return _engine().speech_status()
def speech_synthesize(text, output_wav, *, voice=None): return _engine().speech_synthesize(text, output_wav, voice=voice)
def speech_play(input_wav): return _engine().speech_play(input_wav)
def speech_recognize(input_wav=None, *, timeout_seconds=5, grammar=None, push_to_talk=False,
                     root_dir=None, active_phrases=()):
    return _engine().speech_recognize(input_wav, timeout_seconds=timeout_seconds, grammar=grammar,
                                     push_to_talk=push_to_talk, root_dir=root_dir, active_phrases=active_phrases)
def process_sample(pid=None): return _engine().process_sample(pid)
def process_metrics(pid): return process_sample(pid)
def companion_metadata(root, *, max_files=256, max_bytes=16 * 1024 * 1024, with_fingerprint=True):
    return _engine().companion_metadata(root, max_files=max_files, max_bytes=max_bytes, with_fingerprint=with_fingerprint)
def companion_file_stamp(root, relative): return _engine().companion_file_stamp(root, relative)
def spawn_companion_process(brain_dir): return _engine().spawn_companion_process(brain_dir)
def brain_writer_lock(brain_dir, *, timeout_seconds=2): return _engine().brain_writer_lock(brain_dir, timeout_seconds=timeout_seconds)
def process_alive(pid): return _engine().process_sample(pid).get('alive', False)
def network_disabled_speech(*, timeout_seconds=120, audit_path=None, development_audit=False, acceptance_revision=None, development_revision=None):
    options = dict(timeout_seconds=timeout_seconds, audit_path=audit_path)
    if development_audit is not False:
        options['development_audit'] = development_audit
    if acceptance_revision is not None:
        options['acceptance_revision'] = acceptance_revision
    if development_revision is not None:
        options['development_revision'] = development_revision
    return _engine().network_disabled_speech(**options)
def network_guard_snapshot(): return _engine().network_guard_snapshot()
def install_network_guard_from_environment(): return _engine().install_network_guard_from_environment()
def migrate_recovery(legacy_root, new_root, *, auth_key): return _engine().migrate_recovery(legacy_root, new_root, auth_key=auth_key)
def archive_migrated_recovery(migration, *, brain_root, auth_key, metadata_backup=None):
    return _engine().archive_migrated_recovery(migration, brain_root=brain_root, auth_key=auth_key, metadata_backup=metadata_backup)
def retire_migrated_recovery(migration, *, brain_root, auth_key, checkpoint_hash):
    return _engine().retire_migrated_recovery(migration, brain_root=brain_root, auth_key=auth_key, checkpoint_hash=checkpoint_hash)
def checked_path(value, *, directory=False, must_exist=False):
    return _engine().checked_path(value, directory=directory, must_exist=must_exist)
def inventory_category(brain_root): return _engine().inventory_category(brain_root)
def check_projectx_capacity(brain_root, *, extra_files=0, extra_bytes=0):
    return _engine().check_projectx_capacity(brain_root, extra_files=extra_files, extra_bytes=extra_bytes)


def checked_root(value):
    return _engine().checked_path(value, directory=True, must_exist=True)


def contained_path(root, relative, *, exists=True):
    return _engine().contained_path(root, relative, exists=exists)


def read_file(root, relative, *, max_bytes=1_000_000):
    path = contained_path(root, relative)
    info = path.stat()
    if not path.is_file() or info.st_nlink != 1 or info.st_size > max_bytes:
        raise ValueError('bounded ordinary file required')
    with path.open('rb') as stream: data = stream.read(max_bytes + 1)
    after = path.stat()
    if len(data) > max_bytes or (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns) != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
        raise ValueError('file changed during bounded read')
    return data


def workspace_source_texts(state, *, max_files=256, max_bytes=16 * 1024 * 1024):
    """Read only bounded permitted Python sources pinned to this observation.

    A missing entry denotes an incomplete observation; callers must not infer
    absence of imports from a truncated or unread file.
    """
    if (type(max_files) is not int or not 0 <= max_files <= 256
            or type(max_bytes) is not int or not 0 <= max_bytes <= 16 * 1024 * 1024):
        raise ValueError('invalid bounded workspace source observation')
    result = {}; used = 0
    for name, meta in sorted(state.get('files', {}).items()):
        if not name.casefold().endswith('.py') or meta.get('sha256') is None: continue
        if len(result) >= max_files or meta['size'] > max_bytes - used: continue
        data = read_file(state['root'], name, max_bytes=max_bytes - used)
        if len(data) != meta['size'] or hashlib.sha256(data).hexdigest() != meta['sha256']:
            raise ValueError('workspace source changed after observation')
        try: text = data.decode('utf-8')
        except UnicodeError: continue
        result[name] = text; used += len(data)
    return result


def table_schemas(root, files):
    result = {}
    for relative, meta in files.items():
        if relative.lower().endswith('.csv') and meta['size'] <= 1_000_000:
            try:
                rows = csv.reader(io.StringIO(read_file(root, relative).decode('utf-8-sig')))
                columns = next(rows, [])
                if columns and len(columns) <= 64 and len(set(columns)) == len(columns):
                    result[relative] = {'columns': columns}
            except (UnicodeError, csv.Error): pass
    return result


def verified_repair(agent, root, relative, storage, *, goals=None, max_candidates=64, contracts=None,
                    max_steps=100000, timeout_seconds=5.0):
    """Run the established restricted repair pipeline on a bounded private copy."""
    if contracts is not None:
        return _explicit_repair(root, relative, contracts, max_candidates=max_candidates,
                                max_steps=max_steps, timeout_seconds=timeout_seconds)
    started = time.perf_counter()
    exhaustion = _search_limits(max_candidates, max_steps, timeout_seconds)
    if exhaustion:
        return {'status': 'budget_exhausted', 'success': False, 'patches': {}, 'exhaustion': exhaustion,
                'verification': {'status': 'budget_exhausted', 'exhaustion': exhaustion},
                'resources': {'guest_steps': 0, 'candidates': 0, 'elapsed_seconds': time.perf_counter() - started}}
    if max_steps != 100000 or timeout_seconds != 5.0:
        raise ValueError('custom search budgets require explicit repair contracts')
    target = checked_root(contained_path(root, relative)) if relative else checked_root(root)
    state = scan_directory(target, limits={'max_bytes': 16 * 1024 * 1024, 'max_files': 256})
    storage = checked_path(storage, directory=True, must_exist=False)
    sizes = [meta['size'] for meta in state['files'].values()]
    check_projectx_capacity(storage, extra_files=len(sizes) + 1,
                            extra_bytes=sum(sizes) + max(sizes, default=0))
    missing = []
    for directory in (storage, *storage.parents):
        if directory.exists(): break
        missing.append(directory)
    created_directories = []
    def cleanup_storage():
        while created_directories:
            directory = created_directories.pop()
            try:
                checked_path(directory, directory=True, must_exist=True).rmdir()
            except FileNotFoundError:
                pass
            except OSError as error:
                if error.errno not in {errno.ENOTEMPTY, errno.EEXIST}: raise
    # Transaction snapshots preserve their owner's aliases for rollback and
    # cannot initialize a different agent. Copy the full object graph so every
    # kernel consumer points at the private kernel throughout this search.
    from xaip.environment.search_budget import SearchBudget, search_scope
    try:
        for directory in reversed(missing):
            try:
                directory.mkdir()
                created_directories.append(directory)
            except FileExistsError:
                checked_path(directory, directory=True, must_exist=True)
        clone = copy.deepcopy(agent)
        clone._compaction_zones = []
        clone.k.config['learning_enabled'] = False
        with search_scope(SearchBudget(max_candidates=max_candidates, max_steps=max_steps,
                                       timeout_seconds=timeout_seconds)) as budget:
            try:
                try:
                    with tempfile.TemporaryDirectory(prefix='repair-', dir=storage) as temporary:
                        scratch = Path(temporary) / 'project'; scratch.mkdir()
                        for directory in state.get('directories', []):
                            budget.charge()
                            name = directory if isinstance(directory, str) else directory['path']
                            (scratch / name).mkdir(parents=True, exist_ok=True)
                        for name, meta in state['files'].items():
                            budget.charge()
                            destination = scratch / name; destination.parent.mkdir(parents=True, exist_ok=True)
                            destination = checked_path(destination, must_exist=False)
                            copied = 0; digest = hashlib.sha256()
                            with contained_path(target, name).open('rb') as source, destination.open('xb') as output:
                                while chunk := source.read(64 * 1024):
                                    budget.charge()
                                    copied += len(chunk)
                                    if copied > meta['size']: raise ValueError('repair source grew after observation')
                                    digest.update(chunk); output.write(chunk)
                            if copied != meta['size'] or digest.hexdigest() != meta['sha256']:
                                raise ValueError('repair source changed after observation')
                        _repair_unchanged(target, state)
                        result = clone.auto_repair_directory(scratch, 'projectx_repair', goals=goals, max_candidates=max_candidates,
                                                             rollback_on_failure=True, use_local_proposer=True)
                        # Sticky exhaustion cannot become success in legacy adapters.
                        budget.charge()
                        outcome = {'success': bool(result.get('success')), 'verification': result, 'patches': {}}
                        if outcome['success']:
                            after = scan_directory(scratch, limits={'max_bytes': 16 * 1024 * 1024, 'max_files': 256})
                            for name, meta in state['files'].items():
                                budget.charge()
                                if name not in after['files']: raise ValueError('repair removed an original project file')
                                if after['files'][name]['sha256'] != meta['sha256']:
                                    if not name.lower().endswith('.py'): raise ValueError('repair modified a project resource')
                                    key = (relative.rstrip('/') + '/' if relative else '') + name
                                    outcome['patches'][key] = read_file(scratch, name).decode('utf-8')
                finally:
                    cleanup_storage()
                # Include final verification, patch extraction and all scratch
                # cleanup in the same deadline before publishing success.
                outcome['resources'] = budget.resources()
                budget.charge()
            except RuntimeError as error:
                try:
                    budget.charge()
                except RuntimeError:
                    pass
                status = 'budget_exhausted' if budget.exhausted else 'verification_failed'
                outcome = {'status': status, 'success': False, 'patches': {},
                           'exhaustion': budget.exhaustion,
                           'verification': {'status': status, 'success': False,
                                            'exhaustion': budget.exhaustion, 'error': str(error)},
                           'resources': budget.resources()}
            return outcome
    finally:
        cleanup_storage()


def validate_repair_dependencies(agent, action):
    """Revalidate local taught behavior before using a compiled repair rule."""
    from xaip import python_tools
    from xaip.environment.tool_composition import binding
    if not isinstance(action, dict):
        raise ValueError('invalid taught repair action')
    dependencies = action.get('taught_dependencies', [])
    if not isinstance(dependencies, list) or len(dependencies) > 64:
        raise ValueError('invalid taught repair dependencies')
    agent.k.store.verify_integrity()
    identities = set()
    for pinned in dependencies:
        if (not isinstance(pinned, dict)
                or set(pinned) != {'id', 'name', 'version', 'source_sha256', 'type_sig'}
                or not isinstance(pinned['id'], str) or pinned['id'] in identities
                or type(pinned['version']) is not int or pinned['version'] < 1
                or not python_tools.valid_type_sig(pinned['type_sig'])):
            raise ValueError('invalid or duplicate taught repair binding')
        record = python_tools.resolve_tool(agent, pinned.get('name'))
        if record is None or binding(record) != pinned:
            raise ValueError('missing, changed or invalid taught repair behavior')
        identities.add(pinned['id'])


def _repair_contracts(contracts, *, examples=False, budget=None):
    """Validate inert complete contracts before source reads or result projection."""
    from xaip.language.task_semantics import _identifier
    from xaip.kernel.kernel import _check_json
    from xaip.environment import python_sandbox as ps
    if not isinstance(contracts, list) or not 1 <= len(contracts) <= 64:
        raise ValueError('repair requires 1..64 contracts')
    identities = set()
    for contract in contracts:
        if (not isinstance(contract, dict)
                or set(contract) != {'path', 'symbol', 'params', 'rule', 'checks', 'source_sha256'}):
            raise ValueError('invalid repair contract fields')
        params, checks, digest = contract['params'], contract['checks'], contract['source_sha256']
        if (not isinstance(contract['path'], str) or not _identifier(contract['symbol'])
                or not isinstance(params, list) or not 1 <= len(params) <= 3
                or not all(_identifier(param) for param in params) or len(set(params)) != len(params)
                or not isinstance(digest, str) or len(digest) != 64
                or any(char not in '0123456789abcdef' for char in digest)
                or not isinstance(checks, list) or len(checks) > 16):
            raise ValueError('invalid repair source, signature or checks')
        identity = (contract['path'], contract['symbol'])
        if identity in identities:
            raise ValueError('duplicate repair contract')
        identities.add(identity)
        if checks:
            ps.validate_function_tests(checks)
        if any(set(case) != {'args', 'expected'} or len(case['args']) != len(params) for case in checks):
            raise ValueError('invalid repair check arity')
        try:
            _check_json(checks)
            ps._Budget(budget).value(checks)
        except (ValueError, TypeError, RuntimeError, RecursionError, OverflowError) as error:
            active = ps.current_budget()
            if isinstance(error, RuntimeError) and ((budget is not None and budget.exhausted)
                                                    or (active is not None and active.exhausted)):
                raise
            raise ValueError('repair checks require bounded finite data') from error
        if contract['rule'] is None:
            if not examples or len(checks) < 2:
                raise ValueError('example-only preview requires two distinct supplied inputs')
            keys = [ps._observation_key(case['args']) for case in checks]
            if len(set(keys)) != len(keys):
                raise ValueError('repair preview checks require distinct supplied inputs')
        else:
            _contract_definition(contract)
            if contract['rule']['op'] == 'expression':
                if any(type(value) not in (int, float) for case in checks
                       for value in case['args'] + [case['expected']]):
                    raise ValueError('numeric expression checks require numeric inputs and results')
                expression, _ = _repair_expression(contract['rule']['expression'], params)
                runtime = ps._Budget(budget)
                runtime.value(contract['rule']['expression'])
                runtime.tick(sum(1 for _ in ast.walk(expression)))


def _repair_bound_source(root, prefix, state, contract):
    """Require one observed ordinary file and its exact fixed target signature."""
    from xaip.environment import python_sandbox as ps
    path = contract['path']
    if not path.startswith(prefix) or not path.endswith('.py') or path[len(prefix):] not in state['files']:
        raise ValueError('repair path is outside the observed selected project')
    original = read_file(root, path, max_bytes=16 * 1024 * 1024)
    if hashlib.sha256(original).hexdigest() != contract['source_sha256']:
        raise ValueError('repair source binding changed')
    tree = ps.safe_python_ast(original.decode('utf-8-sig'))
    targets = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == contract['symbol']]
    if len(targets) != 1 or [arg.arg for arg in targets[0].args.args] != contract['params']:
        raise ValueError('repair symbol/signature binding changed')
    signature = targets[0].args
    if signature.posonlyargs or signature.vararg or signature.kwarg or signature.kwonlyargs or signature.defaults or targets[0].decorator_list:
        raise ValueError('repair requires a fixed undecorated signature')
    return original


def _repair_unchanged(target, state):
    after = scan_directory(target, limits={'max_bytes': 16 * 1024 * 1024, 'max_files': 256})
    if (after['root_identity'] != state['root_identity'] or after['files'] != state['files']
            or after.get('directories') != state.get('directories')):
        raise ValueError('selected project changed during staged repair')


def _preview_rules(contract):
    """A small authored proposal vocabulary; never infer behavior from a name."""
    params, checks = contract['params'], contract['checks']
    if len(params) == 1:
        parameter = params[0]
        if all(isinstance(case['args'][0], list) for case in checks):
            return [{'op': 'first', 'value': parameter, 'empty': None},
                    {'op': 'sum', 'value': parameter, 'empty': 0},
                    {'op': 'empty', 'value': parameter}]
        if all(isinstance(case['args'][0], str) for case in checks):
            return [{'op': 'strip', 'value': parameter}, {'op': 'empty', 'value': parameter}]
    if len(params) == 2:
        if all(all(type(value) in (int, float) for value in case['args']) for case in checks):
            return [{'op': 'binary', 'operands': list(params), 'operator': op}
                    for op in ('add', 'sub', 'mul')]
        if all(all(isinstance(value, str) for value in case['args']) for case in checks):
            return [{'op': 'append', 'text': params[0], 'tail': params[1]}]
        if all(all(type(value) is bool for value in case['args']) for case in checks):
            return [{'op': 'both', 'values': list(params)}]
    if len(params) == 3 and all(all(type(value) in (int, float) for value in case['args']) for case in checks):
        return [{'op': op, 'value': params[0], 'lower': params[1], 'upper': params[2]}
                for op in ('clamp', 'inside')]
    return []


def preview_repair(root, relative, contracts, *, max_candidates=64, max_steps=100000, timeout_seconds=5.0):
    """Stage finite repair proposals in memory without authorizing any write."""
    import itertools
    from xaip.environment.learning_synthesis import HardBudget
    from xaip.environment.search_budget import SearchBudget, current_budget, search_scope
    exhaustion = _search_limits(max_candidates, max_steps, timeout_seconds)
    examples_only = isinstance(contracts, list) and any(isinstance(c, dict) and c.get('rule') is None for c in contracts)
    budget = None if exhaustion else HardBudget(max_steps, max_candidates, timeout_seconds)
    def failed(reason, resources):
        return {'success': False, 'proposals': [], 'examples_only': examples_only,
                'verification': {'status': 'budget_exhausted', 'exhaustion': reason,
                                 'general_behavior_verified': False}, 'resources': resources}
    def resources():
        return {'guest_steps': budget.steps if budget else 0, 'candidates': budget.candidate_evaluations if budget else 0,
                'elapsed_seconds': time.perf_counter() - budget.started if budget else 0.0}
    try:
        _repair_contracts(contracts, examples=True, budget=budget)
    except RuntimeError:
        active = current_budget()
        if budget is not None and budget.exhausted:
            return failed(budget.exhaustion, resources())
        if active is not None and active.exhausted:
            return failed(exhaustion or active.exhaustion, resources())
        raise
    contracts = copy.deepcopy(contracts)
    if exhaustion:
        return failed(exhaustion, resources())
    proposed_budget = SearchBudget(max_candidates=max_candidates, max_steps=max_steps, timeout_seconds=timeout_seconds)
    with search_scope(proposed_budget):
        try:
            budget.charge()
            root = checked_root(root)
            target = checked_root(contained_path(root, relative)) if relative else root
            local_root = target.relative_to(root).as_posix()
            prefix = '' if local_root == '.' else local_root + '/'
            state = scan_directory(target, limits={'max_bytes': 16 * 1024 * 1024, 'max_files': 256})
            budget.charge()
            choices = []
            for contract in contracts:
                budget.charge()
                _repair_bound_source(root, prefix, state, contract)
                choices.append(_preview_rules(contract) if contract['rule'] is None else [contract['rule']])
            proposals = []
            for rules in itertools.product(*choices):
                selected = [dict(contract, rule=rule) for contract, rule in zip(contracts, rules)]
                result = _explicit_repair(root, relative, selected, max_candidates=max_candidates,
                                          max_steps=max_steps, timeout_seconds=timeout_seconds, _budget=budget)
                budget.charge()
                if result['verification'].get('status') == 'budget_exhausted':
                    return failed(result['verification'].get('exhaustion'), resources())
                if result['success']:
                    candidate_verification = copy.deepcopy(result['verification'])
                    candidate_verification.update(general_behavior_verified=False,
                        semantic_rule_supplied=not examples_only,
                        scope='finite supplied checks and independent checks of supplied closed rules')
                    if examples_only:
                        candidate_verification.update(status='proposal_only',
                            scope='finite supplied checks and independent checks of assumed rules')
                    proposals.append({'patches': result['patches'], 'assumed_rules': copy.deepcopy(list(rules)),
                                      'candidate_verification': candidate_verification})
            _repair_unchanged(target, state)
            budget.charge()
            verification = {'status': ('proposal_only' if examples_only else 'verified') if proposals else 'no_solution',
                            'general_behavior_verified': False, 'semantic_rule_supplied': not examples_only,
                            'scope': 'supplied examples and a finite authored proposal vocabulary' if examples_only else 'supplied closed semantic rules and finite independent checks'}
            return {'success': bool(proposals), 'examples_only': examples_only, 'proposals': proposals,
                    'verification': verification, 'resources': resources()}
        except RuntimeError:
            if not budget.exhausted: raise
            return failed(budget.exhaustion, resources())


def _repair_expression(expression, params):
    """Validate a bounded arithmetic tree without granting execution authority."""
    from xaip.language.task_semantics import _identifier
    if (not isinstance(expression, str) or not 1 <= len(expression) <= 256
            or not isinstance(params, list) or not 1 <= len(params) <= 3
            or not all(_identifier(param) for param in params) or len(set(params)) != len(params)):
        raise ValueError('invalid bounded repair expression or parameters')
    try:
        tree = ast.parse(expression, mode='eval')
    except (SyntaxError, ValueError, RecursionError) as error:
        raise ValueError('invalid repair arithmetic syntax') from error
    allowed = (ast.Expression, ast.Name, ast.Load, ast.Constant, ast.BinOp,
               ast.Add, ast.Sub, ast.Mult, ast.UnaryOp, ast.UAdd, ast.USub)
    nodes = list(ast.walk(tree))
    if len(nodes) > 128:
        raise ValueError('repair expression exceeds AST bound')
    for node in nodes:
        if type(node) not in allowed:
            raise ValueError('unsupported repair arithmetic node')
        if isinstance(node, ast.Name) and node.id not in params:
            raise ValueError('repair expression name is not a bound parameter')
        if isinstance(node, ast.Constant) and (type(node.value) not in (int, float)
                or type(node.value) is float and not math.isfinite(node.value)
                or abs(node.value) > 2**63 - 1):
            raise ValueError('repair expression requires bounded finite numeric constants')
    normalized = ast.unparse(tree.body)
    if len(normalized) > 256:
        raise ValueError('normalized repair expression exceeds character bound')
    return tree, normalized


def _repair_expression_expected(node, bound, runtime):
    """Pure arithmetic semantics independent of candidate source and execution."""
    runtime.tick()
    if isinstance(node, ast.Constant):
        result = node.value
    elif isinstance(node, ast.Name):
        result = bound[node.id]
    elif isinstance(node, ast.UnaryOp):
        operand = _repair_expression_expected(node.operand, bound, runtime)
        result = -operand if isinstance(node.op, ast.USub) else +operand
    elif isinstance(node, ast.BinOp):
        left = _repair_expression_expected(node.left, bound, runtime)
        right = _repair_expression_expected(node.right, bound, runtime)
        result = left + right if isinstance(node.op, ast.Add) else left - right if isinstance(node.op, ast.Sub) else left * right
    else:
        raise ValueError('unsupported repair arithmetic semantics')
    if type(result) not in (int, float) or type(result) is float and not math.isfinite(result):
        raise ValueError('repair expression has nonfinite boundary arithmetic')
    return runtime.value(result)


def _contract_definition(contract):
    """Translate only the closed semantic data grammar into a safe definition."""
    from xaip.language.task_semantics import _identifier
    if not isinstance(contract, dict) or set(contract) != {'path', 'symbol', 'params', 'rule', 'checks', 'source_sha256'}:
        raise ValueError('invalid explicit repair contract fields')
    name, params, rule = contract['symbol'], contract['params'], contract['rule']
    if (not _identifier(name) or not isinstance(params, list) or not 1 <= len(params) <= 3
            or len(set(params)) != len(params) or not all(_identifier(p) for p in params)
            or not isinstance(rule, dict) or not isinstance(rule.get('op'), str)):
        raise ValueError('invalid explicit repair signature or rule')
    op = rule['op']
    keys = {'binary': {'op', 'operator', 'operands'}, 'clamp': {'op', 'value', 'lower', 'upper'},
            'append': {'op', 'text', 'tail'}, 'strip': {'op', 'value'}, 'empty': {'op', 'value'},
            'first': {'op', 'value', 'empty'}, 'sum': {'op', 'value', 'empty'},
            'count_compare': {'op', 'value', 'operator', 'threshold'}, 'both': {'op', 'values'},
            'inside': {'op', 'value', 'lower', 'upper'}, 'divisible': {'op', 'value', 'divisor'},
            'expression': {'op', 'expression'}}
    if op not in keys or set(rule) != keys[op]:
        raise ValueError('unsupported explicit repair rule fields')
    def parameter(key):
        value = rule[key]
        if not isinstance(value, str) or value not in params:
            raise ValueError('explicit rule operand is not a bound parameter')
        return value
    if op == 'expression':
        _, expression = _repair_expression(rule['expression'], params)
        body = 'return ' + expression
    elif op == 'binary':
        operands = rule['operands']
        if (not isinstance(operands, list) or len(operands) != 2 or any(p not in params for p in operands)
                or rule['operator'] not in ('add', 'sub', 'mul') or len(params) != 2):
            raise ValueError('invalid binary repair operands')
        body = 'return ' + operands[0] + ' ' + {'add': '+', 'sub': '-', 'mul': '*'}[rule['operator']] + ' ' + operands[1]
    elif op in ('clamp', 'inside'):
        p, lo, hi = parameter('value'), parameter('lower'), parameter('upper')
        if len(params) != 3 or len({p, lo, hi}) != 3:
            raise ValueError('invalid bound repair signature')
        body = ('if ' + p + ' < ' + lo + ':\n        return ' + lo + '\n    if ' + p + ' > ' + hi + ':\n        return ' + hi + '\n    return ' + p) if op == 'clamp' else 'return ' + p + ' >= ' + lo + ' and ' + p + ' <= ' + hi
    elif op == 'append':
        p, tail = parameter('text'), parameter('tail')
        if len(params) != 2 or p == tail: raise ValueError('invalid append signature')
        body = 'return ' + p + ' + ' + tail
    elif op == 'both':
        if rule['values'] != params or len(params) != 2:
            raise ValueError('invalid Boolean repair operands')
        body = 'return ' + params[0] + ' and ' + params[1]
    else:
        p = parameter('value')
        if len(params) != 1: raise ValueError('invalid unary repair signature')
        if op == 'strip': body = 'return ' + p + '.strip()'
        elif op == 'empty': body = 'return len(' + p + ') == 0'
        elif op == 'first':
            if rule['empty'] is not None: raise ValueError('unsupported empty-list policy')
            body = 'if len(' + p + ') == 0:\n        return None\n    return ' + p + '[0]'
        elif op == 'sum':
            if type(rule['empty']) is not int or rule['empty'] != 0: raise ValueError('unsupported sum initial value')
            body = 'result = 0\n    for item in ' + p + ':\n        result = result + item\n    return result'
        elif op == 'count_compare':
            if rule['operator'] not in ('gt', 'ge', 'lt', 'le') or type(rule['threshold']) is not int or abs(rule['threshold']) > 2**63 - 1:
                raise ValueError('invalid count threshold')
            body = 'result = 0\n    for item in ' + p + ':\n        if item ' + {'gt': '>', 'ge': '>=', 'lt': '<', 'le': '<='}[rule['operator']] + ' ' + str(rule['threshold']) + ':\n            result = result + 1\n    return result'
        elif op == 'divisible':
            if type(rule['divisor']) is not int or not 1 <= rule['divisor'] <= 2**31 - 1:
                raise ValueError('invalid divisibility contract')
            body = 'return ' + p + ' % ' + str(rule['divisor']) + ' == 0'
    return 'def ' + name + '(' + ', '.join(params) + '):\n    ' + body + '\n'


def _independent_contract_checks(contract, *, budget=None):
    """Compute boundary expectations from semantic data, independently of code."""
    rule, params = contract['rule'], contract['params']; op = rule['op']
    if op == 'expression':
        from xaip.environment import python_sandbox as ps
        tree, _ = _repair_expression(rule['expression'], params)
        runtime = ps._Budget(budget)
        runtime.value(rule['expression'])
        runtime.tick(sum(1 for _ in ast.walk(tree)))
        inputs = [[value] * len(params) for value in (0, 1, -1, 2, -3, 7)]
        for index in range(len(params)):
            for sign in (1, -1):
                args = [0] * len(params)
                args[index] = sign
                inputs.append(args)
        inputs += [[2, -3, 7][:len(params)], [-3, 7, 2][:len(params)],
                   [0.5, -1.5, 2.5][:len(params)], [-0.5, 1.5, -2.5][:len(params)]]
        cases, seen = [], set()
        for args in inputs:
            identity = tuple(args)
            if identity in seen:
                continue
            seen.add(identity)
            runtime.value(args)
            expected = _repair_expression_expected(tree.body, dict(zip(params, args)), runtime)
            cases.append({'args': args, 'expected': expected})
        return cases
    if op == 'binary': inputs = [[2, 3], [-7, 4], [0, 0], [11, -5]]
    elif op in ('clamp', 'inside'): inputs = [[-1, 0, 10], [0, 0, 10], [5, 0, 10], [10, 0, 10], [11, 0, 10]]
    elif op == 'append': inputs = [['ab', '!'], ['', 'tail'], ['a b', ''], ['Plan', '.txt']]
    elif op in ('strip', 'empty'): inputs = [[''], ['  a b  '], ['\t x\n'], [' '], ['a']]
    elif op in ('first', 'sum'): inputs = [[[]], [[2, 3, 4]], [[-3, 2]], [[0]]]
    elif op == 'count_compare':
        t = rule['threshold']; inputs = [[[]], [[t - 1, t, t + 1]], [[t, t]], [[t + 2, t - 2]]]
    elif op == 'both': inputs = [[False, False], [False, True], [True, False], [True, True]]
    else:
        d = rule['divisor']; inputs = [[-2 * d], [-1], [0], [d], [d + 1]]
    cases = []
    for args in inputs:
        bound = dict(zip(params, args))
        if op == 'binary':
            a, b = (bound[p] for p in rule['operands'])
            expected = a + b if rule['operator'] == 'add' else a - b if rule['operator'] == 'sub' else a * b
        elif op == 'append': expected = bound[rule['text']] + bound[rule['tail']]
        elif op in ('clamp', 'inside'):
            x, lo, hi = (bound[rule[k]] for k in ('value', 'lower', 'upper'))
            expected = max(lo, min(hi, x)) if op == 'clamp' else lo <= x <= hi
        elif op == 'both': expected = all(args)
        else:
            value = bound[rule['value']]
            if op == 'strip': expected = value.strip()
            elif op == 'empty': expected = len(value) == 0
            elif op == 'first': expected = next(iter(value), None)
            elif op == 'sum': expected = sum(value)
            elif op == 'divisible': expected = value % rule['divisor'] == 0
            else:
                t = rule['threshold']
                expected = sum(1 for item in value if {'gt': item > t, 'ge': item >= t, 'lt': item < t, 'le': item <= t}[rule['operator']])
        cases.append({'args': args, 'expected': expected})
    return cases


def _search_limits(max_candidates, max_steps, timeout_seconds):
    if (type(max_candidates) is not int or not 0 <= max_candidates <= 64
            or type(max_steps) is not int or not 0 <= max_steps <= 100000
            or type(timeout_seconds) not in (int, float) or not math.isfinite(timeout_seconds)
            or not 0 <= timeout_seconds <= 5.0):
        raise ValueError('search limits require 0..64 candidates, 0..100000 steps, and 0..5 seconds')
    return 'candidates' if max_candidates == 0 else 'steps' if max_steps == 0 else 'time' if timeout_seconds == 0 else None


def _explicit_repair(root, relative, contracts, *, max_candidates=64, max_steps=100000, timeout_seconds=5.0, _budget=None):
    """Read a bounded selected project and return verified replacements only."""
    from xaip.environment import python_sandbox as ps
    from xaip.environment.file_repair import py_replace_function
    from xaip.environment.learning_synthesis import HardBudget
    exhaustion = _search_limits(max_candidates, max_steps, timeout_seconds)
    if exhaustion:
        try:
            _repair_contracts(contracts)
        except RuntimeError:
            active = ps.current_budget()
            if active is None or not active.exhausted:
                raise
        return {'success': False, 'patches': {}, 'verification': {'status': 'budget_exhausted', 'exhaustion': exhaustion},
                'resources': {'guest_steps': 0, 'candidates': 0, 'elapsed_seconds': 0.0}}
    if _budget is not None and not isinstance(_budget, HardBudget):
        raise ValueError('invalid aggregate repair budget')
    budget = _budget if _budget is not None else HardBudget(max_steps, max_candidates, timeout_seconds)
    originals = {}; replacements = {}; evidence = []; tested = 0
    def measured(data, symbol, cases):
        ps.validate_function_tests(cases)
        tree = ps.safe_python_ast(data.decode('utf-8-sig'))
        runtime = ps._Budget(budget)
        for case in cases:
            runtime.value(case['args']); runtime.value(case['expected'])
        namespace = ps._execution_namespace(tree, runtime)
        try:
            results = [ps.call_python_case(namespace, runtime, symbol, case) for case in cases]
        except TypeError:
            # Incompatible inert values reject this candidate. Sticky exhaustion
            # still takes precedence, and source/contract checks stay outside.
            budget.charge()
            return False
        return all(ps.values_equal(result, case['expected']) for result, case in zip(results, cases))
    try:
        _repair_contracts(contracts, budget=budget)
        contracts = copy.deepcopy(contracts)
        if len(contracts) > max_candidates:
            budget.exhausted, budget.exhaustion = True, 'candidates'
            raise RuntimeError('repair contracts exceed candidate budget')
        budget.charge()
        root = checked_root(root)
        target = checked_root(contained_path(root, relative)) if relative else root
        local_root = target.relative_to(root).as_posix()
        prefix = '' if local_root == '.' else local_root + '/'
        state = scan_directory(target, limits={'max_bytes': 16 * 1024 * 1024, 'max_files': 256})
        budget.charge()
        definitions = [_contract_definition(contract) for contract in contracts]
        for contract, definition in zip(contracts, definitions):
            budget.charge(); path = contract['path']
            original = _repair_bound_source(root, prefix, state, contract)
            originals.setdefault(path, original)
            checks = contract['checks']
            independent = _independent_contract_checks(contract, budget=budget)
            if budget.candidate_evaluations >= budget.evaluation_limit:
                budget.exhausted, budget.exhaustion = True, 'candidates'
                raise RuntimeError('repair exceeded aggregate candidate budget')
            try:
                ps.reserve_candidate()
            except RuntimeError:
                budget.charge()
                raise
            budget.candidate_evaluations += 1
            candidate = py_replace_function(replacements.get(path, original), contract['symbol'], definition)
            tested += 1
            if not measured(candidate, contract['symbol'], checks + independent):
                return {'success': False, 'patches': {}, 'verification': {'status': 'verification_failed', 'symbol': contract['symbol']},
                        'resources': {'guest_steps': budget.steps, 'candidates': tested, 'elapsed_seconds': time.perf_counter() - budget.started}}
            replacements[path] = candidate
            evidence.append({'path': path, 'symbol': contract['symbol'], 'source_sha256': contract['source_sha256'],
                             'replacement_sha256': hashlib.sha256(candidate).hexdigest(), 'supplied_checks': len(checks), 'independent_checks': len(independent)})
        # Recheck all contracts on final staged bytes and every original binding.
        for contract in contracts:
            if not measured(replacements[contract['path']], contract['symbol'], contract['checks'] + _independent_contract_checks(contract, budget=budget)):
                raise ValueError('final staged repair lost a verified contract')
        _repair_unchanged(target, state)
        patches = {path: data.decode('utf-8') for path, data in replacements.items() if data != originals[path]}
        budget.charge()
        return {'success': True, 'patches': patches, 'verification': {'status': 'verified', 'contracts': evidence,
                'scope': 'supplied closed semantic rules and finite independent checks'},
                'resources': {'guest_steps': budget.steps, 'candidates': tested, 'elapsed_seconds': time.perf_counter() - budget.started}}
    except RuntimeError as error:
        return {'success': False, 'patches': {}, 'verification': {'status': 'budget_exhausted' if budget.exhausted else 'verification_failed', 'error': str(error), 'exhaustion': budget.exhaustion},
                'resources': {'guest_steps': budget.steps, 'candidates': tested, 'elapsed_seconds': time.perf_counter() - budget.started}}


def execute_tool_chain(agent, action, *, max_candidates=64, max_steps=100000, timeout_seconds=5.0):
    """Revalidate pinned tools and execute all stages under shared limits."""
    from xaip import python_tools
    from xaip.environment import python_sandbox as ps
    from xaip.environment import tool_composition as composition
    from xaip.environment.learning_synthesis import HardBudget
    if not isinstance(action, dict) or action.get('kind') != 'tool_chain' or not isinstance(action.get('chain'), list) or not 1 <= len(action['chain']) <= 4:
        raise ValueError('invalid typed TOOL chain action')
    args = action.get('args')
    if not isinstance(args, list) or len(args) != 1:
        raise ValueError('typed TOOL chain requires one bounded input')
    exhaustion = _search_limits(max_candidates, max_steps, timeout_seconds)
    if exhaustion:
        return {'status': 'budget_exhausted', 'verified': False, 'result': None, 'exhaustion': exhaustion,
                'resources': {'guest_steps': 0, 'candidates': 0, 'elapsed_seconds': 0.0}}
    budget = HardBudget(max_steps, timeout_seconds=timeout_seconds)
    agent.k.store.verify_integrity()
    records = {}; stages = []; dependencies = []
    for pinned in action['chain']:
        if not isinstance(pinned, dict): raise ValueError('invalid pinned TOOL identity')
        record = python_tools.resolve_tool(agent, pinned.get('name'))
        if record is None or composition.binding(record) != pinned:
            raise ValueError('missing, changed or tampered taught TOOL dependency')
        graph = composition.resolve_graph(agent, record)
        for key, item in graph.items():
            if key in records and records[key] != item: raise ValueError('conflicting taught TOOL graph')
            records[key] = item
        if len(records) > max_candidates:
            return {'status': 'budget_exhausted', 'verified': False, 'result': None, 'exhaustion': 'candidates',
                    'resources': {'guest_steps': budget.steps, 'candidates': max_candidates, 'elapsed_seconds': time.perf_counter() - budget.started}}
        if record['content']['type_sig']['arity'] != 1: raise ValueError('typed TOOL chain arity mismatch')
        stages.append((record, graph))
        dependencies.append(copy.deepcopy(pinned))
    names = [item['content']['name'] for item in records.values()]
    if len(set(names)) != len(names): raise ValueError('conflicting taught TOOL names')
    try:
        budget.charge()
        result = args[0]
        for record, graph in stages:
            budget.charge()
            content = record['content']
            if content.get('dependencies'):
                sources = {item['content']['name']: item['content']['source'] for key, item in graph.items() if key != record['id']}
                result = ps.run_python_tool_graph(content['source'], content['name'], [{'args': [result], 'expected': None}], sources,
                         params=content['params'], type_signatures=composition.runtime_metadata(graph), synthesis=budget,
                         dependency_bindings=composition.source_bindings(graph))[0]
            else:
                tree = ps.safe_python_ast(content['source'])
                runtime = ps._Budget(budget); runtime.value(result)
                runtime.verify_output_contracts = True
                runtime.function_type_sigs = composition.runtime_metadata(graph)
                namespace = ps._execution_namespace(tree, runtime)
                result = ps.call_python_case(namespace, runtime, content['name'], {'args': [result]})
        return {'status': 'verified', 'verified': True, 'result': result, 'dependencies': dependencies,
                'evidence': [item['id'] + ':' + item['source_sha256'] for item in dependencies],
                'resources': {'guest_steps': budget.steps, 'candidates': len(records), 'elapsed_seconds': time.perf_counter() - budget.started}}
    except RuntimeError as error:
        return {'status': 'budget_exhausted' if budget.exhausted else 'verification_failed', 'verified': False,
                'result': None, 'error': str(error), 'exhaustion': budget.exhaustion, 'dependencies': dependencies,
                'resources': {'guest_steps': budget.steps, 'candidates': len(records), 'elapsed_seconds': time.perf_counter() - budget.started}}
