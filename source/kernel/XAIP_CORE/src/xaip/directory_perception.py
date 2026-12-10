"""Checked directory perception and literal-only convention contracts.

Examples are parsed as data; assertion runners and companion metadata are never
executed. Contracts use the same declarative schema as explicit directory goals.
"""
from __future__ import annotations

import ast
import copy
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import socket
import tokenize

from xaip.environment.containment import ContainmentZone, validate_directory_max_candidates
from xaip.environment.python_sandbox import safe_python_ast, function_name, values_equal
from xaip.kernel.kernel import _check_json, canon

_SECTIONS = {"py_tests", "csv_contracts", "json_contracts", "md_contracts"}
_SOURCE_LIMIT = 1_000_000
_EXAMPLE_LIMIT = 256


def checked_token_similarity(left, right, *, use_native=True):
    """Expose pure local token/edit features across the environment boundary."""
    from xaip.environment.rust_accelerator import token_jaccard_and_edit_distance
    return token_jaccard_and_edit_distance(left, right, use_native=use_native)


def local_accelerator_status():
    """Report the actual optional local engine without triggering installation."""
    try:
        from xaip.environment.rust_accelerator import accelerator_status
    except ImportError:
        return {'status': 'unavailable', 'reason': 'Local accelerator module is unavailable'}
    return accelerator_status()


def _system_memory():
    """Read physical memory from Windows; unavailable platforms stay explicit."""
    import ctypes
    class MemoryStatus(ctypes.Structure):
        _fields_ = [('length', ctypes.c_uint32), ('load', ctypes.c_uint32),
                    ('total_physical', ctypes.c_uint64), ('available_physical', ctypes.c_uint64),
                    ('total_pagefile', ctypes.c_uint64), ('available_pagefile', ctypes.c_uint64),
                    ('total_virtual', ctypes.c_uint64), ('available_virtual', ctypes.c_uint64),
                    ('available_extended_virtual', ctypes.c_uint64)]
    if os.name != 'nt':
        return {'status': 'unavailable', 'reason': 'Windows memory API is unavailable'}
    try:
        memory = MemoryStatus()
        memory.length = ctypes.sizeof(memory)
        query = ctypes.windll.kernel32.GlobalMemoryStatusEx
        if not query(ctypes.byref(memory)):
            return {'status': 'unavailable', 'reason': 'Windows memory query failed'}
        total, available = int(memory.total_physical), int(memory.available_physical)
        if total <= 0 or not 0 <= available <= total or not 0 <= memory.load <= 100:
            return {'status': 'unavailable', 'reason': 'Windows memory query returned invalid values'}
        return {'status': 'available', 'total_bytes': total, 'available_bytes': available,
                'used_bytes': total - available, 'load_percent': int(memory.load)}
    except (AttributeError, OSError, ValueError):
        return {'status': 'unavailable', 'reason': 'Windows memory API is unavailable'}


def _system_workspace(root, entry_limit=10000):
    """Count bounded metadata without opening files or following directory links."""
    result = {'status': 'available', 'path': str(root), 'file_count': 0,
              'directory_count': 0, 'bytes': 0, 'skipped_entries': 0,
              'summary_bounded': False, 'entry_limit': entry_limit, 'contents_read': False}
    pending = [root]; visited = 0
    while pending:
        directory = pending.pop()
        try:
            with os.scandir(directory) as entries:
                for entry in entries:
                    if visited >= entry_limit:
                        result.update(status='partial', summary_bounded=True)
                        return result
                    visited += 1
                    # Integrity keys and Git internals do not enter the summary.
                    if entry.name.casefold() in {'.brain-key', '.git'}:
                        result['skipped_entries'] += 1
                        continue
                    try:
                        metadata = entry.stat(follow_symlinks=False)
                        if entry.is_symlink() or getattr(metadata, 'st_file_attributes', 0) & 0x400:
                            result['skipped_entries'] += 1
                        elif entry.is_dir(follow_symlinks=False):
                            result['directory_count'] += 1
                            pending.append(Path(entry.path))
                        elif entry.is_file(follow_symlinks=False):
                            result['file_count'] += 1
                            result['bytes'] += metadata.st_size
                        else:
                            result['skipped_entries'] += 1
                    except OSError:
                        result['status'] = 'partial'
                        result['skipped_entries'] += 1
        except OSError:
            result['status'] = 'partial'
            result['skipped_entries'] += 1
    return result


def perceive_system_health(root_dir=None):
    """Observe local hardware, workspace metadata and the fixed loopback port.

    Socket reachability is a TCP observation, not service authentication. No
    remote hosts, file contents, subprocesses or physical writes are involved.
    CPU utilization remains unmeasured. The optional local accelerator reports
    its own measured availability without downloading or building anything.
    """
    root = Path.cwd() if root_dir is None else Path(root_dir).expanduser()
    if str(root).startswith(('\\\\', '//')):
        raise ValueError('system health requires a selected local directory')
    try:
        root = root.resolve(strict=True)
        if not root.is_dir():
            raise ValueError('system health requires a selected local directory')
    except OSError as error:
        raise ValueError('system health requires an existing selected directory') from error
    if str(root).startswith(('\\\\', '//')):
        raise ValueError('system health requires a selected local directory')
    ram = _system_memory()
    count = os.cpu_count()
    cpu = {'status': 'available' if count is not None else 'unavailable',
           'logical_count': count, 'utilization_status': 'unmeasured'}
    try:
        usage = shutil.disk_usage(root)
        disk = {'status': 'available', 'path': str(root), 'total_bytes': usage.total,
                'used_bytes': usage.used, 'free_bytes': usage.free}
    except OSError:
        disk = {'status': 'unavailable', 'path': str(root), 'reason': 'Disk usage query failed'}
    services = []
    for name, port in (('projectx', 8765),):
        reachable = False
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                probe.settimeout(0.1)
                reachable = probe.connect_ex(('127.0.0.1', port)) == 0
        except OSError:
            pass
        services.append({'name': name, 'port': port, 'reachable': reachable,
                         'observation': 'tcp_only'})
    workspace = _system_workspace(root)
    return {'schema': 'projectx-system-health-v1',
            'status': 'available' if all(item['status'] == 'available' for item in (ram, cpu, disk, workspace)) else 'partial',
            'read_only': True, 'ram': ram, 'cpu': cpu, 'disk': disk,
            'accelerator': local_accelerator_status(),
            'workspace': workspace, 'loopback': {'host': '127.0.0.1', 'services': services}}


def _finite_literal(node):
    """Decode bounded JSON literals without calling any workspace function."""
    nodes = list(ast.walk(node))
    if len(nodes) > 2000:
        raise ValueError("example AST exceeds resource bounds")
    value = ast.literal_eval(node)
    _check_json(value)
    # Bound integers/strings and nested values before retaining a convention.
    pending = [(value, 0)]
    units = 0
    while pending:
        item, depth = pending.pop()
        units += 1
        if depth > 64 or units > 10000:
            raise ValueError("example value exceeds resource bounds")
        if type(item) is int and item.bit_length() > 4096:
            raise ValueError("example integer exceeds resource bounds")
        if isinstance(item, str):
            units += len(item)
        elif isinstance(item, list):
            pending.extend((child, depth + 1) for child in item)
        elif isinstance(item, dict):
            pending.extend((child, depth + 1) for pair in item.items() for child in pair)
        if units > 10000:
            raise ValueError("example value exceeds resource bounds")
    return value


def _literal_arguments(call):
    """Decode one argument list without executing a constructor or function."""
    if not isinstance(call, ast.Call):
        raise ValueError("literal example requires a call")
    if any(isinstance(arg, ast.Starred) for arg in call.args) or any(key.arg is None for key in call.keywords):
        raise ValueError("expanded example arguments are forbidden")
    args = [_finite_literal(arg) for arg in call.args]
    kwargs = {key.arg: _finite_literal(key.value) for key in call.keywords}
    if len(kwargs) != len(call.keywords):
        raise ValueError("duplicate example keyword arguments")
    return args, kwargs


def _literal_case(expression):
    if (not isinstance(expression, ast.Compare) or len(expression.ops) != 1
            or not isinstance(expression.ops[0], ast.Eq) or len(expression.comparators) != 1
            or not isinstance(expression.left, ast.Call)):
        return None
    call = expression.left
    try:
        args, kwargs = _literal_arguments(call)
        expected = _finite_literal(expression.comparators[0])
        constructor = call.func.value if isinstance(call.func, ast.Attribute) else None
        initialization = _literal_arguments(constructor) if isinstance(constructor, ast.Call) else None
    except (ValueError, TypeError, RecursionError, MemoryError):
        return None
    case = {"args": args, "expected": expected}
    if kwargs:
        case["kwargs"] = kwargs
    if initialization is not None:
        case["init_args"] = initialization[0]
        if initialization[1]:
            case["init_kwargs"] = initialization[1]
    return call.func, case


def _source_examples(source):
    """Yield literal call examples only from documented convention locations."""
    if not isinstance(source, str) or len(source) > _SOURCE_LIMIT:
        return
    try:
        tree = ast.parse(source.lstrip("\ufeff"))
        if len(list(ast.walk(tree))) > 2000:
            return
    except (SyntaxError, ValueError, TypeError, RecursionError):
        return
    documents = [ast.get_docstring(tree, clean=False) or ""]
    documents.extend(ast.get_docstring(node, clean=False) or "" for node in tree.body
                     if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)))
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            documents.append(ast.get_docstring(node, clean=False) or "")
            documents.extend(ast.get_docstring(method, clean=False) or "" for method in node.body
                             if isinstance(method, ast.FunctionDef))
    texts = []
    for document in documents:
        lines = document.splitlines()
        for index, line in enumerate(lines):
            line = line.strip()
            if not line.startswith(">>>"):
                continue
            example = line[3:].strip()
            # Also accept the ordinary two-line doctest form for literal output.
            if "==" not in example and index + 1 < len(lines):
                following = lines[index + 1].strip()
                if following and not following.startswith((">>>", "...")):
                    example += " == " + following
            texts.append(example)
    try:
        for token in tokenize.generate_tokens(io.StringIO(source.lstrip("\ufeff")).readline):
            if token.type == tokenize.COMMENT:
                match = re.fullmatch(r"#\s*TEST:\s*(.*?)\s*", token.string)
                if match:
                    # Token locations distinguish a convention arrow from an
                    # arrow inside a literal string or nested call argument.
                    body = match[1]
                    depth = 0
                    try:
                        for item in tokenize.generate_tokens(io.StringIO(body).readline):
                            if item.type != tokenize.OP:
                                continue
                            if item.string in ("(", "[", "{"):
                                depth += 1
                            elif item.string in (")", "]", "}"):
                                depth -= 1
                            elif item.string == "->" and depth == 0:
                                texts.append(body[:item.start[1]] + " == " + body[item.end[1]:])
                                break
                    except (tokenize.TokenError, IndentationError):
                        continue
    except (tokenize.TokenError, IndentationError):
        pass
    count = 0
    for text in texts:
        if len(text) > 10000:
            continue
        try:
            expression = ast.parse(text, mode="eval").body
        except (SyntaxError, ValueError, TypeError, RecursionError):
            continue
        pair = _literal_case(expression)
        if pair is not None:
            yield tree, pair
            count += 1
            if count >= _EXAMPLE_LIMIT:
                return
    for node in tree.body:
        if isinstance(node, ast.Assert):
            pair = _literal_case(node.test)
            if pair is not None:
                yield tree, pair
                count += 1
                if count >= _EXAMPLE_LIMIT:
                    return
            continue
        if (not isinstance(node, ast.FunctionDef) or not node.name.startswith("test_")
                or node.args.args or node.args.posonlyargs or node.args.kwonlyargs
                or node.args.vararg or node.args.kwarg):
            continue
        for statement in node.body:
            if not isinstance(statement, ast.Assert):
                continue
            pair = _literal_case(statement.test)
            if pair is not None:
                yield tree, pair
                count += 1
                if count >= _EXAMPLE_LIMIT:
                    return


def _append_case(tests, function, case):
    cases = tests.setdefault(function, [])
    if not any(values_equal(existing, case) for existing in cases):
        cases.append(copy.deepcopy(case))


def infer_python_tests(source: str) -> dict:
    """Infer bounded local function examples from source without executing it.

Only finite JSON literals in positional/keyword arguments and expected outputs
are supported, matching containment's serializable contract boundary.
"""
    tests = {}
    for tree, (target, case) in _source_examples(source):
        defined = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
        if isinstance(target, ast.Name) and function_name(target.id) and target.id in defined:
            _append_case(tests, target.id, case)
        elif (isinstance(target, ast.Attribute) and isinstance(target.value, ast.Call)
              and isinstance(target.value.func, ast.Name) and function_name(target.attr)):
            class_name = target.value.func.id
            cls = next((node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name), None)
            if function_name(class_name) and cls is not None and any(
                    isinstance(node, ast.FunctionDef) and node.name == target.attr for node in cls.body):
                _append_case(tests, class_name + "." + target.attr, case)
    return dict(sorted(tests.items()))


def _directory_python_tests(files):
    tests = {}
    for path, data in sorted(files.items()):
        if PurePosixPath(path).suffix.lower() != ".py":
            continue
        try:
            source = data.decode("utf-8-sig")
        except UnicodeError:
            continue
        parent = PurePosixPath(path).parent
        runner = PurePosixPath(path).name.lower().startswith("test_")
        for tree, (target, case) in _source_examples(source):
            definitions = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
            classes = {node.name for node in tree.body if isinstance(node, ast.ClassDef)}
            aliases, modules = {}, {}
            rebound, declared = set(), set()
            imported_names = set()
            for statement in tree.body:
                if isinstance(statement, ast.ImportFrom) and statement.level == 0 and function_name(statement.module):
                    for alias in statement.names:
                        if function_name(alias.name):
                            local = alias.asname or alias.name
                            if local in imported_names:
                                rebound.add(local)
                            imported_names.add(local)
                            aliases[local] = (statement.module, alias.name)
                elif isinstance(statement, ast.Import):
                    for alias in statement.names:
                        if function_name(alias.name):
                            local = alias.asname or alias.name
                            if local in imported_names:
                                rebound.add(local)
                            imported_names.add(local)
                            modules[local] = alias.name
                else:
                    if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        declared.add(statement.name)
                        if not isinstance(statement, ast.FunctionDef) or not statement.name.startswith('test_'):
                            continue
                    # A convention name must still refer to its imported or
                    # declared binding. Ambiguous shadowed names are ignored.
                    rebound.update(node.id for node in ast.walk(statement)
                                   if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)))
                    rebound.update(node.name for node in ast.walk(statement)
                                   if isinstance(node, (ast.MatchAs, ast.MatchStar, ast.ExceptHandler)) and node.name)
                    rebound.update(node.rest for node in ast.walk(statement)
                                   if isinstance(node, ast.MatchMapping) and node.rest)
                    rebound.update(node.name for node in ast.walk(statement)
                                   if node is not statement and isinstance(node, (ast.FunctionDef, ast.ClassDef)))
                    rebound.update(alias.asname or alias.name for node in ast.walk(statement)
                                   if isinstance(node, (ast.Import, ast.ImportFrom)) for alias in node.names)
            ambiguous = rebound | (declared & (set(aliases) | set(modules)))
            destination, function = None, None
            if isinstance(target, ast.Name) and function_name(target.id):
                if target.id in ambiguous or runner and target.id in declared:
                    continue
                if target.id in definitions and not runner:
                    destination, function = path, target.id
                elif target.id in aliases:
                    module, function = aliases[target.id]
                    destination = (parent / (module + ".py")).as_posix()
                elif runner:
                    destination = (parent / (PurePosixPath(path).name[5:])).as_posix()
                    function = target.id
            elif (isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name)
                  and target.value.id in modules and target.value.id not in ambiguous and function_name(target.attr)):
                destination = (parent / (modules[target.value.id] + ".py")).as_posix()
                function = target.attr
            elif (isinstance(target, ast.Attribute) and isinstance(target.value, ast.Call)
                  and function_name(target.attr)):
                constructor = target.value.func
                class_name = None
                if isinstance(constructor, ast.Name) and function_name(constructor.id):
                    if constructor.id in ambiguous or runner and constructor.id in declared:
                        continue
                    if constructor.id in classes and not runner:
                        destination, class_name = path, constructor.id
                    elif constructor.id in aliases:
                        module, class_name = aliases[constructor.id]
                        destination = (parent / (module + ".py")).as_posix()
                    elif runner:
                        destination = (parent / PurePosixPath(path).name[5:]).as_posix()
                        class_name = constructor.id
                elif (isinstance(constructor, ast.Attribute) and isinstance(constructor.value, ast.Name)
                      and constructor.value.id in modules and constructor.value.id not in ambiguous
                      and function_name(constructor.attr)):
                    destination = (parent / (modules[constructor.value.id] + ".py")).as_posix()
                    class_name = constructor.attr
                if class_name is not None:
                    function = class_name + "." + target.attr
            if (destination in files and destination.lower().endswith(".py")
                    and not PurePosixPath(destination).name.lower().startswith("test_")):
                _append_case(tests.setdefault(destination, {}), function, case)
    return {path: dict(sorted(functions.items())) for path, functions in sorted(tests.items())}


def _merge_inferred(target, discovered):
    """Combine independent conventions; contradictory tests stay unsatisfied."""
    from xaip.environment.containment import _relative
    from xaip.environment.python_sandbox import validate_function_tests, callable_target_name
    for section, contracts in discovered.items():
        if section not in _SECTIONS or not isinstance(contracts, dict):
            raise ValueError("invalid convention contract section")
        current = target.setdefault(section, {})
        for path, contract in sorted(contracts.items()):
            _relative(path)
            suffix = {"py_tests": ".py", "csv_contracts": ".csv", "json_contracts": ".json", "md_contracts": ".md"}[section]
            if not path.lower().endswith(suffix) or not isinstance(contract, dict):
                raise ValueError("invalid convention contract for " + path)
            if section == "py_tests":
                functions = current.setdefault(path, {})
                for function, cases in sorted(contract.items()):
                    if not callable_target_name(function):
                        raise ValueError("Python examples require public function names")
                    validate_function_tests(cases)
                    _check_json(cases)
                    for case in cases:
                        _append_case(functions, function, case)
            elif path not in current:
                current[path] = copy.deepcopy(contract)
            elif current[path] != contract:
                raise ValueError("conflicting convention contracts: " + path)


def _companion_contract(value):
    """Accept goal-shaped data and per-file JSON schema defaults."""
    if not isinstance(value, dict):
        return {}
    if "goals" in value:
        if not isinstance(value["goals"], dict):
            raise ValueError("companion goals must be a mapping")
        value = value["goals"]
    if set(value) & _SECTIONS or not value:
        if set(value) - _SECTIONS:
            raise ValueError("unknown companion goal section")
        return value
    contracts = {}
    if isinstance(value.get("files"), dict):
        for path, schema in sorted(value["files"].items()):
            if not isinstance(path, str) or not isinstance(schema, dict):
                continue
            suffix = PurePosixPath(path).suffix.lower()
            if suffix == ".json":
                defaults = copy.deepcopy(schema.get("defaults", {}))
                if not isinstance(defaults, dict):
                    continue
                properties = schema.get("properties", {})
                if isinstance(properties, dict):
                    for key, definition in sorted(properties.items()):
                        if isinstance(definition, dict) and "default" in definition:
                            defaults.setdefault(key, copy.deepcopy(definition["default"]))
                if defaults:
                    contracts.setdefault("json_contracts", {})[path] = {"defaults": defaults}
            elif suffix == ".csv" and "columns" in schema:
                contracts.setdefault("csv_contracts", {})[path] = {key: copy.deepcopy(schema[key])
                    for key in ("columns", "min_rows", "filter") if key in schema}
            elif suffix == ".py" and isinstance(schema.get("tests"), dict):
                contracts.setdefault("py_tests", {})[path] = copy.deepcopy(schema["tests"])
            elif suffix == ".md" and any(key in schema for key in ("title", "headers", "required_headers")):
                contracts.setdefault("md_contracts", {})[path] = {key: copy.deepcopy(schema[key])
                    for key in ("title", "headers", "required_headers", "doc_type", "source_json", "require_provenance")
                    if key in schema}
    return contracts


def _report_directive(text, parent, files):
    """Parse a grounded report declaration as bounded inert tokens."""
    from xaip.environment.containment import _relative
    from xaip.language.writer import validate_markdown_headers
    match = re.fullmatch(r"#\s*REPORT:\s*(.*?)\s*", text, re.I)
    if match is None:
        return None
    if len(text) > 10000:
        raise ValueError("report directive exceeds resource bounds")
    try:
        tokens = shlex.split(match[1], posix=True)
    except ValueError as error:
        raise ValueError("malformed report directive") from error
    if not tokens:
        raise ValueError("report directive requires a destination and title")
    destination = _relative(tokens[0])
    if not destination.lower().endswith(".md"):
        raise ValueError("report directive requires a Markdown destination")
    options = {}
    for token in tokens[1:]:
        key, separator, value = token.partition("=")
        if not separator or key not in {"title", "source_json"} or key in options:
            raise ValueError("invalid report directive option")
        options[key] = value
    title = options.get("title")
    validate_markdown_headers([title])
    result = {"title": title, "headers": [title]}
    if "source_json" in options:
        source = _relative(options["source_json"])
        if not source.lower().endswith(".json"):
            raise ValueError("report source must be a JSON path")
        result["source_json"] = _relative((parent / source).as_posix())
    else:
        summaries = [path for path in files if PurePosixPath(path).parent == parent
                     and PurePosixPath(path).name.casefold() == "summary.json"]
        if len(summaries) == 1:
            result["source_json"] = summaries[0]
    return {_relative((parent / destination).as_posix()): result}


def _report_directives(path, data, files):
    """Use real Python comment tokens or standalone README directive lines."""
    try:
        source = data.decode("utf-8-sig")
    except UnicodeError:
        return
    if len(source) > _SOURCE_LIMIT:
        return
    if path.lower().endswith(".py"):
        try:
            comments = [token.string for token in tokenize.generate_tokens(io.StringIO(source).readline)
                        if token.type == tokenize.COMMENT]
        except (tokenize.TokenError, IndentationError):
            return
    elif PurePosixPath(path).name.casefold() == "readme.md":
        comments = [line.strip() for line in source.splitlines()]
    else:
        return
    for text in comments:
        report = _report_directive(text, PurePosixPath(path).parent, files)
        if report is not None:
            yield report


def _infer_directory_goals_from_files(files):
    from xaip.environment.file_repair import clean_rows, csv_input, csv_metrics, read_json
    goals = {}
    for path, data in sorted(files.items()):
        name = PurePosixPath(path).name.lower()
        if name in {"contracts.json", "schema.json"}:
            value = read_json(data)
            _merge_inferred(goals, _companion_contract(value))
        elif name == "readme.md":
            try:
                text = data.decode("utf-8-sig")
            except UnicodeError:
                continue
            for match in re.finditer(r"```(?:json|xaip)\s*\n(.*?)\n\s*```", text, re.S | re.I):
                try:
                    value = read_json(match[1].encode("utf-8"))
                except ValueError:
                    continue
                _merge_inferred(goals, _companion_contract(value))
        for report in _report_directives(path, data, files):
            _merge_inferred(goals, {"md_contracts": report})
    inferred_tests = _directory_python_tests(files)
    if inferred_tests:
        _merge_inferred(goals, {"py_tests": inferred_tests})
    numeric = {}
    for path, data in sorted(files.items()):
        if not path.lower().endswith(".csv"):
            continue
        try:
            with csv_input(data.decode("utf-8-sig")) as stream:
                columns = next(csv.reader(stream, strict=True))
            if not columns or any(not column for column in columns) or len(set(columns)) != len(columns):
                continue
            cleaned = clean_rows(data, columns)
            with csv_input(cleaned.decode("utf-8")) as stream:
                count = max(0, len(list(csv.reader(stream, strict=True))) - 1)
        except (UnicodeError, ValueError, csv.Error, StopIteration):
            continue
        goals.setdefault("csv_contracts", {}).setdefault(path, {"columns": columns, "min_rows": count})
        metrics = []
        for column in columns:
            try:
                metrics.append((column, csv_metrics(cleaned, column)))
            except (ValueError, UnicodeError, csv.Error, OverflowError):
                continue
        if len(metrics) == 1:
            numeric[path] = metrics[0]
    # There is one honest conventional association: one numeric CSV beside a
    # summary.json. Ambiguous tables require a companion or explicit contract.
    for path in sorted(files):
        if PurePosixPath(path).name.lower() != "summary.json":
            continue
        siblings = [name for name in numeric if PurePosixPath(name).parent == PurePosixPath(path).parent]
        if len(siblings) != 1 or path in goals.get("json_contracts", {}):
            continue
        csv_path = siblings[0]
        column, metrics = numeric[csv_path]
        goals.setdefault("json_contracts", {})[path] = {
            "aggregate_csv": {"csv_path": csv_path, "column": column, "key": "metrics"},
            "equals": {"key": "metrics", "expected": metrics}}
    return {section: paths for section, paths in sorted(goals.items()) if paths}


def infer_directory_goals(root_dir: Path | str) -> dict:
    """Infer deterministic repair contracts from a checked regular directory.

Python conventions are literal doctests, ``# TEST: call(...) -> value`` and
simple assertions in top-level ``test_*`` functions. ``contracts.json`` and
``schema.json`` accept directory-goal mappings (optionally inside ``goals``);
README accepts fenced JSON/xaip mappings. Schema ``files`` entries support JSON
property defaults and Markdown report headers. A ``# REPORT: REPORT.md
title="Project Summary"`` comment or README line supplies a report contract,
with a unique sibling ``summary.json`` as its grounded source. A unique numeric
CSV feeds a sibling ``summary.json`` under ``metrics``. Literal class calls
retain constructor arguments under ``init_args``/``init_kwargs``.
Assertion-runner files remain observation-only.
"""
    from xaip.environment.containment import _directory_files
    return _infer_directory_goals_from_files(_directory_files(root_dir))


def directory_convention_input(name, data=None):
    """Identify regular contract sources that physical repairs must preserve."""
    basename = PurePosixPath(name).name.casefold()
    if basename in {'contracts.json', 'schema.json'} or basename.startswith('test_') and basename.endswith('.py'):
        return True
    if basename != 'readme.md' or data is None:
        return False
    from xaip.environment.file_repair import read_json
    try:
        text = data.decode('utf-8-sig')
    except UnicodeError:
        return False
    if any(re.fullmatch(r"#\s*REPORT:\s*.*", line.strip(), re.I) for line in text.splitlines()):
        return True
    for match in re.finditer(r'```(?:json|xaip)\s*\n(.*?)\n\s*```', text, re.S | re.I):
        try:
            if _companion_contract(read_json(match[1].encode('utf-8'))):
                return True
        except ValueError:
            continue
    return False


def merge_directory_goals(inferred, goals):
    """Honor explicit contracts and add only non-conflicting Python examples."""
    if goals is None:
        return copy.deepcopy(inferred)
    if not isinstance(goals, dict) or set(goals) - _SECTIONS:
        raise ValueError("goals must contain only py_tests, csv_contracts, json_contracts and md_contracts")
    result = copy.deepcopy(goals)
    for section in _SECTIONS:
        if section in result and not isinstance(result[section], dict):
            raise TypeError(section + " must be a path mapping")
    for path, functions in inferred.get("py_tests", {}).items():
        for function, cases in functions.items():
            current = result.setdefault("py_tests", {}).setdefault(path, {}).setdefault(function, [])
            if not isinstance(current, list):
                raise ValueError("Python tests must be a nonempty test list")
            explicit = copy.deepcopy(current)
            for case in cases:
                same_input = lambda prior: (values_equal(prior.get("args", []), case.get("args", []))
                    and values_equal(prior.get("kwargs", {}), case.get("kwargs", {}))
                    and values_equal(prior.get("init_args", []), case.get("init_args", []))
                    and values_equal(prior.get("init_kwargs", {}), case.get("init_kwargs", {})))
                if any(same_input(prior) and not values_equal(prior.get("expected"), case.get("expected"))
                       for prior in explicit if isinstance(prior, dict)):
                    continue
                _append_case({function: current}, function, case)
    return result


def containment_from_directory(root_dir, goals=None, auth_key=None, agent=None, max_candidates=None):
    """Keep legacy surfaces unless an existing binding gives them another meaning."""
    zone = ContainmentZone.from_directory(root_dir, goals=goals, auth_key=auth_key,
                                          max_candidates=max_candidates)
    if agent is None:
        return zone
    agent.k.store.verify_integrity()
    bindings = {}
    for key in agent.k.store.keys("semantic", "STATE_PRED|"):
        record = agent.k.store.get("semantic", key)
        content = record.get("content") if isinstance(record, dict) else None
        bindings[key.removeprefix("STATE_PRED|")] = (
            content.get("predicates") if isinstance(content, dict) else None)

    def compatible(candidate):
        return all(node not in bindings or bindings[node] == vector
                   for node, vector in candidate.state_predicates().items())

    if compatible(zone):
        return zone
    schema = sorted(zone._spec["predicates"])
    # The candidate order depends on the schema, so registering a selected
    # mapping cannot change the next allocation for that same schema.
    for attempt in range(256):
        seed = int(hashlib.sha256(canon(["directory_namespace", schema, attempt])
                                  .encode("utf-8")).hexdigest()[:16], 16)
        candidate = ContainmentZone(zone.root, zone._spec, seed=seed, auth_key=auth_key,
                                    surface_prefix=f"n{attempt % 9 + 1}",
                                    _candidate_limit=zone._candidate_limit)
        if compatible(candidate):
            return candidate
    raise ValueError("no compatible directory state namespace within allocation budget")


def checked_python_source(source, module_resolver=None):
    """Inspect workspace syntax through the public cognitive boundary adapter."""
    return safe_python_ast(source, module_resolver=module_resolver)


def checked_python_method_pattern(source, function, tests, module_resolver=None):
    """Expose independently verified class fields as pure concept inputs."""
    from xaip.environment.python_sandbox import pure_method_pattern
    return pure_method_pattern(source, function, tests, module_resolver=module_resolver)


def _observed(value):
    """Retain non-JSON output types in a deterministic, finite receipt."""
    if type(value) in (str, int, bool, type(None)):
        return value
    if type(value) is float:
        return value if math.isfinite(value) else {'type': 'float', 'value': repr(value)}
    if type(value) is list:
        return [_observed(item) for item in value]
    if type(value) is dict and all(type(key) is str for key in value):
        return {key: _observed(item) for key, item in value.items()}
    if type(value) in (tuple, set, frozenset):
        values = [_observed(item) for item in value]
        if type(value) is not tuple:
            values.sort(key=canon)
        return {'type': type(value).__name__, 'items': values}
    if type(value) is dict:
        values = [[_observed(key), _observed(item)] for key, item in value.items()]
        return {'type': 'dict', 'items': sorted(values, key=canon)}
    return {'type': type(value).__name__}


def observe_python_function_failures(data, function, tests, resolver):
    """Observe all cases in one namespace with the normal shared sandbox budget."""
    from xaip.environment.python_sandbox import _Budget, _execution_namespace, call_python_case
    from xaip.kernel.kernel import canon
    budget = _Budget()
    try:
        tree = safe_python_ast(data.decode('utf-8-sig'), module_resolver=resolver)
        for case in tests:
            budget.value(case.get('args', []))
            budget.value(case.get('kwargs', {}))
            budget.value(case.get('init_args', []))
            budget.value(case.get('init_kwargs', {}))
            budget.value(case['expected'])
        namespace = _execution_namespace(tree, budget)
    except (ValueError, TypeError, RuntimeError, RecursionError, UnicodeError) as exc:
        failures = []
        for i, case in enumerate(tests):
            observed = dict(index=i, args=_observed(case.get('args', [])),
                            kwargs=_observed(case.get('kwargs', {})), expected=_observed(case['expected']),
                            exception_type=type(exc).__name__)
            if '.' in function:
                observed.update(init_args=_observed(case.get('init_args', [])),
                                init_kwargs=_observed(case.get('init_kwargs', {})))
            failures.append(observed)
        return failures
    failures = []
    for i, case in enumerate(tests):
        observed = {'index': i, 'args': _observed(case.get('args', [])),
                    'kwargs': _observed(case.get('kwargs', {})), 'expected': _observed(case['expected'])}
        if '.' in function:
            observed.update(init_args=_observed(case.get('init_args', [])),
                            init_kwargs=_observed(case.get('init_kwargs', {})))
        try:
            actual = call_python_case(namespace, budget, function, case)
            if values_equal(actual, case['expected']):
                continue
            observed['actual'] = _observed(actual)
        except Exception as exc:
            observed['exception_type'] = type(exc).__name__
        failures.append(observed)
    return failures


def checked_python_function_tests(data, function, tests, module_resolver=None):
    """Evaluate a declared function contract through the checked sandbox boundary."""
    from xaip.environment.python_sandbox import py_function_tests
    return py_function_tests(data, function, tests, module_resolver=module_resolver)


def checked_python_function_fingerprint(data, function, module_resolver=None):
    """Bind a proven function's AST independently of later sibling body edits."""
    from xaip.environment.python_sandbox import locate_function
    tree = safe_python_ast(data.decode('utf-8-sig'), module_resolver=module_resolver)
    node = locate_function(tree, function)
    if node is None:
        return None
    if '.' in function:
        cls = next(item for item in tree.body if isinstance(item, ast.ClassDef) and item.name == function.split('.')[0])
        cls = copy.deepcopy(cls)
        cls.body = [item for item in cls.body if isinstance(item, ast.FunctionDef)
                    and item.name in {'__init__', node.name}]
        node = cls
    return hashlib.sha256(ast.dump(node, include_attributes=False).encode('utf-8')).hexdigest()


def counterfactual_python_repair(data, function, tests, diagnostics=None, module_resolver=None):
    """Return an in-memory byte repair; no physical workspace action is performed."""
    from xaip.environment.file_repair import py_auto_repair
    return py_auto_repair(data, function, tests, diagnostics=diagnostics, module_resolver=module_resolver)
