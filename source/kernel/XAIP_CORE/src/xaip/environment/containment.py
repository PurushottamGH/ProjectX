"""Declarative filesystem tasks in a dedicated, caller-owned sandbox.

All operations use checked relative paths. Snapshots contain bytes in memory;
restore uses atomic file replacements and verifies the complete manifest. The
directory as a whole is not atomically swapped. Callers must own the directory
exclusively: this is a task environment, not an OS boundary for hostile code or
concurrent filesystem writers. No arbitrary task callbacks are executed.
"""
from __future__ import annotations

import csv
import copy
import hashlib
import hmac
import io
import json
import os
import math
import random
from types import MappingProxyType
from pathlib import Path, PurePosixPath
import stat
import tempfile
import weakref
from typing import Optional

from .xworld import Observation
from .file_repair import (merge_defaults, clean_rows, csv_input, json_set_nested, csv_filter_rows, csv_metrics,
                         py_syntax_valid, py_function_tests, py_replace_function, function_name,
                         py_auto_repair, py_synthesize_function, validate_function_tests, py_transform_json,
                         json_key_path, read_json, values_equal, py_tool_transform_json,
                         python_tool_definition, doc_write_report, markdown_sections,
                         markdown_source_matches, validate_document_options, validate_markdown_headers)
from xaip.kernel.kernel import IntegrityError, normalize_auth_key
from .python_sandbox import validate_python_concepts, callable_target_name

__all__ = ["ContainmentZone", "ContainmentIncident"]
_PROTECTED = {"xaip_core", "project_x", "archive"}
_DEVICES = {"con", "prn", "aux", "nul", "conin$", "conout$"}
_DEVICES.update(f"{p}{i}" for p in ("com", "lpt") for i in "123456789¹²³")


def _canon(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _component(name):
    if (not name or name in (".", "..") or name.rstrip(" .") != name
            or any(ord(c) < 32 or c in '<>:"|?*\\/' for c in name)
            or name.casefold() in _PROTECTED
            or name.split(".")[0].casefold() in _DEVICES):
        raise PermissionError(f"unsafe sandbox path component: {name!r}")


def _relative(value):
    if not isinstance(value, str) or not value:
        raise PermissionError("file paths must be nonempty relative strings")
    value = value.replace("\\", "/")
    parts = value.split("/")
    for part in parts:
        _component(part)
    return "/".join(parts)


def _checked_stat(path):
    s = path.lstat()
    if (stat.S_ISLNK(s.st_mode)
            or getattr(s, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise PermissionError(f"links/reparse points are forbidden: {path}")
    if not (stat.S_ISDIR(s.st_mode) or stat.S_ISREG(s.st_mode)):
        raise PermissionError(f"special files are forbidden: {path}")
    if stat.S_ISREG(s.st_mode) and s.st_nlink != 1:
        raise PermissionError(f"hardlinked files are forbidden: {path}")
    return s


def _label(value):
    if not isinstance(value, str) or not value.strip() or any(c in value for c in "|+\r\n"):
        raise ValueError("names must be nonempty strings without key delimiters")
    return value


def _strings(value, field):
    if (not isinstance(value, list) or not value or not all(isinstance(x, str) and x for x in value)
            or len(set(value)) != len(value)):
        raise ValueError(f"{field} must be a nonempty list of distinct strings")


def _directory_files(root_dir):
    """Read a regular-file inventory while enforcing the containment boundary."""
    raw = Path(root_dir).absolute()
    for path in reversed((raw, *raw.parents)):
        if path != path.anchor and path.name:
            _component(path.name)
        _checked_stat(path)
    root = raw.resolve(strict=True)
    for path in reversed((root, *root.parents)):
        if path.name:
            _component(path.name)
        _checked_stat(path)
    source = Path(__file__).resolve().parents[3]
    if root == source or root in source.parents or source in root.parents:
        raise PermissionError("sandbox overlaps the engine installation")
    if not root.is_dir():
        raise PermissionError("sandbox root must be an existing directory")
    files, aliases = {}, set()

    def checked(name):
        _relative(name)
        path = root
        for part in name.split("/"):
            path /= part
            try:
                _checked_stat(path)
            except FileNotFoundError:
                pass
        if not path.resolve(strict=False).is_relative_to(root):
            raise PermissionError("file operation escapes sandbox")
        return path

    def walk(directory):
        for entry in sorted(directory.iterdir()):
            name = entry.relative_to(root).as_posix()
            alias = name.casefold()
            if alias in aliases:
                raise PermissionError("case-aliased sandbox entries")
            aliases.add(alias)
            path = checked(name)
            info = _checked_stat(path)
            if stat.S_ISDIR(info.st_mode):
                walk(path)
            else:
                files[name] = path.read_bytes()

    walk(root)
    return files


def _directory_id(kind, *parts):
    slug = "_".join("".join(c.lower() if c.isalnum() else "_" for c in part) for part in parts)
    digest = _sha(_canon(list(parts)).encode())[:12]
    return f"{kind}:{slug[:48]}:{digest}"


def _discovered_csv_columns(data):
    if data is not None:
        try:
            with csv_input(data.decode("utf-8-sig")) as stream:
                header = next(csv.reader(stream, strict=True))
            if header and all(isinstance(column, str) and column for column in header) \
                    and len(set(header)) == len(header):
                return header
        except (UnicodeError, ValueError, csv.Error, StopIteration):
            pass
    return ["value"]


def _valid_json_bytes(data):
    if data is None:
        return False
    try:
        read_json(data)
        return True
    except (ValueError, TypeError, RecursionError):
        return False


def _directory_spec(root_dir, goals):
    """Translate optional declarative contracts into an ordinary task spec."""
    files = _directory_files(root_dir)
    from xaip.directory_perception import (_infer_directory_goals_from_files, merge_directory_goals,
                                         directory_convention_input)
    goals = merge_directory_goals(_infer_directory_goals_from_files(files), goals)
    if not isinstance(goals, dict) or set(goals) - {"py_tests", "csv_contracts", "json_contracts", "md_contracts"}:
        raise ValueError("goals must contain only py_tests, csv_contracts, json_contracts and md_contracts")
    sections = {}
    for section, suffix, fields in (
            ("py_tests", ".py", None),
            ("csv_contracts", ".csv", {"columns", "min_rows", "filter"}),
            ("json_contracts", ".json", {"defaults", "aggregate_csv", "equals", "py_transform", "tool_transform"}),
            ("md_contracts", ".md", {"title", "doc_type", "headers", " headers", "required_headers", "source_json", "require_provenance"})):
        raw = goals.get(section, {})
        if not isinstance(raw, dict):
            raise TypeError(f"{section} must be a path mapping")
        contracts = {}
        for name, contract in raw.items():
            path = _relative(name)
            if not path.casefold().endswith(suffix) or not isinstance(contract, dict):
                raise ValueError(f"invalid {section} contract for {name!r}")
            if fields is not None and set(contract) - fields:
                raise ValueError(f"unknown {section} fields for {path}")
            contracts[path] = contract
        sections[section] = contracts
    def convention_input(name):
        return directory_convention_input(name, files.get(name))

    paths = {name for name in files if name.casefold().endswith((".py", ".csv", ".json"))
             and not convention_input(name)}
    for contracts in sections.values():
        if any(convention_input(name) for name in contracts):
            raise ValueError("assertion runners and companion contracts are read-only convention inputs")
        paths.update(contracts)
    if len({path.casefold() for path in paths}) != len(paths):
        raise PermissionError("case-aliased directory goal paths")
    if not paths:
        raise ValueError("directory perception requires a .py, .csv, .json or explicit .md goal")
    predicates, actions = {}, {}

    def add_predicate(kind, parts, check):
        name = _directory_id(kind, *parts)
        if name in predicates and predicates[name] != check:
            raise ValueError("conflicting discovered predicate")
        predicates[name] = check

    def add_action(kind, parts, operations):
        name = _directory_id(kind, *parts)
        if name in actions and actions[name] != operations:
            raise ValueError("conflicting discovered action")
        actions[name] = operations

    for path in sorted(paths):
        data = files.get(path)
        if path.casefold().endswith(".md"):
            contract = sections["md_contracts"][path]
            aliases = [field for field in ("headers", " headers", "required_headers") if field in contract]
            if len(aliases) > 1:
                raise ValueError("Markdown contract must use only one headers field")
            title = contract.get("title", PurePosixPath(path).stem)
            doc_type = contract.get("doc_type", "executive_report")
            headers = contract[aliases[0]] if aliases else [title]
            check = {"check": "markdown_sections", "path": path, "required_headers": headers,
                     "require_provenance": contract.get("require_provenance", True)}
            operation = {"op": "doc_write_report", "path": path, "title": title,
                         "doc_type": doc_type, "required_headers": headers}
            if "source_json" in contract:
                check["source_json"] = operation["source_json"] = _relative(contract["source_json"])
            add_predicate("markdown_sections", (path,), check)
            add_action("doc_write_report", (path,), [operation])
            continue
        if path.casefold().endswith(".py"):
            add_predicate("py_syntax_valid", (path,), {"check": "py_syntax_valid", "path": path})
            tests_by_function = sections["py_tests"].get(path, {})
            for function, tests in sorted(tests_by_function.items()):
                if not callable_target_name(function):
                    raise ValueError("Python tests require public function names")
                validate_function_tests(tests)
                check = {"check": "py_function_tests", "path": path, "function": function, "tests": tests}
                operation = {"op": "py_auto_repair", "path": path, "function": function, "tests": tests}
                add_predicate("py_function_tests", (path, function), check)
                add_action("py_auto_repair", (path, function), [operation])
            continue
        if path.casefold().endswith(".csv"):
            contract = sections["csv_contracts"].get(path, {})
            columns = contract["columns"] if "columns" in contract else _discovered_csv_columns(data)
            filtered = "filter" in contract
            if "min_rows" in contract or filtered:
                check = {"check": "csv_min_rows", "path": path, "columns": columns,
                         "min_rows": contract.get("min_rows", 0)}
                if filtered:
                    check["filter"] = contract["filter"]
                add_predicate("csv_min_rows", (path,), check)
            else:
                add_predicate("csv_columns", (path,),
                              {"check": "csv_columns", "path": path, "columns": columns})
            if filtered:
                operation = dict(contract["filter"], op="csv_filter_rows", path=path, columns=columns)
                add_action("csv_filter_rows", (path,), [operation])
            else:
                add_action("csv_clean_rows", (path,),
                           [{"op": "csv_clean_rows", "path": path, "columns": columns}])
            continue

        contract = sections["json_contracts"].get(path, {})
        add_predicate("json_valid", (path,), {"check": "json_valid", "path": path})
        defaults = contract.get("defaults", {})
        if not isinstance(defaults, dict):
            raise TypeError("JSON defaults must be dict")
        fields = set(defaults)
        aggregate = contract.get("aggregate_csv")
        if aggregate is not None:
            if not isinstance(aggregate, dict) or set(aggregate) - {"csv_path", "column", "json_path", "key"}:
                raise ValueError("invalid CSV aggregation contract")
            if "json_path" in aggregate and _relative(aggregate["json_path"]) != path:
                raise ValueError("aggregate_csv json_path must name its contract file")
            operation = {"op": "json_aggregate_csv", "csv_path": _relative(aggregate.get("csv_path")),
                         "column": aggregate.get("column"), "json_path": path, "key": aggregate.get("key")}
            key = aggregate.get("key")
            if isinstance(key, str) and key:
                fields.add(key)
            elif isinstance(key, list) and key and isinstance(key[0], str):
                fields.add(key[0])
            add_action("json_aggregate_csv", (path,), [operation])
        if fields:
            add_predicate("json_fields", (path,),
                          {"check": "json_fields", "path": path, "fields": sorted(fields)})
        if "defaults" in contract or not contract and not _valid_json_bytes(data):
            add_action("json_merge_defaults", (path,),
                       [{"op": "json_merge_defaults", "path": path, "defaults": defaults}])

        producers = bool(aggregate)
        for kind, field in (("py_transform_json", "py_transform"), ("py_tool_transform_json", "tool_transform")):
            transform = contract.get(field)
            if transform is None:
                continue
            producers = True
            allowed = ({"py_path", "function", "input_path", "key"} if field == "py_transform"
                       else {"tool", "input_path", "key"})
            if not isinstance(transform, dict) or set(transform) - allowed:
                raise ValueError(f"invalid {field} contract")
            operation = {"op": kind, "input_path": _relative(transform.get("input_path")), "output_path": path}
            if field == "py_transform":
                operation.update(py_path=_relative(transform.get("py_path")), function=transform.get("function"))
            else:
                operation["tool"] = transform.get("tool")
            if "key" in transform:
                operation["key"] = transform["key"]
            add_action(kind, (path,), [operation])
        if "equals" in contract:
            expected, key = contract["equals"], None
            if isinstance(expected, dict) and set(expected) == {"key", "expected"}:
                key, expected = expected["key"], expected["expected"]
            check = {"check": "json_equals", "path": path, "expected": expected}
            if key is not None:
                check["key"] = key
            add_predicate("json_equals", (path,), check)
            if not producers:
                keys = json_key_path(key)
                if keys is None:
                    add_action("write_json", (path,),
                               [{"op": "write_json", "path": path, "value": expected}])
                else:
                    add_action("json_set_nested", (path,),
                               [{"op": "json_set_nested", "path": path, "keys": keys, "value": expected}])
    if not actions:
        # Syntax-only Python has no honest automatic repair without examples.
        # A byte-preserving checked action still exposes the ordinary Observation API.
        if not files:
            raise ValueError("directory goals provide no executable repair action")
        path = sorted(files)[0]
        actions[_directory_id("directory_check", (path,))] = [{"op": "copy_file", "src": path, "dst": path}]
    return {"predicates": dict(sorted(predicates.items())), "actions": dict(sorted(actions.items()))}


class _ZoneSnapshot(dict):
    """Physical-content equality for snapshots; dict() exposes strict metadata equality.

    Epochs and signatures always remain present and are verified during restore.
    Equality is a convenience for comparing filesystem state, never authentication.
    """
    def __eq__(self, other):
        if isinstance(other, _ZoneSnapshot):
            volatile = {"snapshot_seq", "hmac_sha256"}
            return ({k: v for k, v in self.items() if k not in volatile}
                    == {k: v for k, v in other.items() if k not in volatile})
        return super().__eq__(other)

    def __ne__(self, other):
        return not self == other


def validate_directory_max_candidates(value):
    """Validate an optional directory search budget before any state change."""
    if value is not None and (type(value) is not int or not 1 <= value <= 512):
        raise ValueError("max_candidates must be an integer from 1 to 512")


class ContainmentZone:
    @classmethod
    def from_directory(cls, root_dir: Path | str, goals: Optional[dict] = None, seed: int = 0,
                       surface_prefix: str = "n1", zone_id: Optional[str] = None,
                       auth_key: Optional[str | bytes] = None,
                       max_candidates: Optional[int] = None) -> "ContainmentZone":
        """Perceive standard workspace files without a hand-authored task spec."""
        validate_directory_max_candidates(max_candidates)
        spec = _directory_spec(root_dir, goals)
        if max_candidates is not None:
            for operations in spec["actions"].values():
                for operation in operations:
                    if operation["op"] in ("py_auto_repair", "py_synthesize_function"):
                        operation["max_candidates"] = max_candidates
        return cls(root_dir, spec, seed=seed, auth_key=auth_key,
                   surface_prefix=surface_prefix, zone_id=zone_id,
                   _candidate_limit=512 if max_candidates is not None else 256)

    def __init__(self, root_dir: Path, tasks_spec: dict, seed: int = 0, auth_key=None, surface_prefix="n1",
                 zone_id: str = None, epoch_state: dict | None = None, *, _candidate_limit=256):
        if type(_candidate_limit) is not int or _candidate_limit not in (256, 512):
            raise ValueError("candidate limit must be 256 or 512")
        self._candidate_limit = _candidate_limit
        self._auth_key = normalize_auth_key(auth_key)
        if (not isinstance(surface_prefix, str) or len(surface_prefix) != 2
                or surface_prefix[0] != "n" or surface_prefix[1] not in "123456789"):
            raise ValueError("surface_prefix must be n1 through n9")
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise TypeError("seed must be int")
        raw = Path(root_dir).absolute()
        # Check lexical ancestors before resolve, so a link cannot conceal a
        # protected host path. Check all ancestors for junctions as well.
        for p in reversed((raw, *raw.parents)):
            if p != p.anchor and p.name:
                _component(p.name)
            _checked_stat(p)
        self.root_dir = raw.resolve(strict=True)
        for p in reversed((self.root_dir, *self.root_dir.parents)):
            if p.name:
                _component(p.name)
            _checked_stat(p)
        source = Path(__file__).resolve().parents[3]
        if (self.root_dir == source or self.root_dir in source.parents
                or source in self.root_dir.parents):
            raise PermissionError("sandbox overlaps the engine installation")
        if not self.root_dir.is_dir():
            raise PermissionError("sandbox root must be an existing directory")
        self._root_identity = self._identity(_checked_stat(self.root_dir))
        self.seed = seed
        if zone_id is not None and (not isinstance(zone_id, str) or not zone_id.strip()):
            raise ValueError("zone_id must be a nonempty string")
        self._snapshot_seq = 0
        self._min_valid_seq = 0
        self.rollback_count = 0
        self.step_count = 0
        self.last_error = None
        self._registered_tools = {}
        self._bound_tool_records = {}
        self._composition_owner = None
        self._agent_synced_tools = set()
        self._tool_executions = []
        self._repair_lessons = []
        self._python_concepts = []
        self._repair_executions = []
        # JSON copy rejects callbacks and isolates the spec from caller mutation.
        if not isinstance(tasks_spec, dict):
            raise TypeError("tasks_spec must be dict")
        self._spec = json.loads(_canon(tasks_spec))
        self.zone_id = zone_id if zone_id is not None else _sha(
            _canon({"root": str(self.root_dir), "seed": seed, "spec": self._spec}).encode())
        self._validate_spec()
        self._scan()
        self._names = sorted(self._spec["predicates"])
        size = 1 << len(self._names)
        offset = int(_sha(f"{seed}|containment".encode())[:8], 16) % 10000
        self._surfaces = {tuple(bool(i & (1 << j)) for j in range(len(self._names))):
                          f"{surface_prefix}{(offset + i) % 10000:04d}" for i in range(size)}
        self._surface_ids = set(self._surfaces.values())
        goal = self._spec.get("goal", {n: True for n in self._names})
        if set(goal) != set(self._names):
            raise ValueError("goal must specify every predicate")
        self.goal = self._surfaces[tuple(goal[n] for n in self._names)]
        self._task_goal = self.goal
        if epoch_state is not None:
            self.import_epoch_state(epoch_state)

    @property
    def root(self):
        """Public canonical root identity for durable agent bindings."""
        return self.root_dir

    def register_python_tool(self, tool_name, source):
        """Validate fully before replacing a manual or synchronized tool."""
        python_tool_definition(source, tool_name)
        self._registered_tools[tool_name] = source
        self._bound_tool_records.pop(tool_name, None)

    def sync_python_tools(self, mapping):
        """Atomically replace agent bindings, retaining other manual names."""
        if not isinstance(mapping, dict):
            raise TypeError("tool mapping must be dict")
        for name, source in mapping.items():
            python_tool_definition(source, name)
        tools = {name: source for name, source in self._registered_tools.items()
                 if name not in self._agent_synced_tools}
        tools.update(mapping)
        self._registered_tools = tools
        self._agent_synced_tools = set(mapping)
        self._bound_tool_records = {}
        self._composition_owner = None

    def sync_python_tool_records(self, sources, bundles, owner):
        """Bind checked inert dependency snapshots and retain their live owner.

        The owner reference checks staleness outside the interpreter. No owner,
        resolver or callback is placed in a guest namespace.
        """
        from .tool_composition import validate_bundle
        if not isinstance(bundles, dict) or not set(bundles) <= set(sources):
            raise ValueError('invalid synchronized dependency mapping')
        reference = weakref.ref(owner)
        for name, bundle in bundles.items():
            root, _, _ = validate_bundle(bundle)
            if root['content']['name'] != name or root['content']['source'] != sources[name]:
                raise ValueError('synchronized dependency root mismatch')
        # Validation and copying finish before any prior binding is replaced.
        prepared = copy.deepcopy(bundles)
        self.sync_python_tools(sources)
        self._bound_tool_records = prepared
        self._composition_owner = reference

    def tool_execution_log(self, offset=0):
        """Return defensive execution evidence; snapshots never rewind it."""
        if type(offset) is not int or not 0 <= offset <= len(self._tool_executions):
            raise ValueError("invalid tool execution offset")
        return copy.deepcopy(self._tool_executions[offset:])

    def sync_python_concepts(self, entries):
        """Atomically replace checked canonical concept bindings."""
        if not isinstance(entries, list):
            raise TypeError("Python concepts must be a list")
        self._python_concepts = validate_python_concepts(entries)

    def bind_concepts(self, records):
        """Bind validated agent memory records through a defensive atomic copy."""
        from xaip.python_tools import valid_concept_record
        if not isinstance(records, list):
            raise TypeError("Python concept records must be a list")
        if any(not valid_concept_record(record) for record in records):
            raise ValueError("invalid learned Python concept record")
        self.sync_python_concepts([dict({name: record['content'][name] for name in
                                        ('arity', 'template', 'kind', 'type_sig', 'uses', 'times_used', 'keywords')
                                        if name in record['content']}, id=record['id']) for record in records])

    def repair_execution_log(self, offset=0):
        """Return persistent defensive evidence of module repair attempts."""
        if type(offset) is not int or not 0 <= offset <= len(self._repair_executions):
            raise ValueError("invalid repair execution offset")
        return copy.deepcopy(self._repair_executions[offset:])

    def repair_lessons(self, offset=0):
        """Return observed repair evidence; restoring files never rewinds it."""
        if type(offset) is not int or not 0 <= offset <= len(self._repair_lessons):
            raise ValueError("invalid repair lesson offset")
        return copy.deepcopy(self._repair_lessons[offset:])

    @property
    def task_goal(self):
        """The task's configured goal, independent of navigation reset goals."""
        return self._task_goal

    @staticmethod
    def _identity(s):
        return s.st_dev, s.st_ino

    def _root_check(self):
        for p in reversed((self.root_dir, *self.root_dir.parents)):
            _checked_stat(p)
        if self._identity(_checked_stat(self.root_dir)) != self._root_identity:
            raise PermissionError("sandbox root was replaced")

    def _path(self, name):
        name = _relative(name)
        self._root_check()
        p = self.root_dir
        for part in name.split("/"):
            p = p / part
            try:
                _checked_stat(p)
            except FileNotFoundError:
                pass
        resolved = p.resolve(strict=False)
        if not resolved.is_relative_to(self.root_dir):
            raise PermissionError("file operation escapes sandbox")
        for part in resolved.relative_to(self.root_dir).parts:
            _component(part)
        return p

    def _scan(self):
        self._root_check()
        files, directories, aliases = {}, [], set()

        def walk(directory):
            for entry in sorted(directory.iterdir()):
                name = entry.relative_to(self.root_dir).as_posix()
                _relative(name)
                alias = name.casefold()
                if alias in aliases:
                    raise PermissionError("case-aliased sandbox entries")
                aliases.add(alias)
                p = self._path(name)
                s = _checked_stat(p)
                if stat.S_ISDIR(s.st_mode):
                    directories.append(name)
                    walk(p)
                else:
                    files[name] = p.read_bytes()

        walk(self.root_dir)
        return files, sorted(directories)

    def module_resolver(self):
        """Return fresh checked sources for public direct sibling Python files."""
        files, _ = self._scan()
        modules = {}
        for name, data in sorted(files.items()):
            path = Path(name)
            if ('/' in name or path.suffix != '.py' or not function_name(path.stem)
                    or path.name.casefold().startswith('test_')):
                continue
            try:
                source = data.decode('utf-8-sig')
            except UnicodeError:
                continue
            if len(source) <= 1_000_000:
                modules[path.stem] = source
        return modules

    def _validate_pattern(self, pattern):
        if (not isinstance(pattern, dict) or not pattern
                or not set(pattern) <= set(self._spec["predicates"])
                or any(type(v) is not bool for v in pattern.values())):
            raise ValueError("predicate patterns require known names and booleans")

    def _validate_spec(self):
        spec = self._spec
        if set(spec) - {"predicates", "actions", "goal", "hazards", "auto_rollback_on_hazard"}:
            raise ValueError("unknown tasks_spec field")
        predicates, actions = spec.get("predicates"), spec.get("actions")
        if not isinstance(predicates, dict) or not 1 <= len(predicates) <= 13:
            raise ValueError("one to thirteen predicates required")
        if not isinstance(actions, dict) or not actions:
            raise ValueError("at least one action required")
        checks = {"json_valid", "json_fields", "csv_columns", "csv_min_rows", "file_exists", "sha256",
                  "py_syntax_valid", "py_function_tests", "json_equals", "markdown_sections"}
        for name, check in predicates.items():
            _label(name)
            if not isinstance(check, dict) or check.get("check") not in checks:
                raise ValueError("unknown validation predicate")
            self._path(check.get("path"))
            kind = check["check"]
            extra = {"json_fields": {"fields"}, "csv_columns": {"columns"},
                     "csv_min_rows": {"columns", "min_rows"}, "sha256": {"sha256"},
                     "py_function_tests": {"function", "tests"}, "json_equals": {"expected"},
                     "markdown_sections": {"required_headers"}}.get(kind, set())
            required = {"check", "path"} | extra
            optional = ({"key"} if kind == "json_equals" else
                        {"filter"} if kind == "csv_min_rows" else
                        {"require_provenance", "source_json"} if kind == "markdown_sections" else set())
            if not required <= set(check) or set(check) - required - optional:
                raise ValueError("invalid predicate fields")
            if kind == "json_equals":
                json_key_path(check.get("key"))
            if kind == "markdown_sections":
                validate_markdown_headers(check["required_headers"])
                if type(check.get("require_provenance", True)) is not bool:
                    raise TypeError("require_provenance must be bool")
                if "source_json" in check:
                    self._path(check["source_json"])
                    if check["source_json"].casefold() == check["path"].casefold():
                        raise ValueError("Markdown source and output paths must differ")
            if kind == "json_fields":
                _strings(check["fields"], "fields")
            if kind == "py_function_tests":
                if not callable_target_name(check["function"]) or not isinstance(check["tests"], list):
                    raise ValueError("Python tests require a public function name and a test list")
            if kind in ("csv_columns", "csv_min_rows"):
                _strings(check["columns"], "columns")
            if kind == "csv_min_rows":
                if type(check["min_rows"]) is not int or check["min_rows"] < 0:
                    raise ValueError("min_rows must be a nonnegative integer")
                if "filter" in check:
                    rule = check["filter"]
                    if (not isinstance(rule, dict) or set(rule) != {"column", "allowed"}
                            or not isinstance(rule["column"], str) or rule["column"] not in check["columns"]
                            or not isinstance(rule["allowed"], list) or not rule["allowed"]
                            or any(not isinstance(value, str) for value in rule["allowed"])):
                        raise ValueError("CSV filtering requires a known column and nonempty string list")
            if kind == "sha256":
                h = check["sha256"]
                if not isinstance(h, str) or len(h) != 64 or any(c not in "0123456789abcdef" for c in h):
                    raise ValueError("sha256 must be a lowercase hex digest")
        fields = {"write_text": {"path", "text"}, "write_json": {"path", "value"},
                  "json_set": {"path", "field", "value"}, "write_csv": {"path", "columns", "rows"},
                  "json_merge_defaults": {"path", "defaults"}, "csv_clean_rows": {"path", "columns"},
                  "json_set_nested": {"path", "keys", "value"},
                  "csv_filter_rows": {"path", "columns", "column", "allowed"},
                  "py_replace_function": {"path", "function", "source"},
                  "py_auto_repair": {"path", "function", "tests"},
                  "py_synthesize_function": {"path", "function", "tests"},
                  "doc_write_report": {"path", "title"},
                  "py_transform_json": {"py_path", "function", "input_path", "output_path"},
                  "py_tool_transform_json": {"tool", "input_path", "output_path"},
                  "json_aggregate_csv": {"csv_path", "column", "json_path", "key"},
                  "copy_file": {"src", "dst"}, "delete": {"path"}, "raise": set()}
        for label, operations in actions.items():
            _label(label)
            if not isinstance(operations, list) or not operations:
                raise ValueError("action must have an ordered nonempty operation list")
            for op in operations:
                if not isinstance(op, dict) or op.get("op") not in fields:
                    raise ValueError("unknown file transformation")
                required = {"op"} | fields[op["op"]]
                optional = {"fill_value"} if op["op"] == "csv_clean_rows" else set()
                if op["op"] in ("py_auto_repair", "py_synthesize_function"):
                    optional = {"max_candidates", "param_names"}
                elif op["op"] in ("py_transform_json", "py_tool_transform_json"):
                    optional = {"key"}
                elif op["op"] == "doc_write_report":
                    optional = {"doc_type", "source_json", "required_headers"}
                if not required <= set(op) or set(op) - required - optional:
                    raise ValueError("invalid transformation fields")
                if "path" in op:
                    self._path(op["path"])
                if op["op"] == "doc_write_report":
                    validate_document_options(op.get("doc_type", "executive_report"), op["title"])
                    if not op["path"].casefold().endswith(".md"):
                        raise ValueError("document output path must end with .md")
                    if "required_headers" in op:
                        validate_markdown_headers(op["required_headers"])
                    if "source_json" in op:
                        self._path(op["source_json"])
                        if op["source_json"].casefold() == op["path"].casefold():
                            raise ValueError("Markdown source and output paths must differ")
                if op["op"] == "copy_file":
                    self._path(op["src"])
                    self._path(op["dst"])
                if op["op"] == "json_aggregate_csv":
                    self._path(op["csv_path"])
                    self._path(op["json_path"])
                    keys = [op["key"]] if isinstance(op["key"], str) else op["key"]
                    if (not isinstance(op["column"], str) or not op["column"]
                            or not isinstance(keys, list) or not keys
                            or any(not isinstance(key, str) or not key for key in keys)):
                        raise ValueError("CSV aggregation requires a column and nonempty JSON keys")
                if op["op"] == "json_merge_defaults" and not isinstance(op["defaults"], dict):
                    raise TypeError("json_merge_defaults defaults must be dict")
                if op["op"] == "py_replace_function":
                    if not callable_target_name(op["function"]) or not isinstance(op["source"], str):
                        raise ValueError("Python replacement requires a public function name and source text")
                if op["op"] in ("py_auto_repair", "py_synthesize_function"):
                    if not callable_target_name(op["function"]):
                        raise ValueError("Python repair requires a public function name")
                    validate_function_tests(op["tests"])
                    cap = op.get("max_candidates", 80 if op["op"] == "py_synthesize_function" else 64)
                    if type(cap) is not int or not 1 <= cap <= self._candidate_limit:
                        raise ValueError(f"max_candidates must be an integer from 1 to {self._candidate_limit}")
                    if "param_names" in op:
                        params = op["param_names"]
                        if (not isinstance(params, list) or len(params) > 16
                                or any(not function_name(name) for name in params)
                                or len(params) != len(set(params))):
                            raise ValueError("params must be distinct public Python identifiers")
                if op["op"] == "py_transform_json":
                    for field in ("py_path", "input_path", "output_path"):
                        self._path(op[field])
                    if not function_name(op["function"]):
                        raise ValueError("Python transformation requires a public function name")
                    json_key_path(op.get("key"))
                if op["op"] == "py_tool_transform_json":
                    self._path(op["input_path"])
                    self._path(op["output_path"])
                    if not function_name(op["tool"]):
                        raise ValueError("Python tool requires a public function name")
                    json_key_path(op.get("key"))
                if op["op"] == "csv_clean_rows":
                    _strings(op["columns"], "columns")
                    if op.get("fill_value") is not None and not isinstance(op["fill_value"], str):
                        raise TypeError("fill_value must be str or None")
                if op["op"] == "json_set_nested":
                    if (not isinstance(op["keys"], list) or not op["keys"]
                            or any(not isinstance(key, str) or not key for key in op["keys"])):
                        raise ValueError("keys must be a nonempty list of nonempty strings")
                if op["op"] == "csv_filter_rows":
                    _strings(op["columns"], "columns")
                    if (not isinstance(op["column"], str) or op["column"] not in op["columns"]
                            or not isinstance(op["allowed"], list) or not op["allowed"]
                            or any(not isinstance(value, str) for value in op["allowed"])):
                        raise ValueError("CSV filtering requires a known column and nonempty string list")
                if op["op"] == "write_text" and not isinstance(op["text"], str):
                    raise TypeError("write_text text must be str")
                if op["op"] == "json_set" and (not isinstance(op["field"], str) or not op["field"]):
                    raise ValueError("json_set field must be nonempty str")
                if op["op"] == "write_csv":
                    _strings(op["columns"], "columns")
                    if (not isinstance(op["rows"], list)
                            or any(not isinstance(row, list) or len(row) != len(op["columns"])
                                   or any(isinstance(x, (list, dict)) for x in row) for row in op["rows"])):
                        raise ValueError("CSV rows must match column width and contain scalar values")
        if type(spec.get("auto_rollback_on_hazard", True)) is not bool:
            raise TypeError("auto_rollback_on_hazard must be bool")
        hazards = spec.get("hazards", [])
        if not isinstance(hazards, list):
            raise TypeError("hazards must be a list")
        for pattern in hazards:
            self._validate_pattern(pattern)
        if "goal" in spec:
            self._validate_pattern(spec["goal"])

    @staticmethod
    def _manifest(files):
        return {n: {"sha256": _sha(data), "bytes": len(data)} for n, data in sorted(files.items())}

    @staticmethod
    def _digest(manifest, directories):
        return _sha(_canon({"manifest": manifest, "directories": sorted(directories)}).encode())

    def _key(self, auth_key):
        key = normalize_auth_key(auth_key)
        if self._auth_key is not None:
            if key is not None and not hmac.compare_digest(key, self._auth_key):
                raise IntegrityError("snapshot HMAC mismatch (tampered or wrong key)")
            return self._auth_key
        return key

    @staticmethod
    def _signed_payload(snap):
        payload = {n: snap.get(n) for n in ("version", "root", "manifest", "directories", "zone_sha256")}
        for name in ("snapshot_seq", "zone_id"):
            if name in snap:
                payload[name] = snap[name]
        return payload

    def snapshot_zone(self, auth_key=None) -> dict:
        key = self._key(auth_key)
        files, directories = self._scan()
        manifest = self._manifest(files)
        self._snapshot_seq += 1
        snap = _ZoneSnapshot(version=1, root=str(self.root_dir), files=files, directories=directories,
                             manifest=manifest, zone_sha256=self._digest(manifest, directories),
                             snapshot_seq=self._snapshot_seq, zone_id=self.zone_id)
        if key is not None:
            snap["hmac_sha256"] = hmac.new(key, _canon(self._signed_payload(snap)).encode(), hashlib.sha256).hexdigest()
        return snap

    def seal_epoch(self) -> int:
        """Reject every snapshot issued before this boundary, without changing files."""
        self._min_valid_seq = max(self._min_valid_seq, self._snapshot_seq + 1)
        return self._min_valid_seq

    def export_epoch_state(self, auth_key: str | bytes | None = None) -> dict:
        """Return caller-owned epoch metadata for durable storage outside the zone.

        Authentication follows snapshot key rules. Neither keys nor epoch
        files are written by the environment; callers persist this payload.
        """
        key = self._key(auth_key)
        state = {"zone_id": self.zone_id, "root": str(self.root_dir),
                 "snapshot_seq": self._snapshot_seq, "min_valid_seq": self._min_valid_seq}
        body = _canon(state).encode()
        state["sha256"] = _sha(body)
        if key is not None:
            state["hmac_sha256"] = hmac.new(key, body, hashlib.sha256).hexdigest()
        return state

    def import_epoch_state(self, state: dict, auth_key: str | bytes | None = None) -> int:
        """Authenticate identity and counters, then monotonically raise both.

        Return the effective minimum valid sequence. Invalid input changes
        neither counter and never touches sandbox files.
        """
        key = self._key(auth_key)
        fields = {"zone_id", "root", "snapshot_seq", "min_valid_seq"}
        if (not isinstance(state, dict) or set(state) not in
                (fields | {"sha256"}, fields | {"sha256", "hmac_sha256"})):
            raise IntegrityError("invalid epoch state")
        payload = {name: state[name] for name in fields}
        if (not isinstance(payload["zone_id"], str) or not payload["zone_id"].strip()
                or not isinstance(payload["root"], str)
                or any(type(payload[name]) is not int or payload[name] < 0
                       for name in ("snapshot_seq", "min_valid_seq"))
                or payload["min_valid_seq"] > payload["snapshot_seq"] + 1):
            raise IntegrityError("invalid epoch state")
        body = _canon(payload).encode()
        digest = state["sha256"]
        if (not isinstance(digest, str) or not digest.isascii()
                or not hmac.compare_digest(digest, _sha(body))):
            raise IntegrityError("epoch state SHA-256 mismatch")
        if key is not None or "hmac_sha256" in state:
            signature = state.get("hmac_sha256")
            expected = hmac.new(key, body, hashlib.sha256).hexdigest() if key is not None else None
            if (expected is None or not isinstance(signature, str) or not signature.isascii()
                    or not hmac.compare_digest(signature, expected)):
                raise IntegrityError("epoch state HMAC mismatch (tampered or wrong key)")
        if payload["zone_id"] != self.zone_id:
            raise IntegrityError("epoch state zone identity mismatch")
        if payload["root"] != str(self.root_dir):
            raise IntegrityError("epoch state root mismatch")
        self._snapshot_seq = max(self._snapshot_seq, payload["snapshot_seq"])
        self._min_valid_seq = max(self._min_valid_seq, payload["min_valid_seq"])
        return self._min_valid_seq

    def _validate_snapshot(self, snap):
        if (not isinstance(snap, dict) or snap.get("version") != 1
                or snap.get("root") != str(self.root_dir)):
            raise ValueError("snapshot version/root mismatch")
        files, directories = snap.get("files"), snap.get("directories")
        if (not isinstance(files, dict) or not isinstance(directories, list)
                or any(not isinstance(b, bytes) for b in files.values())):
            raise ValueError("invalid snapshot entries")
        names = list(files) + directories
        for n in names:
            if _relative(n) != n:
                raise PermissionError("snapshot paths must be canonical")
        if len(set(n.casefold() for n in names)) != len(names):
            raise ValueError("duplicate/aliased snapshot paths")
        dirs = set(directories)
        for n in names:
            parents = [p.as_posix() for p in PurePosixPath(n).parents if p.as_posix() != "."]
            if any(p not in dirs for p in parents):
                raise ValueError("snapshot missing parent directory or file/directory conflict")
        manifest = self._manifest(files)
        if (manifest != snap.get("manifest")
                or self._digest(manifest, directories) != snap.get("zone_sha256")):
            raise ValueError("snapshot SHA-256 mismatch")
        return dict(files), sorted(dirs)

    def _mkdirs(self, parent):
        relative = parent.relative_to(self.root_dir)
        current = self.root_dir
        for part in relative.parts:
            current /= part
            self._path(current.relative_to(self.root_dir).as_posix())
            current.mkdir(exist_ok=True)

    def diff_snapshots(self, snap_before: dict, snap_after: dict) -> dict:
        """Compare validated historical manifests without restoring or advancing epochs."""
        for snap in (snap_before, snap_after):
            if not isinstance(snap, dict) or snap.get("zone_id") != self.zone_id:
                raise IntegrityError("snapshot zone identity mismatch")
        before, _ = self._validate_snapshot(snap_before)
        after, _ = self._validate_snapshot(snap_after)
        shared = before.keys() & after.keys()
        added, removed = sorted(after.keys() - before.keys()), sorted(before.keys() - after.keys())
        modified = sorted(name for name in shared if before[name] != after[name])
        return {"added": added, "removed": removed, "modified": modified,
                "unchanged": sorted(name for name in shared if before[name] == after[name]),
                "changed": bool(added or removed or modified)}

    def _write(self, name, data):
        p = self._path(name)
        from .computer_control import check_projectx_capacity
        check_projectx_capacity(self.root_dir, extra_files=1 + int(not p.exists()), extra_bytes=len(data))
        self._mkdirs(p.parent)
        # Stage only in the checked sandbox; clean up on both replace and error.
        fd, staged = tempfile.mkstemp(prefix=".xaip-stage-", dir=p.parent)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            self._path(name)
            os.replace(staged, p)
        finally:
            stage_path = Path(staged)
            if stage_path.exists():
                self._path(stage_path.relative_to(self.root_dir).as_posix()).unlink()

    def restore_zone(self, snap: dict, auth_key=None):
        key = self._key(auth_key)
        signed = isinstance(snap, dict) and "hmac_sha256" in snap
        if key is not None or signed:
            signature = snap.get("hmac_sha256") if isinstance(snap, dict) else None
            try:
                expected = hmac.new(key, _canon(self._signed_payload(snap)).encode(), hashlib.sha256).hexdigest() if key else None
            except (TypeError, ValueError) as exc:
                raise IntegrityError("snapshot HMAC mismatch (tampered or wrong key)") from exc
            if (expected is None or not isinstance(signature, str) or not signature.isascii()
                    or not hmac.compare_digest(signature, expected)):
                raise IntegrityError("snapshot HMAC mismatch (tampered or wrong key)")
        if isinstance(snap, dict):
            sequence = snap.get("snapshot_seq", 0)
            if (type(sequence) is not int or sequence < 0
                    or "snapshot_seq" in snap and sequence == 0):
                raise IntegrityError("invalid snapshot sequence")
            if sequence < self._min_valid_seq:
                raise IntegrityError("stale snapshot replay rejected")
            if ("snapshot_seq" in snap or "zone_id" in snap) and snap.get("zone_id") != self.zone_id:
                raise IntegrityError("snapshot zone identity mismatch")
        try:
            files, directories = self._validate_snapshot(snap)
        except (ValueError, TypeError, PermissionError) as exc:
            if key is not None or signed:
                raise IntegrityError("authenticated snapshot integrity mismatch") from exc
            raise
        current_files, current_dirs = self._scan()  # preflight before mutation
        keep_dirs = set(directories)
        # First remove new files and incompatible shapes, deepest paths first.
        for name in sorted(current_files, key=lambda n: (-n.count("/"), n)):
            if name not in files:
                self._path(name).unlink()
        for name in sorted(current_dirs, key=lambda n: (-n.count("/"), n)):
            if name not in keep_dirs:
                self._path(name).rmdir()
        for name in sorted(directories, key=lambda n: (n.count("/"), n)):
            self._mkdirs(self._path(name))
        for name, data in sorted(files.items()):
            if current_files.get(name) != data or not self._path(name).is_file():
                self._write(name, data)
        self._snapshot_seq = max(self._snapshot_seq, snap.get("snapshot_seq", 0))
        actual = self.snapshot_zone()
        if actual["zone_sha256"] != snap["zone_sha256"]:
            raise RuntimeError("restored workspace SHA-256 mismatch")

    def _predicate(self, check):
        p = self._path(check["path"])
        try:
            if not p.is_file():
                return False
            if check["check"] == "file_exists":
                return True
            data = p.read_bytes()
            if check["check"] == "markdown_sections":
                valid = markdown_sections(data, check["required_headers"], check.get("require_provenance", True))
                if valid and "source_json" in check:
                    source = self._path(check["source_json"])
                    source_data = source.read_bytes()
                    read_json(source_data)
                    valid = markdown_source_matches(data, check["source_json"], source_data)
                return valid
            if check["check"] == "sha256":
                return _sha(data) == check["sha256"]
            if check["check"] == "py_syntax_valid":
                return py_syntax_valid(data, module_resolver=self.module_resolver())
            if check["check"] == "py_function_tests":
                return py_function_tests(data, check["function"], check["tests"],
                                         module_resolver=self.module_resolver())
            if check["check"] == "json_equals":
                value = read_json(data)
                for key in json_key_path(check.get("key")) or []:
                    if not isinstance(value, dict) or key not in value:
                        return False
                    value = value[key]
                return values_equal(value, check["expected"])
            if check["check"] in ("json_valid", "json_fields"):
                value = read_json(data)
                return (check["check"] == "json_valid"
                        or isinstance(value, dict) and all(f in value for f in check["fields"]))
            if check["check"] == "csv_min_rows":
                with csv_input(data.decode("utf-8")) as stream:
                    rows = list(csv.reader(stream, strict=True))
            else:
                rows = list(csv.reader(io.StringIO(data.decode("utf-8")), strict=True))
            valid = (bool(rows) and rows[0] == check["columns"]
                     and all(len(row) == len(rows[0]) and any(cell.strip() for cell in row)
                             for row in rows[1:]))
            if valid and check["check"] == "csv_min_rows":
                valid = len(rows) - 1 >= check["min_rows"]
                if valid and "filter" in check:
                    rule = check["filter"]
                    index, allowed = rows[0].index(rule["column"]), set(rule["allowed"])
                    valid = all(row[index] in allowed for row in rows[1:])
            return valid
        except (FileNotFoundError, IsADirectoryError, UnicodeError, ValueError, csv.Error, RecursionError):
            return False

    def _values(self):
        return {n: self._predicate(self._spec["predicates"][n]) for n in self._names}

    def state_predicates(self):
        """Public meanings of surfaces, without action or outcome information."""
        return {node: dict(zip(self._names, values)) for values, node in self._surfaces.items()}

    def observe(self):
        self._scan()
        values = self._values()
        node = self._surfaces[tuple(values[n] for n in self._names)]
        done = self.goal is not None and node == self.goal
        return Observation("nav", node, tuple(sorted(self._spec["actions"])), self.goal, float(done), done)

    def reset(self, start=None, goal=None):
        current = self.observe()
        if start is not None and start != current.node:
            raise PermissionError("containment reset cannot teleport")
        if goal is not None and goal not in self._surface_ids:
            raise ValueError("unknown containment goal")
        if goal is None:
            desired = self._spec.get("goal", {n: True for n in self._names})
            goal = self._surfaces[tuple(desired[n] for n in self._names)]
        self.goal = goal
        return self.observe()

    def _transform(self, op):
        kind = op["op"]
        if kind == "raise":
            raise ValueError("designated task failure")
        if kind == "copy_file":
            source = self._path(op["src"])
            self._path(op["dst"])
            self._write(op["dst"], source.read_bytes())
            return
        if kind == "doc_write_report":
            self._path(op["path"])
            source_path = op.get("source_json")
            source_data = None if source_path is None else self._path(source_path).read_bytes()
            data = doc_write_report(source_data, title=op["title"],
                                    doc_type=op.get("doc_type", "executive_report"),
                                    source_path=source_path, required_headers=op.get("required_headers"))
            self._write(op["path"], data)
            return
        if kind == "py_tool_transform_json":
            name = op["tool"]
            source = self._registered_tools.get(name)
            if source is None:
                raise ValueError(f"unknown or unregistered tool {name!r}")
            self._tool_executions.append({"name": name, "source_sha256": _sha(source.encode("utf-8")),
                                          "step": self.step_count, "success": False})
            bundle = self._bound_tool_records.get(name)
            if bundle is not None:
                from .tool_composition import binding
                from xaip.python_tools import resolve_tool
                owner = None if self._composition_owner is None else self._composition_owner()
                if owner is None:
                    raise ValueError('bound tool owner is unavailable')
                owner.k.store.verify_integrity()
                current = resolve_tool(owner, name)
                root = bundle['records'][bundle['root_id']]
                if current is None or binding(current) != binding(root):
                    raise ValueError('bound tool dependency changed; synchronize after reverification')
                self._tool_executions[-1]['dependencies'] = copy.deepcopy(root['content']['dependencies'])
            input_path = self._path(op["input_path"])
            output_path = self._path(op["output_path"])
            try:
                input_data = input_path.read_bytes()
            except (FileNotFoundError, IsADirectoryError) as exc:
                raise ValueError("Python tool requires an existing JSON file") from exc
            try:
                output_data = output_path.read_bytes()
            except FileNotFoundError:
                output_data = b""
            if bundle is None:
                transformed = py_tool_transform_json(source, name, input_data, output_data, op.get('key'))
            else:
                from .tool_composition import execute_bundle
                params = root['content']['params']
                value = read_json(input_data)
                if len(params) == 1:
                    args = [value]
                elif isinstance(value, list) and len(value) == len(params):
                    args = value
                elif isinstance(value, dict) and set(value) == set(params):
                    args = [value[param] for param in params]
                else:
                    raise ValueError('JSON input does not match tool parameters')
                result = execute_bundle(bundle, args)
                keys = json_key_path(op.get('key'))
                transformed = (json_set_nested(output_data, keys, result) if keys is not None
                               else (_canon(result) + '\n').encode('utf-8'))
            self._write(op['output_path'], transformed)
            return
        if kind == "py_transform_json":
            py_path = self._path(op["py_path"])
            input_path = self._path(op["input_path"])
            output_path = self._path(op["output_path"])
            try:
                py_data, input_data = py_path.read_bytes(), input_path.read_bytes()
            except (FileNotFoundError, IsADirectoryError) as exc:
                raise ValueError("Python transformation requires existing Python and JSON files") from exc
            try:
                output_data = output_path.read_bytes()
            except FileNotFoundError:
                output_data = b""
            self._write(op["output_path"], py_transform_json(py_data, op["function"], input_data,
                                                          output_data, op.get("key"),
                                                          module_resolver=self.module_resolver()))
            return
        if kind == "json_aggregate_csv":
            source = self._path(op["csv_path"])
            destination = self._path(op["json_path"])
            try:
                metrics = csv_metrics(source.read_bytes(), op["column"])
            except FileNotFoundError as exc:
                raise ValueError("CSV aggregation source is missing") from exc
            try:
                existing = destination.read_bytes()
            except FileNotFoundError:
                existing = b""
            keys = [op["key"]] if isinstance(op["key"], str) else op["key"]
            self._write(op["json_path"], json_set_nested(existing, keys, metrics))
            return
        p = self._path(op["path"])
        if kind == "delete":
            p.unlink(missing_ok=True)
            return
        if kind == "write_text":
            data = op["text"].encode("utf-8")
        elif kind == "write_json":
            data = (_canon(op["value"]) + "\n").encode("utf-8")
        elif kind == "json_set":
            value = json.loads(p.read_text(encoding="utf-8"))
            if not isinstance(value, dict):
                raise ValueError("json_set requires a JSON object")
            value[op["field"]] = op["value"]
            data = (_canon(value) + "\n").encode("utf-8")
        elif kind in ("json_merge_defaults", "csv_clean_rows", "json_set_nested", "csv_filter_rows",
                      "py_replace_function", "py_auto_repair", "py_synthesize_function"):
            try:
                existing = p.read_bytes()
            except FileNotFoundError:
                existing = b""
            if kind == "json_merge_defaults":
                data = merge_defaults(existing, op["defaults"])
            elif kind == "py_replace_function":
                data = py_replace_function(existing, op["function"], op["source"],
                                           module_resolver=self.module_resolver())
            elif kind in ("py_auto_repair", "py_synthesize_function"):
                diagnostics = {}
                execution = {"path": op["path"], "function": op["function"],
                             "concept_ids": [], "step": self.step_count, "success": False}
                self._repair_executions.append(execution)
                try:
                    options = {}
                    if self._candidate_limit == 512:
                        from .python_sandbox import _SynthesisBudget
                        options["_synthesis_budget"] = _SynthesisBudget(candidate_limit=512)
                    learned_result = None
                    if getattr(self, '_workflow_learning', None):
                        from .workflow_synthesis import synthesize, PendingInquiry
                        try:
                            learned_result = synthesize(existing, op['function'], op['tests'],
                                self._workflow_learning, self._python_concepts,
                                op.get('max_candidates', 64 if kind == 'py_auto_repair' else 80),
                                self.module_resolver())
                        except PendingInquiry as pending_error:
                            self._pending_inquiry = dict(pending_error.pending,
                                workspace={'root': str(self.root), 'path': op['path'],
                                           'source_sha256': _sha(existing)})
                            raise
                    if learned_result is not None:
                        data = learned_result['data']
                        diagnostics.update({key: value for key, value in learned_result.items()
                                            if key not in ('data', 'source')})
                    elif kind == "py_auto_repair":
                        data = py_auto_repair(existing, op["function"], op["tests"], op.get("max_candidates", 64),
                                             diagnostics=diagnostics, learned_concepts=self._python_concepts,
                                             param_names=op.get("param_names"), module_resolver=self.module_resolver(), **options)
                    else:
                        data = py_synthesize_function(existing, op["function"], op["tests"],
                                                      op.get("param_names"), op.get("max_candidates", 80),
                                                      self._python_concepts, diagnostics,
                                                      module_resolver=self.module_resolver(), **options)
                    updates = diagnostics.get("module_updates", {})
                    if not isinstance(updates, dict):
                        raise ValueError("pipeline module updates must be a mapping")
                    resolver = self.module_resolver()
                    for module, source in sorted(updates.items()):
                        if (not function_name(module) or module.startswith("test_")
                                or module not in resolver or not isinstance(source, str)
                                or len(source) > 1_000_000):
                            raise ValueError("pipeline update must name a checked existing sibling module")
                        helper_path = module + ".py"
                        if helper_path == op["path"]:
                            raise ValueError("pipeline sibling update overlaps the target module")
                        previous = self._path(helper_path).read_bytes()
                        bom = b"\xef\xbb\xbf" if previous.startswith(b"\xef\xbb\xbf") else b""
                        repaired = bom + source.lstrip("\ufeff").encode("utf-8")
                        self._write(helper_path, repaired)
                    if updates and not py_function_tests(data, op["function"], op["tests"],
                                                         module_resolver=self.module_resolver()):
                        raise ValueError("committed pipeline did not satisfy target tests")
                    if updates:
                        execution["module_updates"] = sorted(module + ".py" for module in updates)
                        if diagnostics.get("concept_ids") and diagnostics.get("function_repairs"):
                            execution["function_repairs"] = copy.deepcopy(diagnostics["function_repairs"])
                    for field in ("candidates_tried", "strategy", "helper_functions", "schema_ids",
                                  "case_evaluations", "candidate_evaluations"):
                        if field in diagnostics:
                            execution[field] = copy.deepcopy(diagnostics[field])
                    execution["source_sha256"] = _sha(data)
                    if diagnostics.get('concept_ids'):
                        from xaip.directory_perception import checked_python_function_fingerprint
                        execution['function_sha256'] = checked_python_function_fingerprint(
                            data, op['function'], module_resolver=self.module_resolver())
                        execution['tests'] = copy.deepcopy(op['tests'])
                finally:
                    execution["concept_ids"] = list(diagnostics.get("concept_ids", []))
                    for lesson in diagnostics.get("mistakes", []):
                        record = copy.deepcopy(lesson)
                        record.setdefault("function", op["function"])
                        record.setdefault("tool_or_func", op["function"])
                        record["path"] = op["path"]
                        record["step"] = self.step_count
                        self._repair_lessons.append(record)
                if data == existing:
                    return
            elif kind == "json_set_nested":
                data = json_set_nested(existing, op["keys"], op["value"])
            elif kind == "csv_filter_rows":
                data = csv_filter_rows(existing, op["columns"], op["column"], op["allowed"])
            else:
                data = clean_rows(existing, op["columns"], op.get("fill_value"))
        else:
            stream = io.StringIO(newline="")
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(op["columns"])
            writer.writerows(op["rows"])
            data = stream.getvalue().encode("utf-8")
        self._write(op["path"], data)

    def step(self, action):
        if action not in self._spec["actions"]:
            raise ValueError(f"unknown containment action: {action!r}")
        before = self.snapshot_zone()
        self.last_error = None
        self.step_count += 1
        tool_offset = len(self._tool_executions)
        repair_offset = len(self._repair_executions)
        try:
            for op in self._spec["actions"][action]:
                self._transform(op)
            values = self._values()
            if self._spec.get("auto_rollback_on_hazard", True):
                if any(all(values[n] == v for n, v in h.items()) for h in self._spec.get("hazards", [])):
                    raise ValueError("designated hazard")
            observation = self.observe()
            for execution in self._tool_executions[tool_offset:]:
                execution["success"] = True
            for execution in self._repair_executions[repair_offset:]:
                execution["success"] = True
            return observation
        except Exception as exc:
            self.restore_zone(before)
            self.rollback_count += 1
            self.last_error = f"{type(exc).__name__}: {exc}"
            actual = self.observe()
            return Observation("nav", actual.node, actual.actions, actual.goal, -1.0, False)


class ContainmentIncident:
    """OR probes and real repairs over a public subsystem/action catalog."""

    def __init__(self, zone: ContainmentZone, subsystem_repairs: dict, fault_pair,
                 seed: int = 0, eps: float = 0.0, include_singles: bool = False):
        if type(include_singles) is not bool:
            raise TypeError("include_singles must be bool")
        if not isinstance(zone, ContainmentZone):
            raise TypeError("zone must be ContainmentZone")
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise TypeError("seed must be int")
        if (not isinstance(eps, (int, float)) or isinstance(eps, bool)
                or not math.isfinite(eps) or not 0 <= eps <= 0.5):
            raise ValueError("eps must be finite and between 0 and 0.5")
        if not isinstance(subsystem_repairs, dict) or len(subsystem_repairs) < 2:
            raise ValueError("at least two subsystem repairs required")
        for switch, action in subsystem_repairs.items():
            _label(switch)
            _label(action)
        if len(set(subsystem_repairs.values())) != len(subsystem_repairs):
            raise ValueError("subsystem repair actions must be unique")
        if not zone._spec.get("auto_rollback_on_hazard", True):
            raise ValueError("incident requires automatic hazard rollback")
        if not set(subsystem_repairs.values()) <= set(zone.observe().actions):
            raise ValueError("repair catalog contains unavailable actions")
        if zone.goal != zone.task_goal:
            raise ValueError("incident requires the configured zone task goal")
        self.zone = zone
        self._goal = zone.task_goal
        self._repairs = dict(sorted(subsystem_repairs.items()))
        self._include_singles = include_singles
        self._fault_pair = self._pair(fault_pair)
        self._noise = float(eps)
        self._rng = random.Random(int(_sha(f"{seed}|incident|noise".encode())[:16], 16))

    def _pair(self, pair):
        cardinalities = (1, 2) if self._include_singles else (2,)
        if (not isinstance(pair, (tuple, list)) or len(pair) not in cardinalities
                or any(not isinstance(x, str) or x not in self._repairs for x in pair)
                or len(set(pair)) != len(pair)):
            raise ValueError("fault diagnosis must use allowed distinct catalog switches")
        return tuple(sorted(pair))

    @property
    def include_singles(self):
        return self._include_singles

    @property
    def subsystem_repairs(self):
        return MappingProxyType(self._repairs)

    @property
    def noise(self):
        return self._noise

    @property
    def rollback_count(self):
        return self.zone.rollback_count

    def observe(self):
        return Observation("mech", switches=tuple(self._repairs))

    def experiment(self, on):
        if (not isinstance(on, (tuple, list)) or not on
                or any(not isinstance(s, str) or s not in self._repairs for s in on)
                or len(set(on)) != len(on)):
            raise ValueError("probe requires distinct catalog switches")
        light = int(any(s in self._fault_pair for s in on))
        if self._rng.random() < self._noise:
            light = 1 - light
        return Observation("mech", switches=tuple(self._repairs), light=light)

    def step(self, action):
        if self.zone.goal != self._goal:
            raise ValueError("incident zone task goal was changed")
        reverse = {a: s for s, a in self._repairs.items()}
        if action not in reverse:
            raise ValueError("action is not a subsystem repair")
        before = self.zone.snapshot_zone()
        result = self.zone.step(action)
        if reverse[action] not in self._fault_pair:
            self.zone.restore_zone(before)
            # The zone may already have rolled back an operation exception.
            if result.reward >= 0:
                self.zone.rollback_count += 1
            self.zone.last_error = "repair targeted a nonfaulty subsystem"
            actual = self.zone.observe()
            return Observation("nav", actual.node, actual.actions, actual.goal, -1.0, False)
        return result

    def repair_world(self, diagnosed_pair):
        if self.zone.goal != self._goal:
            raise ValueError("incident zone task goal was changed")
        pair = self._pair(diagnosed_pair)
        return _IncidentRepairWorld(self, tuple(self._repairs[s] for s in pair))


class _IncidentRepairWorld:
    """A public command schedule selected solely from diagnosed labels."""

    def __init__(self, incident, actions):
        self._incident, self._actions, self._index = incident, actions, 0

    def _available(self, observation):
        action = self._actions[min(self._index, len(self._actions) - 1)]
        return Observation("nav", observation.node, (action,), observation.goal,
                           observation.reward, observation.done)

    def observe(self):
        if self._incident.zone.goal != self._incident._goal:
            raise ValueError("incident zone task goal was changed")
        return self._available(self._incident.zone.observe())

    def reset(self, start=None, goal=None):
        # Reset verifies the physical node; it cannot select a synthetic goal.
        if self._incident.zone.goal != self._incident._goal:
            raise ValueError("incident zone task goal was changed")
        if goal is not None and goal != self._incident._goal:
            raise ValueError("incident goal must remain the real zone goal")
        observation = self._incident.zone.reset(start=start, goal=self._incident._goal)
        self._index = 0
        return self._available(observation)

    def step(self, action):
        if action != self._actions[min(self._index, len(self._actions) - 1)]:
            raise ValueError("repair is outside the diagnosed command schedule")
        result = self._incident.step(action)
        if result.reward >= 0 and self._index < len(self._actions):
            self._index += 1
        return self._available(result)
