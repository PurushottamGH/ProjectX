"""Test imports and bounded retirement of explicitly owned gate fixtures.

Only the parent-run repository runner enables lifecycle hooks. A passed authored
test completes its synthetic fixture even when testing a conflict. Failed or
interrupted pending fixtures stay live. Owner/preexisting trees are never owned
by this helper. Public archival is verified and durable before any retirement.
"""
import copy
import hashlib
import io
import json
import os
import re
import stat
import sys
import tarfile
import time
from pathlib import Path

import pytest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

PROJECT_ROOT = Path(__file__).absolute().parents[2]
MAX_FILES = 650
MAX_BYTES = 146_800_640
MAX_EVIDENCE_BYTES = 32 * 1024 * 1024
MAX_FIXTURE_BYTES = 64 * 1024 * 1024
REPARSE = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
EVIDENCE_NAME = "pytest-public-evidence.tar"


def _link(info):
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & REPARSE)


def _absolute(path):
    return Path(os.path.abspath(path))


def _validate_run(run, project_root):
    project_root, run = _absolute(project_root), _absolute(run)
    scratch = project_root / ".phase34-tmp"
    if run == scratch or not run.is_relative_to(scratch):
        raise ValueError("gate scratch is outside ProjectX task ownership")
    for path in [run, *run.parents]:
        if path.exists() and _link(path.lstat()):
            raise ValueError("gate scratch ownership contains a link")
        if path == project_root:
            break
    return run, project_root


def physical_usage(root):
    """Count actual tracked, untracked and ignored entries; never follow links."""
    root = _absolute(root)
    count = used = 0
    pending = [root]
    while pending:
        directory = pending.pop()
        with os.scandir(directory) as entries:
            for entry in entries:
                path = Path(entry.path)
                info = path.lstat()
                directory_entry = stat.S_ISDIR(info.st_mode)
                if directory == root and entry.name == ".git" and directory_entry and not _link(info):
                    continue
                if directory_entry:
                    if not _link(info):
                        pending.append(path)
                else:
                    count += 1
                    used += info.st_size
    return count, used


def _reserve(root, extra_files, extra_bytes):
    count, used = physical_usage(root)
    if count + extra_files > MAX_FILES:
        raise ValueError("physical file budget would be exceeded before evidence write")
    if used + extra_bytes >= MAX_BYTES:
        raise ValueError("physical byte budget would be exceeded before evidence write")


def _entries(paths):
    result = []
    pending = list(reversed(paths))
    while pending:
        path = pending.pop()
        info = path.lstat()
        result.append((path, info))
        if stat.S_ISDIR(info.st_mode) and not _link(info):
            with os.scandir(path) as entries:
                pending.extend(reversed(sorted((Path(entry.path) for entry in entries), key=str)))
    return result


def _stamp(info):
    return (info.st_mode, info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)


def _pending_recovery(entries):
    pending_states = {"prepared", "executing", "files_committed", "pending_checkpoint", "conflict"}
    for path, info in entries:
        name = path.name.casefold()
        if name in {".projectx-pending.json", ".recovery-migration.json", ".recovery-supervisor-prior.json"} or name.endswith(".pending"):
            return True
        if _link(info):
            continue
        if stat.S_ISREG(info.st_mode) and path.suffix.casefold() == ".json":
            if info.st_size > 16 * 1024 * 1024:
                return True
            try:
                payload = json.loads(path.read_bytes())
            except (OSError, ValueError):
                if name == "journal.json" or "recovery" in path.parts:
                    return True
                continue
            values = [payload]
            while values:
                value = values.pop()
                if isinstance(value, dict):
                    status = value.get("status")
                    if isinstance(status, str) and status in pending_states:
                        return True
                    values.extend(value.values())
                elif isinstance(value, list):
                    values.extend(value)
            if name == "journal.json":
                payload = payload.get("payload", payload) if isinstance(payload, dict) else {}
                if payload.get("status") not in {"finalized", "undone"}:
                    return True
    return False


def _private_artifact(path):
    name = path.name.casefold()
    return ("key" in name or "traceback" in name or path.suffix.casefold() in {".log", ".pem"}
            or name in {"stdout", "stderr", "stdout.txt", "stderr.txt"})


def _digest(stream):
    digest = hashlib.sha256()
    while block := stream.read(1024 * 1024):
        digest.update(block)
    return digest.hexdigest()


def _remove_owned(path):
    """Checked Python-only removal, never descending into a Windows junction."""
    info = path.lstat()
    if stat.S_ISDIR(info.st_mode):
        if not _link(info):
            with os.scandir(path) as entries:
                children = [Path(entry.path) for entry in entries]
            for child in children:
                _remove_owned(child)
        path.rmdir()
    else:
        path.unlink()


def _archive_and_retire(paths, arcnames, evidence, *, nodeid, outcome, project_root, archive_completed=False):
    entries = _entries(paths)
    if sum(info.st_size for _, info in entries if stat.S_ISREG(info.st_mode)) > MAX_FIXTURE_BYTES:
        raise ValueError("fixture evidence exceeds the bounded archive input")
    pending = _pending_recovery(entries)
    completed = outcome == "passed"
    recovery_evidence = any(path.name == "journal.json" or
                            any("recovery" in part.casefold() for root in paths
                                if path == root or path.is_relative_to(root)
                                for part in path.relative_to(root).parts)
                            for path, _ in entries)
    if completed and not pending and not recovery_evidence and not archive_completed:
        _reserve(project_root, 0, 0)
        if any(_stamp(path.lstat()) != _stamp(info) for path, info in entries):
            raise ValueError("ordinary fixture changed before owned scratch retirement")
        for path in paths:
            _remove_owned(path)
        return {"retired": [str(path) for path in paths], "retained": [],
                "evidence": None, "policy": "ordinary-completed-pytest-scratch"}
    retire = completed or not pending
    manifest = {"schema": "projectx-authored-fixture-evidence-v1",
                "nodeid": nodeid.split("[", 1)[0], "outcome": outcome,
                "policy": "completed-authored-pytest-fixture" if completed else "failed-pending-preserved" if pending else "failed-public-evidence-preserved",
                "omitted_private_artifacts": [], "public_files": {}}
    compressed = io.BytesIO()
    with tarfile.open(fileobj=compressed, mode="w:xz") as archive:
        for path, info in entries:
            root = next(root for root in paths if path == root or path.is_relative_to(root))
            name = (Path(arcnames[root]) / path.relative_to(root)).as_posix()
            if _private_artifact(path):
                manifest["omitted_private_artifacts"].append(name)
                continue
            member = archive.gettarinfo(str(path), arcname=name)
            if _link(info):
                member.type = tarfile.SYMTYPE
                member.linkname = os.readlink(path)
                member.size = 0
                archive.addfile(member)
            elif stat.S_ISREG(info.st_mode):
                with path.open("rb") as source:
                    manifest["public_files"][name] = {"bytes": info.st_size, "sha256": _digest(source)}
                    source.seek(0)
                    archive.addfile(member, source)
            elif stat.S_ISDIR(info.st_mode):
                archive.addfile(member)
            else:
                raise ValueError("fixture contains an unsupported physical entry")
        data = json.dumps(manifest, sort_keys=True).encode()
        member = tarfile.TarInfo("_manifest.json")
        member.size = len(data)
        archive.addfile(member, io.BytesIO(data))
    payload = compressed.getvalue()
    if len(payload) > MAX_EVIDENCE_BYTES:
        raise ValueError("compressed fixture exceeds the bounded evidence archive")
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:xz") as verified:
        for name, expected in manifest["public_files"].items():
            member = verified.getmember(name)
            if member.size != expected["bytes"] or _digest(verified.extractfile(member)) != expected["sha256"]:
                raise ValueError("public fixture archive verification failed")
    prior_size = evidence.stat().st_size if evidence.exists() else 0
    growth = len(payload) + 20_480
    if prior_size + growth > MAX_EVIDENCE_BYTES:
        raise ValueError("per-run evidence archive exceeds its bounded capacity")
    _reserve(project_root, 0 if evidence.exists() else 1, growth)
    name = hashlib.sha256((nodeid + str(time.time_ns())).encode()).hexdigest()[:24] + ".tar.xz"
    new_archive = not evidence.exists()
    with evidence.open("x+b" if new_archive else "r+b") as destination:
        with tarfile.open(fileobj=destination, mode="w" if new_archive else "a") as archive:
            offset = archive.offset
            member = tarfile.TarInfo(name)
            member.size = len(payload)
            archive.addfile(member, io.BytesIO(payload))
        destination.flush()
        os.fsync(destination.fileno())
        destination.seek(offset + tarfile.BLOCKSIZE)
        if hashlib.sha256(destination.read(len(payload))).digest() != hashlib.sha256(payload).digest():
            raise ValueError("durable fixture evidence verification failed")
    # No mutation between inventory/archive verification and retirement is accepted.
    if any(_stamp(path.lstat()) != _stamp(info) for path, info in entries):
        raise ValueError("fixture changed during verified evidence retirement")
    retired = []
    if retire:
        for path in paths:
            _remove_owned(path)
            retired.append(str(path))
    return {"retired": retired, "retained": [] if retire else [str(path) for path in paths],
            "evidence": str(evidence), "policy": manifest["policy"]}


def retire_fixture(pytest_root, paths, evidence_tar, *, nodeid, outcome, project_root=PROJECT_ROOT):
    pytest_root = _absolute(pytest_root)
    run, project_root = _validate_run(pytest_root.parent, project_root)
    evidence_tar = _absolute(evidence_tar)
    if pytest_root.name != "pytest" or evidence_tar != run / EVIDENCE_NAME:
        raise ValueError("fixture archive is outside pytest ownership")
    paths = [_absolute(path) for path in paths]
    if not paths or any(path.parent != pytest_root or _link(path.lstat()) for path in paths):
        raise ValueError("fixture path is outside fresh pytest ownership")
    if outcome not in {"passed", "failed", "interrupted", "skipped"}:
        raise ValueError("unknown authored test outcome")
    return _archive_and_retire(paths, {path: path.name for path in paths}, evidence_tar,
                               nodeid=nodeid, outcome=outcome, project_root=project_root)


def retire_generated_outputs(run_root, *, preexisting, outcome, project_root=PROJECT_ROOT):
    run, project_root = _validate_run(run_root, project_root)
    allowed = {project_root / "XAIP_CORE/build", project_root / "XAIP_CORE/src/xaip_core.egg-info"}
    preexisting = {_absolute(path) for path in preexisting}
    if not preexisting <= allowed:
        raise ValueError("baseline is outside the generated output allowlist")
    paths = sorted((path for path in allowed - preexisting if path.exists()), key=str)
    if not paths:
        return {"retired": [], "retained": []}
    if any(_link(path.lstat()) for path in paths):
        raise ValueError("generated output contains an unsafe root link")
    return _archive_and_retire(paths, {path: "generated/" + path.relative_to(project_root).as_posix() for path in paths},
                               run / EVIDENCE_NAME, nodeid="generated-packaging-outputs",
                               outcome=outcome, project_root=project_root, archive_completed=True)


def _signature(archive):
    return [(member.name, member.type, member.size, member.mode, member.mtime, member.uid, member.gid,
             member.uname, member.gname, member.linkname, member.pax_headers,
             _digest(archive.extractfile(member)) if member.isfile() else None)
            for member in archive]


class _BoundedWriter:
    def __init__(self, stream, limit):
        self.stream, self.limit = stream, limit

    def write(self, data):
        if self.stream.tell() + len(data) > self.limit:
            raise ValueError("merged evidence exceeds physical or historical byte budget")
        return self.stream.write(data)

    def __getattr__(self, name):
        return getattr(self.stream, name)


def merge_gate_evidence(run_root, destination, *, project_root=PROJECT_ROOT):
    """Parent-run entrypoint only; preserve every prior member and live fixture."""
    run, project_root = _validate_run(run_root, project_root)
    destination = _absolute(destination)
    current = project_root / "XAIP_CORE/docs/PHASE40_REV15_VALIDATION_EVIDENCE.tar.xz"
    if not current.is_file(): current = project_root / "XAIP_CORE/docs/PHASE40_REV14_VALIDATION_EVIDENCE.tar.xz"
    if not current.is_file(): current = project_root / "XAIP_CORE/docs/PHASE40_REV13_VALIDATION_EVIDENCE.tar.xz"
    if not current.is_file(): current = project_root / "XAIP_CORE/docs/PHASE40_REV12_VALIDATION_EVIDENCE.tar.xz"
    if project_root == _absolute(PROJECT_ROOT) and destination != current:
        raise ValueError("Current revision cleanup cannot modify a protected prior archive")
    approved = {project_root / "releases/PHASE40_REV3_EVIDENCE.tar.xz",
                project_root / "releases/PHASE40_REV8_EVIDENCE.tar.xz",
                project_root / "XAIP_CORE/docs/PHASE40_REV9_VALIDATION_EVIDENCE.tar.xz",
                project_root / "XAIP_CORE/docs/PHASE40_REV10_VALIDATION_EVIDENCE.tar.xz",
                project_root / "XAIP_CORE/docs/PHASE40_REV11_VALIDATION_EVIDENCE.tar.xz",
                project_root / "XAIP_CORE/docs/PHASE40_REV12_VALIDATION_EVIDENCE.tar.xz",
                project_root / "XAIP_CORE/docs/PHASE40_REV13_VALIDATION_EVIDENCE.tar.xz",
                project_root / "XAIP_CORE/docs/PHASE40_REV14_VALIDATION_EVIDENCE.tar.xz",
                project_root / "XAIP_CORE/docs/PHASE40_REV15_VALIDATION_EVIDENCE.tar.xz"}
    if destination not in approved or not destination.is_file() or _link(destination.lstat()):
        raise ValueError("parent evidence consolidation destination is not the existing approved archive")
    source = run / EVIDENCE_NAME
    if not source.exists():
        return {"merged": False}
    staging = run / "merged-evidence.pending.tar.xz"
    if staging.exists():
        raise ValueError("prior pending evidence consolidation is preserved")
    count, used = physical_usage(project_root)
    _reserve(project_root, 1, 0)
    if destination in {project_root / "XAIP_CORE/docs/PHASE40_REV9_VALIDATION_EVIDENCE.tar.xz",
                       project_root / "XAIP_CORE/docs/PHASE40_REV10_VALIDATION_EVIDENCE.tar.xz",
                project_root / "XAIP_CORE/docs/PHASE40_REV11_VALIDATION_EVIDENCE.tar.xz",
                project_root / "XAIP_CORE/docs/PHASE40_REV12_VALIDATION_EVIDENCE.tar.xz",
                project_root / "XAIP_CORE/docs/PHASE40_REV13_VALIDATION_EVIDENCE.tar.xz",
                project_root / "XAIP_CORE/docs/PHASE40_REV14_VALIDATION_EVIDENCE.tar.xz",
                project_root / "XAIP_CORE/docs/PHASE40_REV15_VALIDATION_EVIDENCE.tar.xz"}:
        # Current v24 validation is active documentation. Earlier revision
        # archives remain in releases, with their bytes and historical cap intact.
        import runpy
        hygiene = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools/repo_hygiene.py"))
        category = hygiene["storage_category"]
        active = [(path, info) for path, info in _entries([project_root])
                  if stat.S_ISREG(info.st_mode) and category(path.relative_to(project_root)) == "active"]
        if len(active) > 250:
            raise ValueError("active file budget is already exceeded")
        limit = min(MAX_BYTES - used - 1,
                    hygiene["CATEGORY_LIMITS"]["active"][1] - sum(info.st_size for path, info in active if path != destination) - 1)
    else:
        historical = [path for path in destination.parent.iterdir() if path.is_file() and path.name.endswith((".tar.xz", ".json"))]
        if len(historical) > 15:
            raise ValueError("historical file budget is already exceeded")
        limit = min(MAX_BYTES - used - 1,
                    33_554_432 - sum(path.stat().st_size for path in historical if path != destination) - 1)
    if limit <= 0:
        raise ValueError("no physical or historical budget for evidence consolidation")
    with tarfile.open(destination, "r:xz") as old:
        expected = _signature(old)
    old_stamp = _stamp(destination.lstat())
    with staging.open("xb") as stream:
        # One parent-only consolidation uses a larger dictionary so repeated
        # historical source/evidence stays byte-preserved inside the fixed cap.
        # Per-test fixture compression remains small and unchanged.
        with tarfile.open(fileobj=_BoundedWriter(stream, limit), mode="w:xz", preset=9) as output:
            with tarfile.open(destination, "r:xz") as old:
                for member in old:
                    output.addfile(copy.copy(member), old.extractfile(member) if member.isfile() else None)
            names = {row[0] for row in expected}
            with tarfile.open(source, "r:") as additions:
                for member in additions:
                    updated = copy.copy(member)
                    updated.name = "repository-gates/" + run.name + "/" + member.name
                    updated.pax_headers = dict(member.pax_headers)
                    # Tarfile generates a PAX path for long or non-ASCII names.
                    # Bind that metadata to the renamed member before recording
                    # the expected signature; never retain an obsolete source path.
                    if ("path" in updated.pax_headers or len(updated.name) > 100
                            or not updated.name.isascii()):
                        updated.pax_headers["path"] = updated.name
                    if updated.name in names:
                        raise ValueError("evidence consolidation would duplicate an existing member")
                    signature = (updated.name, updated.type, updated.size, updated.mode, updated.mtime,
                                 updated.uid, updated.gid, updated.uname, updated.gname, updated.linkname,
                                 updated.pax_headers, _digest(additions.extractfile(member)) if member.isfile() else None)
                    expected.append(signature)
                    names.add(updated.name)
                    output.addfile(updated, additions.extractfile(member) if member.isfile() else None)
        stream.flush()
        os.fsync(stream.fileno())
    with tarfile.open(staging, "r:xz") as verified:
        if _signature(verified) != expected:
            raise ValueError("parent evidence member bytes or metadata changed during consolidation")
    if _stamp(destination.lstat()) != old_stamp:
        raise ValueError("parent evidence archive changed during consolidation")
    os.replace(staging, destination)
    source.unlink()
    return {"merged": True, "members": len(expected), "bytes": destination.stat().st_size}


def remove_empty_gate_scratch(run_root, *, project_root=PROJECT_ROOT):
    """Remove empty owned containers only; nonempty evidence/recovery remains."""
    run, _ = _validate_run(run_root, project_root)
    if not run.exists():
        return
    entries = _entries([run])
    for path, info in reversed(entries):
        if stat.S_ISDIR(info.st_mode) and not _link(info):
            try:
                path.rmdir()
            except OSError:
                pass
        elif _link(info) and path.parent == run / "pytest":
            # pytest's disposable current links are removed without target access.
            _remove_owned(path)




def _completed_research_snapshots(path, run):
    """Recognize authenticated copied test journals with absent owned roots."""
    import hashlib
    import hmac
    path, run = _absolute(path), _absolute(run)
    if path != run / "pytest/legacy-retained" or not path.is_dir():
        return False
    entries = _entries([path])
    if any(_link(info) or entry.name.casefold() in {
            ".projectx-pending.json", ".recovery-migration.json",
            ".recovery-supervisor-prior.json"} or entry.name.casefold().endswith(".pending")
            for entry, info in entries):
        return False

    try:
        for entry, info in entries:
            if not stat.S_ISREG(info.st_mode) or entry.suffix.casefold() != ".json":
                continue
            if info.st_size > 16 * 1024 * 1024:
                return False
            values = [json.loads(entry.read_bytes())]
            while values:
                value = values.pop()
                if isinstance(value, dict):
                    if value.get("status") in {"prepared", "executing", "pending_checkpoint", "conflict"}:
                        return False
                    values.extend(value.values())
                elif isinstance(value, list):
                    values.extend(value)
    except (OSError, ValueError, TypeError):
        return False

    journals = [entry for entry, info in entries
                if stat.S_ISREG(info.st_mode) and entry.name == "journal.json"]
    if not journals:
        return False
    try:
        for journal in journals:
            key_path = journal.parent.parent / ".brain-key"
            if not key_path.is_file() or _link(key_path.lstat()):
                return False
            wrapper = json.loads(journal.read_bytes())
            payload = wrapper["payload"]
            if payload["status"] not in {"files_committed", "finalized", "undone"}:
                return False
            original = _absolute(payload["root"]).resolve(strict=False)
            if not original.is_relative_to(run) or original.exists():
                return False
            encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                 ensure_ascii=True, allow_nan=False).encode("utf-8")
            expected = hmac.new(key_path.read_bytes(), encoded, hashlib.sha256).hexdigest()
            if not hmac.compare_digest(expected, wrapper["hmac_sha256"]):
                return False
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return True

def finish_gate_scratch(run_root, *, preexisting, outcome, project_root=PROJECT_ROOT):
    """Archive interrupted leftovers, consolidate, and prune empty owned paths."""
    run, project_root = _validate_run(run_root, project_root)
    current = project_root / "XAIP_CORE/docs/PHASE40_REV15_VALIDATION_EVIDENCE.tar.xz"
    if not current.is_file(): current = project_root / "XAIP_CORE/docs/PHASE40_REV14_VALIDATION_EVIDENCE.tar.xz"
    if not current.is_file(): current = project_root / "XAIP_CORE/docs/PHASE40_REV13_VALIDATION_EVIDENCE.tar.xz"
    if not current.is_file(): current = project_root / "XAIP_CORE/docs/PHASE40_REV12_VALIDATION_EVIDENCE.tar.xz"
    if project_root == _absolute(PROJECT_ROOT) and (not current.is_file() or _link(current.lstat())):
        raise ValueError("Current revision cleanup requires its current archive; unfinished evidence stays retained")
    pytest_root = run / "pytest"
    if pytest_root.is_dir() and not _link(pytest_root.lstat()):
        for path in list(pytest_root.iterdir()):
            if path.is_dir() and not _link(path.lstat()):
                if _completed_research_snapshots(path, run):
                    _archive_and_retire([path], {path: path.name}, run / EVIDENCE_NAME,
                                        nodeid="completed-authenticated-research-snapshots",
                                        outcome="passed", project_root=project_root,
                                        archive_completed=True)
                else:
                    retire_fixture(pytest_root, [path], run / EVIDENCE_NAME,
                                   nodeid="retained-or-interrupted-fixture", outcome="interrupted",
                                   project_root=project_root)
    retire_generated_outputs(run, preexisting=preexisting, outcome=outcome, project_root=project_root)
    root_outputs = sorted(path for path in run.iterdir()
                          if path.is_file() and path.name not in {
                              EVIDENCE_NAME, "merged-evidence.pending.tar.xz"})
    if root_outputs:
        _archive_and_retire(
            root_outputs,
            {path: "generated-run/" + path.name for path in root_outputs},
            run / EVIDENCE_NAME, nodeid="generated-run-root-outputs",
            outcome=outcome, project_root=project_root, archive_completed=True)
    destination = project_root / "XAIP_CORE/docs/PHASE40_REV15_VALIDATION_EVIDENCE.tar.xz"
    if not destination.is_file(): destination = project_root / "XAIP_CORE/docs/PHASE40_REV14_VALIDATION_EVIDENCE.tar.xz"
    if not destination.is_file(): destination = project_root / "XAIP_CORE/docs/PHASE40_REV13_VALIDATION_EVIDENCE.tar.xz"
    if not destination.is_file(): destination = project_root / "XAIP_CORE/docs/PHASE40_REV12_VALIDATION_EVIDENCE.tar.xz"
    if not destination.is_file(): destination = project_root / "XAIP_CORE/docs/PHASE40_REV11_VALIDATION_EVIDENCE.tar.xz"
    if not destination.is_file(): destination = project_root / "XAIP_CORE/docs/PHASE40_REV10_VALIDATION_EVIDENCE.tar.xz"
    if not destination.is_file(): destination = project_root / "XAIP_CORE/docs/PHASE40_REV9_VALIDATION_EVIDENCE.tar.xz"
    if not destination.is_file(): destination = project_root / "releases/PHASE40_REV8_EVIDENCE.tar.xz"
    if not destination.is_file(): destination = project_root / "releases/PHASE40_REV3_EVIDENCE.tar.xz"
    result = merge_gate_evidence(run, destination,
                                 project_root=project_root)
    remove_empty_gate_scratch(run, project_root=project_root)
    return result


@pytest.fixture
def tmp_path(request, tmp_path_factory):
    if os.environ.get("PROJECTX_TEST_RETIREMENT") != "1":
        # Keep standard fixture semantics for focused owner-coordinated checks.
        from _pytest.tmpdir import tmp_path as standard_tmp_path
        yield from standard_tmp_path.__wrapped__(request, tmp_path_factory)
        return
    basename = re.sub(r"\W", "_", request.node.name)[:30]
    path = tmp_path_factory.mktemp(basename, numbered=True)
    request.node._projectx_fixture_path = path
    yield path


@pytest.hookimpl(hookwrapper=True, trylast=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if os.environ.get("PROJECTX_TEST_RETIREMENT") != "1":
        return
    reports = getattr(item, "_projectx_reports", {})
    reports[report.when] = report
    item._projectx_reports = reports
    path = getattr(item, "_projectx_fixture_path", None)
    if report.when != "teardown" or path is None or not path.exists():
        return
    paths = [path]
    paths.extend(child for child in path.parent.iterdir()
                 if child.name.startswith(path.name + "-") and child.is_dir() and not _link(child.lstat()))
    status = "failed" if any(row.failed for row in reports.values()) else "skipped" if any(row.skipped for row in reports.values()) else "passed"
    try:
        retire_fixture(path.parent, paths, path.parent.parent / EVIDENCE_NAME,
                       nodeid=item.nodeid, outcome=status)
    except Exception as error:
        report.outcome = "failed"
        report.longrepr = "ProjectX authored fixture retirement refused: " + type(error).__name__ + ": " + str(error)
        item.session.shouldstop = "ProjectX retained fixture needs parent review"


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Parent-run bounded gate evidence consolidation")
    parser.add_argument("--finish-gate", action="store_true", required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--outcome", choices=("passed", "failed", "interrupted"), required=True)
    parser.add_argument("--preexisting", type=Path, action="append", default=[])
    options = parser.parse_args()
    try:
        result = finish_gate_scratch(options.run_root, preexisting=options.preexisting,
                                     outcome=options.outcome)
    except Exception:
        import traceback
        print("FINISH_GATE_TRACEBACK_BEGIN", flush=True)
        traceback.print_exc(file=sys.stdout)
        print("FINISH_GATE_TRACEBACK_END", flush=True)
        raise
    print(json.dumps(result, sort_keys=True))
