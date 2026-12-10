"""Physical repository limits are checked after all test scratch is removed.

Normal pytest runs verify the scanner with local fixtures. Run
``python -B XAIP_CORE/tools/repo_hygiene.py`` from ProjectX after cleanup
for the authoritative repository check; it never excludes active scratch.
"""

import importlib.util
from contextlib import nullcontext
import io
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tarfile
from types import SimpleNamespace

import pytest


TOOL = Path(__file__).resolve().parents[1] / "tools" / "repo_hygiene.py"
WORKSPACE = TOOL.parents[2]


def _tool():
    assert TOOL.is_file(), "The standalone physical repository guard is missing"
    spec = importlib.util.spec_from_file_location("projectx_repo_hygiene", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write(root, relative, contents=b"x"):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(contents)
    return path


def _metadata_inventory(guard, root, monkeypatch):
    """Replace only OS enumeration/metadata below a synthetic, nonexistent root.

    The scanner, ancestor checks, traversal, classification and limits remain
    real. Hundreds of boundary entries therefore consume no physical files.
    Every other path still uses its actual filesystem metadata.
    """
    root = root / "synthetic-inventory"
    metadata = {}
    children = {}
    real_lstat = Path.lstat
    real_scandir = os.scandir

    def record(path, size, directory):
        info = SimpleNamespace(st_mode=(stat.S_IFDIR if directory else stat.S_IFREG) | 0o700,
                               st_dev=1, st_ino=len(metadata) + 1, st_size=size,
                               st_file_attributes=0)
        metadata[path] = info
        if directory:
            children[path] = []
        if path != root:
            children[path.parent].append(SimpleNamespace(
                name=path.name, path=str(path),
                stat=lambda *, follow_symlinks=True: info,
                is_dir=lambda *, follow_symlinks=True: directory,
                is_file=lambda *, follow_symlinks=True: not directory,
                is_symlink=lambda: False,
                inode=lambda: info.st_ino,
            ))

    record(root, 0, True)

    def add(relative, size=0):
        path = root / relative
        for parent in reversed(path.parents):
            if parent != root and root not in parent.parents:
                continue
            if parent not in metadata:
                record(parent, 0, True)
        record(path, size, False)

    def lstat(path):
        return metadata[path] if path in metadata else real_lstat(path)

    def scandir(path):
        path = Path(path)
        return nullcontext(iter(children[path])) if path in children else real_scandir(path)

    monkeypatch.setattr(Path, "lstat", lstat)
    monkeypatch.setattr(guard.os, "scandir", scandir)
    return root, add


@pytest.mark.parametrize("relative", ["unknown", "releases/unknown", "README.md"])
def test_empty_unclassified_directories_are_rejected(tmp_path, relative):
    (tmp_path / relative).mkdir(parents=True)
    guard = _tool()
    report = guard.scan_repository(tmp_path)
    assert report["file_count"] == 0
    assert report["total_bytes"] == 0
    assert report["scan_complete"] is True
    with pytest.raises(AssertionError, match="unclassified directory: " + relative):
        guard.assert_hygiene(report)


@pytest.mark.parametrize("relative", [
    "XAIP_CORE/empty", "brain", "brain/recovery", "releases", "releases/v24.0.0-phase40",
])
def test_known_empty_category_containers_are_permitted(tmp_path, relative):
    (tmp_path / relative).mkdir(parents=True)
    guard = _tool()
    report = guard.scan_repository(tmp_path)
    assert report["file_count"] == 0
    assert report["total_bytes"] == 0
    guard.assert_hygiene(report)


def test_scoped_metadata_inventory_exercises_actual_scanner(tmp_path, monkeypatch):
    guard = _tool()
    root, add = _metadata_inventory(guard, tmp_path, monkeypatch)
    add("XAIP_CORE/source.py", 5)
    add("releases/prior.tar.xz", 7)
    add("brain/memory.json", 11)
    add("brain/recovery/receipt.json", 13)
    report = guard.scan_repository(root)
    assert report["file_count"] == 4
    assert report["folder_count"] == 4
    assert report["total_bytes"] == 36
    assert {name: (values["files"], values["bytes"])
            for name, values in report["categories"].items()} == {
                "active": (1, 5), "historical": (1, 7),
                "memory": (1, 11), "recovery": (1, 13),
            }
    guard.assert_hygiene(report)
    assert list(tmp_path.iterdir()) == []


def test_physical_inventory_counts_ignored_files_and_exact_bytes(tmp_path):
    _write(tmp_path, ".gitignore", b"XAIP_CORE/ignored/\n")
    _write(tmp_path, "XAIP_CORE/ignored/local.bin", b"abc")
    _write(tmp_path, "XAIP_CORE/source.py", b"12345")
    _write(tmp_path, ".git/objects/not-counted", b"git metadata")
    (tmp_path / "XAIP_CORE/empty").mkdir()
    report = _tool().scan_repository(tmp_path)
    assert report["file_count"] == 3
    assert report["folder_count"] == 3
    assert report["total_bytes"] == 27
    assert report["files"] == [
        {"path": ".gitignore", "bytes": 19},
        {"path": "XAIP_CORE/ignored/local.bin", "bytes": 3},
        {"path": "XAIP_CORE/source.py", "bytes": 5},
    ]
    assert report["folders"] == ["XAIP_CORE", "XAIP_CORE/empty", "XAIP_CORE/ignored"]
    assert report["top_level"]["XAIP_CORE"] == {
        "files": 2, "folders": 3, "bytes": 8
    }
    assert report["violations"] == []


def test_only_root_git_directory_is_excluded(tmp_path):
    _write(tmp_path, "nested/.git/payload", b"hidden")
    report = _tool().scan_repository(tmp_path)
    assert report["file_count"] == 1
    assert report["total_bytes"] == 6
    assert report["files"] == [{"path": "nested/.git/payload", "bytes": 6}]


def test_root_git_file_cannot_hide_bytes(tmp_path):
    _write(tmp_path, ".git", b"gitdir: somewhere\n")
    report = _tool().scan_repository(tmp_path)
    assert report["file_count"] == 1
    assert report["total_bytes"] == 18


def test_active_file_limit_accepts_250_and_rejects_251_even_when_ignored(tmp_path, monkeypatch):
    guard = _tool()
    root, add = _metadata_inventory(guard, tmp_path, monkeypatch)
    for number in range(250):
        add(f"XAIP_CORE/ignored/{number:03}.bin")
    guard.assert_hygiene(guard.scan_repository(root))
    add("XAIP_CORE/ignored/overflow.bin")
    report = guard.scan_repository(root)
    assert report["file_count"] == 251
    with pytest.raises(AssertionError, match="251.*250"):
        guard.assert_hygiene(report)


def test_byte_limit_is_strict_and_uses_actual_file_lengths(tmp_path, monkeypatch):
    # The production active cap is exactly 64 MiB, asserted by
    # test_segmented_category_caps_and_exact_physical_totals. Materializing that
    # boundary here would collide with the independent 146,800,640-byte
    # whole-tree cap while the gate reserves evidence for this live fixture.
    # Exercise the same strict comparison and actual-length accounting at a
    # smaller scale.
    limit = 8 * 1024 * 1024
    guard = _tool()
    monkeypatch.setitem(guard.CATEGORY_LIMITS, "active", (250, limit))
    large = tmp_path / "README.md"
    with large.open("wb") as stream:
        stream.seek(limit - 2)
        stream.write(b"x")
    report = guard.scan_repository(tmp_path)
    assert report["total_bytes"] == limit - 1
    guard.assert_hygiene(report)
    with large.open("ab") as stream:
        stream.write(b"x")
    report = guard.scan_repository(tmp_path)
    assert report["total_bytes"] == limit
    with pytest.raises(AssertionError, match=str(limit)):
        guard.assert_hygiene(report)


@pytest.mark.parametrize("cache", [
    "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
    ".cache", ".tox", ".nox", ".hypothesis",
])
def test_cache_folders_fail_and_their_files_still_count(tmp_path, cache):
    _write(tmp_path, f"nested/{cache}/payload", b"cache")
    guard = _tool()
    report = guard.scan_repository(tmp_path)
    assert report["file_count"] == 1
    assert report["total_bytes"] == 5
    with pytest.raises(AssertionError, match="forbidden cache"):
        guard.assert_hygiene(report)


@pytest.mark.parametrize("folder", [
    ".phase34-tmp", ".phase7-tmp", "recovery", "old-recovery-backup",
])
def test_root_scratch_or_recovery_is_forbidden_even_when_empty(tmp_path, folder):
    (tmp_path / folder).mkdir()
    guard = _tool()
    with pytest.raises(AssertionError, match="forbidden root"):
        guard.assert_hygiene(guard.scan_repository(tmp_path))


def test_scratch_and_recovery_names_inside_release_are_counted(tmp_path):
    _write(tmp_path, "releases/recovery-receipt.json", b"receipt")
    report = _tool().scan_repository(tmp_path)
    assert report["total_bytes"] == 7
    assert report["violations"] == []


def test_symbolic_link_is_rejected_without_reading_target(tmp_path):
    outside = tmp_path.parent / f"{tmp_path.name}-target"
    outside.mkdir()
    _write(outside, "outside-secret.bin", b"must never be counted")
    link = tmp_path / "escape"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError as error:
        pytest.skip(f"Creating symbolic links is unavailable: {error}")
    guard = _tool()
    report = guard.scan_repository(tmp_path)
    assert report["files"] == []
    assert not any("outside-secret" in path for path in report["folders"])
    with pytest.raises(AssertionError, match="link or reparse"):
        guard.assert_hygiene(report)


@pytest.mark.skipif(os.name != "nt", reason="Windows junction semantics")
def test_windows_junction_is_rejected_without_traversal(tmp_path):
    outside = tmp_path.parent / f"{tmp_path.name}-junction-target"
    outside.mkdir()
    _write(outside, "outside-secret.bin", b"must never be counted")
    link = tmp_path / "escape"
    result = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(link), str(outside)],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    guard = _tool()
    report = guard.scan_repository(tmp_path)
    assert report["files"] == []
    with pytest.raises(AssertionError, match="link or reparse"):
        guard.assert_hygiene(report)


@pytest.mark.skipif(os.name != "nt", reason="Windows junction semantics")
@pytest.mark.parametrize("relative", ["escape", ".git"])
def test_root_or_git_junction_cannot_hide_external_files(tmp_path, relative):
    outside = tmp_path.parent / f"{tmp_path.name}-{relative}-root-target"
    outside.mkdir()
    _write(outside, "outside-secret.bin", b"must never be counted")
    link = tmp_path / relative
    result = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(link), str(outside)],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    guard = _tool()
    root = link if relative == "escape" else tmp_path
    report = guard.scan_repository(root)
    assert report["files"] == []
    assert report["scan_complete"] is False
    with pytest.raises(AssertionError, match="link or reparse"):
        guard.assert_hygiene(report)


@pytest.mark.skipif(os.name != "nt", reason="Windows junction semantics")
def test_junction_ancestor_of_selected_root_is_rejected(tmp_path):
    outside = tmp_path.parent / f"{tmp_path.name}-ancestor-target"
    _write(outside, "child/outside-secret.bin", b"must never be counted")
    link = tmp_path / "escape"
    result = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(link), str(outside)],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    guard = _tool()
    report = guard.scan_repository(link / "child")
    assert report["files"] == []
    with pytest.raises(AssertionError, match="link or reparse"):
        guard.assert_hygiene(report)


def test_missing_root_fails_closed(tmp_path):
    guard = _tool()
    report = guard.scan_repository(tmp_path / "missing")
    with pytest.raises(AssertionError, match="cannot inspect"):
        guard.assert_hygiene(report)


def test_unreadable_folder_fails_instead_of_claiming_zero_bytes(tmp_path, monkeypatch):
    _write(tmp_path, "locked/payload.bin", b"unseen data")
    real_scandir = os.scandir

    def deny_locked(path):
        if Path(path) == tmp_path / "locked":
            raise PermissionError("fixture access denied")
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", deny_locked)
    guard = _tool()
    report = guard.scan_repository(tmp_path)
    assert report["scan_complete"] is False
    with pytest.raises(AssertionError, match="cannot inspect locked"):
        guard.assert_hygiene(report)


def test_cli_reports_exact_json_and_nonzero_exit_on_dirty_fixture(tmp_path):
    _write(tmp_path, "nested/.pytest_cache/payload", b"abc")
    _tool()
    result = subprocess.run(
        [sys.executable, "-B", str(TOOL), "--root", str(tmp_path), "--json"],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 1, result.stderr
    report = json.loads(result.stdout)
    assert report["file_count"] == 1
    assert report["total_bytes"] == 3
    assert report["files"] == [{"path": "nested/.pytest_cache/payload", "bytes": 3}]
    assert report["violations"]


def test_cli_returns_zero_for_clean_fixture(tmp_path):
    _write(tmp_path, "README.md", b"pass\n")
    _tool()
    result = subprocess.run(
        [sys.executable, "-B", str(TOOL), "--root", str(tmp_path)],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "README.md" in result.stdout
    assert "5 bytes" in result.stdout
    assert "PASS" in result.stdout


@pytest.mark.skipif(
    os.environ.get("PROJECTX_POST_CLEANUP_CHECK") != "1",
    reason=("The physical repository check requires all scratch removed. "
            "After pytest cleanup run python -B XAIP_CORE/tools/repo_hygiene.py; "
            "PROJECTX_POST_CLEANUP_CHECK=1 opts into the same strict check."),
)
def test_monorepo_hygiene_limits():
    guard = _tool()
    guard.assert_hygiene(guard.scan_repository(WORKSPACE))


@pytest.mark.parametrize("scope,category,cap,byte_cap", [
    ("XAIP_CORE", "active", 250, 67108864),
    ("releases", "historical", 15, 33554432),
    ("brain", "memory", 60, 33554432),
    ("brain/recovery", "recovery", 60, 67108864),
])
def test_segmented_category_caps_and_exact_physical_totals(tmp_path,monkeypatch,scope,category,cap,byte_cap):
    guard=_tool()
    root,add=_metadata_inventory(guard,tmp_path,monkeypatch)
    for i in range(cap):
        name=f"{i}.tar.xz" if category=="historical" else f"{i}.bin"
        add(scope+"/"+name)
    report=guard.scan_repository(root)
    assert report["categories"][category]["files"]==cap
    assert report["file_count"]==cap
    guard.assert_hygiene(report)
    add(scope+"/overflow.tar.xz" if category=="historical" else scope+"/overflow.bin",1)
    with pytest.raises(AssertionError,match=category):
        guard.assert_hygiene(guard.scan_repository(root))


def test_unclassified_files_are_counted_and_rejected(tmp_path):
    _write(tmp_path,"releases/scratch/loose.txt",b"owner data")
    guard=_tool();report=guard.scan_repository(tmp_path)
    assert report["file_count"]==1 and report["total_bytes"]==10
    with pytest.raises(AssertionError,match="unclassified"):
        guard.assert_hygiene(report)


def test_whole_file_limit_counts_all_categories_with_scoped_metadata(tmp_path, monkeypatch):
    guard = _tool()
    assert guard.MAX_FILES == 410
    root, add = _metadata_inventory(guard, tmp_path, monkeypatch)
    # Fill every category to its own owner cap: 385 is the largest valid
    # inventory, still below the owner's 410 whole-tree file cap.
    for scope, count, suffix in [
        ("XAIP_CORE", 250, ".bin"), ("releases", 15, ".tar.xz"),
        ("brain", 60, ".json"), ("brain/recovery", 60, ".json"),
    ]:
        for number in range(count):
            add(f"{scope}/{number}{suffix}", 1)
    report = guard.scan_repository(root)
    assert report["file_count"] == 385
    assert report["total_bytes"] == 385
    guard.assert_hygiene(report)
    # The whole-tree ceiling is still enforced when it is configured below
    # the category sum; verify the exact measured overflow message.
    monkeypatch.setattr(guard, "MAX_FILES", 385)
    add("brain/overflow.json", 1)
    report = guard.scan_repository(root)
    assert report["categories"]["memory"]["files"] == 61
    with pytest.raises(AssertionError, match="386 files > 385"):
        guard.assert_hygiene(report)


def _scratch_controls():
    spec = importlib.util.spec_from_file_location("projectx_scratch_controls", TOOL.parent.parent / "tests/conftest.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _retirement_scope(tmp_path):
    project = tmp_path / "project"
    run = project / ".phase34-tmp/continuation40/repository-gate-test"
    pytest_root = run / "pytest"
    fixture = pytest_root / "case0"
    fixture.mkdir(parents=True)
    return project, run, pytest_root, fixture


def _archived_fixture(evidence):
    with tarfile.open(evidence, "r:") as archive:
        members = archive.getmembers()
        assert len(members) == 1
        compressed = archive.extractfile(members[0]).read()
    with tarfile.open(fileobj=io.BytesIO(compressed), mode="r:xz") as fixture_archive:
        return {member.name: fixture_archive.extractfile(member).read()
                for member in fixture_archive.getmembers() if member.isfile()}


def test_retirement_archives_successful_negative_synthetic_fixture_before_cleanup(tmp_path):
    controls = _scratch_controls()
    project, run, pytest_root, fixture = _retirement_scope(tmp_path)
    _write(fixture, "selected/payload.txt", b"negative public evidence")
    _write(fixture, "brain/.brain-key", b"synthetic-test-private-key")
    _write(fixture, "brain/recovery/tx/journal.json", b'{"payload":{"status":"conflict"}}')
    evidence = run / "pytest-public-evidence.tar"
    result = controls.retire_fixture(pytest_root, [fixture], evidence,
                                    nodeid="authored-negative", outcome="passed", project_root=project)
    assert result["retired"] == [str(fixture)]
    assert not fixture.exists()
    archived = _archived_fixture(evidence)
    assert archived["case0/selected/payload.txt"] == b"negative public evidence"
    assert archived["case0/brain/recovery/tx/journal.json"] == b'{"payload":{"status":"conflict"}}'
    assert not any(".brain-key" in name for name in archived)
    manifest = json.loads(archived["_manifest.json"])
    assert manifest["outcome"] == "passed"
    assert manifest["policy"] == "completed-authored-pytest-fixture"


def test_retirement_removes_ordinary_passed_scratch_without_historical_archive(tmp_path):
    controls = _scratch_controls()
    project, run, pytest_root, fixture = _retirement_scope(tmp_path)
    _write(fixture, "input/temporary.txt", b"ordinary transient fixture")
    evidence = run / "pytest-public-evidence.tar"
    result = controls.retire_fixture(pytest_root, [fixture], evidence,
                                    nodeid="ordinary-passed", outcome="passed", project_root=project)
    assert result["retired"] == [str(fixture)]
    assert not fixture.exists()
    assert not evidence.exists()


def test_retirement_retains_failed_pending_fixture_and_its_key(tmp_path):
    controls = _scratch_controls()
    project, run, pytest_root, fixture = _retirement_scope(tmp_path)
    _write(fixture, "brain/.brain-key", b"synthetic-test-private-key")
    pending = _write(fixture, "brain/.projectx-pending.json", b"pending evidence")
    evidence = run / "pytest-public-evidence.tar"
    result = controls.retire_fixture(pytest_root, [fixture], evidence,
                                    nodeid="failed-pending", outcome="failed", project_root=project)
    assert result["retired"] == []
    assert result["retained"] == [str(fixture)]
    assert pending.read_bytes() == b"pending evidence"
    assert (fixture / "brain/.brain-key").is_file()
    assert _archived_fixture(evidence)["case0/brain/.projectx-pending.json"] == b"pending evidence"


def test_retirement_archives_failed_nonpending_fixture_before_cleanup(tmp_path):
    controls = _scratch_controls()
    project, run, pytest_root, fixture = _retirement_scope(tmp_path)
    _write(fixture, "selected/report.txt", b"original failure evidence")
    _write(fixture, "traceback.log", b"private authentication arguments")
    evidence = run / "pytest-public-evidence.tar"
    result = controls.retire_fixture(pytest_root, [fixture], evidence,
                                    nodeid="failed-ordinary", outcome="failed", project_root=project)
    assert result["retired"] == [str(fixture)]
    assert not fixture.exists()
    archived = _archived_fixture(evidence)
    assert archived["case0/selected/report.txt"] == b"original failure evidence"
    assert "case0/traceback.log" not in archived


def test_retirement_rejects_fixture_outside_fresh_pytest_scope(tmp_path):
    controls = _scratch_controls()
    project, run, pytest_root, fixture = _retirement_scope(tmp_path)
    owner = project / "brain/recovery/live"
    _write(owner, "journal.json", b"live owner recovery")
    with pytest.raises(ValueError, match="pytest ownership"):
        controls.retire_fixture(pytest_root, [owner], run / "pytest-public-evidence.tar",
                                nodeid="escape", outcome="passed", project_root=project)
    assert (owner / "journal.json").read_bytes() == b"live owner recovery"
    assert not (run / "pytest-public-evidence.tar").exists()
    assert fixture.exists()


def test_retirement_stops_before_physical_budget_write(tmp_path, monkeypatch):
    controls = _scratch_controls()
    project, run, pytest_root, fixture = _retirement_scope(tmp_path)
    _write(fixture, "payload.txt", b"retained at budget")
    _write(fixture, "recovery/tx/journal.json", b'{"payload":{"status":"conflict"}}')
    # Only whole-tree stat metadata is substituted; archive/retirement is real.
    monkeypatch.setattr(controls, "physical_usage", lambda root: (650, 100))
    evidence = run / "pytest-public-evidence.tar"
    with pytest.raises(ValueError, match="physical file budget"):
        controls.retire_fixture(pytest_root, [fixture], evidence,
                                nodeid="budget", outcome="passed", project_root=project)
    assert not evidence.exists()
    assert (fixture / "payload.txt").read_bytes() == b"retained at budget"


def test_gate_evidence_merge_preserves_old_members_and_pending_fixture(tmp_path):
    controls = _scratch_controls()
    project, run, pytest_root, fixture = _retirement_scope(tmp_path)
    _write(fixture, "brain/.projectx-pending.json", b"pending original bytes")
    evidence = run / "pytest-public-evidence.tar"
    controls.retire_fixture(pytest_root, [fixture], evidence,
                            nodeid="pending", outcome="failed", project_root=project)
    destination = project / "releases/PHASE40_REV3_EVIDENCE.tar.xz"
    destination.parent.mkdir()
    with tarfile.open(destination, "w:xz") as archive:
        old = tarfile.TarInfo("original/signed-receipt.json")
        old.size = len(b"original immutable receipt")
        old.mtime = 123456
        old.mode = 0o640
        archive.addfile(old, io.BytesIO(b"original immutable receipt"))
    controls.merge_gate_evidence(run, destination, project_root=project)
    assert not evidence.exists()
    assert (fixture / "brain/.projectx-pending.json").read_bytes() == b"pending original bytes"
    with tarfile.open(destination, "r:xz") as archive:
        old = archive.getmember("original/signed-receipt.json")
        assert archive.extractfile(old).read() == b"original immutable receipt"
        assert old.mtime == 123456 and old.mode == 0o640
        assert len(archive.getmembers()) == 2


@pytest.mark.parametrize('operation', ['finish', 'merge'])
def test_rev12_current_cleanup_preserves_prior_archive_when_current_is_missing(tmp_path, monkeypatch, operation):
    controls = _scratch_controls()
    project, run, _, _ = _retirement_scope(tmp_path)
    monkeypatch.setattr(controls, 'PROJECT_ROOT', project)
    destination = project / 'XAIP_CORE/docs/PHASE40_REV11_VALIDATION_EVIDENCE.tar.xz'
    destination.parent.mkdir(parents=True)
    with tarfile.open(destination, 'w:xz') as archive:
        entry = tarfile.TarInfo('original/signed-receipt.json')
        entry.size = len(b'protected prior original bytes')
        archive.addfile(entry, io.BytesIO(b'protected prior original bytes'))
    evidence = run / controls.EVIDENCE_NAME
    with tarfile.open(evidence, 'w') as archive:
        entry = tarfile.TarInfo('current-public-receipt.json')
        entry.size = len(b'current unfinished evidence')
        archive.addfile(entry, io.BytesIO(b'current unfinished evidence'))
    original, unfinished = destination.read_bytes(), evidence.read_bytes()
    with pytest.raises(ValueError, match='Current revision cleanup'):
        if operation == 'finish':
            controls.finish_gate_scratch(run, preexisting=[], outcome='failed', project_root=project)
        else:
            controls.merge_gate_evidence(run, destination, project_root=project)
    assert destination.read_bytes() == original
    assert evidence.read_bytes() == unfinished


def test_generated_output_retirement_archives_only_fresh_allowlisted_outputs(tmp_path):
    controls = _scratch_controls()
    project, run, _, _ = _retirement_scope(tmp_path)
    build = project / "XAIP_CORE/build"
    preexisting = project / "XAIP_CORE/src/xaip_core.egg-info"
    _write(build, "generated.txt", b"fresh generated evidence")
    _write(preexisting, "owner.txt", b"preexisting protected bytes")
    controls.retire_generated_outputs(run, preexisting=[preexisting], outcome="passed", project_root=project)
    assert not build.exists()
    assert (preexisting / "owner.txt").read_bytes() == b"preexisting protected bytes"
    archived = _archived_fixture(run / "pytest-public-evidence.tar")
    assert archived["generated/XAIP_CORE/build/generated.txt"] == b"fresh generated evidence"
    assert not any("egg-info" in name for name in archived)


def test_generated_output_retirement_rejects_nonallowlisted_baseline(tmp_path):
    controls = _scratch_controls()
    project, run, _, _ = _retirement_scope(tmp_path)
    owner = project / "brain"
    _write(owner, "owner.json", b"protected owner bytes")
    with pytest.raises(ValueError, match="generated output allowlist"):
        controls.retire_generated_outputs(run, preexisting=[owner], outcome="passed", project_root=project)
    assert (owner / "owner.json").read_bytes() == b"protected owner bytes"
    assert not (run / "pytest-public-evidence.tar").exists()
