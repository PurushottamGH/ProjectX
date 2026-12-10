"""v24.0.1 regression coverage for the transient whole-tree capacity guard."""
from pathlib import Path
from types import SimpleNamespace

import os

import pytest

from xaip.environment import computer_control
from xaip.environment.computer_control import check_projectx_capacity


def _project(tmp_path: Path) -> Path:
    (tmp_path / "AGENTS.md").write_text("ProjectX\n", encoding="utf-8")
    (tmp_path / "XAIP_CORE").mkdir()
    return tmp_path


class _Entry:
    def __init__(self, path: Path, directory: bool = False):
        self.path = str(path)
        self.name = path.name
        self.directory = directory


class _Scandir:
    def __init__(self, entries):
        self.entries = entries

    def __enter__(self):
        return iter(self.entries)

    def __exit__(self, *exc):
        return False


def _virtual_scan(monkeypatch, root: Path, files: int):
    """Count synthetic physical files without materializing them.

    The gate's whole-tree reservation counts live fixtures. Materializing the
    650-file boundary inside this repository would exceed that independent
    limit, so the scanner sees the same entry/metadata shape virtually while
    the production 650 ceiling remains exercised exactly.
    """
    def scandir(path):
        current = Path(path)
        if current == root:
            return _Scandir([_Entry(root / "AGENTS.md"),
                             _Entry(root / "XAIP_CORE", True)])
        if current == root / "XAIP_CORE":
            return _Scandir([_Entry(root / "XAIP_CORE" / f"{number:03}.txt")
                             for number in range(files)])
        raise AssertionError(f"unexpected virtual scan: {current}")

    def metadata(path):
        current = Path(path)
        if current == root / "XAIP_CORE":
            return (True, False, False, 1, 0)
        return (False, True, False, 1, 0)

    monkeypatch.setattr(computer_control, "os",
                        SimpleNamespace(scandir=scandir, path=os.path))
    monkeypatch.setattr(computer_control, "_capacity_metadata_query",
                        lambda: metadata)


def test_capacity_reservation_accepts_peak_650_files(tmp_path):
    root = _project(tmp_path)
    result = check_projectx_capacity(root, extra_files=649)
    assert result["files"] == 1
    assert result["peak_files"] == 650


def test_capacity_scan_accepts_650_physical_files(tmp_path, monkeypatch):
    root = _project(tmp_path)
    _virtual_scan(monkeypatch, root, 649)
    result = check_projectx_capacity(root)
    assert result["files"] == 650
    assert result["peak_files"] == 650


def test_capacity_rejects_651_physical_files_and_reservations(tmp_path, monkeypatch):
    root = _project(tmp_path)
    _virtual_scan(monkeypatch, root, 650)
    with pytest.raises(ValueError, match="ceiling exceeded"):
        check_projectx_capacity(root)
    with pytest.raises(ValueError, match="ceiling exceeded"):
        check_projectx_capacity(root, extra_files=650)
    with pytest.raises(ValueError, match="ceiling exceeded"):
        check_projectx_capacity(root, extra_files=651)
