"""Read-only physical ProjectX hygiene check, run after test scratch removal.

From ProjectX: python -B XAIP_CORE/tools/repo_hygiene.py [--json]

Only the normal root .git directory is excluded. Git tracking and ignore
rules do not affect inventory. Bytes are summed stat file lengths (each
directory entry counts, including hard links), not compressed or allocated
disk blocks. Links, reparse points and inspection errors fail closed; their
targets are never visited. No file contents are opened.
"""

import argparse
import fnmatch
import json
import os
from pathlib import Path
import stat


MAX_FILES = 410
MAX_BYTES = 140 * 1024 * 1024
CATEGORY_LIMITS = {
    'active': (250, 64 * 1024 * 1024),
    'historical': (15, 32 * 1024 * 1024),
    'memory': (60, 32 * 1024 * 1024),
    'recovery': (60, 64 * 1024 * 1024),
}


def storage_category(path, *, is_directory=False):
    """Fixed owner scopes; unknown directories cannot hide in a larger budget."""
    parts = Path(path).as_posix().split('/')
    if parts[0] == 'brain':
        return 'recovery' if len(parts) > 1 and parts[1] == 'recovery' else 'memory'
    if parts[0] == 'XAIP_CORE': return 'active'
    if not is_directory and len(parts) == 1 and (parts[0].endswith(('.md', '.json', '.toml')) or parts[0] in ('.gitignore', '.gitattributes')):
        return 'active'
    if parts[0] == 'releases':
        if is_directory and len(parts) == 1: return 'historical'
        if not is_directory and len(parts) == 2 and (parts[1].endswith(('.tar.xz', '.json'))): return 'historical'
        if len(parts) >= (2 if is_directory else 3) and parts[1] == 'v24.0.0-phase40': return 'active'
    return None
CACHE_NAMES = frozenset({
    "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
    ".cache", ".tox", ".nox", ".hypothesis",
})
REPARSE_ATTRIBUTE = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)


def _is_link(info):
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & REPARSE_ATTRIBUTE
    )


def scan_repository(root):
    """Inventory actual entries with fixed limits and no link traversal."""
    root = Path(os.path.abspath(root))
    report = {
        "root": str(root),
        "limits": {"max_files": MAX_FILES, "bytes_strictly_below": MAX_BYTES},
        "excluded": [".git/ (normal root directory only)"],
        "file_count": 0,
        "folder_count": 0,
        "total_bytes": 0,
        "files": [],
        "folders": [],
        "top_level": {},
        "categories": {name: {'files': 0, 'bytes': 0, 'max_files': bounds[0],
                                  'bytes_strictly_below': bounds[1]}
                       for name, bounds in CATEGORY_LIMITS.items()},
        "scan_complete": True,
        "violations": [],
    }

    def inspection_error(path, error):
        report["scan_complete"] = False
        report["violations"].append(f"cannot inspect {path}: {error}")

    def blocked_link(path):
        report["scan_complete"] = False
        report["violations"].append(f"unsafe link or reparse point: {path}")

    # Checking ancestors prevents a supplied root inside a junction from
    # silently resolving to a directory outside the selected workspace.
    root_info = None
    for ancestor in [*reversed(root.parents), root]:
        try:
            info = ancestor.lstat()
        except OSError as error:
            inspection_error(str(ancestor), error)
            break
        if _is_link(info):
            blocked_link(str(ancestor))
            break
        if not stat.S_ISDIR(info.st_mode):
            inspection_error(str(ancestor), "not a directory")
            break
        if ancestor == root:
            root_info = info

    pending = [(root, "", root_info)] if root_info is not None else []
    while pending:
        directory, relative, expected = pending.pop()
        try:
            current = directory.lstat()
            if _is_link(current):
                blocked_link(relative or ".")
                continue
            if (current.st_dev, current.st_ino) != (expected.st_dev, expected.st_ino):
                inspection_error(relative or ".", "directory changed during scan")
                continue
            with os.scandir(directory) as iterator:
                entries = sorted(iterator, key=lambda entry: entry.name)
        except OSError as error:
            inspection_error(relative or ".", error)
            continue
        for entry in entries:
            path = f"{relative}/{entry.name}" if relative else entry.name
            try:
                # Windows DirEntry.stat() caches zero st_dev/st_ino; lstat
                # supplies the identity needed before descending safely.
                info = Path(entry.path).lstat()
            except OSError as error:
                inspection_error(path, error)
                continue
            is_directory = stat.S_ISDIR(info.st_mode)
            is_link = _is_link(info)
            if not relative and entry.name == ".git" and is_directory and not is_link:
                continue
            top_name = path.split("/", 1)[0]
            top = report["top_level"].setdefault(
                top_name, {"files": 0, "folders": 0, "bytes": 0}
            )
            if is_directory:
                report["folders"].append(path)
                top["folders"] += 1
                if storage_category(path, is_directory=True) is None:
                    report['violations'].append(f'unclassified directory: {path}')
            else:
                report["files"].append({"path": path, "bytes": info.st_size})
                report["total_bytes"] += info.st_size
                top["files"] += 1
                top["bytes"] += info.st_size
                category = storage_category(path)
                if category is None:
                    report['violations'].append(f'unclassified file: {path}')
                else:
                    report['categories'][category]['files'] += 1
                    report['categories'][category]['bytes'] += info.st_size
            name = entry.name.casefold()
            if name in CACHE_NAMES:
                report["violations"].append(f"forbidden cache entry: {path}")
            if not relative and (
                fnmatch.fnmatchcase(name, ".phase*-tmp") or "recovery" in name
            ):
                report["violations"].append(f"forbidden root scratch or recovery entry: {path}")
            if is_link:
                blocked_link(path)
            elif is_directory:
                pending.append((Path(entry.path), path, info))
            elif not stat.S_ISREG(info.st_mode):
                inspection_error(path, "not a regular file")

    report["files"].sort(key=lambda item: item["path"])
    report["folders"].sort()
    report["top_level"] = dict(sorted(report["top_level"].items()))
    report["file_count"] = len(report["files"])
    report["folder_count"] = len(report["folders"])
    for name, values in report['categories'].items():
        if values['files'] > values['max_files']:
            report['violations'].append(f"{name} file limit exceeded: {values['files']} files > {values['max_files']}")
        if values['bytes'] >= values['bytes_strictly_below']:
            report['violations'].append(f"{name} byte limit exceeded: {values['bytes']} bytes >= {values['bytes_strictly_below']}")
    if report["file_count"] > MAX_FILES:
        report["violations"].append(
            f"file limit exceeded: {report['file_count']} files > {MAX_FILES}"
        )
    if report["total_bytes"] >= MAX_BYTES:
        report["violations"].append(
            f"byte limit exceeded: {report['total_bytes']} bytes >= {MAX_BYTES}"
        )
    report["violations"].sort()
    return report


def format_report(report):
    """Return deterministic exact paths, file lengths and top-level totals."""
    status = "FAIL" if report["violations"] else "PASS"
    lines = [
        f"{status}: physical repository hygiene: {report['root']}",
        f"{report['file_count']} files; {report['folder_count']} folders; "
        f"{report['total_bytes']} bytes",
        f"Whole-tree limits: <= {MAX_FILES} files; < {MAX_BYTES} bytes (140 MiB)",
        "Excluded: normal root .git/ only",
        f"Scan complete: {report['scan_complete']}",
        "Per top-level entry:",
    ]
    for name, values in report['categories'].items():
        lines.append(f"Category {name}: {values['files']} files; {values['bytes']} bytes; "
                     f"limits <= {values['max_files']} files, < {values['bytes_strictly_below']} bytes")
    for path, totals in report["top_level"].items():
        lines.append(
            f"  {path}: {totals['files']} files; {totals['folders']} folders; "
            f"{totals['bytes']} bytes"
        )
    lines.append("Files (exact stat lengths):")
    lines.extend(f"  {item['path']}: {item['bytes']} bytes" for item in report["files"])
    lines.append("Folders:")
    lines.extend(f"  {path}/" for path in report["folders"])
    if report["violations"]:
        lines.append("Violations:")
        lines.extend(f"  {violation}" for violation in report["violations"])
    return "\n".join(lines)


def assert_hygiene(report):
    """Fail with the measured inventory; never trim data to satisfy limits."""
    if report["violations"]:
        raise AssertionError(format_report(report))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).absolute().parents[2],
        help="workspace root (default: the ProjectX containing this script)",
    )
    parser.add_argument("--json", action="store_true", help="print the exact inventory as JSON")
    args = parser.parse_args(argv)
    report = scan_repository(args.root)
    print(json.dumps(report, indent=2) if args.json else format_report(report))
    return 1 if report["violations"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
