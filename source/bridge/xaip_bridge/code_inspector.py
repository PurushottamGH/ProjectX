"""Strict R0 code eyes over watched repositories.

Only ``git diff``/``git log`` shows ever write to a log variable; every git
command is already routed through ``WorkspaceRegistry._run_git`` with
``--no-optional-locks`` and ``GIT_OPTIONAL_LOCKS=0``. File reads reject
traversal, escaping symlinks, binaries and secret-shaped names before opening.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - type-only import
    from xaip_bridge.workspace_registry import WorkspaceRegistry

SENSITIVE_PATTERNS = (
    re.compile(r"^\.env(?:\..*)?$", re.I),
    re.compile(r"^\.brain-key$", re.I),
    re.compile(r".*\.pem$", re.I),
    re.compile(r".*\.key$", re.I),
    re.compile(r".*secret.*", re.I),
    re.compile(r".*credential.*", re.I),
    re.compile(r".*token.*", re.I),
    re.compile(r"^id_rsa$", re.I),
    re.compile(r"^id_ed25519$", re.I),
)

BINARY_SAMPLE = 4096
MAX_READ_BYTES = 512 * 1024
MAX_PREVIEW_CHARS = 3000


def is_sensitive_path(rel_path: str) -> bool:
    parts = [part for part in re.split(r"[\\/]+", str(rel_path or "")) if part]
    basename = parts[-1] if parts else ""
    return any(pattern.search(basename) for pattern in SENSITIVE_PATTERNS)


def looks_binary(sample: bytes) -> bool:
    if not sample:
        return False
    if b"\x00" in sample:
        return True
    control = sum(
        1
        for byte in sample
        if byte < 32 and byte not in (9, 10, 12, 13)
    )
    return control / max(len(sample), 1) > 0.05


def safe_relative_path(rel_path: str) -> tuple[bool, str, str]:
    raw = str(rel_path or "").strip().strip('"').strip("'")
    if not raw:
        return False, "", "no path given"
    if "\x00" in raw:
        return False, "", "path contains a null byte"
    path = Path(raw)
    if path.is_absolute() or re.match(r"^[A-Za-z]:", raw) or raw.startswith("\\\\"):
        return False, "", "absolute paths are not allowed"
    parts = path.parts
    if any(part == ".." for part in parts):
        return False, "", "path traversal is not allowed"
    if any(part in {"", "."} for part in parts):
        return False, "", "path is not a clean relative file"
    return True, path.as_posix(), ""


def format_diff(summary: dict) -> str:
    if summary.get("error"):
        return f"{summary.get('repo', 'repo')}: {summary['error']}"
    name = summary.get("repo", "repo")
    branch = summary.get("branch") or "detached HEAD"
    modified = summary.get("modified") or []
    untracked = summary.get("untracked") or []
    lines = [
        f"{name} on {branch}: {len(modified)} modified, {len(untracked)} untracked."
    ]
    if modified:
        lines.append("Modified: " + ", ".join(modified[:8]) + (" ..." if len(modified) > 8 else ""))
    if untracked:
        lines.append(
            "Untracked: " + ", ".join(untracked[:8]) + (" ..." if len(untracked) > 8 else "")
        )
    if summary.get("stat"):
        lines.append(summary["stat"].strip())
    elif not modified and not untracked:
        lines.append("The working tree is clean.")
    if summary.get("preview"):
        lines.append(summary["preview"].rstrip())
        if summary.get("truncated"):
            lines.append("[preview truncated at 3000 characters]")
    return "\n".join(line for line in lines if line)


def format_file_view(view: dict) -> str:
    if not view.get("ok"):
        return f"Refused: {view.get('reason', 'unreadable file')}."
    header = (
        f"{view.get('repo')}/{view.get('path')} "
        f"lines {view.get('start_line')}-{view.get('end_line')} "
        f"of {view.get('line_count')}"
    )
    body = "\n".join(
        f"{item['number']:>5} | {item['text']}" for item in view.get("lines", [])
    )
    return header + ("\n" + body if body else "")


class CodeInspector:
    """Facade over the registry's read-only code methods."""

    def __init__(self, registry: "WorkspaceRegistry | None"):
        self.registry = registry

    @property
    def available(self) -> bool:
        return self.registry is not None

    def diff(self, repo_name: str) -> dict:
        if self.registry is None:
            return {"repo": repo_name, "error": "multi-repo awareness is disabled"}
        return self.registry.repo_diff_summary(repo_name)

    def commits(self, repo_name: str, limit: int = 5) -> dict:
        if self.registry is None:
            return {"repo": repo_name, "error": "multi-repo awareness is disabled"}
        return self.registry.repo_recent_commits(repo_name, limit=limit)

    def read(self, repo_name: str, rel_path: str, start_line: int = 1, max_lines: int = 60) -> dict:
        if self.registry is None:
            return {
                "ok": False,
                "repo": repo_name,
                "path": rel_path,
                "reason": "multi-repo awareness is disabled",
                "bytes_read": 0,
            }
        return self.registry.read_repo_file(
            repo_name, rel_path, start_line=start_line, max_lines=max_lines
        )

    def describe_diff(self, repo_name: str) -> str:
        return format_diff(self.diff(repo_name))

    def describe_read(self, repo_name: str, rel_path: str, start_line: int = 1, max_lines: int = 60) -> str:
        return format_file_view(self.read(repo_name, rel_path, start_line, max_lines))
