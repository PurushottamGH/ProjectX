"""Capability grants for repository operations."""
from __future__ import annotations

import re
from pathlib import Path

from xaip_bridge.code_inspector import is_sensitive_path, safe_relative_path

BRIDGE_ROOT = Path(__file__).resolve().parents[1]
KERNEL_ROOT = (BRIDGE_ROOT.parent / "ProjectX").resolve()
KERNEL_NAMES = {"projectx", "xaipcore"}


def is_kernel(name: str = "", path=None) -> bool:
    if re.sub(r"[^a-z0-9]", "", str(name).casefold()) in KERNEL_NAMES:
        return True
    if path is None:
        return False
    try:
        resolved = Path(path).resolve()
        return (
            resolved.is_relative_to(KERNEL_ROOT)
            or any(part.casefold() == "xaip_core" for part in resolved.parts)
            or resolved.name.casefold() == "projectx"
        )
    except (OSError, RuntimeError, ValueError):
        return True


def overlaps_kernel(path) -> bool:
    if is_kernel(path=path):
        return True
    try:
        return KERNEL_ROOT.is_relative_to(Path(path).resolve())
    except (OSError, RuntimeError, ValueError):
        return True


def protected_path(value: str) -> bool:
    return any(
        part.casefold().rstrip(" .").split(":")[0] in {".git", ".scratch", "__pycache__"}
        or is_sensitive_path(part.rstrip(" .").split(":")[0])
        for part in re.split(r"[\\/]+", value)
    )


def validate_path(root: Path, value: str) -> Path:
    ok, clean, reason = safe_relative_path(value)
    if not ok:
        raise ValueError(reason)
    if ":" in clean or protected_path(clean):
        raise ValueError("protected or sensitive path")
    root = root.resolve()
    candidate = root / clean
    if candidate.is_symlink():
        raise ValueError("symlink files are refused")
    resolved = candidate.resolve()
    if not resolved.is_relative_to(root):
        raise ValueError("path escapes the authorized workspace")
    if protected_path(resolved.relative_to(root).as_posix()):
        raise ValueError("path resolves to protected storage")
    return resolved


class WorkspacePolicy:
    def __init__(self, root, registry=None):
        self.root = Path(root).resolve()
        self.registry = registry

    def refusal(self, ring: str, repo: str | None = None) -> str:
        workspace = self.registry.find(repo) if self.registry is not None and repo else None
        path = Path(workspace.path) if workspace else self.root
        if ring != "R0" and (is_kernel(repo or "", path) or overlaps_kernel(path)):
            return "ProjectX is permanently R0-locked and cannot be overridden."
        if repo and workspace is None:
            return "That repository is not watched."
        if ring != "R0" and workspace and workspace.read_only:
            return f"{workspace.name} is registered read-only."
        if ring == "R1" and repo:
            if not workspace.dev_hands:
                return f"{workspace.name} has no developer-hands grant."
            if str(path).startswith(("\\\\", "//")):
                return "Developer hands require a local repository."
        if ring == "R2" and self.registry is not None:
            if not self.registry.is_mutable(path):
                return "Only the active writable workspace permits file changes."
        return ""
