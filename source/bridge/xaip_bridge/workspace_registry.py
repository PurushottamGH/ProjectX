"""Read-only multi-repo awareness for the self-built mind.

Every watched project is inspected with a bounded, strictly RO ``git`` surface
(``--no-optional-locks`` plus ``GIT_OPTIONAL_LOCKS=0`` so ``git status`` never
refreshes an index). Only the single active ``--root`` may ever be writable;
everything else is forced read-only even if a caller asks for ``:rw``.

No network, no models, no writes to a watched repository. Snapshots are cached
for a short TTL so conversational turns stay under a few milliseconds.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from dataclasses import asdict, dataclass
from pathlib import Path

from xaip_bridge.code_inspector import (
    MAX_PREVIEW_CHARS,
    MAX_READ_BYTES,
    BINARY_SAMPLE,
    is_sensitive_path,
    looks_binary,
    safe_relative_path,
)

from xaip_bridge.workspace_policy import is_kernel, protected_path, validate_path

CREATE_NO_WINDOW = 0x08000000
SCHEMA = "xaip-native-workspaces-v1"
DEFAULT_TTL_SECONDS = 15.0
GIT_TIMEOUT_SECONDS = 2.0

TEXT_EXTENSIONS = {
    ".txt", ".md", ".py", ".json", ".jsonl", ".csv", ".log", ".ps1", ".toml", ".yaml", ".yml",
}
SKIP_DIRS = {".git", ".scratch", "__pycache__", "node_modules", ".venv", "models"}

DANGEROUS = re.compile(
    r"\b(?:delete|remove|erase|wipe|trash|nuke|purge|destroy|drop|rm|del|format|"
    r"fdisk|mkfs|kill|terminate|taskkill|run|exec|execute|powershell|pwsh|cmd|bash|shell)\b",
    re.I,
)


class ReadOnlyViolation(RuntimeError):
    """Raised when a mutation targets a workspace registered read-only."""


@dataclass
class Workspace:
    name: str
    path: str
    read_only: bool = True
    kind: str = "folder"
    added_at: float = 0.0
    dev_hands: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict) -> "Workspace":
        allowed = {key: value[key] for key in cls.__dataclass_fields__ if key in value}
        return cls(**allowed)


def _key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (value or "").lower())


def _resolve(path_text) -> Path:
    expanded = os.path.expandvars(os.path.expanduser(str(path_text).strip().strip('"')))
    return Path(expanded).resolve()


@lru_cache(maxsize=1)
def git_executable() -> str:
    """Use the native Git for Windows binary when PATH points at its shim."""
    executable = Path(shutil.which("git") or "git")
    if os.name == "nt" and executable.parent.name.casefold() == "cmd":
        native = executable.parent.parent / "mingw64" / "bin" / "git.exe"
        if native.is_file():
            return str(native)
    return str(executable)


def parse_watch_spec(spec: str) -> tuple[str, str, bool]:
    """Parse ``name=path[:ro|:rw]`` without breaking Windows drive letters."""
    raw = (spec or "").strip()
    if "=" not in raw:
        raise ValueError("watch spec must look like name=path[:ro|:rw]")
    name, rest = raw.split("=", 1)
    name = name.strip()
    rest = rest.strip()
    if not name or not rest:
        raise ValueError("watch spec needs a name and a path")
    read_only = True
    lowered = rest.lower()
    if lowered.endswith(":rw"):
        read_only = False
        rest = rest[:-3]
    elif lowered.endswith(":ro"):
        read_only = True
        rest = rest[:-3]
    rest = rest.strip().strip('"').strip("'")
    if not rest:
        raise ValueError("watch spec needs a path")
    return name, rest, read_only


class WorkspaceRegistry:
    def __init__(
        self,
        mind_dir=None,
        *,
        active_root=None,
        ttl_seconds: float = DEFAULT_TTL_SECONDS,
        clock=None,
        git_timeout: float = GIT_TIMEOUT_SECONDS,
    ):
        if mind_dir is None:
            mind_dir = Path(__file__).resolve().parents[1] / ".scratch" / "native_mind"
        self.mind_dir = Path(mind_dir)
        self.mind_dir.mkdir(parents=True, exist_ok=True)
        self.active_root = _resolve(active_root) if active_root is not None else None
        self.ttl_seconds = max(0.0, float(ttl_seconds))
        self.clock = clock or time.time
        self.git_timeout = max(0.1, float(git_timeout))
        self._workspaces: list[Workspace] = []
        self._integrity_errors: list[str] = []
        self._cache: dict[str, tuple[float, dict]] = {}
        self._git_commands = 0
        self._cache_hits = 0
        self._load()

    # -- persistence ------------------------------------------------------
    @property
    def path(self) -> Path:
        return self.mind_dir / "workspaces.json"

    def _digest(self, items: list[dict]) -> str:
        canonical = json.dumps(items, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _save(self) -> None:
        items = [workspace.to_dict() for workspace in self._workspaces]
        payload = {
            "schema": SCHEMA,
            "digest": self._digest(items),
            "updated": round(time.time(), 3),
            "items": items,
        }
        target = self.path
        temporary = target.with_suffix(target.suffix + ".tmp")
        data = json.dumps(payload, indent=1, sort_keys=True, ensure_ascii=True)
        with open(temporary, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)

    def _load(self) -> None:
        try:
            raw = self.path.read_text(encoding="utf-8")
        except OSError:
            return
        try:
            payload = json.loads(raw)
        except ValueError:
            self._integrity_errors.append("workspaces: unreadable")
            return
        items = payload.get("items") if isinstance(payload, dict) else payload
        if not isinstance(items, list):
            self._integrity_errors.append("workspaces: malformed")
            return
        expected = payload.get("digest") if isinstance(payload, dict) else None
        if expected and expected != self._digest(items):
            self._integrity_errors.append("workspaces: digest mismatch")
        for item in items:
            if not isinstance(item, dict):
                continue
            try:
                workspace = Workspace.from_dict(item)
            except (TypeError, ValueError):
                continue
            if workspace.name and workspace.path:
                self._workspaces.append(workspace)

    # -- registration -----------------------------------------------------
    def add(self, name: str, path, read_only: bool = True, *, replace: bool = True,
            dev_hands: bool = False) -> Workspace:
        clean_name = re.sub(r"\s+", " ", (name or "").strip())
        if not clean_name:
            raise ValueError("a watched project needs a name")
        if len(clean_name) > 64:
            raise ValueError("a watched project name must be 64 characters or fewer")
        resolved = _resolve(path)
        dev_hands = bool(dev_hands and not read_only and not is_kernel(clean_name, resolved))
        effective_read_only = (
            read_only or is_kernel(clean_name, resolved)
            or (resolved != self.active_root and not dev_hands)
        )
        kind = "git" if (resolved / ".git").exists() else "folder"
        existing = next(
            (item for item in self._workspaces if _key(item.name) == _key(clean_name)),
            None,
        )
        now = time.time()
        if existing is not None and replace:
            existing.name = clean_name
            existing.path = str(resolved)
            existing.read_only = effective_read_only
            existing.kind = kind
            existing.dev_hands = dev_hands
            workspace = existing
        else:
            if existing is not None:
                raise ValueError(f"already watching {existing.name}")
            workspace = Workspace(
                name=clean_name,
                path=str(resolved),
                read_only=effective_read_only,
                kind=kind,
                added_at=round(now, 3),
                dev_hands=dev_hands,
            )
            self._workspaces.append(workspace)
        self._cache.pop(str(resolved), None)
        self._save()
        return workspace

    def remove(self, name: str) -> bool:
        wanted = _key(name)
        for index, workspace in enumerate(self._workspaces):
            if _key(workspace.name) == wanted:
                self._workspaces.pop(index)
                self._cache.pop(workspace.path, None)
                self._save()
                return True
        return False

    def find(self, name: str) -> Workspace | None:
        wanted = _key(name)
        if not wanted:
            return None
        for workspace in self._workspaces:
            if _key(workspace.name) == wanted:
                return workspace
        for workspace in self._workspaces:
            if _key(Path(workspace.path).name) == wanted:
                return workspace
        return None

    def workspaces(self) -> list[Workspace]:
        return list(self._workspaces)

    # -- read-only ownership ---------------------------------------------
    def read_only_owner(self, path, base=None) -> Workspace | None:
        candidate = Path(str(path))
        if not candidate.is_absolute():
            anchor = Path(base) if base is not None else self.active_root
            if anchor is not None:
                candidate = Path(anchor) / candidate
        try:
            candidate = candidate.resolve()
        except (OSError, ValueError):
            return None
        for workspace in self._workspaces:
            if not (workspace.read_only or is_kernel(workspace.name, workspace.path)
                    or (workspace.dev_hands and Path(workspace.path) != self.active_root)):
                continue
            root = Path(workspace.path)
            try:
                if candidate == root or candidate.is_relative_to(root):
                    return workspace
            except (OSError, ValueError):
                continue
        return None

    def is_mutable(self, path, base=None) -> bool:
        candidate_path = Path(base or self.active_root or ".") / Path(path)
        if is_kernel(path=candidate_path) or self.read_only_owner(path, base=base) is not None:
            return False
        if self.active_root is None:
            return False
        candidate = Path(str(path))
        if not candidate.is_absolute():
            candidate = self.active_root / candidate
        try:
            candidate = candidate.resolve()
        except (OSError, ValueError):
            return False
        try:
            return candidate == self.active_root or candidate.is_relative_to(self.active_root)
        except (OSError, ValueError):
            return False

    def assert_mutable(self, path, base=None) -> None:
        owner = self.read_only_owner(path, base=base)
        if owner is not None:
            raise ReadOnlyViolation(
                f"'{owner.name}' is registered read-only and can never be mutated"
            )
        if not self.is_mutable(path, base=base):
            raise ReadOnlyViolation(
                "mutations are restricted to the single active writable --root"
            )

    # -- bounded R0 git ---------------------------------------------------
    def _run_git(self, cwd: Path, arguments: list[str]):
        environment = dict(os.environ)
        environment.update(
            {
                "GIT_OPTIONAL_LOCKS": "0",
                "GIT_TERMINAL_PROMPT": "0",
                "GIT_PAGER": "cat",
                "LC_ALL": "C",
            }
        )
        if arguments[0] == "diff":
            arguments = ["diff", "--no-ext-diff", "--no-textconv", *arguments[1:]]
        command = [git_executable(), "-C", str(cwd), "--no-optional-locks", "-c",
                   "core.fsmonitor=false", *arguments]
        self._git_commands += 1
        return subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=self.git_timeout,
            env=environment,
            creationflags=CREATE_NO_WINDOW if os.name == "nt" else 0,
        )

    def _read_git_pair(self, root: Path, first: list[str], second: list[str]):
        # The commands are read-only and independently bounded. Use one
        # helper thread to overlap process startup on Windows.
        with ThreadPoolExecutor(max_workers=1) as reader:
            other = reader.submit(self._run_git, root, second)
            result = self._run_git(root, first)
            return result, other.result()

    @staticmethod
    def _latest_file(root: Path, max_entries: int = 1500, max_depth: int = 4) -> str:
        best_mtime = -1.0
        best_path = ""
        seen = 0
        frontier: list[tuple[Path, int]] = [(root, 0)]
        while frontier and seen < max_entries:
            current, depth = frontier.pop(0)
            try:
                entries = list(os.scandir(current))
            except OSError:
                continue
            for entry in entries:
                seen += 1
                if seen >= max_entries:
                    break
                try:
                    if entry.is_symlink():
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        if depth < max_depth and entry.name not in SKIP_DIRS and not entry.name.startswith("."):
                            frontier.append((Path(entry.path), depth + 1))
                        continue
                    if not entry.is_file(follow_symlinks=False):
                        continue
                    info = entry.stat(follow_symlinks=False)
                except OSError:
                    continue
                if info.st_mtime > best_mtime:
                    best_mtime = info.st_mtime
                    try:
                        best_path = Path(entry.path).relative_to(root).as_posix()
                    except ValueError:
                        best_path = entry.name
        return best_path

    @staticmethod
    def _parse_status(text: str) -> tuple[list[str], list[str]]:
        modified: list[str] = []
        untracked: list[str] = []
        for line in (text or "").splitlines():
            if not line.strip():
                continue
            code = line[:2]
            path = line[3:] if len(line) > 3 else ""
            if " -> " in path:
                path = path.split(" -> ", 1)[1]
            path = path.strip().strip('"')
            if not path:
                continue
            if code.startswith("??"):
                untracked.append(path)
            else:
                modified.append(path)
        return modified, untracked

    @staticmethod
    def _parse_branch_status(text: str) -> tuple[str, str]:
        header, _, entries = text.partition("\n")
        branch = header.removeprefix("## ").split("...", 1)[0].split(" [", 1)[0]
        if branch.startswith("HEAD ("):
            branch = "HEAD"
        return branch.removeprefix("No commits yet on "), entries

    @staticmethod
    def _parse_log(text: str) -> list[dict]:
        commits: list[dict] = []
        for line in (text or "").splitlines():
            if not line.strip():
                continue
            parts = line.split("|", 2)
            if len(parts) < 3:
                continue
            commits.append({"hash": parts[0], "date": parts[1], "subject": parts[2]})
        return commits

    def _snapshot(self, workspace: Workspace) -> dict:
        root = Path(workspace.path)
        snapshot = {
            "name": workspace.name,
            "path": workspace.path,
            "kind": workspace.kind,
            "read_only": workspace.read_only,
            "available": root.is_dir(),
            "branch": "",
            "dirty_count": 0,
            "untracked_count": 0,
            "modified_sample": [],
            "recent_commits": [],
            "latest_mtime_file": "",
            "is_clean": False,
            "error": "",
            "inspected_at": round(self.clock(), 3),
            "from_cache": False,
        }
        if not snapshot["available"]:
            snapshot["error"] = "path is missing or is not a directory"
            return snapshot

        kind = "git" if (root / ".git").exists() else "folder"
        snapshot["kind"] = kind
        snapshot["latest_mtime_file"] = self._latest_file(root)
        if kind != "git":
            snapshot["is_clean"] = True
            return snapshot

        try:
            status, log = self._read_git_pair(
                root, ["status", "--porcelain", "--branch"], ["log", "-n", "5", "--format=%h|%cs|%s"]
            )
        except (OSError, subprocess.SubprocessError) as error:
            snapshot["error"] = f"git unavailable: {type(error).__name__}"
            return snapshot

        snapshot["branch"], entries = self._parse_branch_status(status.stdout)
        modified, untracked = self._parse_status(entries)
        snapshot["dirty_count"] = len(modified) + len(untracked)
        snapshot["untracked_count"] = len(untracked)
        snapshot["modified_sample"] = (modified + untracked)[:5]
        snapshot["recent_commits"] = self._parse_log(log.stdout)
        snapshot["is_clean"] = snapshot["dirty_count"] == 0
        if status.returncode != 0:
            snapshot["error"] = (status.stderr or "git status failed").strip().splitlines()[0][:180]
            snapshot["is_clean"] = False
        return snapshot

    # -- inspector --------------------------------------------------------
    def inspect_project(self, name_or_path, *, force: bool = False) -> dict:
        workspace = self.find(str(name_or_path))
        if workspace is None:
            for candidate in self._workspaces:
                if _key(Path(candidate.path).name) == _key(str(name_or_path)):
                    workspace = candidate
                    break
        if workspace is None:
            return {
                "name": str(name_or_path),
                "path": "",
                "kind": "folder",
                "read_only": True,
                "available": False,
                "branch": "",
                "dirty_count": 0,
                "untracked_count": 0,
                "modified_sample": [],
                "recent_commits": [],
                "latest_mtime_file": "",
                "is_clean": False,
                "error": "not a watched project",
                "inspected_at": round(self.clock(), 3),
                "from_cache": False,
            }

        key = workspace.path
        cached = self._cache.get(key)
        now = self.clock()
        if not force and cached is not None and (now - cached[0]) <= self.ttl_seconds:
            self._cache_hits += 1
            value = dict(cached[1])
            value["from_cache"] = True
            return value
        snapshot = self._snapshot(workspace)
        self._cache[key] = (now, snapshot)
        return dict(snapshot)

    def inspect_all(self, *, force: bool = False) -> list[dict]:
        return [self.inspect_project(item.name, force=force) for item in self._workspaces]

    # -- natural language answers ----------------------------------------
    def describe_watching(self) -> str:
        if not self._workspaces:
            return (
                "I'm not watching any projects yet. Use /watch add <name> <path> [ro] "
                "or launch with --watch name=path:ro."
            )
        parts = []
        for workspace in self._workspaces:
            access = "read-only" if workspace.read_only else "writable"
            parts.append(f"{workspace.name} ({access}, {workspace.kind}) at {workspace.path}")
        return f"I'm watching {len(parts)}: " + "; ".join(parts) + "."

    def describe_status(self, name: str | None = None, *, snapshot: dict | None = None) -> str:
        if not self._workspaces:
            return (
                "I'm not watching any projects yet, so I can't see a repo status. "
                "Use /watch add <name> <path> [ro]."
            )
        snapshots = [snapshot] if snapshot is not None else (
            [self.inspect_project(name, force=True)]
            if name
            else self.inspect_all(force=True)
        )
        if not snapshots:
            return f"I'm not watching a project called '{name}'."
        if len(snapshots) == 1 and snapshots[0].get("error") == "not a watched project":
            return f"I'm not watching a project called '{name}'."

        pieces: list[str] = []
        dirty_repos = 0
        git_available = 0
        for snapshot in snapshots:
            label = snapshot["name"] + (" (read-only)" if snapshot["read_only"] else "")
            if not snapshot["available"]:
                pieces.append(f"{label} is unavailable at {snapshot['path'] or '(unknown path)'}.")
                continue
            if snapshot["kind"] != "git":
                pieces.append(f"{label} is a plain folder with no git metadata.")
                continue
            git_available += 1
            if snapshot.get("error"):
                pieces.append(f"{label} could not be inspected: {snapshot['error']}.")
                continue
            branch = snapshot["branch"] or "detached HEAD"
            if snapshot["is_clean"]:
                commit = snapshot["recent_commits"][0] if snapshot["recent_commits"] else None
                tail = ""
                if commit:
                    tail = f"; latest {commit['hash']} on {commit['date']}"
                pieces.append(f"{label} is clean on {branch}{tail}.")
            else:
                dirty_repos += 1
                modified_count = snapshot["dirty_count"] - snapshot["untracked_count"]
                detail = (
                    f"{label} is dirty on {branch}: {snapshot['dirty_count']} uncommitted "
                    f"change{'s' if snapshot['dirty_count'] != 1 else ''} "
                    f"({modified_count} modified, {snapshot['untracked_count']} untracked)"
                )
                sample = snapshot["modified_sample"][:3]
                if sample:
                    detail += ", e.g. " + ", ".join(sample)
                pieces.append(detail + ".")
        if git_available > 1:
            if dirty_repos:
                pieces.append(
                    f"{dirty_repos} of {git_available} watched git repos have uncommitted changes."
                )
            else:
                pieces.append(f"All {git_available} watched git repos are clean.")
        return " ".join(pieces)

    def describe_commits(self, name: str, limit: int = 3) -> str:
        snapshot = self.inspect_project(name, force=True)
        if snapshot.get("error") == "not a watched project":
            return f"I'm not watching a project called '{name}'."
        if not snapshot["available"]:
            return f"{snapshot['name']} is unavailable at {snapshot['path'] or '(unknown path)'}."
        if snapshot["kind"] != "git":
            return f"{snapshot['name']} is a plain folder with no git history."
        commits = snapshot["recent_commits"][:limit]
        if not commits:
            return f"{snapshot['name']} has no readable commits on {snapshot['branch'] or 'this branch'}."
        rendered = "; ".join(
            f"{item['hash']} on {item['date']}: {item['subject']}" for item in commits
        )
        return f"{snapshot['name']} on {snapshot['branch'] or 'detached HEAD'} recently committed {rendered}."

    # -- read-only code eyes ---------------------------------------------
    def repo_diff_summary(self, name: str) -> dict:
        workspace = self.find(name)
        if workspace is None:
            return {"repo": str(name), "error": "not a watched project"}
        root = Path(workspace.path)
        if not root.is_dir():
            return {"repo": workspace.name, "error": "path is missing or unavailable"}
        if not (root / ".git").exists():
            return {"repo": workspace.name, "error": "plain folder with no git metadata"}
        try:
            status = self._run_git(root, ["status", "--porcelain", "--branch",
                                          "--untracked-files=all"])
            if status.returncode:
                return {"repo": workspace.name, "error": "git status failed"}
            branch, entries = self._parse_branch_status(status.stdout)
            modified, untracked = self._parse_status(entries)
            sensitive_present = any(protected_path(path) for path in modified + untracked)
            stat_parts, preview_parts = [], []
            if modified and not sensitive_present:
                options = ["--stat", "--patch", "--no-color", "--unified=3"]
                for result in self._read_git_pair(root, ["diff", *options], ["diff", "--cached", *options]):
                    if result.returncode:
                        return {"repo": workspace.name, "error": "git diff failed"}
                    stats, boundary, patch = result.stdout.partition("\ndiff --git ")
                    if result.stdout.startswith("diff --git "):
                        preview_parts.append(result.stdout)
                    elif boundary:
                        stat_parts.append(stats.strip())
                        preview_parts.append("diff --git " + patch)
                    elif stats.strip():
                        stat_parts.append(stats.strip())
        except (OSError, subprocess.SubprocessError) as error:
            return {"repo": workspace.name, "error": f"git unavailable: {type(error).__name__}"}
        full_preview = "\n".join(preview_parts)
        preview = full_preview[:MAX_PREVIEW_CHARS]
        if sensitive_present:
            preview = (
                "[diff preview suppressed: a sensitive file path is involved; "
                "use /read only on non-sensitive files]"
            )
        return {
            "repo": workspace.name,
            "path": workspace.path,
            "read_only": workspace.read_only,
            "branch": branch,
            "modified": modified,
            "untracked": untracked,
            "dirty_count": len(modified) + len(untracked),
            "stat": "\n".join(stat_parts),
            "preview": preview,
            "preview_chars": len(preview),
            "truncated": (not sensitive_present) and len(full_preview) > MAX_PREVIEW_CHARS,
            "sensitive_preview_suppressed": sensitive_present,
            "error": "",
        }

    def repo_recent_commits(self, name: str, limit: int = 5) -> dict:
        workspace = self.find(name)
        if workspace is None:
            return {"repo": str(name), "commits": [], "error": "not a watched project"}
        root = Path(workspace.path)
        if not root.is_dir():
            return {"repo": workspace.name, "commits": [], "error": "path is missing"}
        if not (root / ".git").exists():
            return {"repo": workspace.name, "commits": [], "error": "plain folder with no git metadata"}
        limit = max(1, min(20, int(limit)))
        try:
            result, branch = self._read_git_pair(
                root, ["log", "-n", str(limit), "--format=%h|%cs|%s"],
                ["rev-parse", "--abbrev-ref", "HEAD"],
            )
        except (OSError, subprocess.SubprocessError) as error:
            return {"repo": workspace.name, "commits": [], "error": f"git unavailable: {type(error).__name__}"}
        if result.returncode != 0:
            return {"repo": workspace.name, "commits": [], "error": "git log failed"}
        return {
            "repo": workspace.name,
            "path": workspace.path,
            "read_only": workspace.read_only,
            "branch": branch.stdout.strip() if branch.returncode == 0 else "",
            "commits": self._parse_log(result.stdout)[:limit],
            "error": "",
        }

    def read_repo_file(
        self,
        name: str,
        rel_path: str,
        start_line: int = 1,
        max_lines: int = 60,
    ) -> dict:
        workspace = self.find(name)
        base = {
            "ok": False,
            "repo": str(name),
            "path": str(rel_path),
            "bytes_read": 0,
            "lines": [],
        }
        if workspace is None:
            base["reason"] = "not a watched project"
            return base
        base["repo"] = workspace.name
        if protected_path(rel_path):
            base["reason"] = "sensitive secret-shaped file is refused by policy"
            return base
        ok, clean, reason = safe_relative_path(rel_path)
        if not ok:
            base["reason"] = reason
            return base
        root = Path(workspace.path)
        if not root.is_dir():
            base["reason"] = "path is missing or unavailable"
            return base
        candidate = root / clean
        if candidate.is_symlink():
            base["reason"] = "symlink files are not read"
            return base
        try:
            resolved = validate_path(root, clean)
            root_resolved = root.resolve()
            if not (resolved == root_resolved or resolved.is_relative_to(root_resolved)):
                base["reason"] = "path escapes the watched repository root"
                return base
            if not resolved.is_file():
                base["reason"] = "file does not exist in this repository"
                return base
            size = resolved.stat().st_size
            if size > MAX_READ_BYTES:
                base["reason"] = f"file is too large ({size} bytes)"
                return base
            with open(resolved, "rb") as handle:
                sample = handle.read(BINARY_SAMPLE)
            if looks_binary(sample):
                base["reason"] = "binary files are not read"
                return base
            raw = resolved.read_text(encoding="utf-8", errors="replace")
        except (OSError, ValueError) as error:
            base["reason"] = f"read failed: {type(error).__name__}"
            return base
        lines = raw.splitlines()
        line_count = len(lines)
        start = min(max(1, int(start_line)), max(1, line_count))
        maximum = max(1, min(200, int(max_lines)))
        end = min(line_count, start + maximum - 1)
        selected = [
            {"number": number, "text": lines[number - 1]}
            for number in range(start, end + 1)
        ]
        return {
            "ok": True,
            "repo": workspace.name,
            "path": clean,
            "branch": "",
            "start_line": start,
            "end_line": end,
            "line_count": line_count,
            "lines": selected,
            "bytes_read": len(raw.encode("utf-8")),
            "reason": "",
        }

    def search(self, query: str, limit: int = 10) -> list[dict]:
        needle = (query or "").strip()
        if len(needle) < 2:
            return []
        hits: list[dict] = []
        for workspace in self._workspaces:
            root = Path(workspace.path)
            if not root.is_dir():
                continue
            hits.extend(self._search_one(workspace, root, needle, limit - len(hits)))
            if len(hits) >= limit:
                break
        return hits[:limit]

    def _search_one(self, workspace: Workspace, root: Path, needle: str, remaining: int) -> list[dict]:
        if remaining <= 0:
            return []
        lowered = needle.lower()
        found: list[dict] = []
        scanned = 0
        for current, directories, files in os.walk(root, followlinks=False):
            try:
                relative_current = Path(current).relative_to(root)
            except ValueError:
                continue
            depth = len(relative_current.parts)
            directories[:] = sorted(
                name for name in directories if name not in SKIP_DIRS and not name.startswith(".")
            )
            if depth >= 5:
                directories[:] = []
            for filename in sorted(files):
                if scanned >= 250 or len(found) >= remaining:
                    return found
                if filename.startswith("."):
                    continue
                path = Path(current) / filename
                if path.is_symlink():
                    continue
                if path.suffix.lower() not in TEXT_EXTENSIONS:
                    continue
                try:
                    info = path.stat()
                except OSError:
                    continue
                if info.st_size == 0 or info.st_size > 256 * 1024:
                    continue
                scanned += 1
                try:
                    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
                except OSError:
                    continue
                for number, line in enumerate(lines, 1):
                    if lowered in line.lower():
                        try:
                            relative = path.relative_to(root).as_posix()
                        except ValueError:
                            continue
                        found.append(
                            {
                                "project": workspace.name,
                                "file": relative,
                                "citation": f"{workspace.name}/{relative}",
                                "line": number,
                                "text": re.sub(r"\s+", " ", line).strip()[:160],
                            }
                        )
                        if len(found) >= remaining:
                            return found
                        break
        return found

    def describe_search(self, query: str, limit: int = 6) -> str:
        hits = self.search(query, limit=limit)
        if not hits:
            return f"I didn't find '{query}' in any watched project."
        rendered = "; ".join(
            f"{item['citation']}:{item['line']} - {item['text']}" for item in hits
        )
        return (
            f"Found {len(hits)} match{'es' if len(hits) != 1 else ''} for '{query}': {rendered}."
        )

    # -- introspection ----------------------------------------------------
    def integrity(self) -> dict:
        if not self.path.exists():
            return {"workspaces": True}
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            items = payload.get("items", [])
            return {"workspaces": payload.get("digest") == self._digest(items)}
        except (OSError, ValueError):
            return {"workspaces": False}

    def stats(self) -> dict:
        return {
            "workspaces": len(self._workspaces),
            "read_only": sum(1 for item in self._workspaces if item.read_only),
            "writable": sum(1 for item in self._workspaces if not item.read_only),
            "git": sum(1 for item in self._workspaces if (Path(item.path) / ".git").exists()),
            "integrity_errors": len(self._integrity_errors),
            "git_commands": self._git_commands,
            "cache_hits": self._cache_hits,
        }


def format_repo_table(snapshots: list[dict]) -> list[str]:
    """Return a dynamically aligned ``/repos`` table with a 2-space gutter."""
    header = ["name", "access", "branch", "state", "latest"]
    rows: list[list[str]] = []
    for snapshot in snapshots:
        label = str(snapshot.get("name", ""))
        access = "read-only" if snapshot.get("read_only") else "writable"
        branch = str(snapshot.get("branch") or "-")
        latest = "-"
        if not snapshot.get("available"):
            state = "unavailable"
            latest = str(snapshot.get("error", "") or "-")
        elif snapshot.get("kind") != "git":
            state = "folder (no git)"
        elif snapshot.get("error"):
            state = "error"
            latest = str(snapshot.get("error", ""))
        elif snapshot.get("is_clean"):
            state = "clean"
            commits = snapshot.get("recent_commits") or []
            if commits:
                latest = f"{commits[0].get('hash', '')} {commits[0].get('date', '')}".strip()
        else:
            modified = int(snapshot.get("dirty_count", 0)) - int(
                snapshot.get("untracked_count", 0)
            )
            state = (
                f"dirty {snapshot.get('dirty_count', 0)} "
                f"({modified}M/{snapshot.get('untracked_count', 0)}U)"
            )
            commits = snapshot.get("recent_commits") or []
            if commits:
                latest = f"{commits[0].get('hash', '')} {commits[0].get('date', '')}".strip()
        rows.append([label, access, branch, state, latest])

    widths = []
    for index in range(4):
        longest = max([len(header[index])] + [len(row[index]) for row in rows]) if rows else len(header[index])
        widths.append(longest + 2)

    def render(cells: list[str]) -> str:
        prefix = "".join(
            cell.ljust(widths[index]) for index, cell in enumerate(cells[:4])
        )
        line = "  " + prefix + cells[4]
        return line.rstrip()

    return [render(header)] + [render(row) for row in rows]
