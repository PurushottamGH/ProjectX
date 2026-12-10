"""Allowlisted local developer operations and sidecar drafts."""
from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from uuid import uuid4

from xaip_bridge.workspace_policy import WorkspacePolicy, overlaps_kernel, protected_path, validate_path

MAX_AST_FILES = 200
MAX_AST_SCAN = 2_000
MAX_AST_BYTES = 256 * 1024
MAX_AST_RESULTS = 30
TEST_COUNTS = re.compile(r"\b(\d+) (passed|failed|skipped|errors?)\b")
DURATION = re.compile(r"\bin (\d+(?:\.\d+)?)s\b")
TEST_FAILURE = re.compile(r"^(?:FAILED|ERROR) ([^\r\n]+?)(?: - .*|)$", re.M)
# The retained core suite (797+ fast tests) runs ~44s on this laptop; the old
# 30s default timed out live. Injectable via run_tests(timeout_s=...) so unit
# tests with fake runners stay instant.
CORE_TEST_TIMEOUT_S = 120


def parse_test_result(output: str, returncode: int) -> dict:
    lines = output.splitlines()
    summary = next((line for line in reversed(lines) if DURATION.search(line)), "")
    counts = {label: int(value) for value, label in TEST_COUNTS.findall(summary)}
    duration = DURATION.search(summary)
    return {
        "passed": counts.get("passed", 0),
        "failed": counts.get("failed", 0) + counts.get("error", 0) + counts.get("errors", 0),
        "skipped": counts.get("skipped", 0),
        "duration_s": float(duration[1]) if duration else None,
        "failing_tests": list(dict.fromkeys(TEST_FAILURE.findall(output))),
        "raw_tail": "\n".join(lines[-16:])[-4000:],
        "returncode": returncode,
        "verified": bool(duration and (returncode == 0 and counts.get("passed", 0)
                                       or returncode == 1 and counts.get("failed", 0))),
    }


def diagnose_failures(run: dict, diff: dict | None = None) -> str:
    if not run.get("verified"):
        return "Pytest produced no verified completion."
    if not run["failed"]:
        suffix = f" ({run['skipped']} skipped)" if run["skipped"] else ""
        return f"All {run['passed']} tests passed{suffix} — nothing broke."
    modified = (diff or {}).get("modified", []) + (diff or {}).get("untracked", [])
    files = [file for file in modified if not protected_path(file)]
    failing = run["failing_tests"]
    clues = []
    for test in failing[:8]:
        module = Path(test.split("::")[0]).stem.removeprefix("test_")
        matches = [path for path in files if Path(path).stem.removeprefix("test_") == module]
        clues.append(test + (" (changed: " + ", ".join(matches) + ")" if matches else ""))
    return f"{run['failed']} tests failed." + (" " + "; ".join(clues) if clues else "")


class DevHands:
    def __init__(self, registry, mind_dir, root=None):
        self.registry = registry
        self.mind_dir = Path(mind_dir).resolve()
        self.policy = WorkspacePolicy(root or (registry.active_root if registry else None)
                                      or self.mind_dir, registry)

    def _local_dir(self, relative: str) -> Path:
        directory = self.mind_dir / relative
        if (overlaps_kernel(self.mind_dir) or overlaps_kernel(directory)
                or directory.resolve() != directory or str(directory).startswith(("\\\\", "//"))):
            raise ValueError("unsafe sidecar storage path")
        if self.registry:
            for workspace in self.registry.workspaces():
                workspace_root = Path(workspace.path).resolve()
                if (directory.is_relative_to(workspace_root)
                        and directory.relative_to(workspace_root).parts[:1] != (".scratch",)):
                    raise ValueError("sidecar storage inside a repo requires .scratch")
        return directory

    def _run(self, argv, **kwargs):
        return subprocess.run(argv, **kwargs)

    def run_tests(self, repo: str, suite: str = "core", timeout_s: float = CORE_TEST_TIMEOUT_S) -> dict:
        refusal = self.policy.refusal("R1", repo)
        if refusal or suite != "core":
            return {"error": refusal or "Only the core suite is allowlisted."}
        root = Path(self.registry.find(repo).path).resolve()
        if not root.is_dir():
            return {"error": "Repository is unavailable."}
        try:
            cache = self._local_dir("pytest_cache")
            temp_root = self._local_dir("pytest_runs")
            temp_root.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix="core-", dir=temp_root) as tmp:
                env = dict(os.environ)
                for key in ("PYTEST_ADDOPTS", "PYTEST_PLUGINS", "PYTHONPATH", "PYTHONHOME"):
                    env.pop(key, None)
                env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0",
                           PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", TEMP=tmp, TMP=tmp,
                           GIT_OPTIONAL_LOCKS="0")
                argv = [sys.executable, "-B", "-m", "pytest", "-m", "not audio and not slow",
                        "-q", "-o", "addopts=", "-o", f"cache_dir={cache}",
                        "-p", "no:cacheprovider",
                        "--basetemp", str(Path(tmp) / "pytest")]
                result = self._run(argv, cwd=root, env=env, timeout=float(timeout_s), capture_output=True,
                                   text=True, encoding="utf-8", errors="replace", shell=False)
        except subprocess.TimeoutExpired:
            return {"error": f"Core suite hit its {float(timeout_s):g}-second timeout."}
        except (OSError, ValueError) as error:
            return {"error": f"Could not run core suite: {error}"}
        return parse_test_result(result.stdout + "\n" + result.stderr, result.returncode)

    def search_code_ast(self, repo: str, query: str, *, path: str = "") -> dict:
        refusal = self.policy.refusal("R0", repo)
        if refusal:
            return {"error": refusal}
        if not query or len(query) > 120 or protected_path(query) or ".." in query:
            return {"error": "Search requires a bounded, non-sensitive symbol or phrase."}
        if not re.fullmatch(r"[\w .]+", query):
            return {"error": "Search accepts literal symbol names and phrases."}
        root = Path(self.registry.find(repo).path).resolve()
        try:
            start = validate_path(root, path) if path else root
            if start.is_file():
                candidates = [start]
            elif start.is_dir():
                candidates = self._python_sources(start)
            else:
                return {"error": "Search path does not exist."}
            matches = []
            examined = 0
            pattern = re.compile(r"(?<!\w)" + re.escape(query) + r"(?!\w)", re.I)
            for candidate in candidates:
                if candidate.suffix.lower() != ".py":
                    continue
                try:
                    rel = candidate.relative_to(root).as_posix()
                    candidate = validate_path(root, rel)
                    with candidate.open("rb") as source:
                        raw = source.read(MAX_AST_BYTES + 1)
                    if len(raw) > MAX_AST_BYTES or b"\x00" in raw:
                        continue
                    tree = ast.parse(raw)
                except (OSError, SyntaxError, ValueError, RecursionError):
                    continue
                examined += 1
                for node in ast.walk(tree):
                    match = self._symbol(node)
                    if match and pattern.search(match[1]):
                        matches.append({"path": rel, "line": node.lineno, "kind": match[0],
                                        "symbol": match[1]})
                        if len(matches) == MAX_AST_RESULTS:
                            return {"matches": matches, "files": examined, "truncated": True}
            return {"matches": matches, "files": examined, "truncated": False}
        except (OSError, RuntimeError, ValueError) as error:
            return {"error": f"Search refused: {error}"}

    @staticmethod
    def _python_sources(start: Path):
        pending = [start]
        scanned = 0
        yielded = 0
        while pending and scanned < MAX_AST_SCAN and yielded < MAX_AST_FILES:
            directory = pending.pop()
            with os.scandir(directory) as entries:
                children = []
                for entry in entries:
                    if scanned >= MAX_AST_SCAN:
                        break
                    scanned += 1
                    if entry.name.startswith(".") or protected_path(entry.name):
                        continue
                    child = Path(entry.path)
                    if entry.is_symlink() or getattr(child, "is_junction", lambda: False)():
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        if child.resolve().is_relative_to(start):
                            pending.append(child)
                    elif entry.name.lower().endswith(".py") and entry.is_file(follow_symlinks=False):
                        children.append(child)
            for child in sorted(children):
                yield child
                yielded += 1
                if yielded >= MAX_AST_FILES:
                    return

    @staticmethod
    def _symbol(node):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return "function", node.name
        if isinstance(node, ast.ClassDef):
            return "class", node.name
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                return "call", node.func.id
            if isinstance(node.func, ast.Attribute):
                return "call", node.func.attr
        return None

    def stage_commit(self, repo: str, diff: dict, run: dict | None = None) -> dict:
        if diff.get("error"):
            return {"error": diff["error"]}
        files = [path for path in diff.get("modified", []) + diff.get("untracked", [])
                 if not protected_path(path)]
        if not files:
            return {"error": "No eligible changed files to draft a commit message for."}
        title = "Update " + ", ".join(Path(path).name for path in files[:3])
        if len(files) > 3:
            title += f" and {len(files) - 3} more"
        payload = {"message": title[:72].rstrip(), "files": files, "stat": diff.get("stat", "")
                   if not diff.get("sensitive_preview_suppressed") else ""}
        if run and run.get("verified"):
            payload["tests"] = {key: run[key] for key in ("passed", "failed", "skipped")}
        return self._stage(repo, "commit", payload)

    def stage_note(self, repo: str, text: str) -> dict:
        if not text.strip() or len(text) > 2000:
            return {"error": "A staged note needs 1–2000 characters."}
        return self._stage(repo, "note", {"message": text})

    def _stage(self, repo: str, kind: str, payload: dict) -> dict:
        refusal = self.policy.refusal("R1", repo)
        if refusal:
            return {"error": refusal}
        try:
            stage_dir = self._local_dir("stage")
            stage_dir.mkdir(parents=True, exist_ok=True)
            ident = f"{kind}-{uuid4().hex}.json"
            target = stage_dir / ident
            row = {"schema": "xaip-stage-v1", "repo": repo, "kind": kind, **payload}
            with tempfile.NamedTemporaryFile(dir=stage_dir, mode="w", encoding="utf-8",
                                             delete=False) as handle:
                temporary = Path(handle.name)
                json.dump(row, handle, ensure_ascii=False, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
            try:
                os.replace(temporary, target)
            finally:
                temporary.unlink(missing_ok=True)
            return {"draft": ident, **row}
        except (OSError, ValueError) as error:
            return {"error": f"Could not stage draft: {error}"}

    def list_stage(self, draft: str = "") -> dict:
        try:
            directory = self._local_dir("stage")
            if not draft:
                return {"drafts": sorted(path.name for path in directory.glob("*.json")
                                          if not path.is_symlink())[:40]}
            if not re.fullmatch(r"(?:commit|note)-[a-f0-9]{32}\.json", draft):
                raise ValueError("invalid draft name")
            path = directory / draft
            if path.is_symlink() or path.stat().st_size > 64 * 1024:
                raise ValueError("invalid draft file")
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            return {"error": f"Draft unavailable: {error}"}
