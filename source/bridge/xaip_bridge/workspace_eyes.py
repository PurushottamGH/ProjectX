"""Pillar 2: Opt-in Workspace Eyes & Secret Firewall for Ring 1.

Provides strictly opt-in, read-only local awareness across three channels:
  1. Foreground Editor/Terminal Resolver (window title + process -> watched repo)
  2. Structured Traceback & Diagnostic Extractor (Python, pytest, PowerShell, lint/compiler)
  3. Live Local Diff Correlator (read-only ``git status`` / ``git diff`` against watched repos)

All inputs pass through ``SecretFirewall`` BEFORE diagnostics, diff previews,
or snapshots are stored in RAM or returned to callers. Ring 0 (``ProjectX`` /
``XAIP_CORE``), sensitive files (``.brain-key``, ``.env``, private keys), path
traversals (``..``), and unwatched paths are immediately blocked with
``HARD_REFUSED: ...``.
"""

from __future__ import annotations

import math
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Iterable, Sequence

from xaip_bridge.code_inspector import (
    BINARY_SAMPLE,
    MAX_READ_BYTES,
    is_sensitive_path,
    looks_binary,
)
from xaip_bridge.workspace_policy import (
    BRIDGE_ROOT,
    KERNEL_ROOT,
    is_kernel,
    overlaps_kernel,
    protected_path,
)
from xaip_bridge.workspace_registry import (
    CREATE_NO_WINDOW,
    GIT_TIMEOUT_SECONDS,
    git_executable,
)

if TYPE_CHECKING:  # pragma: no cover - type-only import
    from xaip_bridge.workspace_registry import WorkspaceRegistry

DEFAULT_REDACTION_MARKER = "[REDACTED]"
MAX_DIFF_PREVIEW_CHARS = 600
MAX_TRACEBACK_FRAMES = 24
MAX_DIAGNOSTICS = 20

__all__ = [
    "DEFAULT_REDACTION_MARKER",
    "DiagnosticEntry",
    "DiffCorrelation",
    "ForegroundTarget",
    "SecretFirewall",
    "WorkspaceEyes",
    "WorkspaceSnapshot",
    "format_snapshot",
    "is_eyes_query",
]

# -- SecretFirewall patterns ------------------------------------------------
_PEM_BLOCK_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----[\s\S]*?"
    r"(?:-----END [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----|\Z)"
)

_PROVIDER_KEY_RE = re.compile(
    r"(?<![A-Za-z0-9_-])(?:"
    r"sk-ant-(?:api\d+-)?[A-Za-z0-9_-]{8,}|"
    r"sk-(?:proj-|svcacct-|admin-|none-|live-|test-)?[A-Za-z0-9_-]{8,}|"
    r"sk_(?:live|test)_[A-Za-z0-9]{8,}|"
    r"rk_(?:live|test)_[A-Za-z0-9]{8,}|"
    r"whsec_[A-Za-z0-9]{8,}|"
    r"AIza[0-9A-Za-z_-]{8,}|"
    r"gh[pousr]_[A-Za-z0-9_]{8,}|"
    r"github_pat_[A-Za-z0-9_]{8,}|"
    r"A[KS]IA[0-9A-Z]{8,}|"
    r"xox[baprs]-[A-Za-z0-9-]{8,}|"
    r"eyJ[A-Za-z0-9_-]{6,}\.eyJ[A-Za-z0-9_-]{6,}\.[A-Za-z0-9_-]{6,}"
    r")(?![A-Za-z0-9_-])"
)

_AUTH_HEADER_RE = re.compile(
    r"(?i)\b(Authorization)\s*:\s*"
    r"(?:(?:Bearer|Basic|Token|ApiKey|Digest)\s+)?"
    r"(?!\[REDACTED\]|<REDACTED>)\S+"
)
_CUSTOM_AUTH_HEADER_RE = re.compile(
    r"(?i)\b(X-(?:API|Auth|Secret|Access)-Key|X-Auth-Token)\s*:\s*"
    r"(?!\[REDACTED\]|<REDACTED>)\S+"
)
_BEARER_RE = re.compile(
    r"(?i)\b(Bearer)\s+(?!\[REDACTED\]|<REDACTED>)"
    r"(?!tokens?\b|headers?\b|auth\b|scheme\b|strings?\b|values?\b)"
    r"(?:[A-Za-z0-9._~+/=-]{8,}|(?=[A-Za-z0-9._~+/=-]*[0-9._~+/=-])[A-Za-z0-9._~+/=-]{6,})"
)
_BASIC_AUTH_URL_RE = re.compile(
    r"\b([a-zA-Z][a-zA-Z0-9+.-]*://)"
    r"(?!\[REDACTED\]|<REDACTED>)"
    r"([^/\s:@]*:[^/\s@]+)@"
)

_BRAIN_KEY_PATH_RE = re.compile(
    r"(?:[A-Za-z]:[\\/][^\s\"'<>|]*?\.brain-key|"
    r"(?:[^\s\"'<>|`()\[\]{}]*[\\/])?\.brain-key)"
    r"(?=$|[\s\"'<>|`),;:])",
    re.I,
)

_SECRET_KEYWORD_GROUP = (
    r"(?:aws_secret_access_key|aws_session_token|"
    r"(?:[A-Za-z0-9_-]*_)?(?:api[_ -]?key|apikey|auth[_ -]?key|authkey|"
    r"secret(?:[_ -]?key)?|client[_ -]?secret|webhook[_ -]?secret|signing[_ -]?secret|"
    r"(?:auth|access|refresh|session|bot)[_ -]?token|token|"
    r"password|passwd|pwd|credential[s]?|private[_ -]?key|\.?brain(?:[_ -]?key)?))"
)

_SECRET_ASSIGN_RE = re.compile(
    rf"(?i)(?:^|(?<=[\s,;+\-{{\(\[?&]))['\"]?"
    rf"{_SECRET_KEYWORD_GROUP}"
    rf"['\"]?\s*(?:[:=](?!=)|->)\s*"
    rf"(?!['\"]?(?:\[REDACTED\]|<REDACTED>)['\"]?)"
    rf"(?:\"[^\"\r\n]*\"|'[^'\r\n]*'|[^\s,;}}\]\r\n]+)"
)

_EXPORT_ENV_RE = re.compile(
    r"(?m)(?:^|(?<=[\s,;+\-]))export\s+[A-Za-z_][A-Za-z0-9_]*\s*=(?!=)\s*"
    r"(?!['\"]?(?:\[REDACTED\]|<REDACTED>)['\"]?)"
    r"(?:\"[^\"\r\n]*\"|'[^'\r\n]*'|[^\s\r\n]+)"
)

_ENV_LINE_RE = re.compile(
    r"(?m)(?:^|(?<=[\s,;+\-]))[A-Z][A-Z0-9_]{1,}\s*=(?!=)\s*"
    r"(?!['\"]?(?:\[REDACTED\]|<REDACTED>)['\"]?)"
    r"(?:\"[^\"\r\n]*\"|'[^'\r\n]*'|[^\s\r\n]+)"
)

_HEX_SECRET_RE = re.compile(r"\b[0-9a-fA-F]{24,}\b")

_SECRET_KEYWORD_PROXIMITY_RE = re.compile(
    rf"(?i)\b{_SECRET_KEYWORD_GROUP}\b"
)
_CANDIDATE_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_/+=-])[A-Za-z0-9_/+=-]{16,}(?![A-Za-z0-9_/+=-])")
_PASCAL_WORDS_RE = re.compile(r"^(?:[A-Z][a-z]{2,}){2,6}$")
_SAFE_CODE_EXTS = (
    ".py", ".pyw", ".ps1", ".ts", ".tsx", ".js", ".jsx", ".rs", ".go",
    ".c", ".cpp", ".h", ".hpp", ".md", ".txt", ".json", ".toml", ".yaml", ".yml",
)

# -- Path & Kernel Sandbox patterns -----------------------------------------
_DOT_ENV_NAME_RE = re.compile(
    r"(?:^|[\s\"'`\\/:|(])\.env(?:\.[A-Za-z0-9_.-]+)?(?=$|[\s\"'`\\/:|),])",
    re.I,
)
_DOT_BRAIN_KEY_NAME_RE = re.compile(
    r"(?:^|[\s\"'`\\/:|(])\.brain-key(?=$|[\s\"'`\\/:|),])",
    re.I,
)
_TRAVERSAL_RE = re.compile(r"(?:^|[\\/])\.\.(?:[\\/]|$)")
_KERNEL_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:XAIP[_ -]?CORE|Project[- ]?X(?![A-Za-z0-9]|[_-]?Bridge))(?![A-Za-z0-9_])",
    re.I,
)
_MSYS_DRIVE_RE = re.compile(r"^/([a-zA-Z])(/.*)?$")
_ABS_PATH_EXTRACT_RE = re.compile(
    r"(?:[A-Za-z]:[\\/][^\r\n\"'<>|]+|\\\\[^\r\n\"'<>|]+|/[A-Za-z]/[^\r\n\"'<>|]+)"
)

_APP_SUFFIXES = (
    "Visual Studio Code",
    "VS Code",
    "VSCodium",
    "Microsoft Visual Studio",
    "Antigravity",
    "Cursor",
    "Windsurf",
    "Notepad++",
    "Sublime Text",
    "Windows Terminal",
    "Windows PowerShell",
    "PowerShell",
    "Command Prompt",
    "PyCharm",
    "IntelliJ IDEA",
)
_GENERIC_TERMINAL_TITLES = frozenset({
    "windows powershell",
    "administrator: windows powershell",
    "powershell",
    "pwsh",
    "command prompt",
    "administrator: command prompt",
    "cmd",
    "cmd.exe",
    "windows terminal",
    "terminal",
    "git bash",
    "mingw64",
    "mingw32",
})
_EDITOR_PROCESSES = frozenset({
    "code.exe", "cursor.exe", "windsurf.exe", "vscodium.exe",
    "devenv.exe", "pycharm64.exe", "idea64.exe", "notepad++.exe",
    "sublime_text.exe", "antigravity.exe",
})
_TERMINAL_PROCESSES = frozenset({
    "windowsterminal.exe", "powershell.exe", "pwsh.exe",
    "cmd.exe", "mintty.exe", "bash.exe", "conhost.exe",
})

# -- Diagnostic Extraction patterns -----------------------------------------
_PY_FRAME_RE = re.compile(
    r'^\s*File\s+"(?P<file>[^"]+)",\s+line\s+(?P<line>\d+)'
    r'(?:,\s+in\s+(?P<symbol>[^\r\n]+))?\s*$'
)
_PY_EXC_RE = re.compile(
    r"^(?P<error>[A-Za-z_][A-Za-z0-9_.]*"
    r"(?:Error|Exception|Warning|Exit|Interrupt))"
    r"(?:\s*:\s*(?P<msg>.*))?$"
)
_PYTEST_FAILED_RE = re.compile(
    r"^(?:FAILED|ERROR)\s+(?P<file>[^\s:]+?)::(?P<symbol>[^\s-]+)"
    r"(?:\s+-\s+(?P<detail>.+))?$"
)
_PYTEST_SHORT_RE = re.compile(
    r"^(?P<file>(?:[A-Za-z]:)?[^\s:]+\.pyw?):(?P<line>\d+):\s*"
    r"(?:in\s+(?P<symbol>[A-Za-z_][A-Za-z0-9_]*)"
    r"|(?P<error>[A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception))(?:\s*:\s*(?P<msg>.*))?)?\s*$"
)
_PS_AT_RE = re.compile(
    r"^\s*At\s+(?P<file>.+?):(?P<line>\d+)\s+char:\d+\s*$"
)
_PS_CMD_MSG_RE = re.compile(r"^(?P<symbol>[^\s:][^:]{0,80}?)\s+:\s+(?P<msg>.+)$")
_PS_CATEGORY_RE = re.compile(r"CategoryInfo\s*:\s*.*,\s*(?P<error>[A-Za-z0-9_.]+Exception)\b")
_PS7_EXC_RE = re.compile(
    r"^(?P<error>[A-Za-z0-9_.]+Exception)\s*:\s*(?P<file>(?:[A-Za-z]:)?[^:\r\n]+?):(?P<line>\d+)\s*$"
)
_COMPILER_COLON_RE = re.compile(
    r"^(?P<file>(?:[A-Za-z]:)?[^:\r\n]+\.[A-Za-z0-9]{1,8}):(?P<line>\d+)(?::(?P<col>\d+))?:\s*"
    r"(?P<tag>fatal error|error|warning|note|[EWFCBRS]\d{3,4}|TS\d+)?"
    r"(?:\[(?P<code>[^\]]+)\])?:?\s*(?P<msg>.+?)\s*$"
)
_COMPILER_PAREN_RE = re.compile(
    r"^(?P<file>(?:[A-Za-z]:)?[^(\r\n]+\.[A-Za-z0-9]{1,8})\((?P<line>\d+)(?:,(?P<col>\d+))?\):\s*"
    r"(?P<tag>fatal error|error|warning)\s*(?P<code>[A-Za-z0-9_-]+)?:\s*(?P<msg>.+?)\s*$"
)
_HUNK_HEADER_RE = re.compile(
    r"^@@\s+-(?P<old_start>\d+)(?:,(?P<old_count>\d+))?\s+"
    r"\+(?P<new_start>\d+)(?:,(?P<new_count>\d+))?\s+@@"
)

# -- Deictic & /eyes query trigger -----------------------------------------
_EYES_QUERY_RE = re.compile(
    r"(?i)"
    r"(?:^|\s)/eyes\b"
    r"|\bwhat\s+(?:just\s+)?broke(?:\s+here)?\b"
    r"|\bwhy\s+did\s+(?:this|that|it)\s+(?:break|fail|crash|error)\b"
    r"|\bexplain\s+(?:this|the|that)\s+(?:error|failure|traceback|exception|stacktrace|diff)\b"
    r"|\bwhat(?:'s|\s+is)\s+(?:this|the)\s+(?:error|traceback|exception)\b"
    r"|\bcheck\s+(?:this|the)\s+(?:diff|traceback|error|changes)\b"
    r"|\bwhat\s+failed(?:\s+here)?\b"
    r"|\bwhat(?:'s|\s+is)\s+wrong\s+here\b"
    r"|\bwhat\s+changed\s+here\b"
    r"|\bcorrelate\s+(?:this\s+)?diff\b"
    r"|\blook\s+at\s+(?:this\s+)?(?:error|traceback|diff|screen)\b"
)


def _shannon_entropy(value: str) -> float:
    if not value:
        return 0.0
    counts: dict[str, int] = {}
    for ch in value:
        counts[ch] = counts.get(ch, 0) + 1
    total = float(len(value))
    return -sum((count / total) * math.log2(count / total) for count in counts.values())


def _norm_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (value or "").casefold())


def _looks_high_entropy_secret(token: str) -> bool:
    if not token or token in {"[REDACTED]", "<REDACTED>"}:
        return False
    lowered = token.casefold()
    if "\\" in token or lowered.endswith(_SAFE_CODE_EXTS):
        return False
    if "/" in token:
        # Skip unix-style code paths (e.g. xaip_bridge/token_helper), but catch
        # base64/AWS secrets containing '/' when they carry high entropy/mixed case/digits.
        if token.startswith(("/", "./", "../")) or re.match(r"^[a-z0-9_]+(?:/[a-z0-9_]+)+$", token):
            return False

    has_digit = any(ch.isdigit() for ch in token)
    has_upper = any(ch.isupper() for ch in token)
    has_lower = any(ch.islower() for ch in token)
    has_sym = any(ch in "+/=_-." for ch in token)
    entropy = _shannon_entropy(token)

    if len(token) >= 24:
        # Pure lowercase snake_case without digits is usually a code identifier.
        if not has_digit and not has_upper and "_" in token:
            return False
        # Clean PascalCase class names (e.g. WorkspaceRegistryManager) without digits.
        if not has_digit and not has_sym and _PASCAL_WORDS_RE.match(token):
            return False
        # Pure uppercase words with underscores (e.g. SOME_CONSTANT_NAME) are handled by
        # assignment rules when assigned; standalone high-entropy or digit-bearing runs are scrubbed.
        if not has_digit and not has_lower and "_" in token:
            return entropy >= 3.9 and len(token) >= 30
        return True

    # 16..23 chars near a secret keyword: require mixed classes + elevated entropy.
    if not has_digit and not any(ch in "+/=" for ch in token):
        return False
    classes = int(has_digit) + int(has_upper) + int(has_lower) + int(has_sym)
    return classes >= 2 and entropy >= 3.4


def _normalize_path_text(raw: str) -> str:
    text = (raw or "").strip().strip('"').strip("'")
    if text.lower().startswith("file:///"):
        text = text[8:]
    elif text.lower().startswith("file://"):
        text = text[7:]
    match = _MSYS_DRIVE_RE.match(text)
    if match:
        drive = match.group(1).upper()
        rest = (match.group(2) or "/").replace("/", "\\")
        text = f"{drive}:{rest}"
    return text


def _looks_like_path(text: str) -> bool:
    if not text:
        return False
    if re.match(r"^[A-Za-z]:[\\/]", text) or text.startswith(("\\\\", "/", "./", ".\\", "../", "..\\")):
        return True
    return ("/" in text or "\\" in text) and "://" not in text


def _path_segments(text: str) -> list[str]:
    return [part for part in re.split(r"[\\/]+", text) if part]


def _is_watched_dir(path: Path) -> bool:
    try:
        resolved = path.resolve()
        return resolved.is_dir() and not is_kernel(path=resolved) and not overlaps_kernel(resolved)
    except (OSError, RuntimeError, ValueError):
        return False


def _valid_watched_workspaces(registry: "WorkspaceRegistry | None") -> list[tuple[str, Path]]:
    if registry is None:
        return [("ProjectX_Bridge", BRIDGE_ROOT.resolve())] if _is_watched_dir(BRIDGE_ROOT) else []
    valid: list[tuple[str, Path]] = []
    for workspace in registry.workspaces():
        name = getattr(workspace, "name", "")
        raw_path = getattr(workspace, "path", "")
        if not name or not raw_path or is_kernel(name, raw_path) or overlaps_kernel(raw_path):
            continue
        candidate = Path(raw_path)
        if _is_watched_dir(candidate):
            valid.append((name, candidate.resolve()))
    return valid


def _find_watched_for_path(candidate_text: str, registry: "WorkspaceRegistry | None") -> tuple[str, Path, str] | None:
    normalized = _normalize_path_text(candidate_text)
    if not normalized:
        return None
    watched = _valid_watched_workspaces(registry)
    if not watched:
        return None
    path = Path(normalized)
    if path.is_absolute() or re.match(r"^[A-Za-z]:[\\/]", normalized):
        try:
            resolved = path.resolve()
        except (OSError, RuntimeError, ValueError):
            return None
        for name, root in watched:
            try:
                if resolved == root or resolved.is_relative_to(root):
                    rel = "" if resolved == root else resolved.relative_to(root).as_posix()
                    return name, root, rel
            except (OSError, ValueError):
                continue
        return None

    # Relative path or workspace name.
    key = _norm_key(normalized)
    for name, root in watched:
        if key == _norm_key(name) or key == _norm_key(root.name):
            return name, root, ""
    segments = _path_segments(normalized)
    if segments:
        first_key = _norm_key(segments[0])
        for name, root in watched:
            if first_key == _norm_key(name) or first_key == _norm_key(root.name):
                rel = "/".join(segments[1:])
                return name, root, rel
    for name, root in watched:
        try:
            resolved = (root / normalized).resolve()
            if (resolved == root or resolved.is_relative_to(root)) and resolved.exists():
                rel = "" if resolved == root else resolved.relative_to(root).as_posix()
                return name, root, rel
        except (OSError, RuntimeError, ValueError):
            continue
    return None


@dataclass(frozen=True)
class ForegroundTarget:
    """Resolved non-Ring-0 editor or terminal target parsed from a window title."""

    window_title: str
    process_name: str = ""
    app_kind: str = ""
    repo_name: str = ""
    repo_root: str = ""
    active_file: str = ""
    blocked: bool = False
    refusal_reason: str = ""


@dataclass(frozen=True)
class DiagnosticEntry:
    """Structured error/failure/lint entry extracted after SecretFirewall scrubbing."""

    file: str
    line_no: int | None
    symbol: str
    error_type: str
    summary: str
    kind: str = "diagnostic"


@dataclass(frozen=True)
class DiffCorrelation:
    """Link between a diagnostic/active file and uncommitted local git changes."""

    file: str
    status: str
    diagnostic_line: int | None = None
    hunk_start: int | None = None
    hunk_end: int | None = None
    changed_lines: tuple[int, ...] = ()
    exact_line_match: bool = False
    error_type: str = ""
    summary: str = ""
    diff_preview: str = ""


@dataclass(frozen=True)
class WorkspaceSnapshot:
    """Complete read-only, secret-scrubbed WorkspaceEyes inspection result."""

    enabled: bool = False
    blocked: bool = False
    refusal_reason: str = ""
    repo_name: str = ""
    repo_root: str = ""
    active_file: str = ""
    diagnostics: tuple[DiagnosticEntry, ...] = ()
    correlations: tuple[DiffCorrelation, ...] = ()
    redactions: int = 0
    summary: str = ""
    voice_summary: str = ""


class SecretFirewall:
    """Compiled multi-pattern secret scrubber and Ring 0 / path sandbox."""

    def __init__(self, marker: str = DEFAULT_REDACTION_MARKER) -> None:
        self.marker = marker or DEFAULT_REDACTION_MARKER

    def scrub(self, text: str | None) -> tuple[str, int]:
        """Strip secrets BEFORE context enters RAM/logs/memory; return ``(text, count)``."""
        if not text:
            return "", 0
        cleaned = str(text)
        total = 0

        def _apply(pattern: re.Pattern[str], repl) -> None:
            nonlocal cleaned, total
            cleaned, n = pattern.subn(repl, cleaned)
            total += n

        # 1. Multi-line PEM private keys first so inner base64 isn't fragmented.
        _apply(_PEM_BLOCK_RE, self.marker)

        # 2. HTTP Auth headers, Bearer tokens, and basic-auth URLs.
        _apply(_AUTH_HEADER_RE, lambda m: f"{m.group(1)}: {self.marker}")
        _apply(_CUSTOM_AUTH_HEADER_RE, lambda m: f"{m.group(1)}: {self.marker}")
        _apply(_BEARER_RE, lambda m: f"{m.group(1)} {self.marker}")
        _apply(_BASIC_AUTH_URL_RE, lambda m: f"{m.group(1)}{self.marker}@")

        # 3. brain_key / secret keyword assignments first, then .brain-key paths/filenames.
        _apply(_SECRET_ASSIGN_RE, self.marker)
        _apply(_BRAIN_KEY_PATH_RE, self.marker)

        # 4. .env assignments (export KEY=VALUE and KEY=VALUE).
        _apply(_EXPORT_ENV_RE, self.marker)
        _apply(_ENV_LINE_RE, self.marker)

        # 5. Provider API keys (OpenAI, Anthropic, Google, GitHub, AWS, Stripe, Slack, JWT).
        _apply(_PROVIDER_KEY_RE, self.marker)

        # 6. >= 24-char hex runs.
        _apply(_HEX_SECRET_RE, self.marker)

        # 7. High-entropy / >= 24-char alphanumeric tokens near secret keywords.
        cleaned, extra = self._scrub_keyword_proximity(cleaned)
        total += extra
        return cleaned, total

    def _scrub_keyword_proximity(self, text: str) -> tuple[str, int]:
        if not text:
            return text, 0
        lines = text.splitlines(keepends=True)
        out_lines: list[str] = []
        count = 0
        for line in lines:
            if not _SECRET_KEYWORD_PROXIMITY_RE.search(line):
                out_lines.append(line)
                continue
            kw_spans = [m.span() for m in _SECRET_KEYWORD_PROXIMITY_RE.finditer(line)]

            def _replace(match: re.Match[str]) -> str:
                nonlocal count
                tok = match.group(0)
                start, end = match.span()
                if any(start >= ks and end <= ke for ks, ke in kw_spans):
                    return tok
                near = any(
                    (0 <= start - ke <= 72) or (0 <= ks - end <= 48)
                    for ks, ke in kw_spans
                )
                if near and _looks_high_entropy_secret(tok):
                    count += 1
                    return self.marker
                return tok

            out_lines.append(_CANDIDATE_TOKEN_RE.sub(_replace, line))
        return "".join(out_lines), count

    def redact(self, text: str | None) -> str:
        """Return secret-scrubbed string."""
        return self.scrub(text)[0]

    def is_blocked_path(
        self,
        path_or_title: str,
        registry: "WorkspaceRegistry | None" = None,
    ) -> tuple[bool, str]:
        """Refuse Ring 0, sensitive files, path escapes, or unwatched paths."""
        raw = str(path_or_title or "").strip()
        if not raw:
            return True, "HARD_REFUSED: empty path or target"
        if "\x00" in raw:
            return True, "HARD_REFUSED: null byte in path is blocked"
        if "%2e%2e" in raw.casefold() or _TRAVERSAL_RE.search(raw) or ".." in _path_segments(raw):
            return True, "HARD_REFUSED: path traversal ('..') is blocked"

        if _DOT_BRAIN_KEY_NAME_RE.search(raw):
            return True, "HARD_REFUSED: '.brain-key' is permanently protected"
        if _DOT_ENV_NAME_RE.search(raw):
            return True, "HARD_REFUSED: '.env' is permanently protected"

        # Check explicit Ring 0 tokens/paths before anything else.
        if _KERNEL_TOKEN_RE.search(raw):
            return True, "HARD_REFUSED: Ring 0 ProjectX/XAIP_CORE is permanently locked"

        # Inspect any embedded filesystem paths inside titles or command strings.
        title_chunks = [c.strip() for c in re.split(r"\s+(?:-|—|–|\|)\s+", raw) if c.strip()]
        has_title_sep = len(title_chunks) > 1
        candidate_paths: list[str] = []
        for chunk in title_chunks:
            for match in _ABS_PATH_EXTRACT_RE.finditer(chunk):
                norm_extracted = _normalize_path_text(match.group(0))
                if norm_extracted and norm_extracted not in candidate_paths:
                    candidate_paths.append(norm_extracted)
        if not candidate_paths:
            norm_raw = _normalize_path_text(raw)
            if not has_title_sep and _looks_like_path(norm_raw):
                candidate_paths.append(norm_raw)

        for candidate in candidate_paths:
            if _TRAVERSAL_RE.search(candidate) or ".." in _path_segments(candidate):
                return True, "HARD_REFUSED: path traversal ('..') is blocked"
            if is_kernel(path=candidate) or overlaps_kernel(candidate):
                return True, "HARD_REFUSED: Ring 0 ProjectX is permanently locked"
            for seg in _path_segments(candidate):
                if is_kernel(seg):
                    return True, "HARD_REFUSED: Ring 0 ProjectX/XAIP_CORE is permanently locked"

        # If this is a path directly, verify sensitivity + watched workspace membership.
        if candidate_paths:
            for candidate in candidate_paths:
                matched = _find_watched_for_path(candidate, registry)
                if matched is None:
                    return True, "HARD_REFUSED: path is outside watched repositories"
                _, root, rel_path = matched
                if rel_path and protected_path(rel_path):
                    return True, f"HARD_REFUSED: sensitive or protected path '{rel_path}' is blocked"
            return False, ""

        # Check title / relative path tokens for sensitive filenames or Ring 0 names.
        for token in re.split(r"\s+(?:-|—|–|\|)\s+", raw):
            cleaned_tok = token.strip().lstrip("●•* ").strip()
            if not cleaned_tok:
                continue
            if is_kernel(cleaned_tok):
                return True, "HARD_REFUSED: Ring 0 ProjectX/XAIP_CORE is permanently locked"
            if _is_sensitive_segment(cleaned_tok):
                return True, f"HARD_REFUSED: sensitive file '{cleaned_tok}' is protected"

        if _is_sensitive_segment(raw) or protected_path(raw):
            return True, "HARD_REFUSED: sensitive or protected path is blocked"

        # Try matching bare repo name, relative path, or window title against watched repos.
        if _find_watched_for_path(raw, registry) is not None:
            return False, ""

        target = _resolve_title_against_watched(raw, "", registry)
        if target is not None and not target.blocked:
            return False, ""

        return True, "HARD_REFUSED: repository or path is not watched"


def _is_sensitive_segment(segment: str) -> bool:
    cleaned = (segment or "").strip().strip('"').strip("'")
    if not cleaned:
        return False
    parts = [p for p in re.split(r"[\\/]+", cleaned) if p]
    for part in parts:
        bare = part.rstrip(" .").split(":")[0]
        if bare.casefold() in {".git", ".scratch", "__pycache__"} or is_sensitive_path(bare):
            return True
    return False


def _detect_app_kind(title: str, process_name: str) -> tuple[str, str]:
    proc = Path(process_name).name.casefold() if process_name else ""
    lowered = title.casefold()
    if proc in _EDITOR_PROCESSES or any(
        app.casefold() in lowered
        for app in (
            "Visual Studio Code",
            "VS Code",
            "VSCodium",
            "Microsoft Visual Studio",
            "Cursor",
            "Windsurf",
            "Antigravity",
            "PyCharm",
            "IntelliJ IDEA",
            "Notepad++",
            "Sublime Text",
        )
    ):
        return "editor", proc
    if proc in _TERMINAL_PROCESSES or any(
        app.casefold() in lowered
        for app in ("Windows Terminal", "Windows PowerShell", "PowerShell", "Command Prompt", "MINGW")
    ):
        return "terminal", proc
    return "unknown", proc


def _strip_app_suffix(parts: list[str]) -> list[str]:
    if not parts:
        return parts
    last = parts[-1].strip()
    for app in _APP_SUFFIXES:
        if last.casefold() == app.casefold():
            return parts[:-1]
    return parts


def _looks_like_file_label(label: str) -> bool:
    cleaned = label.strip().lstrip("●•* ").strip()
    if not cleaned or cleaned.casefold() in {"welcome", "settings", "extensions", "terminal"}:
        return False
    if "/" in cleaned or "\\" in cleaned:
        return True
    return bool(re.search(r"\.[A-Za-z0-9]{1,8}$", cleaned))


def _clean_file_label(label: str) -> str:
    cleaned = label.strip().lstrip("●•* ").strip()
    for tag in (" (Working Tree)", " (Index)", " (Read-only)", " (Workspace)"):
        if cleaned.endswith(tag):
            cleaned = cleaned[: -len(tag)].strip()
    if cleaned.startswith("diff "):
        cleaned = cleaned[5:].strip()
    return cleaned


def _resolve_title_against_watched(
    window_title: str,
    process_name: str,
    registry: "WorkspaceRegistry | None",
) -> ForegroundTarget | None:
    raw = (window_title or "").strip()
    if not raw:
        return None

    app_kind, proc = _detect_app_kind(raw, process_name)

    # Generic terminal title with no path or repo info is not a blockable repo attempt.
    if raw.casefold() in _GENERIC_TERMINAL_TITLES:
        return None

    # 1. Embedded explicit paths in title (e.g. MINGW64:/c/..., Notepad++, PowerShell).
    resolved_matches: list[tuple[str, Path, str]] = []
    for chunk in re.split(r"\s+(?:-|—|–|\|)\s+", raw):
        for match in _ABS_PATH_EXTRACT_RE.finditer(chunk.strip()):
            matched = _find_watched_for_path(match.group(0), registry)
            if matched is None:
                return ForegroundTarget(
                    window_title=raw,
                    process_name=process_name,
                    app_kind=app_kind,
                    blocked=True,
                    refusal_reason="HARD_REFUSED: foreground path is outside watched repositories",
                )
            resolved_matches.append(matched)
    if resolved_matches:
        name, root, rel = resolved_matches[0]
        active = rel if rel and _looks_like_file_label(rel) else ""
        return ForegroundTarget(
            window_title=raw,
            process_name=process_name,
            app_kind=app_kind,
            repo_name=name,
            repo_root=str(root),
            active_file=active,
        )

    # 2. Split editor/terminal title segments ("file - repo - Visual Studio Code", "repo - file").
    parts = [p.strip() for p in re.split(r"\s+(?:-|—|–|\|)\s+", raw) if p.strip()]
    parts = _strip_app_suffix(parts)
    if parts and parts[0].casefold() in _GENERIC_TERMINAL_TITLES:
        parts = parts[1:]
    if not parts:
        return None

    # Strip trailing "[C:\...]" bracket path if JetBrains included one.
    cleaned_parts: list[str] = []
    for part in parts:
        part_clean = re.sub(r"\s*\[[^\]]+\]\s*$", "", part).strip()
        part_clean = re.sub(r"\s*\(Workspace\)\s*$", "", part_clean, flags=re.I).strip()
        if part_clean:
            cleaned_parts.append(part_clean)

    for idx in range(len(cleaned_parts) - 1, -1, -1):
        candidate = cleaned_parts[idx]
        matched = _find_watched_for_path(candidate, registry)
        if matched is not None:
            name, root, rel = matched
            active = rel
            if not active:
                # VS Code puts active file before repo; JetBrains puts file after repo.
                neighbors = cleaned_parts[:idx] + cleaned_parts[idx + 1 :]
                for item in neighbors:
                    cand_file = _clean_file_label(item)
                    if _looks_like_file_label(cand_file):
                        active = cand_file
                        break
            if active and (_is_sensitive_segment(active) or _TRAVERSAL_RE.search(active)):
                return ForegroundTarget(
                    window_title=raw,
                    process_name=process_name,
                    app_kind=app_kind,
                    blocked=True,
                    refusal_reason=f"HARD_REFUSED: sensitive file '{active}' is protected",
                )
            return ForegroundTarget(
                window_title=raw,
                process_name=process_name,
                app_kind=app_kind,
                repo_name=name,
                repo_root=str(root),
                active_file=active,
            )

    # Also handle "file (Repo) - Sublime Text".
    paren_match = re.match(r"^(?P<file>[^()]+?)\s*\((?P<repo>[^()]+)\)$", cleaned_parts[0])
    if paren_match:
        matched = _find_watched_for_path(paren_match.group("repo"), registry)
        if matched is not None:
            name, root, _ = matched
            cand_file = _clean_file_label(paren_match.group("file"))
            if _is_sensitive_segment(cand_file):
                return ForegroundTarget(
                    window_title=raw,
                    process_name=process_name,
                    app_kind=app_kind,
                    blocked=True,
                    refusal_reason=f"HARD_REFUSED: sensitive file '{cand_file}' is protected",
                )
            return ForegroundTarget(
                window_title=raw,
                process_name=process_name,
                app_kind=app_kind,
                repo_name=name,
                repo_root=str(root),
                active_file=cand_file if _looks_like_file_label(cand_file) else "",
            )

    return None


def is_eyes_query(text: str | None) -> bool:
    """Return True for explicit ``/eyes`` or deictic error/diff inspection utterances."""
    if not text:
        return False
    return bool(_EYES_QUERY_RE.search(str(text)))


def format_snapshot(snapshot: WorkspaceSnapshot) -> str:
    """Format a ``WorkspaceSnapshot`` into a readable HUD/CLI summary."""
    if not snapshot.enabled:
        return snapshot.summary or "Workspace eyes are off (opt-in required)."
    if snapshot.blocked:
        return snapshot.refusal_reason or snapshot.summary or "HARD_REFUSED: workspace access blocked."
    lines: list[str] = []
    if snapshot.repo_name:
        header = f"Eyes [{snapshot.repo_name}]"
        if snapshot.active_file:
            header += f" ({snapshot.active_file})"
        lines.append(header)
    if snapshot.summary:
        lines.append(snapshot.summary)
    if snapshot.diagnostics:
        lines.append("Diagnostics:")
        for diag in snapshot.diagnostics[:5]:
            loc = f"{diag.file}:{diag.line_no}" if diag.line_no else diag.file
            sym = f" in {diag.symbol}" if diag.symbol else ""
            lines.append(f"  - {loc}{sym}: {diag.summary or diag.error_type}")
    if snapshot.correlations:
        lines.append("Diff Correlations:")
        for corr in snapshot.correlations[:5]:
            lines.append(f"  - {corr.summary}")
            if corr.diff_preview:
                lines.append(corr.diff_preview)
    if snapshot.redactions:
        lines.append(f"[SecretFirewall scrubbed {snapshot.redactions} secret(s)]")
    return "\n".join(lines) if lines else "Workspace eyes inspected nothing actionable."


class WorkspaceEyes:
    """Strictly opt-in, three-channel workspace inspector guarded by SecretFirewall."""

    def __init__(
        self,
        *,
        firewall: SecretFirewall | None = None,
        enabled: bool = False,
        git_timeout: float = GIT_TIMEOUT_SECONDS,
        foreground_fn: Callable[[], tuple[str, str]] | None = None,
        clipboard_fn: Callable[[], str | None] | None = None,
    ) -> None:
        self.firewall = firewall or SecretFirewall()
        self.enabled: bool = bool(enabled)
        self.git_timeout = max(0.2, float(git_timeout))
        self._foreground_fn = foreground_fn
        self._clipboard_fn = clipboard_fn

    def toggle(self) -> bool:
        """Flip opt-in WorkspaceEyes state and return the new boolean."""
        self.enabled = not self.enabled
        return self.enabled

    def set_enabled(self, enabled: bool) -> bool:
        """Explicitly enable or disable WorkspaceEyes."""
        self.enabled = bool(enabled)
        return self.enabled

    @staticmethod
    def is_eyes_query(text: str | None) -> bool:
        return is_eyes_query(text)

    @staticmethod
    def format_snapshot(snapshot: WorkspaceSnapshot) -> str:
        return format_snapshot(snapshot)

    # -- Channel 1: Foreground Editor/Terminal Resolver --------------------
    def resolve_foreground(
        self,
        window_title: str,
        process_name: str = "",
        registry: "WorkspaceRegistry | None" = None,
    ) -> ForegroundTarget | None:
        """Parse an editor/terminal title safely; block Ring 0 and unwatched repos."""
        raw_title = (window_title or "").strip()
        if not raw_title:
            return None

        # Generic bare terminal titles (e.g. "Windows PowerShell") are neutral, not blocked.
        if raw_title.casefold() in _GENERIC_TERMINAL_TITLES:
            return None

        # Check Ring 0 / sensitive / traversal / watched sandbox BEFORE storing anything.
        blocked, reason = self.firewall.is_blocked_path(raw_title, registry=registry)
        clean_title = self.firewall.redact(raw_title)
        if blocked:
            return ForegroundTarget(
                window_title=clean_title,
                process_name=process_name,
                app_kind=_detect_app_kind(raw_title, process_name)[0],
                blocked=True,
                refusal_reason=reason,
            )

        target = _resolve_title_against_watched(raw_title, process_name, registry)
        if target is None:
            return ForegroundTarget(
                window_title=clean_title,
                process_name=process_name,
                app_kind=_detect_app_kind(raw_title, process_name)[0],
                blocked=True,
                refusal_reason="HARD_REFUSED: foreground workspace is not watched",
            )
        if target.blocked:
            return ForegroundTarget(
                window_title=clean_title,
                process_name=process_name,
                app_kind=target.app_kind,
                blocked=True,
                refusal_reason=target.refusal_reason,
            )
        return ForegroundTarget(
            window_title=clean_title,
            process_name=process_name,
            app_kind=target.app_kind,
            repo_name=target.repo_name,
            repo_root=target.repo_root,
            active_file=self.firewall.redact(target.active_file),
            blocked=False,
            refusal_reason="",
        )

    # -- Channel 2: Structured Traceback & Diagnostic Extractor ------------
    def extract_diagnostics(self, text: str | None) -> tuple[DiagnosticEntry, ...]:
        """Run SecretFirewall FIRST, then extract structured traceback/lint diagnostics."""
        if not text:
            return ()
        cleaned, _ = self.firewall.scrub(text)
        lines = cleaned.splitlines()
        entries: list[DiagnosticEntry] = []
        seen: set[tuple[str, int | None, str, str, str]] = set()

        def _push(entry: DiagnosticEntry) -> None:
            if len(entries) >= MAX_DIAGNOSTICS:
                return
            key = (entry.file, entry.line_no, entry.symbol, entry.error_type, entry.summary)
            if key not in seen:
                seen.add(key)
                entries.append(entry)

        # Pass 1: Python tracebacks (collect frame list + trailing exception).
        pending_frames: list[tuple[str, int, str]] = []
        i = 0
        while i < len(lines):
            line = lines[i]
            stripped = line.strip()

            frame_m = _PY_FRAME_RE.match(line)
            if frame_m:
                if len(pending_frames) < MAX_TRACEBACK_FRAMES:
                    pending_frames.append((
                        frame_m.group("file").strip(),
                        int(frame_m.group("line")),
                        (frame_m.group("symbol") or "").strip(),
                    ))
                i += 1
                continue

            if pending_frames:
                exc_cand = stripped[2:].strip() if line.startswith("E   ") else stripped
                exc_m = _PY_EXC_RE.match(exc_cand) if (not line.startswith("    ") or line.startswith("E   ")) else None
                if exc_m:
                    err_type = exc_m.group("error").strip()
                    msg = (exc_m.group("msg") or "").strip()
                    summary = f"{err_type}: {msg}" if msg else err_type
                    for fpath, fline, fsym in pending_frames:
                        _push(DiagnosticEntry(
                            file=fpath,
                            line_no=fline,
                            symbol=fsym,
                            error_type=err_type,
                            summary=summary,
                            kind="python_traceback",
                        ))
                    pending_frames.clear()
                    i += 1
                    continue
                if not stripped or stripped.startswith("Traceback "):
                    # Unterminated traceback block; still keep captured frames.
                    for fpath, fline, fsym in pending_frames:
                        _push(DiagnosticEntry(
                            file=fpath,
                            line_no=fline,
                            symbol=fsym,
                            error_type="Traceback",
                            summary=f"{fpath}:{fline}" + (f" in {fsym}" if fsym else ""),
                            kind="python_traceback",
                        ))
                    pending_frames.clear()
                    i += 1
                    continue

            # Pass 2: Pytest FAILED / ERROR summary lines.
            pt_m = _PYTEST_FAILED_RE.match(stripped)
            if pt_m:
                fpath = pt_m.group("file").strip()
                sym = pt_m.group("symbol").strip()
                detail = (pt_m.group("detail") or "").strip()
                err_type = "PytestFailure"
                if detail:
                    err_part = detail.split(":", 1)[0].strip()
                    if re.match(r"^[A-Za-z_][A-Za-z0-9_.]*$", err_part):
                        err_type = err_part
                _push(DiagnosticEntry(
                    file=fpath,
                    line_no=None,
                    symbol=sym,
                    error_type=err_type,
                    summary=detail or f"FAILED {fpath}::{sym}",
                    kind="pytest_failure",
                ))
                i += 1
                continue

            # Pass 3: PowerShell 5.1 ("At file:line char:col") and PS 7 ("Exception: file:line").
            ps7_m = _PS7_EXC_RE.match(stripped)
            if ps7_m:
                err_type = ps7_m.group("error").strip()
                fpath = ps7_m.group("file").strip()
                lno = int(ps7_m.group("line"))
                msg = ""
                for k in range(i + 1, min(i + 6, len(lines))):
                    cand = lines[k].strip()
                    if cand.startswith("|") and len(cand) > 1:
                        body = cand.lstrip("|").strip()
                        if body and set(body) != {"~"}:
                            msg = body
                _push(DiagnosticEntry(
                    file=fpath,
                    line_no=lno,
                    symbol="",
                    error_type=err_type,
                    summary=msg or f"{err_type} at {fpath}:{lno}",
                    kind="powershell_error",
                ))
                i += 1
                continue

            ps_at_m = _PS_AT_RE.match(line)
            if ps_at_m:
                fpath = ps_at_m.group("file").strip()
                lno = int(ps_at_m.group("line"))
                sym = ""
                summary = f"PowerShell error at {fpath}:{lno}"
                err_type = "PowerShellException"
                if i > 0:
                    prev = lines[i - 1].strip()
                    cmd_m = _PS_CMD_MSG_RE.match(prev)
                    if cmd_m:
                        sym = cmd_m.group("symbol").strip()
                        summary = cmd_m.group("msg").strip()
                    elif prev:
                        summary = prev
                for k in range(i + 1, min(i + 8, len(lines))):
                    cat_m = _PS_CATEGORY_RE.search(lines[k])
                    if cat_m:
                        err_type = cat_m.group("error").strip()
                        break
                _push(DiagnosticEntry(
                    file=fpath,
                    line_no=lno,
                    symbol=sym,
                    error_type=err_type,
                    summary=summary,
                    kind="powershell_error",
                ))
                i += 1
                continue

            # Pass 4: Pytest short "file.py:line: Error" lines.
            short_m = _PYTEST_SHORT_RE.match(stripped)
            if short_m and not stripped.startswith(("http://", "https://")):
                fpath = short_m.group("file").strip()
                lno = int(short_m.group("line"))
                sym = (short_m.group("symbol") or "").strip()
                err_type = (short_m.group("error") or ("PytestFrame" if sym else "PythonError")).strip()
                msg = (short_m.group("msg") or "").strip()
                summary = f"{err_type}: {msg}" if msg else (f"in {sym}" if sym else stripped)
                _push(DiagnosticEntry(
                    file=fpath,
                    line_no=lno,
                    symbol=sym,
                    error_type=err_type,
                    summary=summary,
                    kind="pytest_failure" if sym else "python_traceback",
                ))
                i += 1
                continue

            # Pass 5: Compiler / linter lines ("file:line[:col]: code msg" or "file(line,col): error").
            comp_m = _COMPILER_COLON_RE.match(stripped)
            if comp_m and not stripped.startswith(("http://", "https://")):
                tag = (comp_m.group("tag") or "").strip()
                code = (comp_m.group("code") or "").strip()
                msg = comp_m.group("msg").strip()
                if tag or code:
                    err_type = code or tag or "Diagnostic"
                    _push(DiagnosticEntry(
                        file=comp_m.group("file").strip(),
                        line_no=int(comp_m.group("line")),
                        symbol="",
                        error_type=err_type,
                        summary=msg,
                        kind="compiler_lint",
                    ))
                    i += 1
                    continue

            paren_m = _COMPILER_PAREN_RE.match(stripped)
            if paren_m:
                tag = paren_m.group("tag").strip()
                code = (paren_m.group("code") or "").strip()
                msg = paren_m.group("msg").strip()
                _push(DiagnosticEntry(
                    file=paren_m.group("file").strip(),
                    line_no=int(paren_m.group("line")),
                    symbol="",
                    error_type=code or tag,
                    summary=msg,
                    kind="compiler_lint",
                ))
                i += 1
                continue

            i += 1

        if pending_frames:
            for fpath, fline, fsym in pending_frames:
                _push(DiagnosticEntry(
                    file=fpath,
                    line_no=fline,
                    symbol=fsym,
                    error_type="Traceback",
                    summary=f"{fpath}:{fline}" + (f" in {fsym}" if fsym else ""),
                    kind="python_traceback",
                ))

        return tuple(entries)

    # -- Channel 3: Live Local Diff Correlator -----------------------------
    def _run_git(self, root: Path, arguments: list[str]) -> subprocess.CompletedProcess[str]:
        environment = dict(os.environ)
        environment.update({
            "GIT_OPTIONAL_LOCKS": "0",
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_PAGER": "cat",
            "LC_ALL": "C",
        })
        if arguments and arguments[0] == "diff":
            arguments = ["diff", "--no-ext-diff", "--no-textconv", *arguments[1:]]
        command = [
            git_executable(),
            "-C",
            str(root),
            "--no-optional-locks",
            "-c",
            "core.fsmonitor=false",
            *arguments,
        ]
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

    @staticmethod
    def _parse_status_paths(stdout: str) -> dict[str, str]:
        statuses: dict[str, str] = {}
        for line in (stdout or "").splitlines():
            if len(line) < 4:
                continue
            code = line[:2]
            path = line[3:].strip()
            if " -> " in path:
                path = path.split(" -> ", 1)[1]
            path = path.strip('"').replace("\\", "/")
            if not path or protected_path(path):
                continue
            if code == "??":
                statuses[path] = "untracked"
            elif code[0] != " " and code[1] != " ":
                statuses[path] = "modified+staged"
            elif code[0] != " ":
                statuses[path] = "staged"
            else:
                statuses[path] = "modified"
        return statuses

    @staticmethod
    def _parse_diff_hunks(patch_text: str) -> dict[str, list[dict]]:
        by_file: dict[str, list[dict]] = {}
        current_file = ""
        current_hunk: dict | None = None
        cur_line = 0

        def _flush_hunk() -> None:
            nonlocal current_hunk
            if current_file and current_hunk is not None:
                by_file.setdefault(current_file, []).append(current_hunk)
            current_hunk = None

        for line in (patch_text or "").splitlines():
            if line.startswith("diff --git "):
                _flush_hunk()
                current_file = ""
                continue
            if line.startswith("+++ "):
                target = line[4:].strip().strip('"')
                if target == "/dev/null":
                    current_file = ""
                elif target.startswith("b/"):
                    current_file = target[2:].replace("\\", "/")
                else:
                    current_file = target.replace("\\", "/")
                if current_file and protected_path(current_file):
                    current_file = ""
                continue
            if not current_file:
                continue
            hunk_m = _HUNK_HEADER_RE.match(line)
            if hunk_m:
                _flush_hunk()
                start = int(hunk_m.group("new_start"))
                count = int(hunk_m.group("new_count")) if hunk_m.group("new_count") is not None else 1
                end = start + max(0, count - 1)
                cur_line = start
                current_hunk = {
                    "start": start,
                    "end": max(start, end),
                    "changed_lines": [],
                    "lines": [line],
                }
                continue
            if current_hunk is not None:
                current_hunk["lines"].append(line)
                if line.startswith("+") and not line.startswith("+++"):
                    current_hunk["changed_lines"].append(cur_line)
                    cur_line += 1
                elif line.startswith("-") and not line.startswith("---"):
                    current_hunk["changed_lines"].append(cur_line)
                elif line.startswith(" "):
                    cur_line += 1
        _flush_hunk()
        return by_file

    @staticmethod
    def _match_repo_file(candidate: str, repo_root: Path, known_files: Iterable[str]) -> str:
        raw = _normalize_path_text(candidate)
        if not raw or protected_path(raw):
            return ""
        known = list(known_files)
        cand_path = Path(raw)
        if cand_path.is_absolute() or re.match(r"^[A-Za-z]:[\\/]", raw):
            try:
                resolved = cand_path.resolve()
                root_resolved = repo_root.resolve()
                if resolved.is_relative_to(root_resolved):
                    raw = resolved.relative_to(root_resolved).as_posix()
            except (OSError, RuntimeError, ValueError):
                pass
        norm = raw.replace("\\", "/").lstrip("./")
        norm_cf = norm.casefold()
        for rel in known:
            if rel.casefold() == norm_cf:
                return rel
        for rel in known:
            if norm_cf.endswith("/" + rel.casefold()) or rel.casefold().endswith("/" + norm_cf):
                return rel
        base_cf = Path(norm).name.casefold()
        matches = [rel for rel in known if Path(rel).name.casefold() == base_cf]
        if len(matches) == 1:
            return matches[0]
        return matches[0] if matches else ""

    def _safe_untracked_preview(self, repo_root: Path, rel_path: str, line_no: int | None) -> tuple[str, int]:
        if protected_path(rel_path):
            return "", 0
        try:
            resolved = (repo_root / rel_path).resolve()
            root_resolved = repo_root.resolve()
            if not resolved.is_relative_to(root_resolved) or resolved.is_symlink() or not resolved.is_file():
                return "", 0
            if resolved.stat().st_size > MAX_READ_BYTES:
                return "", 0
            with open(resolved, "rb") as handle:
                if looks_binary(handle.read(BINARY_SAMPLE)):
                    return "", 0
            lines = resolved.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return "", 0
        if not lines:
            return "", 0
        center = (line_no - 1) if (line_no and 1 <= line_no <= len(lines)) else 0
        start = max(0, center - 2)
        end = min(len(lines), start + 6)
        snippet = "\n".join(f"+{idx + 1}: {lines[idx]}" for idx in range(start, end))
        cleaned, redactions = self.firewall.scrub(snippet[:MAX_DIFF_PREVIEW_CHARS])
        return cleaned, redactions

    def _correlate_with_count(
        self,
        repo_root: str | Path,
        diagnostics: Sequence[DiagnosticEntry],
        active_file: str = "",
    ) -> tuple[tuple[DiffCorrelation, ...], int]:
        if not repo_root:
            return (), 0
        raw_root = str(repo_root)
        if _TRAVERSAL_RE.search(raw_root) or ".." in _path_segments(raw_root):
            return (), 0
        root = Path(raw_root)
        try:
            resolved_root = root.resolve()
        except (OSError, RuntimeError, ValueError):
            return (), 0
        if is_kernel(path=resolved_root) or overlaps_kernel(resolved_root):
            return (), 0
        if not resolved_root.is_dir() or not (resolved_root / ".git").exists():
            return (), 0

        try:
            status_proc = self._run_git(
                resolved_root, ["status", "--porcelain", "--untracked-files=all"]
            )
            if status_proc.returncode != 0:
                return (), 0
            statuses = self._parse_status_paths(status_proc.stdout)
            if not statuses:
                return (), 0

            hunks_by_file: dict[str, list[dict]] = {}
            diff_opts = ["--no-color", "--unified=3"]
            for args in (["diff", *diff_opts], ["diff", "--cached", *diff_opts]):
                diff_proc = self._run_git(resolved_root, args)
                if diff_proc.returncode == 0 and diff_proc.stdout:
                    parsed = self._parse_diff_hunks(diff_proc.stdout)
                    for fname, hlist in parsed.items():
                        hunks_by_file.setdefault(fname, []).extend(hlist)
        except (OSError, subprocess.SubprocessError):
            return (), 0

        known_dirty = sorted(statuses.keys())
        correlations: list[DiffCorrelation] = []
        seen_keys: set[tuple[str, int | None, int | None]] = set()
        total_redactions = 0

        def _add_corr(rel: str, diag: DiagnosticEntry | None) -> None:
            nonlocal total_redactions
            status = statuses.get(rel, "modified")
            hunks = hunks_by_file.get(rel, [])
            diag_line = diag.line_no if diag is not None else None
            err_type = diag.error_type if diag is not None else ""

            best_hunk: dict | None = None
            exact_hit = False
            if hunks:
                if diag_line is not None:
                    # Prefer a hunk containing diagnostic_line or nearest to it.
                    def _dist(h: dict) -> tuple[int, int]:
                        if diag_line in h["changed_lines"] or h["start"] <= diag_line <= h["end"]:
                            return (0, 0)
                        return (1, min(abs(diag_line - h["start"]), abs(diag_line - h["end"])))

                    best_hunk = min(hunks, key=_dist)
                    exact_hit = (
                        diag_line in best_hunk["changed_lines"]
                        or (best_hunk["start"] <= diag_line <= best_hunk["end"])
                        or min(abs(diag_line - best_hunk["start"]), abs(diag_line - best_hunk["end"])) <= 2
                    )
                else:
                    best_hunk = hunks[0]
            elif status == "untracked" and diag_line is not None:
                exact_hit = True

            h_start = best_hunk["start"] if best_hunk else None
            h_end = best_hunk["end"] if best_hunk else None
            changed = tuple(sorted(set(best_hunk["changed_lines"]))) if best_hunk else ()

            key = (rel, diag_line, h_start)
            if key in seen_keys:
                return
            seen_keys.add(key)

            if best_hunk is not None:
                raw_preview = "\n".join(best_hunk["lines"])[:MAX_DIFF_PREVIEW_CHARS]
                preview, n_red = self.firewall.scrub(raw_preview)
                total_redactions += n_red
            elif status == "untracked":
                preview, n_red = self._safe_untracked_preview(resolved_root, rel, diag_line)
                total_redactions += n_red
            else:
                preview = ""

            if diag is not None and diag_line is not None and best_hunk is not None:
                relation = "overlaps uncommitted edit" if exact_hit else "is in modified file"
                summary = (
                    f"{rel}:{diag_line} ({err_type or 'error'}) {relation} "
                    f"at lines {h_start}-{h_end} [{status}]"
                )
            elif diag is not None:
                summary = f"{rel} ({err_type or 'error'}) has uncommitted local changes [{status}]"
            elif best_hunk is not None:
                summary = f"{rel} has uncommitted edits at lines {h_start}-{h_end} [{status}]"
            else:
                summary = f"{rel} has uncommitted local changes [{status}]"

            correlations.append(DiffCorrelation(
                file=rel,
                status=status,
                diagnostic_line=diag_line,
                hunk_start=h_start,
                hunk_end=h_end,
                changed_lines=changed,
                exact_line_match=exact_hit,
                error_type=err_type,
                summary=self.firewall.redact(summary),
                diff_preview=preview,
            ))

        for diag in diagnostics:
            matched_rel = self._match_repo_file(diag.file, resolved_root, known_dirty)
            if matched_rel:
                _add_corr(matched_rel, diag)

        if active_file:
            active_rel = self._match_repo_file(active_file, resolved_root, known_dirty)
            if active_rel and not any(c.file == active_rel for c in correlations):
                _add_corr(active_rel, None)

        if not diagnostics and not correlations:
            for rel in known_dirty[:5]:
                _add_corr(rel, None)

        return tuple(correlations), total_redactions

    def correlate_git_diff(
        self,
        repo_root: str | Path,
        diagnostics: Sequence[DiagnosticEntry],
        active_file: str = "",
    ) -> tuple[DiffCorrelation, ...]:
        """Run read-only git status/diff on a watched non-Ring-0 repo to link edits."""
        correlations, _ = self._correlate_with_count(repo_root, diagnostics, active_file=active_file)
        return correlations

    # -- Unified opt-in inspection surface ----------------------------------
    def inspect(
        self,
        window_title: str = "",
        process_name: str = "",
        clipboard_text: str = "",
        registry: "WorkspaceRegistry | None" = None,
        *,
        force: bool = False,
        query: str = "",
    ) -> WorkspaceSnapshot:
        """Inspect foreground window, diagnostics, and local git diff strictly on opt-in."""
        active = bool(self.enabled or force or is_eyes_query(query))
        if not active:
            return WorkspaceSnapshot(
                enabled=False,
                blocked=False,
                summary="Workspace eyes are off (opt-in required).",
                voice_summary="Workspace eyes are turned off.",
            )

        # Optionally capture live desktop signals ONLY when explicitly wired and no values supplied.
        if not window_title and self._foreground_fn is not None:
            try:
                window_title, live_proc = self._foreground_fn()
                if not process_name:
                    process_name = live_proc
            except Exception:
                window_title = ""
        if not clipboard_text and self._clipboard_fn is not None:
            try:
                clipboard_text = self._clipboard_fn() or ""
            except Exception:
                clipboard_text = ""

        # Scrub clipboard secrets FIRST before anything else touches them.
        clean_clip, total_redactions = self.firewall.scrub(clipboard_text)
        _, title_redactions = self.firewall.scrub(window_title)
        total_redactions += title_redactions

        target: ForegroundTarget | None = None
        if (window_title or "").strip():
            target = self.resolve_foreground(window_title, process_name, registry=registry)
            if target is not None and target.blocked:
                return WorkspaceSnapshot(
                    enabled=True,
                    blocked=True,
                    refusal_reason=target.refusal_reason,
                    redactions=total_redactions,
                    summary=target.refusal_reason,
                    voice_summary="I cannot inspect that workspace because it is protected or unwatched.",
                )

        diagnostics = self.extract_diagnostics(clean_clip)

        # Reject if any extracted diagnostic path directly points at Ring 0 or an unwatched absolute repo.
        repo_name = target.repo_name if target else ""
        repo_root = target.repo_root if target else ""
        active_file = target.active_file if target else ""

        for diag in diagnostics:
            if _KERNEL_TOKEN_RE.search(diag.file) or _TRAVERSAL_RE.search(diag.file) or _DOT_ENV_NAME_RE.search(diag.file) or _DOT_BRAIN_KEY_NAME_RE.search(diag.file):
                return WorkspaceSnapshot(
                    enabled=True,
                    blocked=True,
                    refusal_reason="HARD_REFUSED: diagnostic references Ring 0 or protected path",
                    redactions=total_redactions,
                    summary="HARD_REFUSED: diagnostic references Ring 0 or protected path",
                    voice_summary="I cannot inspect diagnostics pointing into locked Ring 0 ProjectX.",
                )
            norm_diag = _normalize_path_text(diag.file)
            if _looks_like_path(norm_diag) and (
                Path(norm_diag).is_absolute() or re.match(r"^[A-Za-z]:[\\/]", norm_diag)
            ):
                if is_kernel(path=norm_diag) or overlaps_kernel(norm_diag):
                    return WorkspaceSnapshot(
                        enabled=True,
                        blocked=True,
                        refusal_reason="HARD_REFUSED: diagnostic references Ring 0 ProjectX",
                        redactions=total_redactions,
                        summary="HARD_REFUSED: diagnostic references Ring 0 ProjectX",
                        voice_summary="I cannot inspect diagnostics pointing into locked Ring 0 ProjectX.",
                    )
                matched = _find_watched_for_path(norm_diag, registry)
                if matched is not None:
                    _, matched_root, rel_file = matched
                    if rel_file and protected_path(rel_file):
                        return WorkspaceSnapshot(
                            enabled=True,
                            blocked=True,
                            refusal_reason=f"HARD_REFUSED: protected path '{rel_file}' is blocked",
                            redactions=total_redactions,
                            summary=f"HARD_REFUSED: protected path '{rel_file}' is blocked",
                            voice_summary="I cannot inspect diagnostics from a protected path.",
                        )
                    if not repo_root:
                        repo_name, repo_root = matched[0], str(matched_root)
                        if not active_file and rel_file:
                            active_file = rel_file
                elif not repo_root and not any(
                    seg.casefold() in {"site-packages", "lib", "python311"}
                    for seg in _path_segments(norm_diag)
                ):
                    blocked, reason = self.firewall.is_blocked_path(norm_diag, registry=registry)
                    if blocked:
                        return WorkspaceSnapshot(
                            enabled=True,
                            blocked=True,
                            refusal_reason=reason,
                            redactions=total_redactions,
                            summary=reason,
                            voice_summary="I cannot inspect diagnostics from a protected or unwatched path.",
                        )

        correlations: tuple[DiffCorrelation, ...] = ()
        if repo_root:
            correlations, diff_redactions = self._correlate_with_count(
                repo_root, diagnostics, active_file=active_file
            )
            total_redactions += diff_redactions

        summary, voice_summary = self._build_summaries(
            repo_name=repo_name,
            active_file=active_file,
            diagnostics=diagnostics,
            correlations=correlations,
            redactions=total_redactions,
        )
        return WorkspaceSnapshot(
            enabled=True,
            blocked=False,
            refusal_reason="",
            repo_name=repo_name,
            repo_root=repo_root,
            active_file=active_file,
            diagnostics=diagnostics,
            correlations=correlations,
            redactions=total_redactions,
            summary=summary,
            voice_summary=voice_summary,
        )

    @staticmethod
    def _build_summaries(
        *,
        repo_name: str,
        active_file: str,
        diagnostics: tuple[DiagnosticEntry, ...],
        correlations: tuple[DiffCorrelation, ...],
        redactions: int,
    ) -> tuple[str, str]:
        scope = repo_name or "the workspace"
        exact_corr = next((c for c in correlations if c.exact_line_match), None)
        first_corr = exact_corr or (correlations[0] if correlations else None)
        primary_diag = diagnostics[-1] if diagnostics else None

        parts: list[str] = []
        if first_corr is not None:
            parts.append(first_corr.summary)
        elif primary_diag is not None:
            loc = (
                f"{primary_diag.file}:{primary_diag.line_no}"
                if primary_diag.line_no
                else primary_diag.file
            )
            parts.append(f"Found {primary_diag.error_type} at {loc}: {primary_diag.summary}.")
        elif repo_name:
            loc = f" ({active_file})" if active_file else ""
            parts.append(f"Focused on {repo_name}{loc}; no errors or dirty diff matches detected.")
        else:
            parts.append("No active repository or diagnostic errors detected.")

        if redactions:
            parts.append(f"Scrubbed {redactions} secret pattern(s).")
        summary = " ".join(parts)

        # Crisp voice summary (< ~40 words, natural phrasing).
        if first_corr is not None and primary_diag is not None:
            err = primary_diag.error_type or "an error"
            fname = Path(first_corr.file).name
            if first_corr.exact_line_match and first_corr.hunk_start is not None:
                voice = (
                    f"In {scope}, {err} in {fname} line {first_corr.diagnostic_line} "
                    f"overlaps your uncommitted edit on lines {first_corr.hunk_start} to {first_corr.hunk_end}."
                )
            else:
                voice = f"In {scope}, {err} hits {fname}, which has uncommitted local edits."
        elif primary_diag is not None:
            err = primary_diag.error_type or "An error"
            fname = Path(primary_diag.file).name
            line_txt = f" line {primary_diag.line_no}" if primary_diag.line_no else ""
            voice = f"In {scope}, {err} occurred in {fname}{line_txt}."
        elif first_corr is not None:
            fname = Path(first_corr.file).name
            voice = f"In {scope}, {fname} has uncommitted {first_corr.status} changes."
        elif repo_name:
            file_txt = f" on {Path(active_file).name}" if active_file else ""
            voice = f"You are in {repo_name}{file_txt}, and no errors were detected."
        else:
            voice = "I didn't find a traceback or active watched repo to inspect."

        return summary, voice
