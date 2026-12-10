"""Bidirectional sovereign de-identification.

Three owner-switchable tiers:

``T0_METADATA_ONLY``
    Every drive path, username, email, long hex token and bare filename becomes
    a typed opaque symbol. Structural metadata survives; content never does.

``T1_APPROVED_SNIPPET``
    Same identity masking, plus a bounded snippet of one owner-selected file.

``T2_LOCAL_ONLY``
    Air-gap. Non-loopback URLs are refused before a socket is opened.

Symbols are deterministic for a given input, so the same file always becomes
``<FILE_01>`` and rehydration is exact.
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

T0_METADATA_ONLY = "T0_METADATA_ONLY"
T1_APPROVED_SNIPPET = "T1_APPROVED_SNIPPET"
T2_LOCAL_ONLY = "T2_LOCAL_ONLY"

TIERS = (T0_METADATA_ONLY, T1_APPROVED_SNIPPET, T2_LOCAL_ONLY)
DEFAULT_TIER = T0_METADATA_ONLY
SNIPPET_LIMIT = 2000

LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}

KIND_ORDER = {"USER": 0, "DIR": 1, "FILE": 2, "APP": 3, "EMAIL": 4, "SECRET": 5}

# `C:\...`, `\\server\share`, `..\..\x`
PATH_RE = re.compile(r"""(?:"[A-Za-z]:\\[^"]+"|[A-Za-z]:\\[^\s"']+|\\\\[^\s"']+|\.\.[\\/][^\s"']*)""")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
HEX_RE = re.compile(r"\b[0-9a-fA-F]{24,}\b")
APP_RE = re.compile(r"\b[\w-]+\.(?:exe|dll)\b", re.I)
FILENAME_RE = re.compile(
    r"(?<![\w.-])([\w-][\w.\-()]*\.(?:txt|md|markdown|py|json|jsonl|csv|tsv|log|ini|toml|yaml|yml|"
    r"pdf|docx?|xlsx?|pptx?|png|jpe?g|gif|bmp|svg|wav|mp3|flac|ogg|mp4|mkv|zip|7z|rar|"
    r"exe|dll|bat|ps1|sh|html?|css|js|ts|sql|db|whl|tar|xz))\b",
    re.I,
)
WORD_RE = re.compile(r"(?<!<)\b[A-Za-z][A-Za-z0-9_-]*\b(?!>)")
GENERIC_WORDS = {
    "the", "a", "an", "my", "our", "this", "that", "these", "those", "it", "its",
    "and", "or", "but", "for", "to", "into", "in", "on", "at", "of", "with", "from",
    "is", "are", "was", "were", "be", "been", "do", "does", "did", "can", "could",
    "please", "hey", "hello", "ok", "okay", "now", "then", "there", "here",
    "what", "which", "who", "how", "why", "when", "where", "tell", "show", "me",
    "you", "your", "i", "we", "us", "he", "she", "they", "them",
}


class LocalOnlyPolicyError(RuntimeError):
    """Raised when an air-gapped session targets a non-loopback host."""


@dataclass
class MaskedEntity:
    symbol: str
    kind: str
    real: str
    ext: str = ""
    bytes: int = 0
    mtime_age: int = 0

    def metadata(self) -> str:
        parts = [self.symbol, f"kind={self.kind.lower()}"]
        if self.ext:
            parts.append(f"ext={self.ext}")
        if self.bytes:
            parts.append(f"bytes={self.bytes}")
        if self.mtime_age:
            parts.append(f"age={self.mtime_age}s")
        return " ".join(parts)


@dataclass
class MaskedPayload:
    text: str
    entities: dict[str, MaskedEntity] = field(default_factory=dict)
    tier: str = DEFAULT_TIER
    snippet: str | None = None

    def rehydrate(self, text: str) -> str:
        """Replace every known symbol with its real local entity."""
        restored = text or ""
        for symbol in sorted(self.entities, key=len, reverse=True):
            restored = restored.replace(symbol, self.entities[symbol].real)
        return restored

    def metadata_line(self) -> str:
        if not self.entities:
            return ""
        lines = [entity.metadata() for entity in self.ordered()]
        return "[meta] " + " | ".join(lines)

    def ordered(self) -> list[MaskedEntity]:
        return sorted(self.entities.values(), key=lambda item: item.symbol)

    def for_cortex(self) -> str:
        parts = [self.text]
        if self.snippet:
            parts.append("[snippet]\n" + self.snippet)
        meta = self.metadata_line()
        if meta:
            parts.append(meta)
        return "\n\n".join(parts)


def _norm(value: str) -> str:
    return "".join(re.findall(r"[a-z0-9]+", (value or "").lower()))


def _tokens(name: str) -> list[str]:
    """Split a name into spoken tokens, honouring camelCase boundaries."""
    parts = re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+", str(name))
    lowered = [part.lower() for part in parts if part]
    return lowered or ([_norm(name)] if _norm(name) else [])


class SymbolicMasker:
    def __init__(
        self,
        root,
        tier: str = DEFAULT_TIER,
        *,
        username: str | None = None,
        snippet_limit: int = SNIPPET_LIMIT,
        index_provider=None,
    ):
        self.root = Path(root)
        self.tier = tier if tier in TIERS else DEFAULT_TIER
        self.snippet_limit = snippet_limit
        self._last: MaskedPayload | None = None
        self._index_provider = index_provider
        self._files: list[str] = []
        self._dirs: list[str] = []
        self._usernames = self._discover_usernames(username)

    # -- configuration ---------------------------------------------------
    def set_tier(self, tier: str) -> str:
        if tier not in TIERS:
            raise ValueError(f"unknown privacy tier: {tier}")
        self.tier = tier
        return self.tier

    @property
    def air_gapped(self) -> bool:
        return self.tier == T2_LOCAL_ONLY

    def _discover_usernames(self, explicit: str | None) -> list[str]:
        names: set[str] = set()
        for candidate in (explicit, _safe_login(), Path.home().name):
            if candidate and len(candidate) >= 2:
                names.add(candidate)
        try:
            home = Path.home()
            if home.parent.name.lower() == "users":
                names.add(home.parent.parent.joinpath(home.name).name)
        except OSError:
            pass
        return sorted(names, key=len, reverse=True)

    # -- workspace index -------------------------------------------------
    def _index(self) -> tuple[list[str], list[str]]:
        if self._files or self._dirs:
            return self._files, self._dirs
        if self._index_provider is not None:
            try:
                files, dirs = self._index_provider()
                self._files, self._dirs = list(files), list(dirs)
                return self._files, self._dirs
            except Exception:
                pass
        files: list[str] = []
        dirs: list[str] = []
        try:
            for path in sorted(self.root.rglob("*")):
                if any(part.startswith(".") for part in path.relative_to(self.root).parts):
                    continue
                rel = path.relative_to(self.root).as_posix()
                if path.is_dir():
                    dirs.append(rel)
                elif path.is_file():
                    files.append(rel)
        except OSError:
            pass
        self._files, self._dirs = files, dirs
        return files, dirs

    def invalidate_index(self) -> None:
        self._files, self._dirs = [], []

    # -- collection ------------------------------------------------------
    def _stat_metadata(self, kind: str, real: str) -> tuple[str, int, int]:
        candidate = Path(real)
        if not candidate.is_absolute():
            candidate = self.root / candidate
        try:
            info = candidate.stat()
            ext = Path(real).suffix
            size = info.st_size if kind == "FILE" else 0
            age = max(0, int(time.time() - info.st_mtime))
            return ext, size, age
        except OSError:
            return Path(real).suffix, 0, 0

    def _collect(self, text: str) -> list[tuple[int, int, str, str]]:
        spans: list[tuple[int, int, str, str]] = []

        for match in PATH_RE.finditer(text):
            raw = match.group(0).strip('"')
            kind = "FILE" if Path(raw).suffix else "DIR"
            spans.append((match.start(), match.end(), kind, raw))

        for match in EMAIL_RE.finditer(text):
            spans.append((match.start(), match.end(), "EMAIL", match.group(0)))

        for match in HEX_RE.finditer(text):
            spans.append((match.start(), match.end(), "SECRET", match.group(0)))

        # A running executable is an app, not a workspace file.
        for match in APP_RE.finditer(text):
            spans.append((match.start(), match.end(), "APP", match.group(0)))

        for match in FILENAME_RE.finditer(text):
            if any(start <= match.start() < end for start, end, _, _ in spans):
                continue
            spans.append((match.start(), match.end(), "FILE", match.group(0).strip()))

        for name in self._usernames:
            for match in re.finditer(rf"\b{re.escape(name)}\b", text):
                if any(start <= match.start() < end for start, end, _, _ in spans):
                    continue
                spans.append((match.start(), match.end(), "USER", match.group(0)))

        spans.extend(self._grounded_word_spans(text, spans))

        # Longest span wins on overlap, then earliest.
        spans.sort(key=lambda item: (-(item[1] - item[0]), item[0]))
        chosen: list[tuple[int, int, str, str]] = []
        for span in spans:
            if any(span[0] < other[1] and other[0] < span[1] for other in chosen):
                continue
            chosen.append(span)
        return sorted(chosen, key=lambda item: item[0])

    def _grounded_word_spans(self, text: str, existing) -> list[tuple[int, int, str, str]]:
        """Mask bare words that name a real workspace entity ("sample")."""
        files, dirs = self._index()
        if not files and not dirs:
            return []

        words = [(m.start(), m.end(), m.group(0)) for m in WORD_RE.finditer(text)]
        found: list[tuple[int, int, str, str]] = []

        # Multi-word exact matches first ("voice copies" -> VoiceCopies).
        # The spoken word count must equal the name's own token count, so the
        # verb phrase "back up" can never be mistaken for the "backup" folder.
        for name, kind in [(item, "FILE") for item in files] + [(item, "DIR") for item in dirs]:
            label = Path(name).stem if kind == "FILE" else Path(name).name
            tokens = _tokens(label)
            size = len(tokens)
            if not 1 <= size <= 3:
                continue
            target = "".join(tokens)
            if not target:
                continue
            for index in range(len(words) - size + 1):
                window = words[index : index + size]
                if _norm(" ".join(word[2] for word in window)) != target:
                    continue
                start, end = window[0][0], window[-1][1]
                if any(start < other[1] and other[0] < end for other in existing):
                    continue
                if any(start < other[1] and other[0] < end for other in found):
                    continue
                found.append((start, end, kind, name))
                break

        # Single fuzzy words ("sampl" -> sample.txt).
        for start, end, word in words:
            if word.lower() in GENERIC_WORDS or len(word) < 3:
                continue
            if any(start < other[1] and other[0] < end for other in existing):
                continue
            if any(start < other[1] and other[0] < end for other in found):
                continue
            best, best_score = None, 0.0
            needle = _norm(word)
            for name in files:
                score = _ratio(needle, _norm(Path(name).stem))
                if score > best_score:
                    best, best_score = ("FILE", name), score
            for name in dirs:
                score = _ratio(needle, _norm(Path(name).name))
                if score > best_score:
                    best, best_score = ("DIR", name), score
            if best is not None and best_score >= 0.88 and len(word) >= 5:
                found.append((start, end, best[0], best[1]))
        return found

    # -- masking ---------------------------------------------------------
    def mask_text(
        self,
        text: str,
        *,
        snippet: str | None = None,
        snippet_path: str | None = None,
    ) -> MaskedPayload:
        raw = text or ""
        spans = self._collect(raw)

        # Deduplicate by (kind, real) and assign deterministic symbols.
        unique: dict[tuple[str, str], None] = {}
        for _, _, kind, real in spans:
            unique.setdefault((kind, real), None)
        ordered = sorted(
            unique, key=lambda item: (KIND_ORDER.get(item[0], 9), item[1].lower())
        )
        entities: dict[str, MaskedEntity] = {}
        counters: dict[str, int] = {}
        symbol_for: dict[tuple[str, str], str] = {}
        for kind, real in ordered:
            counters[kind] = counters.get(kind, 0) + 1
            symbol = f"<{kind}_{counters[kind]:02d}>"
            ext, size, age = self._stat_metadata(kind, real)
            entities[symbol] = MaskedEntity(
                symbol=symbol, kind=kind, real=real, ext=ext, bytes=size, mtime_age=age
            )
            symbol_for[(kind, real)] = symbol

        masked = raw
        for start, end, kind, real in sorted(spans, key=lambda item: -item[0]):
            symbol = symbol_for.get((kind, real))
            if symbol:
                masked = masked[:start] + symbol + masked[end:]

        approved: str | None = None
        if self.tier == T1_APPROVED_SNIPPET and snippet:
            approved = self._mask_snippet(snippet)

        payload = MaskedPayload(
            text=masked, entities=entities, tier=self.tier, snippet=approved
        )
        self._last = payload
        return payload

    def _mask_snippet(self, snippet: str) -> str:
        clipped = (snippet or "")[: self.snippet_limit]
        cleaned = PATH_RE.sub("<PATH>", clipped)
        cleaned = EMAIL_RE.sub("<EMAIL>", cleaned)
        cleaned = HEX_RE.sub("<SECRET>", cleaned)
        for name in self._usernames:
            cleaned = re.sub(rf"\b{re.escape(name)}\b", "<USER>", cleaned)
        return cleaned

    def rehydrate(self, text: str) -> str:
        if self._last is None:
            return text
        return self._last.rehydrate(text)

    # -- transport guard -------------------------------------------------
    def guard_url(self, url: str) -> str:
        if not self.air_gapped:
            return url
        host = (urlsplit(url).hostname or "").lower()
        if host not in LOOPBACK_HOSTS:
            raise LocalOnlyPolicyError(
                f"air-gapped session refused a non-loopback host: {host or 'unknown'}"
            )
        return url


def _ratio(left: str, right: str) -> float:
    if not left or not right:
        return 0.0
    if left == right:
        return 1.0
    if left in right or right in left:
        # Substring containment is strong evidence, but a short fragment inside
        # a longer word ("back" in "backup") is not a name match.
        shorter, longer = sorted((left, right), key=len)
        return 0.9 if len(shorter) >= 5 and len(shorter) / len(longer) >= 0.6 else 0.0
    import difflib

    return difflib.SequenceMatcher(None, left, right).ratio()


def _safe_login() -> str | None:
    try:
        return os.getlogin()
    except OSError:
        return None
