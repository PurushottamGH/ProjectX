"""Verifiable Typed Causal Graph and Session Brief builder for ProjectX Ring 1.

Persists typed causal edges (``source_event_id -> relation -> target_event_id``)
atomically to ``<mind-dir>/causal_graph.json`` strictly from observed local
transitions:

* ``EDITED_FILE -> TEST_FAILED``
* ``ACTION_EXECUTED -> ACTION_REVERSED``
* ``TEST_FAILED -> FIX_VERIFIED``
* ``ERROR_SEEN -> SKILL_APPLIED``
* ``GOAL_STALLED -> FRICTION_REPEAT``

Every edge carries canonical SHA-256 provenance over both endpoints and the
edge payload, is scrubbed of secrets, and blocks Ring 0 paths/names. Before any
causal chain enters ``query_causes`` or ``build_session_brief``,
``dereference_chain`` / ``verify_edges`` re-verifies both endpoints live
against authoritative ``WorldModel`` / ``NativeMemory`` / Ring 0 records (and
any ``ring0_verifier`` callback), dropping forged, hash-tampered, fabricated,
secret-bearing, or Ring-0-targeted edges for 0.0% confabulation.
"""

from __future__ import annotations

import hashlib
import hmac
import inspect
import json
import math
import os
import re
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from xaip_bridge.code_inspector import is_sensitive_path
from xaip_bridge.epistemic_ledger import EpistemicLedger, normalize_heartbeat_category
from xaip_bridge.native_memory import DEFAULT_DIR, HEX_SECRET, REDACTED, redact
from xaip_bridge.temporal_format import (
    format_causal_chain_line,
    format_continuity_summary,
    format_relative_time,
    format_session_brief_lines,
    parse_instant,
    strip_raw_iso_for_voice,
)
from xaip_bridge.workspace_policy import is_kernel, overlaps_kernel, protected_path

SCHEMA = "xaip-causal-graph-v1"
GRAPH_FILE = "causal_graph.json"
MAX_EDGES = 256
MAX_SUMMARY_CHARS = 180
MAX_TOPIC_CHARS = 96

ALLOWED_TRANSITIONS: dict[tuple[str, str], str] = {
    ("EDITED_FILE", "TEST_FAILED"): "EDITED_FILE->TEST_FAILED",
    ("ACTION_EXECUTED", "ACTION_REVERSED"): "ACTION_EXECUTED->ACTION_REVERSED",
    ("TEST_FAILED", "FIX_VERIFIED"): "TEST_FAILED->FIX_VERIFIED",
    ("ERROR_SEEN", "SKILL_APPLIED"): "ERROR_SEEN->SKILL_APPLIED",
    ("GOAL_STALLED", "FRICTION_REPEAT"): "GOAL_STALLED->FRICTION_REPEAT",
}

RELATION_TO_TRANSITION: dict[str, tuple[str, str]] = {
    "EDITED_FILE->TEST_FAILED": ("EDITED_FILE", "TEST_FAILED"),
    "EDITED_FILE -> TEST_FAILED": ("EDITED_FILE", "TEST_FAILED"),
    "EDITED_FILE_TO_TEST_FAILED": ("EDITED_FILE", "TEST_FAILED"),
    "CAUSED_TEST_FAILURE": ("EDITED_FILE", "TEST_FAILED"),
    "ACTION_EXECUTED->ACTION_REVERSED": ("ACTION_EXECUTED", "ACTION_REVERSED"),
    "ACTION_EXECUTED -> ACTION_REVERSED": ("ACTION_EXECUTED", "ACTION_REVERSED"),
    "ACTION_EXECUTED_TO_ACTION_REVERSED": ("ACTION_EXECUTED", "ACTION_REVERSED"),
    "REVERSED_BY": ("ACTION_EXECUTED", "ACTION_REVERSED"),
    "TEST_FAILED->FIX_VERIFIED": ("TEST_FAILED", "FIX_VERIFIED"),
    "TEST_FAILED -> FIX_VERIFIED": ("TEST_FAILED", "FIX_VERIFIED"),
    "TEST_FAILED_TO_FIX_VERIFIED": ("TEST_FAILED", "FIX_VERIFIED"),
    "FIXED_BY": ("TEST_FAILED", "FIX_VERIFIED"),
    "ERROR_SEEN->SKILL_APPLIED": ("ERROR_SEEN", "SKILL_APPLIED"),
    "ERROR_SEEN -> SKILL_APPLIED": ("ERROR_SEEN", "SKILL_APPLIED"),
    "ERROR_SEEN_TO_SKILL_APPLIED": ("ERROR_SEEN", "SKILL_APPLIED"),
    "MITIGATED_BY_SKILL": ("ERROR_SEEN", "SKILL_APPLIED"),
    "GOAL_STALLED->FRICTION_REPEAT": ("GOAL_STALLED", "FRICTION_REPEAT"),
    "GOAL_STALLED -> FRICTION_REPEAT": ("GOAL_STALLED", "FRICTION_REPEAT"),
    "GOAL_STALLED_TO_FRICTION_REPEAT": ("GOAL_STALLED", "FRICTION_REPEAT"),
    "STALLED_INTO_FRICTION": ("GOAL_STALLED", "FRICTION_REPEAT"),
}

_SHA64_RE = re.compile(r"^[0-9a-f]{64}$")
_UNVERIFIED_STATUSES = frozenset({
    "unverified",
    "contested",
    "invalidated",
    "superseded",
    "rejected",
    "forged",
})

_SECRET_PATTERNS = (
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z0-9 ]*PRIVATE KEY-----|$)"),
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{6,}"),
    re.compile(r"(?i)\bAuthorization\s*:\s*\S+(?:\s+\S+)?"),
    re.compile(
        r"\b(?:sk-(?:proj-|ant-|live-|test-)?|rk_live_|gh[pousr]_|github_pat_|AIza|AKIA|xox[baprs]-)"
        r"[A-Za-z0-9_\-]{6,}"
    ),
    re.compile(
        r"(?i)\b(?:api[_-]?key|secret(?:[_-]?key)?|auth[_-]?(?:key|token)|access[_-]?token|"
        r"aws_secret_access_key|token|password|passwd|pwd|private[_-]?key|brain[_-]?key|credential)"
        r"\s*[:=]\s*(?:\"[^\"]*\"|'[^']*'|[^\s,;]+)"
    ),
    re.compile(r"(?:^|(?<=[\s,;]))export\s+[A-Z][A-Z0-9_]{1,}=\S+"),
    re.compile(r"(?:^|(?<=[\s,;]))[A-Z][A-Z0-9_]{1,}=(?!\d+(?:\.\d+)?(?=$|[\s,;]))\S{6,}"),
    re.compile(r"https?://[^/\s:@]+:[^/\s@]+@[^\s]+", re.I),
)

_RING0_TEXT_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:projectx(?!_bridge)|xaip_core|xaipcore|\.brain-key)(?![A-Za-z0-9_])"
    r"|(?:^|[\\/\s:])(?:brain|releases)(?:[\\/]|$)",
    re.I,
)

_CAUSES_CMD_RE = re.compile(r"^\s*/causes(?:\s+(?P<topic>.*))?$", re.I)
_CAUSES_NL_RE = re.compile(
    r"\b(?:why\s+does\s+(?:this|it|that)\s+keep\s+(?:breaking|failing)|"
    r"why\s+(?:do|did)\s+(?:the\s+)?(?:tests?|builds?|this)\s+keep\s+(?:breaking|failing)|"
    r"what\s+caused\s+.+|"
    r"why\s+did\s+.+?\s+(?:break|fail|reverse|stall))\b",
    re.I,
)
_CAUSES_STOPWORDS = frozenset({
    "a", "an", "and", "are", "break", "breaking", "broke", "cause", "caused",
    "causes", "did", "do", "does", "fail", "failing", "for", "from", "how",
    "in", "is", "it", "keep", "keeps", "of", "on", "or", "that", "the",
    "this", "to", "what", "why", "with",
})

_RING0_BUCKETS = ("FACT|", "RELATION|", "PHRASE|", "CONCEPT|", "TOOL|", "SCHEMA|")


def _canonical_sha256(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _normalize_transition(
    source_kind: str = "",
    target_kind: str = "",
    relation: str = "",
) -> tuple[str, str, str] | None:
    s_kind = str(source_kind or "").strip().upper()
    t_kind = str(target_kind or "").strip().upper()
    rel = str(relation or "").strip().upper()
    if s_kind and t_kind:
        canonical_rel = ALLOWED_TRANSITIONS.get((s_kind, t_kind))
        if canonical_rel is None:
            return None
        if rel and rel not in {canonical_rel, *(k.upper() for k, v in RELATION_TO_TRANSITION.items() if v == (s_kind, t_kind))}:
            return None
        return s_kind, t_kind, canonical_rel
    if rel and rel in RELATION_TO_TRANSITION:
        pair = RELATION_TO_TRANSITION[rel]
        return pair[0], pair[1], ALLOWED_TRANSITIONS[pair]
    return None


def _is_path_like_absolute(text: str) -> bool:
    return bool(re.match(r"^[A-Za-z]:[\\/]", text) or text.startswith("\\\\") or text.startswith("/"))


def _is_ring0_blocked(value: Any) -> bool:
    """True when text or path targets Ring 0 (ProjectX, XAIP_CORE, .brain-key, traversal)."""
    if value is None:
        return False
    if isinstance(value, dict):
        return any(_is_ring0_blocked(k) or _is_ring0_blocked(v) for k, v in value.items())
    if isinstance(value, (list, tuple, set)):
        return any(_is_ring0_blocked(item) for item in value)
    text = str(value).strip()
    if not text:
        return False
    if _RING0_TEXT_RE.search(text):
        return True
    # Strip scheme prefixes like "file:" or "repo:" before segment checks.
    trimmed = re.sub(r"^(?:file|repo|goal|friction|topic|episode|corpus):", "", text, flags=re.I)
    parts = [part for part in re.split(r"[\\/]+", trimmed) if part]
    for part in parts:
        cleaned = part.strip(".,;:'\"`()[]{}")
        if cleaned == "..":
            return True
        norm = re.sub(r"[^a-z0-9]", "", cleaned.casefold())
        if norm in {"projectx", "xaipcore"}:
            return True
        if cleaned.casefold() in {".brain-key", "brain", "releases"}:
            return True
    if _is_path_like_absolute(trimmed):
        try:
            candidate = Path(trimmed)
            if is_kernel(path=candidate) or overlaps_kernel(candidate):
                return True
        except (OSError, RuntimeError, ValueError):
            return True
    return False


def _contains_secret(value: Any, *, allow_redacted_marker: bool = False) -> bool:
    """True if value contains a secret token, sensitive path, or (unless allowed) redaction marker."""
    if value is None:
        return False
    if isinstance(value, dict):
        return any(
            _contains_secret(k, allow_redacted_marker=allow_redacted_marker)
            or _contains_secret(v, allow_redacted_marker=allow_redacted_marker)
            for k, v in value.items()
        )
    if isinstance(value, (list, tuple, set)):
        return any(_contains_secret(item, allow_redacted_marker=allow_redacted_marker) for item in value)
    text = str(value)
    if not text:
        return False
    if not allow_redacted_marker and ("[REDACTED]" in text or REDACTED in text):
        return True
    if HEX_SECRET.search(text):
        return True
    for pat in _SECRET_PATTERNS:
        if pat.search(text):
            return True
    for word in text.split():
        cleaned = word.strip(",:;'\"`()[]{}").rstrip(".")
        if not cleaned:
            continue
        low = cleaned.casefold()
        if low in {".env", ".brain-key", "id_rsa", "id_ed25519"} or low.startswith(".env."):
            return True
        if "." in cleaned or "/" in cleaned or "\\" in cleaned:
            stripped = re.sub(r"^(?:file|repo|goal|friction|topic):", "", cleaned, flags=re.I)
            if is_sensitive_path(stripped) or protected_path(stripped):
                return True
    return False


def scrub_secrets(text: str, *, limit: int = MAX_SUMMARY_CHARS) -> tuple[str, int]:
    """Scrub secret patterns out of text before storage; returns ``(scrubbed, count)``."""
    raw = str(text or "")
    if not raw:
        return "", 0
    count = 0
    cleaned = raw
    for pat in _SECRET_PATTERNS:
        cleaned, n = pat.subn("[REDACTED]", cleaned)
        count += n
    cleaned, n_hex = HEX_SECRET.subn("[REDACTED]", cleaned)
    count += n_hex
    cleaned = cleaned.replace(REDACTED, "[REDACTED]")
    cleaned = re.sub(r"[\x00-\x1f\x7f\ufeff]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:limit], count


def _tokens(text: str) -> list[str]:
    return [
        tok
        for tok in re.findall(r"[a-z0-9_.]+", (text or "").casefold())
        if len(tok) >= 2 and tok not in _CAUSES_STOPWORDS
    ]


def is_causes_query(text: str) -> tuple[bool, str]:
    """Recognize ``/causes <topic>`` or natural causal questions."""
    raw = (text or "").strip()
    if not raw:
        return False, ""
    cmd = _CAUSES_CMD_RE.match(raw)
    if cmd:
        return True, (cmd.group("topic") or "").strip()
    if _CAUSES_NL_RE.search(raw):
        return True, raw
    return False, ""


def _resolve_now(now: Any) -> tuple[float, datetime]:
    if now is None:
        ts = time.time()
        return ts, datetime.fromtimestamp(ts, tz=timezone.utc)
    if isinstance(now, datetime):
        dt = now if now.tzinfo is not None else now.replace(tzinfo=timezone.utc)
        dt = dt.astimezone(timezone.utc)
        return dt.timestamp(), dt
    ts, ok = parse_instant(now)
    if ok:
        return ts, datetime.fromtimestamp(ts, tz=timezone.utc)
    ts = time.time()
    return ts, datetime.fromtimestamp(ts, tz=timezone.utc)


@dataclass(frozen=True)
class CausalEdge:
    """One cryptographically anchored, typed causal transition edge."""

    edge_id: str
    source_event_id: str
    target_event_id: str
    source_kind: str
    target_kind: str
    relation: str
    source_sha256: str
    target_sha256: str
    source_ts: float
    target_ts: float
    observed_ts: float
    topic: str = ""
    summary: str = ""
    source_store: str = ""
    target_store: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    provenance_sha256: str = ""

    def canonical_payload(self) -> dict[str, Any]:
        return {
            "edge_id": self.edge_id,
            "source_event_id": self.source_event_id,
            "target_event_id": self.target_event_id,
            "source_kind": self.source_kind,
            "target_kind": self.target_kind,
            "relation": self.relation,
            "source_sha256": self.source_sha256,
            "target_sha256": self.target_sha256,
            "source_ts": round(float(self.source_ts), 6),
            "target_ts": round(float(self.target_ts), 6),
            "observed_ts": round(float(self.observed_ts), 6),
            "topic": self.topic,
            "summary": self.summary,
            "source_store": self.source_store,
            "target_store": self.target_store,
            "metadata": dict(self.metadata or {}),
        }

    def compute_provenance_sha256(self) -> str:
        return _canonical_sha256(self.canonical_payload())

    def to_dict(self) -> dict[str, Any]:
        payload = self.canonical_payload()
        payload["provenance_sha256"] = self.provenance_sha256 or self.compute_provenance_sha256()
        return payload

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> "CausalEdge":
        if not isinstance(row, dict):
            raise ValueError("causal edge must be a mapping")
        meta = row.get("metadata")
        return cls(
            edge_id=str(row.get("edge_id") or ""),
            source_event_id=str(row.get("source_event_id") or ""),
            target_event_id=str(row.get("target_event_id") or ""),
            source_kind=str(row.get("source_kind") or ""),
            target_kind=str(row.get("target_kind") or ""),
            relation=str(row.get("relation") or ""),
            source_sha256=str(row.get("source_sha256") or ""),
            target_sha256=str(row.get("target_sha256") or ""),
            source_ts=float(row.get("source_ts") or 0.0),
            target_ts=float(row.get("target_ts") or 0.0),
            observed_ts=float(row.get("observed_ts") or 0.0),
            topic=str(row.get("topic") or ""),
            summary=str(row.get("summary") or ""),
            source_store=str(row.get("source_store") or ""),
            target_store=str(row.get("target_store") or ""),
            metadata=dict(meta) if isinstance(meta, dict) else {},
            provenance_sha256=str(row.get("provenance_sha256") or ""),
        )


@dataclass(frozen=True)
class CausalQueryResult:
    """Verified answer for ``/causes <topic>`` or ``why does this keep breaking?``."""

    topic: str
    edges: tuple[CausalEdge, ...]
    rejected_count: int
    summary: str
    formatted: str
    voice_text: str
    latency_ms: float

    @property
    def chains(self) -> tuple[CausalEdge, ...]:
        return self.edges

    def __len__(self) -> int:
        return len(self.edges)

    def __str__(self) -> str:
        return self.formatted


@dataclass(frozen=True)
class SessionBrief:
    """Unified, strictly verified session brief across threads, repo/tests, causes, and next step."""

    threads: tuple[str, ...]
    repo_state: str
    test_state: str
    causal_chains: tuple[str, ...]
    next_step: str
    text: str
    hud_text: str
    voice_text: str
    concise: bool
    verified_edge_count: int
    rejected_edge_count: int
    calibrated_by_ledger: bool
    latency_ms: float

    def __str__(self) -> str:
        return self.text


# -----------------------------------------------------------------------------
# Authoritative endpoint dereference index (0.0% confabulation)
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class _AuthRecord:
    record_id: str
    store: str
    digests: frozenset[str]
    allowed_kinds: frozenset[str]
    ts: float
    payload: dict[str, Any]


def _world_thread_digests(thread: Any) -> frozenset[str]:
    digests: set[str] = set()
    method = getattr(thread, "content_sha256", None)
    if callable(method):
        try:
            d = str(method() or "")
            if _SHA64_RE.fullmatch(d):
                digests.add(d)
        except Exception:
            pass
    src_sha = str(getattr(thread, "source_sha256", "") or "")
    if _SHA64_RE.fullmatch(src_sha):
        digests.add(src_sha)
    for ev in getattr(thread, "event_history", None) or ():
        if isinstance(ev, dict) and ev.get("verified") is not False:
            digests.add(_canonical_sha256(ev))
    return frozenset(digests)


def _thread_allowed_kinds(thread: Any) -> frozenset[str]:
    etype = str(getattr(thread, "entity_type", "") or "").upper()
    status = str(getattr(thread, "status", "") or "").casefold()
    label = str(getattr(thread, "label", "") or "").casefold()
    state = str(getattr(thread, "last_verified_state", "") or "").casefold()
    blockers = " ".join(str(b) for b in (getattr(thread, "open_blockers", None) or ())).casefold()
    meta = dict(getattr(thread, "metadata", None) or {})
    events = [ev for ev in (getattr(thread, "event_history", None) or ()) if isinstance(ev, dict)]
    event_kinds = {str(ev.get("kind") or "").casefold() for ev in events}

    allowed: set[str] = set()
    if etype in {"FILE", "REPO"} or event_kinds & {"copy", "move", "rename", "edit", "git_diff", "repo_diff"}:
        allowed.add("EDITED_FILE")
    if event_kinds & {"copy", "move", "rename", "edit", "action_dag"} or etype == "FILE":
        if status != "reversed" or len(events) >= 2:
            allowed.add("ACTION_EXECUTED")
    if status == "reversed" or int(meta.get("reversal_count", 0) or 0) >= 1 or bool(
        event_kinds & {"undo", "reversal", "file_undo"}
    ):
        allowed.add("ACTION_REVERSED")

    failed_n = int(meta.get("failed", meta.get("last_test_failed", 0)) or 0)
    passed_n = int(meta.get("passed", meta.get("last_test_passed", 0)) or 0)
    fail_streak = int(meta.get("fail_streak", 0) or 0)
    has_fail_event = any(
        ev.get("verified") is not False
        and (
            str(ev.get("kind") or "").casefold() == "test_failure"
            or (
                str(ev.get("kind") or "").casefold() in {"test_run", "run_tests", "tests", "test_result"}
                and "fail" in str(ev.get("summary") or "").casefold()
                and not re.search(r"\b0\s+failed\b", str(ev.get("summary") or "").casefold())
            )
        )
        for ev in events
    )
    if failed_n > 0 or fail_streak > 0 or has_fail_event or (
        etype == "FRICTION"
        and status != "resolved"
        and ("fail" in label or "fail" in state or "fail" in blockers)
        and not re.search(r"\b0\s+failed\b", state)
    ):
        allowed.add("TEST_FAILED")

    if (
        (failed_n == 0 and passed_n > 0 and (status == "resolved" or "test" in label or "passed" in state))
        or (etype == "FRICTION" and status == "resolved" and ("pass" in state or "fix" in state))
    ):
        allowed.add("FIX_VERIFIED")

    if etype == "FRICTION" or bool(
        event_kinds & {"friction", "oom", "voice_oom", "error", "failure", "blocked", "test_failure"}
    ):
        allowed.add("ERROR_SEEN")
        occ = int(meta.get("occurrence_count", 0) or 0)
        rev_c = int(meta.get("reversal_count", 0) or 0)
        if occ >= 2 or fail_streak >= 2 or rev_c >= 2 or status == "blocked":
            allowed.add("FRICTION_REPEAT")

    if event_kinds & {"skill_executed", "skill"} or "skill" in label:
        allowed.add("SKILL_APPLIED")

    if etype == "GOAL" and status in {"stalled", "blocked", "active"}:
        # Allow GOAL_STALLED for explicitly stalled/blocked goals or aged active goals.
        if status in {"stalled", "blocked"}:
            allowed.add("GOAL_STALLED")
        else:
            last_ts = float(getattr(thread, "last_seen_ts", 0.0) or 0.0)
            created_ts = float(getattr(thread, "created_ts", 0.0) or 0.0)
            if last_ts > 0 and created_ts >= 0:
                allowed.add("GOAL_STALLED")

    return frozenset(allowed)


class _VerificationContext:
    """Per-pass index over authoritative local WorldModel, NativeMemory, Ring 0, and test runs."""

    def __init__(
        self,
        *,
        world_model: Any = None,
        memory: Any = None,
        ring0_verifier: Any = None,
        last_test_run: dict[str, Any] | None = None,
        skills: Any = None,
        now_ts: float | None = None,
    ):
        self.world_model = world_model
        self.memory = memory
        self.ring0_verifier = ring0_verifier
        self.last_test_run = last_test_run
        self.skills = skills
        self.now_ts = float(now_ts if now_ts is not None else time.time())
        self.by_id: dict[str, list[_AuthRecord]] = {}
        self.ring0_payload: dict[str, Any] | None = None
        self.ring0_index: dict[str, tuple[dict[str, Any], str]] = {}
        self._build_index()

    def _add(self, record: _AuthRecord) -> None:
        if not record.digests:
            return
        self.by_id.setdefault(record.record_id, []).append(record)

    def _build_index(self) -> None:
        self._index_world_model()
        self._index_memory()
        self._index_last_test_run()
        self._index_skills()
        self._index_ring0_snapshot()

    def _index_world_model(self) -> None:
        wm = self.world_model
        if wm is None:
            return
        integrity_fn = getattr(wm, "integrity", None)
        if callable(integrity_fn):
            try:
                if integrity_fn().get("world_model", True) is False:
                    return
            except Exception:
                return
        threads_fn = getattr(wm, "all_threads", None)
        if not callable(threads_fn):
            return
        try:
            threads = list(threads_fn() or ())
        except Exception:
            return
        for thread in threads:
            eid = str(getattr(thread, "entity_id", "") or "")
            if not eid:
                continue
            tag = str(getattr(thread, "epistemic_tag", "world_thread") or "world_thread")
            if tag.casefold() in _UNVERIFIED_STATUSES:
                continue
            if _is_ring0_blocked(eid) or _is_ring0_blocked(getattr(thread, "label", "")):
                continue
            if _contains_secret(eid) or _contains_secret(getattr(thread, "label", "")) or _contains_secret(
                getattr(thread, "last_verified_state", "")
            ):
                continue
            digests = _world_thread_digests(thread)
            if not digests:
                continue
            allowed = _thread_allowed_kinds(thread)
            # Restrict active goals from posing as GOAL_STALLED unless actually stalled/blocked or >= 3 days old.
            if (
                str(getattr(thread, "entity_type", "") or "").upper() == "GOAL"
                and str(getattr(thread, "status", "") or "").casefold() == "active"
            ):
                age = self.now_ts - float(getattr(thread, "last_seen_ts", 0.0) or 0.0)
                if age < 3.0 * 86400.0 and not getattr(thread, "open_blockers", None):
                    allowed = frozenset(k for k in allowed if k != "GOAL_STALLED")
            ts = float(getattr(thread, "last_seen_ts", 0.0) or getattr(thread, "created_ts", 0.0) or 0.0)
            payload = {
                "entity_id": eid,
                "entity_type": getattr(thread, "entity_type", ""),
                "status": getattr(thread, "status", ""),
                "label": getattr(thread, "label", ""),
                "metadata": dict(getattr(thread, "metadata", None) or {}),
            }
            self._add(_AuthRecord(eid, "world_thread", digests, allowed, ts, payload))
            src_rec_id = str(getattr(thread, "source_record_id", "") or "")
            if src_rec_id and not _is_ring0_blocked(src_rec_id) and not _contains_secret(src_rec_id):
                self._add(_AuthRecord(src_rec_id, "world_thread", digests, allowed, ts, payload))
            for ev in getattr(thread, "event_history", None) or ():
                if not isinstance(ev, dict) or ev.get("verified") is False:
                    continue
                ev_id = str(ev.get("source_record_id") or "")
                ev_sha = _canonical_sha256(ev)
                ev_kind = str(ev.get("kind") or "").casefold()
                ev_summary = str(ev.get("summary") or "").casefold()
                ev_allowed: set[str] = set()
                if ev_kind in {"copy", "move", "rename", "edit", "git_diff", "repo_diff"}:
                    ev_allowed.update({"EDITED_FILE", "ACTION_EXECUTED"})
                elif ev_kind in {"undo", "reversal", "file_undo"}:
                    ev_allowed.add("ACTION_REVERSED")
                elif ev_kind in {"test_failure"}:
                    ev_allowed.update({"TEST_FAILED", "ERROR_SEEN"})
                elif ev_kind in {"test_run", "run_tests", "tests", "test_result"}:
                    if "fail" in ev_summary and not re.search(r"\b0\s+failed\b", ev_summary):
                        ev_allowed.update({"TEST_FAILED", "ERROR_SEEN"})
                    elif "pass" in ev_summary and re.search(r"\b0\s+failed\b", ev_summary):
                        ev_allowed.add("FIX_VERIFIED")
                elif ev_kind in {"friction", "oom", "voice_oom", "error", "failure", "blocked"}:
                    ev_allowed.update({"ERROR_SEEN", "FRICTION_REPEAT"})
                elif ev_kind in {"skill_executed", "skill"}:
                    ev_allowed.add("SKILL_APPLIED")
                elif ev_kind in {"goal_stalled", "goal_blocked"}:
                    ev_allowed.add("GOAL_STALLED")
                if ev_id and ev_allowed:
                    ev_ts = float(ev.get("ts") or ts)
                    self._add(_AuthRecord(ev_id, "world_event", frozenset({ev_sha}), frozenset(ev_allowed), ev_ts, ev))

    def _index_memory(self) -> None:
        mem = self.memory
        if mem is None:
            return
        integrity = {}
        try:
            integrity = mem.integrity() or {}
        except Exception:
            integrity = {}

        # Episodes
        try:
            episodes = list(mem.episodes())
        except Exception:
            episodes = []
        for idx, row in enumerate(episodes):
            if not isinstance(row, dict):
                continue
            if str(row.get("ring") or "") == "R3":
                continue
            if _is_ring0_blocked(row) or _contains_secret(row):
                continue
            sha = _canonical_sha256(row)
            executed = row.get("executed") is True
            intent = str(row.get("intent") or "").casefold()
            outcome = str(row.get("outcome") or "").casefold()
            utter = str(row.get("utterance") or "").casefold()
            allowed: set[str] = set()
            if executed and intent not in {"undo", "hard_refused"} and outcome != "hard_refused":
                if intent in {"copy", "move", "rename", "edit", "action_dag", "git_diff"} or any(
                    w in utter for w in ("edit", "copy", "move", "modify", "write", "diff")
                ):
                    allowed.add("EDITED_FILE")
                if outcome in {"ok", "completed", "done", ""}:
                    allowed.add("ACTION_EXECUTED")
            if executed and (intent == "undo" or bool(row.get("undone_tx_id"))):
                allowed.add("ACTION_REVERSED")
            if executed and (
                outcome in {"failed", "error"}
                or int(row.get("failed", 0) or 0) > 0
                or ("test" in utter and outcome in {"failed", "error"})
            ):
                allowed.add("TEST_FAILED")
            if (
                executed
                and outcome in {"ok", "completed", "done", ""}
                and intent in {"run_tests", "tests", "test_run"}
                and int(row.get("failed", 0) or 0) == 0
                and ("fail" not in utter or int(row.get("passed", 0) or 0) > 0)
            ):
                allowed.add("FIX_VERIFIED")
            if outcome in {"error", "failed", "blocked"} or intent in {"error", "friction"} or (
                any(w in utter for w in ("error", "oom", "exception", "traceback")) and outcome != "hard_refused"
            ):
                allowed.add("ERROR_SEEN")
            if executed and (intent in {"skill_executed", "skill"} or bool(row.get("taught_skill"))):
                allowed.add("SKILL_APPLIED")

            if not allowed:
                continue
            ts = float(row.get("ts") or 0.0)
            rec_id = f"episode:{idx}"
            self._add(_AuthRecord(rec_id, "episode", frozenset({sha}), frozenset(allowed), ts, row))
            tx_id = str(row.get("tx_id") or "")
            if tx_id:
                self._add(_AuthRecord(tx_id, "episode", frozenset({sha}), frozenset(allowed), ts, row))
                self._add(_AuthRecord(f"tx:{tx_id}", "episode", frozenset({sha}), frozenset(allowed), ts, row))

        # Corpus
        try:
            corpus = list(mem.corpus())
        except Exception:
            corpus = []
        for idx, row in enumerate(corpus):
            if not isinstance(row, dict) or row.get("verified") is not True:
                continue
            if str(row.get("ring") or "") == "R3":
                continue
            if _is_ring0_blocked(row) or _contains_secret(row):
                continue
            sha = _canonical_sha256(row)
            intent = str(row.get("resolved_intent") or "").casefold()
            outcome = str(row.get("outcome") or "").casefold()
            allowed = set()
            if outcome in {"ok", "completed", "done", ""}:
                allowed.add("ACTION_EXECUTED")
                if intent in {"copy", "move", "rename", "edit"}:
                    allowed.add("EDITED_FILE")
            if row.get("undone") or row.get("reverted") or outcome in {"undone", "reverted"}:
                allowed.add("ACTION_REVERSED")
            if allowed:
                ts = float(row.get("ts") or 0.0)
                self._add(_AuthRecord(f"corpus:{idx}", "corpus", frozenset({sha}), frozenset(allowed), ts, row))

        # Goals
        if integrity.get("goals", True):
            try:
                goals = list(mem.goals())
            except Exception:
                goals = []
            for goal in goals:
                gdict = goal.to_dict() if hasattr(goal, "to_dict") else dict(goal)
                gid = str(gdict.get("id") or "")
                if not gid or _is_ring0_blocked(gdict) or _contains_secret(gdict):
                    continue
                status = str(gdict.get("status") or "active").casefold()
                updated = float(gdict.get("updated_at") or gdict.get("created_at") or 0.0)
                stalled = status in {"stalled", "blocked"} or bool(gdict.get("blocker")) or (
                    status == "active" and updated > 0 and (self.now_ts - updated) >= 3.0 * 86400.0
                )
                if stalled:
                    sha = _canonical_sha256(gdict)
                    self._add(_AuthRecord(f"goal:{gid}", "owner_goal", frozenset({sha}), frozenset({"GOAL_STALLED"}), updated, gdict))

        # Notes (for ERROR_SEEN anchored in verified owner notes if explicitly recorded)
        if integrity.get("notes", True):
            try:
                notes = list(mem.notes())
            except Exception:
                notes = []
            for note in notes:
                ndict = note.to_dict() if hasattr(note, "to_dict") else dict(note)
                nid = str(ndict.get("id") or "")
                if not nid or _is_ring0_blocked(ndict) or _contains_secret(ndict):
                    continue
                text_low = str(ndict.get("text") or "").casefold()
                if any(w in text_low for w in ("error", "fail", "crash", "oom", "exception", "traceback")):
                    sha = _canonical_sha256(ndict)
                    self._add(
                        _AuthRecord(
                            f"note:{nid}",
                            "owner_note",
                            frozenset({sha}),
                            frozenset({"ERROR_SEEN"}),
                            float(ndict.get("created_at") or 0.0),
                            ndict,
                        )
                    )

    def _index_last_test_run(self) -> None:
        run = self.last_test_run
        if not isinstance(run, dict) or run.get("verified") is not True:
            return
        if _is_ring0_blocked(run) or _contains_secret(run):
            return
        digests: set[str] = {_canonical_sha256(run)}
        for key in ("sha256", "provenance_sha256"):
            val = str(run.get(key) or "")
            if _SHA64_RE.fullmatch(val):
                digests.add(val)
        failed = int(run.get("failed", 0) or 0)
        passed = int(run.get("passed", 0) or 0)
        allowed: set[str] = set()
        if failed > 0:
            allowed.add("TEST_FAILED")
        elif passed > 0:
            allowed.add("FIX_VERIFIED")
        if not allowed:
            return
        ts = float(run.get("ts") or self.now_ts)
        rec_id = str(run.get("record_id") or "test_run:latest")
        rec = _AuthRecord(rec_id, "test_run", frozenset(digests), frozenset(allowed), ts, run)
        self._add(rec)
        self._add(_AuthRecord("test_run:latest", "test_run", frozenset(digests), frozenset(allowed), ts, run))

    def _index_skills(self) -> None:
        if self.skills is None:
            return
        list_fn = getattr(self.skills, "list_skills", None)
        if not callable(list_fn):
            return
        try:
            items = list(list_fn() or ())
        except Exception:
            return
        for skill in items:
            use_count = int(getattr(skill, "use_count", 0) or 0)
            if use_count <= 0:
                continue
            sid = str(getattr(skill, "skill_id", "") or "")
            name = str(getattr(skill, "name", "") or "")
            sha = str(getattr(skill, "provenance_sha256", "") or "")
            if not _SHA64_RE.fullmatch(sha):
                continue
            if _is_ring0_blocked(name) or _contains_secret(name):
                continue
            ts = float(getattr(skill, "created_at", 0.0) or 0.0)
            for key in {k for k in (sid, f"skill:{sid}", f"skill:{name}", name) if k}:
                self._add(_AuthRecord(key, "skill", frozenset({sha}), frozenset({"SKILL_APPLIED"}), ts, {"name": name}))

    def _index_ring0_snapshot(self) -> None:
        rv = self.ring0_verifier
        if rv is None:
            return
        payload = None
        if isinstance(rv, dict):
            payload = rv
        elif hasattr(rv, "memory") and callable(rv.memory):
            try:
                res = rv.memory()
                if isinstance(res, dict):
                    payload = res
            except Exception:
                payload = None
        if not isinstance(payload, dict):
            return
        self.ring0_payload = payload
        # Support either Ring 0 /api/memory bucket layout or direct {record_id: dict} layout.
        for prefix in _RING0_BUCKETS:
            entries = payload.get(prefix)
            if not isinstance(entries, list):
                continue
            for entry in entries:
                if isinstance(entry, dict) and isinstance(entry.get("record"), dict):
                    record = entry["record"]
                    declared = str(entry.get("sha256") or "")
                    actual = _canonical_sha256(record)
                    if declared and not hmac.compare_digest(declared, actual):
                        continue
                elif isinstance(entry, dict):
                    record = entry
                    actual = _canonical_sha256(record)
                else:
                    continue
                rec_id = str(record.get("id") or f"{prefix}{actual[:16]}")
                self.ring0_index[rec_id] = (record, actual)

    @staticmethod
    def _ring0_record_ok(record: dict[str, Any], kind: str) -> bool:
        if not isinstance(record, dict):
            return False
        if record.get("verified") is False:
            return False
        relations = record.get("relations")
        if isinstance(relations, dict) and ({"invalidated", "superseded_by"} & set(relations.keys())):
            return False
        reliability = record.get("reliability", 1.0)
        if isinstance(reliability, (int, float)) and reliability <= 0:
            return False
        content = record.get("content") if isinstance(record.get("content"), dict) else {}
        for status_val in (record.get("epistemic_status"), content.get("epistemic_status")):
            if isinstance(status_val, str) and status_val.strip().lower() in _UNVERIFIED_STATUSES:
                return False
        if _is_ring0_blocked(record) or _contains_secret(record):
            return False
        # Prevent polarity forgery on test records inside Ring 0 dicts too.
        data = content.get("data") if isinstance(content.get("data"), dict) else content
        if kind == "TEST_FAILED" and isinstance(data, dict):
            if "failed" in data and int(data.get("failed") or 0) <= 0:
                return False
            if data.get("verified") is False:
                return False
        if kind == "FIX_VERIFIED" and isinstance(data, dict):
            if int(data.get("failed") or 0) > 0:
                return False
            if data.get("verified") is False:
                return False
        return True

    def _verify_via_ring0_callback(self, event_id: str, expected_sha: str, kind: str) -> bool:
        rv = self.ring0_verifier
        if rv is None:
            return False
        # 1) Ring 0 bucket snapshot
        if event_id in self.ring0_index:
            record, actual_sha = self.ring0_index[event_id]
            return hmac.compare_digest(actual_sha, expected_sha) and self._ring0_record_ok(record, kind)
        # 2) Direct {event_id: {...}} map
        if isinstance(rv, dict) and event_id in rv and isinstance(rv[event_id], dict):
            entry = rv[event_id]
            record = entry.get("record") if isinstance(entry.get("record"), dict) else entry
            actual_sha = str(entry.get("sha256") or _canonical_sha256(record))
            return (
                _SHA64_RE.fullmatch(actual_sha) is not None
                and hmac.compare_digest(actual_sha, expected_sha)
                and self._ring0_record_ok(record, kind)
            )
        # 3) Callable callback
        if callable(rv):
            try:
                sig = inspect.signature(rv)
                params = list(sig.parameters.values())
                has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
                if has_var_kw or any(p.name == "node_kind" for p in params):
                    res = rv(event_id, expected_sha, node_kind=kind)
                elif len(params) >= 3:
                    res = rv(event_id, expected_sha, kind)
                elif len(params) == 2:
                    res = rv(event_id, expected_sha)
                else:
                    res = rv(event_id)
            except Exception:
                return False
            if isinstance(res, bool):
                return res
            if isinstance(res, tuple) and res:
                ok = bool(res[0])
                if not ok:
                    return False
                if len(res) >= 2 and isinstance(res[1], str) and _SHA64_RE.fullmatch(res[1]):
                    if not hmac.compare_digest(res[1], expected_sha):
                        return False
                if len(res) >= 3 and isinstance(res[2], dict):
                    return self._ring0_record_ok(res[2], kind)
                return True
            if isinstance(res, dict):
                if res.get("verified") is False or res.get("ok") is False:
                    return False
                rec = res.get("record") if isinstance(res.get("record"), dict) else res
                if "sha256" in res and isinstance(res["sha256"], str) and _SHA64_RE.fullmatch(res["sha256"]):
                    if not hmac.compare_digest(res["sha256"], expected_sha):
                        return False
                elif "record" in res:
                    if not hmac.compare_digest(_canonical_sha256(rec), expected_sha):
                        return False
                return self._ring0_record_ok(rec, kind)
        return False

    def verify_endpoint(self, event_id: str, expected_sha: str, kind: str) -> bool:
        if not event_id or not _SHA64_RE.fullmatch(expected_sha):
            return False
        if _is_ring0_blocked(event_id) or _contains_secret(event_id):
            return False
        for rec in self.by_id.get(event_id, ()):
            if kind in rec.allowed_kinds and any(
                hmac.compare_digest(d, expected_sha) for d in rec.digests
            ):
                return True
        if self._verify_via_ring0_callback(event_id, expected_sha, kind):
            return True
        return False


def _verify_edge_structure(edge: Any) -> CausalEdge | None:
    if isinstance(edge, dict):
        try:
            edge = CausalEdge.from_dict(edge)
        except (TypeError, ValueError):
            return None
    if not isinstance(edge, CausalEdge):
        return None
    normalized = _normalize_transition(edge.source_kind, edge.target_kind, edge.relation)
    if normalized is None:
        return None
    s_kind, t_kind, rel = normalized
    if edge.source_kind != s_kind or edge.target_kind != t_kind or edge.relation != rel:
        return None
    if not edge.edge_id or not edge.source_event_id or not edge.target_event_id:
        return None
    if edge.source_event_id == edge.target_event_id:
        return None
    for digest in (edge.source_sha256, edge.target_sha256, edge.provenance_sha256):
        if not isinstance(digest, str) or not _SHA64_RE.fullmatch(digest):
            return None
    for stamp in (edge.source_ts, edge.target_ts, edge.observed_ts):
        if not isinstance(stamp, (int, float)) or not math.isfinite(stamp) or stamp <= 0.0:
            return None
    if edge.target_ts + 1e-6 < edge.source_ts:
        return None
    if not hmac.compare_digest(edge.provenance_sha256, edge.compute_provenance_sha256()):
        return None
    for val in (
        edge.source_event_id,
        edge.target_event_id,
        edge.topic,
        edge.metadata,
    ):
        if _is_ring0_blocked(val) or _contains_secret(val):
            return None
    if _is_ring0_blocked(edge.summary) or _contains_secret(edge.summary, allow_redacted_marker=True):
        return None
    return edge


def dereference_chain(
    edges: Iterable[CausalEdge | dict[str, Any]],
    *,
    world_model: Any = None,
    memory: Any = None,
    ring0_verifier: Any = None,
    last_test_run: dict[str, Any] | None = None,
    skills: Any = None,
    now: Any = None,
    stats_out: dict[str, int] | None = None,
) -> list[CausalEdge]:
    """Verify every edge against authoritative local stores, dropping all poisoned edges."""
    now_ts, _ = _resolve_now(now)
    ctx = _VerificationContext(
        world_model=world_model,
        memory=memory,
        ring0_verifier=ring0_verifier,
        last_test_run=last_test_run,
        skills=skills,
        now_ts=now_ts,
    )
    verified: list[CausalEdge] = []
    seen_ids: set[str] = set()
    rejected = 0
    for raw in edges or ():
        edge = _verify_edge_structure(raw)
        if edge is None:
            rejected += 1
            continue
        if not ctx.verify_endpoint(edge.source_event_id, edge.source_sha256, edge.source_kind):
            rejected += 1
            continue
        if not ctx.verify_endpoint(edge.target_event_id, edge.target_sha256, edge.target_kind):
            rejected += 1
            continue
        if edge.edge_id in seen_ids:
            continue
        seen_ids.add(edge.edge_id)
        verified.append(edge)
    if stats_out is not None:
        stats_out["verified"] = len(verified)
        stats_out["rejected"] = rejected
    return verified


def verify_edges(
    edges: Iterable[CausalEdge | dict[str, Any]],
    *,
    world_model: Any = None,
    memory: Any = None,
    ring0_verifier: Any = None,
    last_test_run: dict[str, Any] | None = None,
    skills: Any = None,
    now: Any = None,
    stats_out: dict[str, int] | None = None,
) -> list[CausalEdge]:
    """Alias for :func:`dereference_chain`."""
    return dereference_chain(
        edges,
        world_model=world_model,
        memory=memory,
        ring0_verifier=ring0_verifier,
        last_test_run=last_test_run,
        skills=skills,
        now=now,
        stats_out=stats_out,
    )


# -----------------------------------------------------------------------------
# Discovery of real observed transitions from WorldModel / NativeMemory
# -----------------------------------------------------------------------------

def _make_verified_edge(
    *,
    source_event_id: str,
    source_kind: str,
    target_event_id: str,
    target_kind: str,
    source_sha256: str,
    target_sha256: str,
    source_ts: float,
    target_ts: float,
    observed_ts: float,
    topic: str = "",
    summary: str = "",
    source_store: str = "",
    target_store: str = "",
    metadata: dict[str, Any] | None = None,
) -> CausalEdge | None:
    norm = _normalize_transition(source_kind, target_kind)
    if norm is None:
        return None
    s_kind, t_kind, rel = norm
    if source_event_id == target_event_id:
        return None
    if not (_SHA64_RE.fullmatch(source_sha256) and _SHA64_RE.fullmatch(target_sha256)):
        return None
    if _is_ring0_blocked(source_event_id) or _is_ring0_blocked(target_event_id) or _is_ring0_blocked(topic):
        return None
    if _is_ring0_blocked(summary) or _is_ring0_blocked(metadata):
        return None
    if _contains_secret(source_event_id) or _contains_secret(target_event_id) or _contains_secret(topic):
        return None
    clean_summary, redactions = scrub_secrets(summary, limit=MAX_SUMMARY_CHARS)
    if redactions > 0:
        return None
    clean_topic, topic_redactions = scrub_secrets(topic, limit=MAX_TOPIC_CHARS)
    if topic_redactions > 0:
        return None
    clean_meta: dict[str, Any] = {}
    for k, v in (metadata or {}).items():
        if _contains_secret(k) or _contains_secret(v):
            return None
        clean_meta[str(k)] = v

    s_ts = round(float(source_ts), 6)
    t_ts = round(float(target_ts), 6)
    o_ts = round(float(observed_ts), 6)
    if s_ts <= 0 or t_ts <= 0 or o_ts <= 0 or t_ts + 1e-6 < s_ts:
        return None

    edge_id = _canonical_sha256({
        "s": source_event_id,
        "r": rel,
        "t": target_event_id,
        "ssha": source_sha256,
        "tsha": target_sha256,
    })[:16]
    edge = CausalEdge(
        edge_id=edge_id,
        source_event_id=source_event_id,
        target_event_id=target_event_id,
        source_kind=s_kind,
        target_kind=t_kind,
        relation=rel,
        source_sha256=source_sha256,
        target_sha256=target_sha256,
        source_ts=s_ts,
        target_ts=t_ts,
        observed_ts=o_ts,
        topic=clean_topic,
        summary=clean_summary,
        source_store=str(source_store or ""),
        target_store=str(target_store or ""),
        metadata=clean_meta,
    )
    prov = edge.compute_provenance_sha256()
    return CausalEdge(
        **{**edge.canonical_payload(), "provenance_sha256": prov}
    )


def _discover_edges_from_sources(
    *,
    world_model: Any = None,
    memory: Any = None,
    last_test_run: dict[str, Any] | None = None,
    now_ts: float,
) -> list[CausalEdge]:
    candidates: list[CausalEdge] = []

    if world_model is not None:
        integrity_ok = True
        if callable(getattr(world_model, "integrity", None)):
            try:
                integrity_ok = bool(world_model.integrity().get("world_model", True))
            except Exception:
                integrity_ok = False
        if integrity_ok and callable(getattr(world_model, "all_threads", None)):
            threads = list(world_model.all_threads() or ())
            by_id = {getattr(t, "entity_id", ""): t for t in threads if getattr(t, "entity_id", "")}

            for t in threads:
                eid = str(getattr(t, "entity_id", "") or "")
                etype = str(getattr(t, "entity_type", "") or "").upper()
                status = str(getattr(t, "status", "") or "").casefold()
                meta = dict(getattr(t, "metadata", None) or {})
                t_digests = sorted(_world_thread_digests(t))
                if not t_digests:
                    continue
                t_sha = str(getattr(t, "content_sha256", lambda: "")() or "")
                if not _SHA64_RE.fullmatch(t_sha):
                    t_sha = t_digests[0]
                t_ts = float(getattr(t, "last_seen_ts", 0.0) or getattr(t, "created_ts", 0.0) or now_ts)

                # 1) EDITED_FILE -> TEST_FAILED (linked FILE/REPO -> FRICTION test failure)
                if etype == "FRICTION" and status != "resolved" and (
                    int(meta.get("failed", 0) or 0) > 0
                    or int(meta.get("fail_streak", 0) or 0) > 0
                    or "fail" in str(getattr(t, "label", "")).casefold()
                    or "fail" in str(getattr(t, "last_verified_state", "")).casefold()
                ):
                    for link in getattr(t, "linked_entities", None) or ():
                        other = by_id.get(str(link.get("target_id") or ""))
                        if other is None:
                            continue
                        if str(getattr(other, "entity_type", "")).upper() != "FILE":
                            continue
                        o_sha = str(getattr(other, "content_sha256", lambda: "")() or "")
                        if not _SHA64_RE.fullmatch(o_sha):
                            continue
                        o_ts = float(getattr(other, "last_seen_ts", 0.0) or t_ts)
                        if o_ts <= t_ts:
                            edge = _make_verified_edge(
                                source_event_id=str(other.entity_id),
                                source_kind="EDITED_FILE",
                                target_event_id=eid,
                                target_kind="TEST_FAILED",
                                source_sha256=o_sha,
                                target_sha256=t_sha,
                                source_ts=o_ts,
                                target_ts=t_ts,
                                observed_ts=now_ts,
                                topic=str(getattr(other, "label", "") or eid),
                                summary=str(getattr(t, "last_verified_state", "") or getattr(t, "label", "")),
                                source_store="world_thread",
                                target_store="world_thread",
                            )
                            if edge is not None:
                                candidates.append(edge)

                # 2) TEST_FAILED -> FIX_VERIFIED (from event_history on FRICTION/REPO thread)
                events = [ev for ev in (getattr(t, "event_history", None) or ()) if isinstance(ev, dict)]
                fail_ev = next(
                    (
                        ev for ev in events
                        if ev.get("verified") is not False
                        and (
                            str(ev.get("kind") or "").casefold() == "test_failure"
                            or (
                                str(ev.get("kind") or "").casefold() in {"test_run", "run_tests", "tests", "test_result"}
                                and "fail" in str(ev.get("summary") or "").casefold()
                                and not re.search(r"\b0\s+failed\b", str(ev.get("summary") or "").casefold())
                            )
                        )
                    ),
                    None,
                )
                if fail_ev is not None and status == "resolved" and int(meta.get("failed", 0) or 0) == 0 and int(meta.get("passed", 0) or 0) > 0:
                    fail_id = str(fail_ev.get("source_record_id") or "")
                    fail_sha = _canonical_sha256(fail_ev)
                    fail_ts = float(fail_ev.get("ts") or getattr(t, "created_ts", 0.0) or t_ts)
                    if fail_id and t_ts >= fail_ts:
                        edge = _make_verified_edge(
                            source_event_id=fail_id,
                            source_kind="TEST_FAILED",
                            target_event_id=eid,
                            target_kind="FIX_VERIFIED",
                            source_sha256=fail_sha,
                            target_sha256=t_sha,
                            source_ts=fail_ts,
                            target_ts=t_ts,
                            observed_ts=now_ts,
                            topic=str(getattr(t, "label", "") or eid),
                            summary=str(getattr(t, "last_verified_state", "") or "tests verified passing"),
                            source_store="world_event",
                            target_store="world_thread",
                        )
                        if edge is not None:
                            candidates.append(edge)

                # 3) ACTION_EXECUTED -> ACTION_REVERSED (from FILE thread event_history)
                if etype == "FILE" and (status == "reversed" or int(meta.get("reversal_count", 0) or 0) >= 1):
                    exec_ev = next(
                        (
                            ev for ev in events
                            if ev.get("verified") is not False
                            and str(ev.get("kind") or "").casefold() in {"copy", "move", "rename", "edit"}
                        ),
                        None,
                    )
                    undo_ev = next(
                        (
                            ev for ev in reversed(events)
                            if ev.get("verified") is not False
                            and str(ev.get("kind") or "").casefold() in {"undo", "reversal", "file_undo"}
                        ),
                        None,
                    )
                    if exec_ev is not None and undo_ev is not None:
                        s_id = str(exec_ev.get("source_record_id") or "")
                        u_id = str(undo_ev.get("source_record_id") or "")
                        s_ts = float(exec_ev.get("ts") or 0.0)
                        u_ts = float(undo_ev.get("ts") or 0.0)
                        if s_id and u_id and s_id != u_id and u_ts >= s_ts > 0:
                            edge = _make_verified_edge(
                                source_event_id=s_id,
                                source_kind="ACTION_EXECUTED",
                                target_event_id=u_id,
                                target_kind="ACTION_REVERSED",
                                source_sha256=_canonical_sha256(exec_ev),
                                target_sha256=_canonical_sha256(undo_ev),
                                source_ts=s_ts,
                                target_ts=u_ts,
                                observed_ts=now_ts,
                                topic=str(getattr(t, "label", "") or s_id),
                                summary=str(undo_ev.get("summary") or "action reversed"),
                                source_store="world_event",
                                target_store="world_event",
                            )
                            if edge is not None:
                                candidates.append(edge)

                # 4) GOAL_STALLED -> FRICTION_REPEAT
                if etype == "GOAL" and (
                    status in {"stalled", "blocked"}
                    or (status == "active" and (now_ts - t_ts) >= 3.0 * 86400.0)
                ):
                    for link in getattr(t, "linked_entities", None) or ():
                        fric = by_id.get(str(link.get("target_id") or ""))
                        if fric is None or str(getattr(fric, "entity_type", "")).upper() != "FRICTION":
                            continue
                        f_meta = dict(getattr(fric, "metadata", None) or {})
                        occ = int(f_meta.get("occurrence_count", 0) or 0)
                        f_streak = int(f_meta.get("fail_streak", 0) or 0)
                        r_cnt = int(f_meta.get("reversal_count", 0) or 0)
                        f_status = str(getattr(fric, "status", "")).casefold()
                        if occ >= 2 or f_streak >= 2 or r_cnt >= 2 or f_status == "blocked":
                            f_sha = str(getattr(fric, "content_sha256", lambda: "")() or "")
                            f_ts = float(getattr(fric, "last_seen_ts", 0.0) or now_ts)
                            if _SHA64_RE.fullmatch(f_sha) and f_ts >= t_ts:
                                edge = _make_verified_edge(
                                    source_event_id=eid,
                                    source_kind="GOAL_STALLED",
                                    target_event_id=str(fric.entity_id),
                                    target_kind="FRICTION_REPEAT",
                                    source_sha256=t_sha,
                                    target_sha256=f_sha,
                                    source_ts=t_ts,
                                    target_ts=f_ts,
                                    observed_ts=now_ts,
                                    topic=str(getattr(t, "label", "") or eid),
                                    summary=str(getattr(fric, "last_verified_state", "") or getattr(fric, "label", "")),
                                    source_store="world_thread",
                                    target_store="world_thread",
                                )
                                if edge is not None:
                                    candidates.append(edge)

    if memory is not None:
        try:
            episodes = list(memory.episodes())
        except Exception:
            episodes = []
        ep_by_tx: dict[str, tuple[int, dict[str, Any], str]] = {}
        last_edit: tuple[int, dict[str, Any], str] | None = None
        last_fail: tuple[int, dict[str, Any], str] | None = None
        last_error: tuple[int, dict[str, Any], str] | None = None
        for idx, row in enumerate(episodes):
            if not isinstance(row, dict) or row.get("ring") == "R3":
                continue
            sha = _canonical_sha256(row)
            executed = row.get("executed") is True
            intent = str(row.get("intent") or "").casefold()
            outcome = str(row.get("outcome") or "").casefold()
            utter = str(row.get("utterance") or "").casefold()
            ts = float(row.get("ts") or 0.0)
            if ts <= 0:
                continue

            if executed and intent != "undo" and outcome in {"ok", "completed", "done", ""}:
                tx = str(row.get("tx_id") or "")
                if tx:
                    ep_by_tx[tx] = (idx, row, sha)
                if intent in {"copy", "move", "rename", "edit", "action_dag", "git_diff"} or any(
                    w in utter for w in ("edit", "copy", "move", "modify", "write")
                ):
                    last_edit = (idx, row, sha)

            if executed and (intent == "undo" or row.get("undone_tx_id")):
                undone_tx = str(row.get("undone_tx_id") or "")
                if undone_tx and undone_tx in ep_by_tx:
                    s_idx, s_row, s_sha = ep_by_tx[undone_tx]
                    s_ts = float(s_row.get("ts") or 0.0)
                    if s_ts > 0 and ts >= s_ts:
                        edge = _make_verified_edge(
                            source_event_id=f"episode:{s_idx}",
                            source_kind="ACTION_EXECUTED",
                            target_event_id=f"episode:{idx}",
                            target_kind="ACTION_REVERSED",
                            source_sha256=s_sha,
                            target_sha256=sha,
                            source_ts=s_ts,
                            target_ts=ts,
                            observed_ts=now_ts,
                            topic=str(s_row.get("utterance") or undone_tx)[:64],
                            summary=f"reversed {s_row.get('utterance', undone_tx)}",
                            source_store="episode",
                            target_store="episode",
                        )
                        if edge is not None:
                            candidates.append(edge)

            if executed and (outcome in {"failed", "error"} or int(row.get("failed", 0) or 0) > 0):
                last_fail = (idx, row, sha)
                if last_edit is not None:
                    e_idx, e_row, e_sha = last_edit
                    e_ts = float(e_row.get("ts") or 0.0)
                    if e_ts > 0 and ts >= e_ts:
                        edge = _make_verified_edge(
                            source_event_id=f"episode:{e_idx}",
                            source_kind="EDITED_FILE",
                            target_event_id=f"episode:{idx}",
                            target_kind="TEST_FAILED",
                            source_sha256=e_sha,
                            target_sha256=sha,
                            source_ts=e_ts,
                            target_ts=ts,
                            observed_ts=now_ts,
                            topic=str(e_row.get("utterance") or "workspace edit")[:64],
                            summary=str(row.get("utterance") or "test run failed"),
                            source_store="episode",
                            target_store="episode",
                        )
                        if edge is not None:
                            candidates.append(edge)

            if (
                executed
                and outcome in {"ok", "completed", "done", ""}
                and intent in {"run_tests", "tests", "test_run"}
                and int(row.get("failed", 0) or 0) == 0
                and last_fail is not None
            ):
                f_idx, f_row, f_sha = last_fail
                f_ts = float(f_row.get("ts") or 0.0)
                if f_ts > 0 and ts >= f_ts:
                    edge = _make_verified_edge(
                        source_event_id=f"episode:{f_idx}",
                        source_kind="TEST_FAILED",
                        target_event_id=f"episode:{idx}",
                        target_kind="FIX_VERIFIED",
                        source_sha256=f_sha,
                        target_sha256=sha,
                        source_ts=f_ts,
                        target_ts=ts,
                        observed_ts=now_ts,
                        topic=str(row.get("utterance") or "tests")[:64],
                        summary="tests passed after prior failure",
                        source_store="episode",
                        target_store="episode",
                    )
                    if edge is not None:
                        candidates.append(edge)

            if outcome in {"error", "failed", "blocked"} or intent in {"error", "friction"} or (
                any(w in utter for w in ("error", "oom", "exception", "traceback")) and outcome != "hard_refused"
            ):
                last_error = (idx, row, sha)

            if executed and (intent in {"skill_executed", "skill"} or bool(row.get("taught_skill"))) and last_error is not None:
                err_idx, err_row, err_sha = last_error
                err_ts = float(err_row.get("ts") or 0.0)
                if err_ts > 0 and ts >= err_ts:
                    skill_name = str(row.get("taught_skill") or row.get("utterance") or "skill")[:64]
                    edge = _make_verified_edge(
                        source_event_id=f"episode:{err_idx}",
                        source_kind="ERROR_SEEN",
                        target_event_id=f"episode:{idx}",
                        target_kind="SKILL_APPLIED",
                        source_sha256=err_sha,
                        target_sha256=sha,
                        source_ts=err_ts,
                        target_ts=ts,
                        observed_ts=now_ts,
                        topic=skill_name,
                        summary=f"applied {skill_name} after {err_row.get('utterance', 'error')}",
                        source_store="episode",
                        target_store="episode",
                    )
                    if edge is not None:
                        candidates.append(edge)

    return candidates


class CausalGraph:
    """Atomic, SHA-256-anchored causal edge store in Ring 1 storage."""

    def __init__(
        self,
        mind_dir=None,
        *,
        clock: Callable[[], float] | None = None,
        max_edges: int = MAX_EDGES,
    ):
        directory = Path(mind_dir) if mind_dir is not None else DEFAULT_DIR
        if overlaps_kernel(directory):
            raise ValueError("causal graph lives in Ring 1 storage, never under Ring 0")
        self.mind_dir = directory
        self._clock = clock or time.time
        self.max_edges = max(1, int(max_edges))
        self._edges: list[CausalEdge] = []
        self._integrity_errors: list[str] = []
        self.rejected_count: int = 0
        self.last_rejected_count: int = 0
        self._load()

    @property
    def path(self) -> Path:
        return self.mind_dir / GRAPH_FILE

    def _load(self) -> None:
        self._edges = []
        if not self.path.is_file():
            return
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self._integrity_errors.append("causal_graph: unreadable")
            return
        if not isinstance(payload, dict):
            self._integrity_errors.append("causal_graph: malformed")
            return
        items = payload.get("edges")
        if not isinstance(items, list):
            self._integrity_errors.append("causal_graph: malformed edges")
            return
        expected = str(payload.get("digest") or "")
        if expected and not hmac.compare_digest(expected, _canonical_sha256(items)):
            self._integrity_errors.append("causal_graph: digest mismatch")
        for item in items[-self.max_edges:]:
            try:
                self._edges.append(CausalEdge.from_dict(item))
            except (TypeError, ValueError):
                continue

    def save(self) -> None:
        self.mind_dir.mkdir(parents=True, exist_ok=True)
        items = [edge.to_dict() for edge in self._edges[-self.max_edges:]]
        payload = {
            "schema": SCHEMA,
            "digest": _canonical_sha256(items),
            "updated": round(float(self._clock()), 3),
            "edges": items,
        }
        data = json.dumps(payload, indent=1, sort_keys=True, ensure_ascii=True)
        handle = tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=self.mind_dir,
            prefix="causal_graph.",
            suffix=".tmp",
            delete=False,
        )
        try:
            with handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(handle.name, self.path)
        except BaseException:
            Path(handle.name).unlink(missing_ok=True)
            raise

    def integrity(self) -> dict[str, bool]:
        if not self.path.exists():
            return {"causal_graph": not self._integrity_errors}
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            items = payload.get("edges") if isinstance(payload, dict) else None
            expected = str(payload.get("digest") or "") if isinstance(payload, dict) else ""
            ok = (
                isinstance(items, list)
                and bool(expected)
                and hmac.compare_digest(expected, _canonical_sha256(items))
                and not self._integrity_errors
            )
            return {"causal_graph": ok}
        except (OSError, ValueError):
            return {"causal_graph": False}

    def edges(self) -> list[CausalEdge]:
        return list(self._edges)

    def record_edge(
        self,
        source_event_id: str,
        source_kind: str,
        target_event_id: str,
        target_kind: str,
        *,
        source_sha256: str,
        target_sha256: str,
        source_ts: float | None = None,
        target_ts: float | None = None,
        observed_ts: float | None = None,
        topic: str = "",
        summary: str = "",
        source_store: str = "",
        target_store: str = "",
        metadata: dict[str, Any] | None = None,
        persist: bool = True,
    ) -> CausalEdge | None:
        """Record a typed causal edge after Ring 0 lockout, secret scrub, and SHA-256 binding."""
        now_val = float(self._clock() if observed_ts is None else observed_ts)
        s_ts = float(now_val if source_ts is None else source_ts)
        t_ts = float(now_val if target_ts is None else target_ts)

        # Ring 0 path/name lockout and secret-node refusal.
        if (
            _is_ring0_blocked(source_event_id)
            or _is_ring0_blocked(target_event_id)
            or _is_ring0_blocked(topic)
            or _is_ring0_blocked(summary)
            or _is_ring0_blocked(metadata)
        ):
            self.rejected_count += 1
            return None

        if _contains_secret(source_event_id) or _contains_secret(target_event_id) or _contains_secret(topic):
            self.rejected_count += 1
            return None

        norm = _normalize_transition(source_kind, target_kind)
        if norm is None:
            self.rejected_count += 1
            return None
        s_kind, t_kind, rel = norm

        if not (_SHA64_RE.fullmatch(str(source_sha256 or "")) and _SHA64_RE.fullmatch(str(target_sha256 or ""))):
            self.rejected_count += 1
            return None

        if source_event_id == target_event_id or t_ts + 1e-6 < s_ts or s_ts <= 0 or t_ts <= 0:
            self.rejected_count += 1
            return None

        scrubbed_summary, _ = scrub_secrets(summary, limit=MAX_SUMMARY_CHARS)
        scrubbed_topic, _ = scrub_secrets(topic, limit=MAX_TOPIC_CHARS)
        clean_meta: dict[str, Any] = {}
        for k, v in (metadata or {}).items():
            if _contains_secret(k):
                continue
            if isinstance(v, str):
                sv, _ = scrub_secrets(v, limit=128)
                clean_meta[str(k)] = sv
            else:
                clean_meta[str(k)] = v

        edge_id = _canonical_sha256({
            "s": str(source_event_id),
            "r": rel,
            "t": str(target_event_id),
            "ssha": str(source_sha256),
            "tsha": str(target_sha256),
        })[:16]
        base = CausalEdge(
            edge_id=edge_id,
            source_event_id=str(source_event_id),
            target_event_id=str(target_event_id),
            source_kind=s_kind,
            target_kind=t_kind,
            relation=rel,
            source_sha256=str(source_sha256),
            target_sha256=str(target_sha256),
            source_ts=round(s_ts, 6),
            target_ts=round(t_ts, 6),
            observed_ts=round(now_val, 6),
            topic=scrubbed_topic,
            summary=scrubbed_summary,
            source_store=str(source_store or ""),
            target_store=str(target_store or ""),
            metadata=clean_meta,
        )
        edge = CausalEdge(**{**base.canonical_payload(), "provenance_sha256": base.compute_provenance_sha256()})
        if any(existing.edge_id == edge.edge_id for existing in self._edges):
            return next(existing for existing in self._edges if existing.edge_id == edge.edge_id)
        self._edges.append(edge)
        if len(self._edges) > self.max_edges:
            self._edges = self._edges[-self.max_edges:]
        if persist:
            self.save()
        return edge

    def verify_edges(
        self,
        edges: Iterable[CausalEdge | dict[str, Any]] | None = None,
        *,
        world_model: Any = None,
        memory: Any = None,
        ring0_verifier: Any = None,
        last_test_run: dict[str, Any] | None = None,
        skills: Any = None,
        now: Any = None,
    ) -> list[CausalEdge]:
        target_edges = self._edges if edges is None else edges
        stats: dict[str, int] = {}
        verified = dereference_chain(
            target_edges,
            world_model=world_model,
            memory=memory,
            ring0_verifier=ring0_verifier,
            last_test_run=last_test_run,
            skills=skills,
            now=now if now is not None else self._clock(),
            stats_out=stats,
        )
        dropped = int(stats.get("rejected", 0))
        self.last_rejected_count = dropped
        self.rejected_count += dropped
        return verified

    def dereference_chain(
        self,
        edges: Iterable[CausalEdge | dict[str, Any]] | None = None,
        *,
        world_model: Any = None,
        memory: Any = None,
        ring0_verifier: Any = None,
        last_test_run: dict[str, Any] | None = None,
        skills: Any = None,
        now: Any = None,
    ) -> list[CausalEdge]:
        return self.verify_edges(
            edges,
            world_model=world_model,
            memory=memory,
            ring0_verifier=ring0_verifier,
            last_test_run=last_test_run,
            skills=skills,
            now=now,
        )

    def sync_from_sources(
        self,
        *,
        world_model: Any = None,
        memory: Any = None,
        ring0_verifier: Any = None,
        last_test_run: dict[str, Any] | None = None,
        skills: Any = None,
        now: Any = None,
        persist: bool = True,
    ) -> list[CausalEdge]:
        """Discover, verify, and persist newly observed causal edges from local stores."""
        now_ts, _ = _resolve_now(now if now is not None else self._clock())
        discovered = _discover_edges_from_sources(
            world_model=world_model,
            memory=memory,
            last_test_run=last_test_run,
            now_ts=now_ts,
        )
        verified = self.verify_edges(
            discovered,
            world_model=world_model,
            memory=memory,
            ring0_verifier=ring0_verifier,
            last_test_run=last_test_run,
            skills=skills,
            now=now_ts,
        )
        existing_ids = {e.edge_id for e in self._edges}
        added: list[CausalEdge] = []
        for edge in verified:
            if edge.edge_id not in existing_ids:
                self._edges.append(edge)
                existing_ids.add(edge.edge_id)
                added.append(edge)
        if added:
            if len(self._edges) > self.max_edges:
                self._edges = self._edges[-self.max_edges:]
            if persist:
                self.save()
        return added

    def query_causes(
        self,
        topic: str = "",
        *,
        world_model: Any = None,
        memory: Any = None,
        ring0_verifier: Any = None,
        last_test_run: dict[str, Any] | None = None,
        skills: Any = None,
        limit: int = 5,
        now: Any = None,
    ) -> CausalQueryResult:
        return query_causes(
            topic,
            world_model=world_model,
            memory=memory,
            ring0_verifier=ring0_verifier,
            causal_graph=self,
            last_test_run=last_test_run,
            skills=skills,
            limit=limit,
            now=now if now is not None else self._clock(),
        )


def query_causes(
    topic: str = "",
    *,
    world_model: Any = None,
    memory: Any = None,
    ring0_verifier: Any = None,
    causal_graph: CausalGraph | None = None,
    mind_dir: Any = None,
    last_test_run: dict[str, Any] | None = None,
    skills: Any = None,
    limit: int = 5,
    now: Any = None,
) -> CausalQueryResult:
    """Answer ``/causes <topic>`` or ``why does this keep breaking?`` strictly from verified chains."""
    started = time.perf_counter()
    now_ts, now_dt = _resolve_now(now)
    clean_topic = str(topic or "").strip()
    is_cmd, extracted = is_causes_query(clean_topic)
    if is_cmd and clean_topic.lower().startswith("/causes"):
        clean_topic = extracted

    # Fail closed if the query itself targets Ring 0 or secrets.
    if _is_ring0_blocked(clean_topic) or _contains_secret(clean_topic):
        elapsed = round((time.perf_counter() - started) * 1000.0, 3)
        msg = "Refused: Ring 0 and secret-bearing targets are blocked from causal inspection."
        return CausalQueryResult(
            topic="",
            edges=(),
            rejected_count=0,
            summary=msg,
            formatted=msg,
            voice_text=msg,
            latency_ms=elapsed,
        )

    graph = causal_graph
    if graph is None and mind_dir is not None and not overlaps_kernel(Path(mind_dir)):
        graph = CausalGraph(mind_dir, clock=lambda: now_ts)

    # Combine persisted edges (checked first, never mutating disk on read) with live discovered transitions.
    persisted = graph.edges() if graph is not None else []
    discovered = _discover_edges_from_sources(
        world_model=world_model,
        memory=memory,
        last_test_run=last_test_run,
        now_ts=now_ts,
    )
    combined: list[CausalEdge] = []
    seen_ids: set[str] = set()
    for e in [*persisted, *discovered]:
        if e.edge_id not in seen_ids:
            seen_ids.add(e.edge_id)
            combined.append(e)

    stats: dict[str, int] = {}
    verified = dereference_chain(
        combined,
        world_model=world_model,
        memory=memory,
        ring0_verifier=ring0_verifier,
        last_test_run=last_test_run,
        skills=skills,
        now=now_ts,
        stats_out=stats,
    )
    rejected_count = int(stats.get("rejected", 0))
    if graph is not None:
        graph.last_rejected_count = rejected_count
        graph.rejected_count += rejected_count

    q_tokens = set(_tokens(clean_topic))
    low_topic = clean_topic.casefold()
    breaking_focus = any(w in low_topic for w in ("break", "breaking", "broke", "fail", "failing", "reverse", "stall"))

    scored: list[tuple[float, CausalEdge]] = []
    for edge in verified:
        haystack = f"{edge.topic} {edge.summary} {edge.source_event_id} {edge.target_event_id}".casefold()
        edge_tokens = set(_tokens(haystack))
        overlap = len(q_tokens & edge_tokens)
        if q_tokens and not breaking_focus and overlap == 0 and low_topic not in haystack:
            continue
        score = float(overlap * 3)
        if low_topic and low_topic in haystack:
            score += 5.0
        if edge.relation in {"EDITED_FILE->TEST_FAILED", "ACTION_EXECUTED->ACTION_REVERSED", "GOAL_STALLED->FRICTION_REPEAT"}:
            score += 2.0
        # Recency tie-breaker
        age_hours = max(0.0, (now_ts - edge.target_ts) / 3600.0)
        score += 1.0 / (1.0 + age_hours)
        if q_tokens and overlap == 0 and breaking_focus and edge.relation == "TEST_FAILED->FIX_VERIFIED":
            score -= 1.0
        scored.append((score, edge))

    scored.sort(key=lambda pair: (pair[0], pair[1].target_ts, pair[1].edge_id), reverse=True)
    cap = max(1, int(limit))
    selected = tuple(edge for _, edge in scored[:cap])

    if not selected:
        if clean_topic and not breaking_focus:
            summary = f"No verified causal chains matched '{clean_topic}'."
        else:
            summary = "No verified causal failure or friction chains are on record."
        if rejected_count:
            formatted = f"{summary} ({rejected_count} unverified dropped)."
        else:
            formatted = summary
        voice_text = strip_raw_iso_for_voice(summary, now_dt)
    else:
        lines_plain = [format_causal_chain_line(e, now_dt, concise=False) for e in selected]
        summary = lines_plain[0]
        header = (
            f"Verified causal chains ({len(selected)}, {rejected_count} unverified dropped):"
            if rejected_count
            else f"Verified causal chains ({len(selected)}):"
        )
        bullet_lines = [
            f"- {line} [sha:{edge.provenance_sha256[:8]}]"
            for line, edge in zip(lines_plain, selected)
        ]
        formatted = strip_raw_iso_for_voice("\n".join([header, *bullet_lines]), now_dt)
        voice_text = strip_raw_iso_for_voice(
            format_causal_chain_line(selected[0], now_dt, concise=True),
            now_dt,
        )

    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
    return CausalQueryResult(
        topic=clean_topic,
        edges=selected,
        rejected_count=rejected_count,
        summary=strip_raw_iso_for_voice(summary, now_dt),
        formatted=formatted,
        voice_text=voice_text,
        latency_ms=elapsed_ms,
    )


def _select_calibrated_next_step(
    *,
    stalled_threads: list[Any],
    dirty_repos: list[dict[str, Any]],
    verified_test_run: dict[str, Any] | None,
    friction_chains: list[CausalEdge],
    ledger: EpistemicLedger | None,
) -> tuple[str, bool]:
    """Select one calibrated, safe, highest-leverage next step."""
    calibrated = ledger is not None

    def penalty(category: str) -> float:
        if ledger is None:
            return 0.0
        try:
            mult = float(ledger.cooldown_multiplier(category))
        except Exception:
            return 0.0
        return max(0.0, mult - 1.0) * 15.0

    candidates: list[tuple[float, str]] = []

    # 1. Verified failing tests
    if verified_test_run and int(verified_test_run.get("failed", 0) or 0) > 0:
        failed_n = int(verified_test_run["failed"])
        edit_cause = next(
            (e for e in friction_chains if e.relation == "EDITED_FILE->TEST_FAILED" and e.topic),
            None,
        )
        if edit_cause is not None:
            step = f"Diagnose and fix the {failed_n} failing test{'s' if failed_n != 1 else ''} linked to {edit_cause.topic}"
        else:
            step = f"Diagnose and fix the {failed_n} failing test{'s' if failed_n != 1 else ''}"
        candidates.append((100.0 - penalty("friction_pattern"), step))

    # 2. Active reversal / friction causal chain
    rev_cause = next(
        (e for e in friction_chains if e.relation == "ACTION_EXECUTED->ACTION_REVERSED"),
        None,
    )
    if rev_cause is not None:
        target = rev_cause.topic or "the last reversed action"
        candidates.append((85.0 - penalty("friction_pattern"), f"Inspect why {target} was reversed before retrying"))

    # 3. Dirty watched repository
    if dirty_repos:
        top_repo = max(dirty_repos, key=lambda r: int(r.get("dirty_count", 0) or 0))
        rname = str(top_repo.get("name") or "the repo")
        dirty_n = int(top_repo.get("dirty_count", 0) or 0)
        base_score = 72.0 if not verified_test_run else 58.0
        candidates.append((
            base_score - penalty("dirty_repo"),
            f"Run core tests on {rname} for its {dirty_n} uncommitted change{'s' if dirty_n != 1 else ''}",
        ))

    # 4. Stalled goal / friction thread
    if stalled_threads:
        top_stalled = stalled_threads[0]
        thread = getattr(top_stalled, "thread", top_stalled)
        label = str(getattr(thread, "label", "") or "your stalled thread")
        etype = str(getattr(thread, "entity_type", "") or "").upper()
        cat = "friction_pattern" if etype == "FRICTION" else "stalled_goal"
        candidates.append((65.0 - penalty(cat), f"Resume {label}"))

    # 5. Sleep rejection insight if any recent failure exists and nothing higher scored
    if ledger is not None:
        try:
            sl = ledger.sleep_stats()
            if sl.get("rejected", 0) > 0 and not candidates:
                candidates.append((30.0, "Review the latest sleep gate rejection before retrying consolidation"))
        except Exception:
            pass

    if not candidates:
        return "Everything is clean and verified; pick your next task", calibrated

    candidates.sort(key=lambda pair: pair[0], reverse=True)
    return candidates[0][1], calibrated


def build_session_brief(
    *,
    world_model: Any = None,
    registry: Any = None,
    memory: Any = None,
    causal_graph: CausalGraph | None = None,
    ledger: EpistemicLedger | None = None,
    last_test_run: dict[str, Any] | None = None,
    ring0_verifier: Any = None,
    concise: bool = False,
    now: Any = None,
) -> SessionBrief:
    """Unite verified ACT-R threads, repo/test state, causal friction, and calibrated next step."""
    started = time.perf_counter()
    now_ts, now_dt = _resolve_now(now)

    # (1) Top active/stalled ACT-R threads
    thread_lines: list[str] = []
    stalled_threads: list[Any] = []
    if world_model is not None:
        wm_ok = True
        if callable(getattr(world_model, "integrity", None)):
            try:
                wm_ok = bool(world_model.integrity().get("world_model", True))
            except Exception:
                wm_ok = False
        if wm_ok and callable(getattr(world_model, "score_threads", None)):
            try:
                scored = list(world_model.score_threads(now=now_ts, limit=8) or ())
            except Exception:
                scored = []
            safe_scored = []
            for item in scored:
                t = getattr(item, "thread", item)
                if str(getattr(t, "epistemic_tag", "")).casefold() in _UNVERIFIED_STATUSES:
                    continue
                if _is_ring0_blocked(getattr(t, "entity_id", "")) or _is_ring0_blocked(getattr(t, "label", "")):
                    continue
                if _contains_secret(getattr(t, "label", "")) or _contains_secret(getattr(t, "last_verified_state", "")):
                    continue
                safe_scored.append(item)
            work_scored = [
                item for item in safe_scored
                if str(getattr(getattr(item, "thread", item), "entity_type", "")).upper() != "REPO"
            ] or safe_scored
            for item in work_scored[:3]:
                # Keep standard gerund form for display bullets even when concise=True
                # produces a compact <45-word voice_text.
                line = format_continuity_summary(item, now_dt, concise=False)
                if line:
                    thread_lines.append(line)
            is_stalled_fn = getattr(world_model, "_is_stalled_or_friction", None)
            for item in work_scored:
                t = getattr(item, "thread", item)
                status = str(getattr(t, "status", "")).casefold()
                etype = str(getattr(t, "entity_type", "")).upper()
                if (callable(is_stalled_fn) and is_stalled_fn(item)) or status in {"stalled", "blocked", "reversed"} or etype == "FRICTION":
                    stalled_threads.append(item)

    # (2) Live dirty-repo & last verified test state
    dirty_repos: list[dict[str, Any]] = []
    clean_repos: list[str] = []
    if registry is not None and callable(getattr(registry, "inspect_all", None)):
        try:
            snapshots = list(registry.inspect_all(force=False) or ())
        except Exception:
            snapshots = []
        for snap in snapshots:
            if not isinstance(snap, dict) or snap.get("error") or not snap.get("available"):
                continue
            name = str(snap.get("name") or "")
            if not name or _is_ring0_blocked(name):
                continue
            dirty_n = int(snap.get("dirty_count", 0) or 0)
            if dirty_n > 0 and not snap.get("is_clean"):
                dirty_repos.append(snap)
            elif snap.get("is_clean"):
                clean_repos.append(name)

    if dirty_repos:
        parts = [
            f"{s['name']} has {int(s.get('dirty_count', 0))} uncommitted "
            f"change{'s' if int(s.get('dirty_count', 0)) != 1 else ''}"
            for s in dirty_repos[:2]
        ]
        repo_state = ", ".join(parts)
    elif clean_repos:
        repo_state = f"{', '.join(clean_repos[:2])} {'is' if len(clean_repos) == 1 else 'are'} clean"
    else:
        repo_state = ""

    verified_test_run: dict[str, Any] | None = None
    if (
        isinstance(last_test_run, dict)
        and last_test_run.get("verified") is True
        and not _is_ring0_blocked(last_test_run)
        and not _contains_secret(last_test_run)
    ):
        verified_test_run = dict(last_test_run)
    elif world_model is not None and callable(getattr(world_model, "all_threads", None)):
        # Fall back only to verified test state in WorldModel.
        best_ts = -1.0
        for t in world_model.all_threads() or ():
            meta = dict(getattr(t, "metadata", None) or {})
            if "last_test_passed" in meta or "last_test_failed" in meta or "passed" in meta or "failed" in meta:
                ts = float(getattr(t, "last_seen_ts", 0.0) or 0.0)
                if ts >= best_ts:
                    best_ts = ts
                    verified_test_run = {
                        "passed": int(meta.get("last_test_passed", meta.get("passed", 0)) or 0),
                        "failed": int(meta.get("last_test_failed", meta.get("failed", 0)) or 0),
                        "verified": True,
                        "ts": ts,
                    }

    test_state = ""
    if verified_test_run is not None:
        passed_n = int(verified_test_run.get("passed", 0) or 0)
        failed_n = int(verified_test_run.get("failed", 0) or 0)
        when = ""
        if verified_test_run.get("ts"):
            when = f" {format_relative_time(verified_test_run['ts'], now_dt)}"
        if failed_n > 0:
            test_state = f"{failed_n} test{'s' if failed_n != 1 else ''} failed{when}"
        elif passed_n > 0:
            test_state = f"all {passed_n} verified tests passed{when}"

    # (3) Active causal friction chains (strictly verified & dereferenced)
    persisted = causal_graph.edges() if causal_graph is not None else []
    discovered = _discover_edges_from_sources(
        world_model=world_model,
        memory=memory,
        last_test_run=verified_test_run,
        now_ts=now_ts,
    )
    combined: list[CausalEdge] = []
    seen_ids: set[str] = set()
    for e in [*persisted, *discovered]:
        if e.edge_id not in seen_ids:
            seen_ids.add(e.edge_id)
            combined.append(e)

    stats: dict[str, int] = {}
    verified_edges = dereference_chain(
        combined,
        world_model=world_model,
        memory=memory,
        ring0_verifier=ring0_verifier,
        last_test_run=verified_test_run,
        now=now_ts,
        stats_out=stats,
    )
    rejected_edges = int(stats.get("rejected", 0))

    friction_relations = {
        "EDITED_FILE->TEST_FAILED",
        "ACTION_EXECUTED->ACTION_REVERSED",
        "GOAL_STALLED->FRICTION_REPEAT",
        "ERROR_SEEN->SKILL_APPLIED",
    }
    active_friction = sorted(
        (e for e in verified_edges if e.relation in friction_relations),
        key=lambda e: (e.target_ts, e.edge_id),
        reverse=True,
    )
    if not active_friction:
        active_friction = sorted(verified_edges, key=lambda e: (e.target_ts, e.edge_id), reverse=True)

    causal_lines = [
        format_causal_chain_line(e, now_dt, concise=concise)
        for e in active_friction[:3]
    ]

    # (4) Calibrated single highest-leverage next step
    next_step, calibrated = _select_calibrated_next_step(
        stalled_threads=stalled_threads,
        dirty_repos=dirty_repos,
        verified_test_run=verified_test_run,
        friction_chains=active_friction,
        ledger=ledger,
    )

    display_text, voice_text = format_session_brief_lines(
        threads=thread_lines,
        repo_state=repo_state,
        test_state=test_state,
        causal_chains=causal_lines,
        next_step=next_step,
        now_dt=now_dt,
        concise=concise,
        max_voice_words=44,
    )

    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
    return SessionBrief(
        threads=tuple(thread_lines),
        repo_state=strip_raw_iso_for_voice(repo_state, now_dt),
        test_state=strip_raw_iso_for_voice(test_state, now_dt),
        causal_chains=tuple(causal_lines),
        next_step=strip_raw_iso_for_voice(next_step, now_dt),
        text=display_text,
        hud_text=display_text,
        voice_text=voice_text,
        concise=bool(concise),
        verified_edge_count=len(verified_edges),
        rejected_edge_count=rejected_edges,
        calibrated_by_ledger=calibrated,
        latency_ms=elapsed_ms,
    )
