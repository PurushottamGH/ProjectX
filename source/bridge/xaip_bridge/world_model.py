"""Persistent ACT-R Entity-Thread World Model for ProjectX v31.0.

Maintains a typed Entity-Thread Graph (REPO, FILE, GOAL, DECISION, FRICTION,
SESSION_TOPIC) persisted atomically in ``<mind-dir>/world_model.json`` with an
integrity SHA-256 digest and per-thread ``content_sha256()`` provenance.

Activation combines exact ACT-R Base-Level Learning (with an O(1) bounded
recent-access window plus continuous power-law summary for older accesses) and
Spreading Activation with the fan effect from the current working context.
"""

from __future__ import annotations

import bisect
import hashlib
import json
import math
import os
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable

from xaip_bridge.native_memory import DEFAULT_DIR, redact

SCHEMA = "xaip-world-model-v1"
ENTITY_TYPES = ("REPO", "FILE", "GOAL", "DECISION", "FRICTION", "SESSION_TOPIC")
THREAD_STATUSES = ("active", "stalled", "resolved", "blocked", "reversed")

MAX_RECENT_ACCESSES = 16
MAX_EVENT_HISTORY = 16
MAX_LINKED_ENTITIES = 128
MAX_BLOCKERS = 8
MAX_THREADS = 256
STALE_THRESHOLD_SECONDS = 3.0 * 86400.0

_SECRET_PATTERNS = (
    re.compile(r"\bbearer\s+[A-Za-z0-9._\-]{8,}", re.I),
    re.compile(r"\bsk-[A-Za-z0-9_\-]{8,}"),
    re.compile(r"\bghp_[A-Za-z0-9]{10,}"),
    re.compile(r"\bAIza[A-Za-z0-9_\-]{10,}"),
    re.compile(r"\bAKIA[A-Z0-9]{12,}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"\b[A-Z][A-Z0-9_]{1,}=\S{6,}"),
)

_STOPWORDS = frozenset({
    "a", "an", "and", "are", "about", "after", "all", "am", "as", "at", "be",
    "been", "before", "but", "by", "can", "could", "did", "do", "does", "done",
    "for", "from", "get", "got", "had", "has", "have", "he", "her", "here", "his",
    "how", "i", "if", "in", "into", "is", "it", "its", "just", "last", "leave",
    "left", "me", "my", "no", "not", "now", "of", "off", "on", "or", "our", "out",
    "please", "recent", "recently", "remember", "she", "should", "show", "so",
    "some", "status", "tell", "that", "the", "their", "them", "then", "there",
    "these", "they", "this", "to", "today", "up", "us", "was", "we", "were",
    "what", "whats", "when", "where", "which", "who", "why", "will", "with",
    "work", "working", "worked", "would", "you", "your",
    "happened", "going", "thread", "threads", "topic",
})

_SPECIFIC_QUERY_PATTERNS = (
    re.compile(r"\bwhat\s+happened\s+(?:with|to)\s+(.+)$", re.I),
    re.compile(r"\bstatus\s+of\s+(.+)$", re.I),
    re.compile(r"^/why\s+(.+)$", re.I),
)


def _slug(value: str, fallback: str = "item") -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", (value or "").casefold()).strip("_")
    return (cleaned[:48] or fallback)


def _norm_path(value: str) -> str:
    text = str(value or "").strip().replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    return re.sub(r"/+", "/", text).strip("/")


def _scrub_text(value: str, *, limit: int = 160) -> str:
    text = redact(str(value or ""))
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub("<REDACTED>", text)
    text = re.sub(r"[\x00-\x1f\x7f\ufeff]+", " ", text)
    text = re.sub(r"(?<![A-Za-z0-9])\.\.(?![A-Za-z0-9])", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > limit:
        text = text[: max(1, limit - 3)].rstrip() + "..."
        # Avoid literal ".." chains if slots forbid them by trimming trailing ellipsis
        text = text.rstrip(".")
    return text


def _safe_slot(value: str, *, limit: int = 112) -> str:
    text = _scrub_text(value, limit=limit).strip().rstrip(".")
    text = text.replace("..", "")
    return re.sub(r"\s+", " ", text).strip()[:limit]


def _tokens(value: str) -> list[str]:
    raw = re.findall(r"[a-z0-9_]+", (value or "").casefold())
    out: list[str] = []
    for token in raw:
        for part in token.split("_"):
            if len(part) >= 2 and part not in _STOPWORDS:
                out.append(part)
        if "_" in token and len(token) >= 3 and token not in _STOPWORDS:
            out.append(token)
    return out


def _iso_utc(ts: float) -> str:
    if ts <= 0:
        return "1970-01-01T00:00:00Z"
    return datetime.fromtimestamp(float(ts), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _format_age(seconds: float, *, compact: bool = False) -> str:
    secs = max(0.0, float(seconds))
    if secs < 60:
        return "now" if compact else "just now"
    if secs < 3600:
        mins = int(secs // 60)
        return f"{mins}m" if compact else f"{mins} minute{'s' if mins != 1 else ''} ago"
    if secs < 86400:
        hours = int(secs // 3600)
        return f"{hours}h" if compact else f"{hours} hour{'s' if hours != 1 else ''} ago"
    days = int(secs // 86400)
    if days < 14:
        return f"{days}d" if compact else f"{days} day{'s' if days != 1 else ''} ago"
    weeks = days // 7
    return f"{weeks}w" if compact else f"{weeks} week{'s' if weeks != 1 else ''} ago"


def _sha256_json(value) -> str:
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _spreading_strength(fan: float, s_max: float = 2.0) -> float:
    """Compute ACT-R S_ki = S_max - ln(fan_k) with smooth positive tail above exp(S_max)."""
    if s_max <= 0.0:
        return 0.0
    fan_eff = max(1.0, float(fan))
    raw = s_max - math.log(fan_eff)
    floor = 0.05 * (s_max / 2.0)
    if raw >= floor:
        return raw
    pivot = math.exp(s_max - floor)
    return floor * (pivot / fan_eff)


@dataclass
class EntityThread:
    entity_id: str
    entity_type: str
    label: str
    created_ts: float
    last_seen_ts: float
    access_times: list[float] = field(default_factory=list)
    status: str = "active"
    linked_entities: list[dict] = field(default_factory=list)
    source_record_id: str = ""
    source_sha256: str = ""
    epistemic_tag: str = "world_thread"
    last_verified_state: str = ""
    open_blockers: list[str] = field(default_factory=list)
    event_history: list[dict] = field(default_factory=list)
    older_access_count: int = 0
    older_first_ts: float = 0.0
    older_last_ts: float = 0.0
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.entity_type not in ENTITY_TYPES:
            raise ValueError(f"unsupported entity_type: {self.entity_type}")
        if self.status not in THREAD_STATUSES:
            raise ValueError(f"unsupported status: {self.status}")
        self.created_ts = float(self.created_ts)
        self.last_seen_ts = float(self.last_seen_ts)
        self.access_times = sorted(float(t) for t in (self.access_times or ()))
        self.older_access_count = max(0, int(self.older_access_count))
        self.older_first_ts = float(self.older_first_ts or 0.0)
        self.older_last_ts = float(self.older_last_ts or 0.0)
        self.linked_entities = [dict(item) for item in (self.linked_entities or ()) if isinstance(item, dict)]
        self.open_blockers = [str(item) for item in (self.open_blockers or ()) if str(item).strip()]
        self.event_history = [dict(item) for item in (self.event_history or ()) if isinstance(item, dict)]
        self.metadata = dict(self.metadata or {})

    def record_access(self, ts: float, *, max_recent: int = MAX_RECENT_ACCESSES) -> None:
        stamp = float(ts)
        self.last_seen_ts = max(self.last_seen_ts, stamp)
        if self.older_access_count > 0 and stamp <= self.older_last_ts:
            self.older_access_count += 1
            self.older_first_ts = min(self.older_first_ts, stamp)
            return
        bisect.insort(self.access_times, stamp)
        while len(self.access_times) > max_recent:
            oldest = self.access_times.pop(0)
            if self.older_access_count == 0:
                self.older_first_ts = oldest
                self.older_last_ts = oldest
            else:
                self.older_first_ts = min(self.older_first_ts, oldest)
                self.older_last_ts = max(self.older_last_ts, oldest)
            self.older_access_count += 1

    def link(self, target_id: str, *, weight: float = 1.0, reason: str = "related") -> None:
        if not target_id or target_id == self.entity_id:
            return
        clean_reason = _safe_slot(reason or "related", limit=48) or "related"
        clean_weight = max(0.05, round(float(weight), 4))
        for edge in self.linked_entities:
            if edge.get("target_id") == target_id and edge.get("reason") == clean_reason:
                edge["weight"] = max(float(edge.get("weight", 0.0)), clean_weight)
                return
        self.linked_entities.append({
            "target_id": target_id,
            "weight": clean_weight,
            "reason": clean_reason,
        })
        if len(self.linked_entities) > MAX_LINKED_ENTITIES:
            self.linked_entities.sort(key=lambda item: float(item.get("weight", 0.0)), reverse=True)
            del self.linked_entities[MAX_LINKED_ENTITIES:]

    def add_blocker(self, text: str) -> None:
        clean = _safe_slot(text, limit=112)
        if not clean:
            return
        if clean not in self.open_blockers:
            self.open_blockers.append(clean)
        if len(self.open_blockers) > MAX_BLOCKERS:
            self.open_blockers = self.open_blockers[-MAX_BLOCKERS:]

    def add_event(self, event_row: dict) -> None:
        self.event_history.append(event_row)
        if len(self.event_history) > MAX_EVENT_HISTORY:
            self.event_history = self.event_history[-MAX_EVENT_HISTORY:]

    def _canonical_dict(self) -> dict:
        return {
            "entity_id": self.entity_id,
            "entity_type": self.entity_type,
            "label": self.label,
            "created_ts": round(float(self.created_ts), 6),
            "last_seen_ts": round(float(self.last_seen_ts), 6),
            "access_times": [round(float(t), 6) for t in self.access_times],
            "status": self.status,
            "linked_entities": self.linked_entities,
            "source_record_id": self.source_record_id,
            "source_sha256": self.source_sha256,
            "epistemic_tag": self.epistemic_tag,
            "last_verified_state": self.last_verified_state,
            "open_blockers": list(self.open_blockers),
            "event_history": list(self.event_history),
            "older_access_count": int(self.older_access_count),
            "older_first_ts": round(float(self.older_first_ts), 6),
            "older_last_ts": round(float(self.older_last_ts), 6),
            "metadata": self.metadata,
        }

    def content_sha256(self) -> str:
        return _sha256_json(self._canonical_dict())

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict) -> "EntityThread":
        allowed = {key: value[key] for key in cls.__dataclass_fields__ if key in value}
        return cls(**allowed)


@dataclass(frozen=True)
class ScoredThread:
    thread: EntityThread
    activation: float
    base_activation: float
    spreading_activation: float
    age_seconds: float
    iso_last_seen: str
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class TopicExplanation:
    topic: str
    matched: bool
    thread: EntityThread | None
    activation: float | None
    iso_last_seen: str
    age_text: str
    last_verified_state: str
    open_blockers: tuple[str, ...]
    linked: tuple[ScoredThread, ...]
    events: tuple[dict, ...]
    provenance: tuple[dict, ...]
    text: str


@dataclass(frozen=True)
class ContinuityRecall:
    threads: tuple[ScoredThread, ...]
    top_thread: ScoredThread | None
    stalled_or_friction: tuple[ScoredThread, ...]
    hud_cue: str
    summary: str


class WorldModel:
    """ACT-R Entity-Thread Graph persisted atomically under ``<mind-dir>``."""

    def __init__(
        self,
        mind_dir=None,
        *,
        now_fn: Callable[[], float] | None = None,
        decay_d: float = 0.5,
        s_max: float = 2.0,
        eps: float = 1.0,
    ):
        self.mind_dir = Path(mind_dir) if mind_dir is not None else DEFAULT_DIR
        self.mind_dir.mkdir(parents=True, exist_ok=True)
        self.now_fn = now_fn or time.time
        self.decay_d = float(decay_d)
        self.s_max = float(s_max)
        self.eps = max(1e-6, float(eps))
        self.path = self.mind_dir / "world_model.json"
        self._threads: dict[str, EntityThread] = {}
        self._last_window: dict[str, str] = {"app": "", "title": ""}
        self._integrity_errors: list[str] = []
        self._last_update_ms: float = 0.0
        self._load()

    def _now(self, now: float | None = None) -> float:
        return float(now) if now is not None else float(self.now_fn())

    # -- atomic persistence ----------------------------------------------
    def _digest(self, items: list[dict]) -> str:
        return _sha256_json(items)

    def save(self) -> None:
        items = [
            self._threads[key].to_dict()
            for key in sorted(self._threads)
        ]
        payload = {
            "schema": SCHEMA,
            "digest": self._digest(items),
            "updated": round(self._now(), 3),
            "last_window": self._last_window,
            "threads": items,
        }
        target = self.path
        temporary = target.with_suffix(target.suffix + ".tmp")
        data = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        try:
            with open(temporary, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, target)
        finally:
            if temporary.exists():
                try:
                    temporary.unlink()
                except OSError:
                    pass

    def _load(self) -> None:
        try:
            raw = self.path.read_text(encoding="utf-8")
        except OSError:
            return
        try:
            payload = json.loads(raw)
        except ValueError:
            self._integrity_errors.append("world_model: unreadable")
            return
        if not isinstance(payload, dict):
            self._integrity_errors.append("world_model: malformed")
            return
        items = payload.get("threads")
        if not isinstance(items, list):
            self._integrity_errors.append("world_model: malformed threads")
            return
        expected = payload.get("digest")
        if expected and expected != self._digest(items):
            self._integrity_errors.append("world_model: digest mismatch")
        window = payload.get("last_window")
        if isinstance(window, dict):
            self._last_window = {
                "app": str(window.get("app", "")),
                "title": str(window.get("title", "")),
            }
        for item in items:
            if not isinstance(item, dict):
                continue
            try:
                thread = EntityThread.from_dict(item)
            except (TypeError, ValueError):
                continue
            if thread.entity_id:
                self._threads[thread.entity_id] = thread

    def integrity(self) -> dict[str, bool]:
        if not self.path.exists():
            return {"world_model": True}
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            items = payload.get("threads", [])
            ok = isinstance(items, list) and payload.get("digest") == self._digest(items)
            return {"world_model": ok and not self._integrity_errors}
        except (OSError, ValueError):
            return {"world_model": False}

    # -- lookup & thread management --------------------------------------
    def get_thread(self, entity_id: str) -> EntityThread | None:
        return self._threads.get(entity_id)

    def all_threads(self) -> list[EntityThread]:
        return list(self._threads.values())

    def _upsert(
        self,
        *,
        entity_id: str,
        entity_type: str,
        label: str,
        ts: float,
        status: str | None = None,
        source_record_id: str = "",
        source_sha256: str = "",
        epistemic_tag: str = "world_thread",
        last_verified_state: str | None = None,
        blocker: str = "",
        clear_blockers: bool = False,
        event_row: dict | None = None,
        metadata_updates: dict | None = None,
        record_access: bool = True,
    ) -> EntityThread:
        clean_label = _safe_slot(label, limit=112) or entity_id
        clean_state = _safe_slot(last_verified_state, limit=112) if last_verified_state is not None else None
        existing = self._threads.get(entity_id)
        if existing is None:
            init_status = status if status in THREAD_STATUSES else "active"
            existing = EntityThread(
                entity_id=entity_id,
                entity_type=entity_type,
                label=clean_label,
                created_ts=ts,
                last_seen_ts=ts,
                access_times=[ts] if record_access else [],
                status=init_status,
                source_record_id=source_record_id,
                source_sha256=source_sha256,
                epistemic_tag=epistemic_tag or "world_thread",
                last_verified_state=clean_state or "",
            )
            self._threads[entity_id] = existing
        else:
            if clean_label and (len(clean_label) >= len(existing.label) or existing.label == entity_id):
                existing.label = clean_label
            if record_access:
                existing.record_access(ts)
            else:
                existing.last_seen_ts = max(existing.last_seen_ts, ts)
            if status in THREAD_STATUSES:
                existing.status = status
            if source_record_id:
                existing.source_record_id = source_record_id
            if source_sha256:
                existing.source_sha256 = source_sha256
            if epistemic_tag:
                existing.epistemic_tag = epistemic_tag
            if clean_state is not None and clean_state:
                existing.last_verified_state = clean_state

        if clear_blockers:
            existing.open_blockers.clear()
        elif blocker:
            existing.add_blocker(blocker)
        if metadata_updates:
            for key, value in metadata_updates.items():
                if value is not None:
                    existing.metadata[key] = value
        if event_row is not None:
            existing.add_event(event_row)
        self._prune_if_needed(ts)
        return existing

    def _link_pair(
        self,
        left: EntityThread | None,
        right: EntityThread | None,
        *,
        weight: float = 1.0,
        reason: str = "related",
    ) -> None:
        if left is None or right is None or left.entity_id == right.entity_id:
            return
        left.link(right.entity_id, weight=weight, reason=reason)
        right.link(left.entity_id, weight=weight, reason=reason)

    def _prune_if_needed(self, now: float) -> None:
        if len(self._threads) <= MAX_THREADS:
            return
        candidates = sorted(
            (t for t in self._threads.values() if t.status == "resolved"),
            key=lambda t: self.base_activation(t, now=now),
        )
        if not candidates:
            candidates = sorted(self._threads.values(), key=lambda t: self.base_activation(t, now=now))
        while len(self._threads) > MAX_THREADS and candidates:
            victim = candidates.pop(0)
            self._threads.pop(victim.entity_id, None)

    # -- event ingestion (<2ms in-memory) --------------------------------
    def ingest_event(
        self,
        event: dict,
        *,
        now: float | None = None,
        persist: bool = True,
    ) -> list[EntityThread]:
        started = time.perf_counter()
        ev = dict(event or {})
        ts = float(ev["ts"]) if ev.get("ts") is not None else self._now(now)
        kind = str(ev.get("kind") or "turn").strip().casefold()
        summary = _safe_slot(str(ev.get("summary") or ""), limit=112)
        repo = str(ev.get("repo") or "").strip()
        files = [_norm_path(f) for f in (ev.get("files") or ()) if _norm_path(f)]
        if ev.get("path"):
            p = _norm_path(str(ev["path"]))
            if p and p not in files:
                files.append(p)
        goal_id = str(ev.get("goal_id") or "").strip()
        topic = str(ev.get("topic") or "").strip()
        explicit_status = str(ev.get("status") or "").strip().casefold()
        if explicit_status not in THREAD_STATUSES:
            explicit_status = ""
        blocker = _safe_slot(str(ev.get("blocker") or ""), limit=112)
        metadata = dict(ev.get("metadata") or {})
        verified = bool(ev.get("verified", True))
        epistemic_tag = str(ev.get("epistemic_tag") or (
            "verified_execution" if verified else "world_thread"
        ))
        source_record_id = str(ev.get("source_record_id") or metadata.get("tx_id") or f"{kind}:{int(ts * 1000)}")
        source_sha256 = str(ev.get("source_sha256") or "")
        if not source_sha256:
            source_sha256 = _sha256_json({
                "kind": kind,
                "summary": summary,
                "repo": repo,
                "files": files,
                "goal_id": goal_id,
                "topic": topic,
                "ts": round(ts, 6),
                "source_record_id": source_record_id,
            })

        event_row = {
            "ts": round(ts, 3),
            "iso": _iso_utc(ts),
            "kind": kind,
            "summary": summary or _safe_slot(topic or repo or kind, limit=112),
            "verified": verified,
            "source_record_id": source_record_id,
            "sha8": source_sha256[:8],
        }

        touched: list[EntityThread] = []

        # Desktop window transition: dedupe identical consecutive windows.
        win = ev.get("window")
        win_app, win_title = "", ""
        if isinstance(win, dict):
            win_app = str(win.get("app") or win.get("foreground_app") or win.get("process") or "").strip()
            win_title = str(win.get("title") or win.get("foreground_title") or "").strip()
        elif isinstance(win, str):
            win_app = win.strip()
        if not win_app and metadata.get("foreground_app"):
            win_app = str(metadata["foreground_app"]).strip()
        if not win_title and metadata.get("foreground_title"):
            win_title = str(metadata["foreground_title"]).strip()

        if kind in {"window_transition", "desktop_context", "desktop_window", "focus_window"}:
            if (
                win_app == self._last_window.get("app")
                and win_title == self._last_window.get("title")
                and not summary
                and not topic
            ):
                self._last_update_ms = round((time.perf_counter() - started) * 1000.0, 4)
                return []
            self._last_window = {"app": win_app, "title": win_title}
            win_label = topic or (f"{win_app}: {win_title}" if win_app and win_title else (win_app or win_title or "desktop session"))
            win_state = summary or _safe_slot(f"Focused {win_app or 'desktop'}" + (f" ({win_title[:48]})" if win_title else ""), limit=112)
            t_win = self._upsert(
                entity_id=f"topic:{_slug(topic or win_app or 'desktop', 'desktop')}",
                entity_type="SESSION_TOPIC",
                label=win_label,
                ts=ts,
                status=explicit_status or "active",
                source_record_id=source_record_id,
                source_sha256=source_sha256,
                epistemic_tag=epistemic_tag,
                last_verified_state=win_state,
                blocker=blocker,
                event_row=event_row,
                metadata_updates={"window_app": win_app, "window_title": win_title[:112], "repo": repo},
            )
            touched.append(t_win)
            # Link window transition to matching watched repos or files if mentioned in title.
            if win_title:
                low_title = win_title.casefold()
                for cand in list(self._threads.values()):
                    if cand.entity_type in {"REPO", "FILE"} and cand.label and cand.label.casefold() in low_title:
                        self._link_pair(t_win, cand, weight=0.9, reason="window_context")

        # Repository thread (always updated if `repo` present).
        repo_thread: EntityThread | None = None
        if repo:
            repo_id = f"repo:{_slug(repo, 'repo')}"
            prev_repo = self._threads.get(repo_id)
            repo_meta: dict = {"repo": repo}
            repo_state = summary
            if kind in {"git_status", "git_diff", "repo_status", "repo_diff", "git_transition"}:
                is_clean = metadata.get("is_clean")
                dirty_count = metadata.get("dirty_count")
                branch = str(metadata.get("branch") or "")
                if is_clean is None and dirty_count is not None:
                    is_clean = int(dirty_count) == 0
                if is_clean is not None:
                    repo_meta["is_clean"] = bool(is_clean)
                    repo_meta["dirty_count"] = int(dirty_count or (0 if is_clean else len(files)))
                    prev_clean = prev_repo.metadata.get("is_clean") if prev_repo else None
                    if prev_clean is not None and prev_clean != bool(is_clean):
                        transition = "dirty->clean" if is_clean else "clean->dirty"
                        repo_meta["last_git_transition"] = transition
                        if not repo_state:
                            repo_state = f"{repo} transitioned {transition}"
                if branch:
                    repo_meta["branch"] = branch
                if not repo_state:
                    state_word = "clean" if repo_meta.get("is_clean") else f"dirty ({repo_meta.get('dirty_count', len(files))} changes)"
                    repo_state = f"{repo} is {state_word}" + (f" on {branch}" if branch else "")

            repo_status = explicit_status if (explicit_status and not files and not goal_id and not topic) else None
            if blocker and kind in {"blocked", "friction", "error"}:
                repo_status = repo_status or "blocked"
            repo_thread = self._upsert(
                entity_id=repo_id,
                entity_type="REPO",
                label=repo,
                ts=ts,
                status=repo_status or ("active" if prev_repo is None else None),
                source_record_id=source_record_id,
                source_sha256=source_sha256,
                epistemic_tag=epistemic_tag,
                last_verified_state=repo_state or None,
                blocker=blocker if (kind in {"git_status", "blocked"} and not topic) else "",
                event_row=event_row if kind in {"git_status", "git_diff", "repo_status", "repo_diff", "git_transition"} else None,
                metadata_updates=repo_meta,
            )
            touched.append(repo_thread)

        # File threads.
        file_threads: list[EntityThread] = []
        is_undo_kind = kind in {"undo", "reversal", "file_undo"}
        for rel_path in files:
            file_id = f"file:{rel_path.casefold()}"
            prev_file = self._threads.get(file_id)
            file_meta: dict = {"repo": repo, "path": rel_path}
            f_status = explicit_status or None
            if is_undo_kind:
                f_status = explicit_status or "reversed"
                rev_count = int((prev_file.metadata.get("reversal_count", 0) if prev_file else 0)) + 1
                file_meta["reversal_count"] = rev_count
                file_meta["undone_tx_id"] = metadata.get("undone_tx_id") or metadata.get("tx_id") or ""
            elif kind in {"copy", "copy_file", "move", "move_file", "rename"}:
                f_status = explicit_status or "active"
                if metadata.get("tx_id"):
                    file_meta["last_tx_id"] = metadata["tx_id"]
            f_thread = self._upsert(
                entity_id=file_id,
                entity_type="FILE",
                label=rel_path,
                ts=ts,
                status=f_status,
                source_record_id=source_record_id,
                source_sha256=source_sha256,
                epistemic_tag=epistemic_tag,
                last_verified_state=summary or (f"Reversed {rel_path}" if is_undo_kind else f"Touched {rel_path}"),
                blocker=blocker if not topic else "",
                event_row=event_row,
                metadata_updates=file_meta,
            )
            file_threads.append(f_thread)
            touched.append(f_thread)
            self._link_pair(repo_thread, f_thread, weight=0.6, reason="in_repo")

        # Undo / reversal without explicit file list still updates matching tx_id or creates reversal friction.
        if is_undo_kind:
            undone_tx = str(metadata.get("undone_tx_id") or metadata.get("tx_id") or "")
            if not file_threads and undone_tx:
                for cand in list(self._threads.values()):
                    if cand.metadata.get("last_tx_id") == undone_tx or cand.source_record_id == undone_tx:
                        cand.status = "reversed"
                        cand.record_access(ts)
                        cand.metadata["reversal_count"] = int(cand.metadata.get("reversal_count", 0)) + 1
                        cand.add_event(event_row)
                        touched.append(cand)
                        if cand.entity_type == "FILE":
                            file_threads.append(cand)
            target_slug = _slug(topic or (files[0] if files else (repo or "action")), "reversal")
            rev_id = f"friction:reversal_{target_slug}"
            prev_rev = self._threads.get(rev_id)
            rev_count = int((prev_rev.metadata.get("reversal_count", 0) if prev_rev else 0)) + 1
            if file_threads:
                rev_count = max(rev_count, max(int(f.metadata.get("reversal_count", 1)) for f in file_threads))
            if rev_count >= 2 or prev_rev is not None or explicit_status == "reversed":
                rev_label = topic or (f"Repeated reversals on {files[0]}" if files else f"Reversal streak in {repo or 'workspace'}")
                rev_thread = self._upsert(
                    entity_id=rev_id,
                    entity_type="FRICTION",
                    label=rev_label,
                    ts=ts,
                    status="blocked" if rev_count >= 2 else "reversed",
                    source_record_id=source_record_id,
                    source_sha256=source_sha256,
                    epistemic_tag=epistemic_tag,
                    last_verified_state=summary or f"{rev_count} reversals recorded",
                    blocker=blocker or (f"Reversed {rev_count} times" if rev_count >= 2 else ""),
                    event_row=event_row,
                    metadata_updates={"reversal_count": rev_count, "repo": repo},
                )
                touched.append(rev_thread)
                self._link_pair(repo_thread, rev_thread, weight=1.0, reason="reversal_friction")
                for ft in file_threads:
                    self._link_pair(ft, rev_thread, weight=1.2, reason="reversal_friction")

        # Test pass/fail streaks.
        if kind in {"test_run", "run_tests", "tests", "test_result", "test_failure", "diagnose_failures"}:
            passed = int(metadata.get("passed", ev.get("passed", 0)) or 0)
            failed = int(metadata.get("failed", ev.get("failed", 0)) or 0)
            if kind == "test_failure" and failed == 0:
                failed = 1
            test_topic = topic or (f"{repo} test failures" if repo else "test failures")
            fric_id = f"friction:{_slug(test_topic, 'test_failures')}"
            if repo_thread is not None:
                prev_pass = int(repo_thread.metadata.get("pass_streak", 0))
                prev_fail = int(repo_thread.metadata.get("fail_streak", 0))
                if failed > 0:
                    repo_thread.metadata["fail_streak"] = prev_fail + 1
                    repo_thread.metadata["pass_streak"] = 0
                elif verified and passed > 0:
                    repo_thread.metadata["pass_streak"] = prev_pass + 1
                    repo_thread.metadata["fail_streak"] = 0
                repo_thread.metadata["last_test_passed"] = passed
                repo_thread.metadata["last_test_failed"] = failed
                repo_thread.last_verified_state = summary or f"tests: {passed} passed, {failed} failed"
                repo_thread.add_event(event_row)
            if failed > 0:
                prev_f = self._threads.get(fric_id)
                streak = int((prev_f.metadata.get("fail_streak", 0) if prev_f else 0)) + 1
                f_thread = self._upsert(
                    entity_id=fric_id,
                    entity_type="FRICTION",
                    label=test_topic,
                    ts=ts,
                    status=explicit_status or ("blocked" if streak >= 2 or blocker else "active"),
                    source_record_id=source_record_id,
                    source_sha256=source_sha256,
                    epistemic_tag=epistemic_tag,
                    last_verified_state=summary or (
                        f"{failed} test{'s' if failed != 1 else ''} failed (streak {streak})"
                    ),
                    blocker=blocker or f"{failed} test{'s' if failed != 1 else ''} failing",
                    event_row=event_row,
                    metadata_updates={"fail_streak": streak, "passed": passed, "failed": failed, "repo": repo},
                )
                touched.append(f_thread)
                self._link_pair(repo_thread, f_thread, weight=1.0, reason="test_failure")
                for ft in file_threads:
                    self._link_pair(ft, f_thread, weight=1.2, reason="test_failure")
            elif verified and passed > 0 and fric_id in self._threads:
                f_thread = self._upsert(
                    entity_id=fric_id,
                    entity_type="FRICTION",
                    label=test_topic,
                    ts=ts,
                    status="resolved",
                    source_record_id=source_record_id,
                    source_sha256=source_sha256,
                    epistemic_tag=epistemic_tag,
                    last_verified_state=summary or f"All {passed} tests passing",
                    clear_blockers=True,
                    event_row=event_row,
                    metadata_updates={"fail_streak": 0, "passed": passed, "failed": 0, "repo": repo},
                )
                touched.append(f_thread)

        # Staged drafts.
        if kind in {"stage_commit", "stage_note", "staged_draft", "list_stage"}:
            draft_name = str(metadata.get("draft") or topic or f"staged_{repo or 'draft'}")
            st_thread = self._upsert(
                entity_id=f"decision:{_slug(draft_name, 'staged_draft')}",
                entity_type="DECISION",
                label=topic or f"Staged draft {draft_name}",
                ts=ts,
                status=explicit_status or "active",
                source_record_id=source_record_id,
                source_sha256=source_sha256,
                epistemic_tag=epistemic_tag,
                last_verified_state=summary or f"Staged {draft_name}",
                blocker=blocker,
                event_row=event_row,
                metadata_updates={"draft": draft_name, "repo": repo},
            )
            touched.append(st_thread)
            self._link_pair(repo_thread, st_thread, weight=0.9, reason="staged_draft")
            for ft in file_threads:
                self._link_pair(ft, st_thread, weight=1.1, reason="staged_draft")

        # Goals.
        if goal_id or kind in {
            "goal_created", "add_goal", "goal_updated", "goal_completed",
            "complete_goal", "goal_blocked", "goal_stalled",
        }:
            g_label = topic or summary or goal_id or "goal"
            g_id = f"goal:{_slug(goal_id or g_label, 'goal')}"
            if kind in {"goal_completed", "complete_goal"}:
                g_status = explicit_status or "resolved"
                g_clear = True
            elif kind == "goal_blocked" or blocker:
                g_status = explicit_status or "blocked"
                g_clear = False
            elif kind == "goal_stalled":
                g_status = explicit_status or "stalled"
                g_clear = False
            else:
                g_status = explicit_status or "active"
                g_clear = False
            g_thread = self._upsert(
                entity_id=g_id,
                entity_type="GOAL",
                label=g_label,
                ts=ts,
                status=g_status,
                source_record_id=source_record_id,
                source_sha256=source_sha256,
                epistemic_tag=str(ev.get("epistemic_tag") or "owner_goal"),
                last_verified_state=summary or f"Goal {g_status}: {g_label}",
                blocker=blocker,
                clear_blockers=g_clear,
                event_row=event_row,
                metadata_updates={"goal_id": goal_id, "repo": repo},
            )
            touched.append(g_thread)
            self._link_pair(repo_thread, g_thread, weight=1.0, reason="repo_goal")
            for ft in file_threads:
                self._link_pair(ft, g_thread, weight=1.1, reason="goal_file")

        # Decisions & owner notes.
        if kind in {"decision", "architecture_decision", "stance_override", "alias_approved", "note", "add_note"}:
            d_type = str(ev.get("entity_type") or "DECISION")
            if d_type not in ENTITY_TYPES:
                d_type = "DECISION"
            d_label = topic or summary or "decision"
            d_prefix = d_type.casefold() if d_type != "SESSION_TOPIC" else "topic"
            d_id = f"{d_prefix}:{_slug(ev.get('entity_id') or d_label, 'decision')}"
            d_tag = str(ev.get("epistemic_tag") or ("owner_note" if kind in {"note", "add_note"} else epistemic_tag))
            d_thread = self._upsert(
                entity_id=d_id,
                entity_type=d_type,
                label=d_label,
                ts=ts,
                status=explicit_status or "active",
                source_record_id=source_record_id,
                source_sha256=source_sha256,
                epistemic_tag=d_tag,
                last_verified_state=summary or d_label,
                blocker=blocker,
                event_row=event_row,
                metadata_updates={"decision_kind": kind, "repo": repo},
            )
            touched.append(d_thread)
            self._link_pair(repo_thread, d_thread, weight=1.0, reason="decision")
            for ft in file_threads:
                self._link_pair(ft, d_thread, weight=1.2, reason="decision")

        # Friction / OOM / recurring failure / blocked events.
        if kind in {"friction", "oom", "voice_oom", "error", "failure", "blocked", "refused", "recurring_failure", "friction_resolved"}:
            f_label = topic or summary or kind
            f_id = f"friction:{_slug(ev.get('entity_id') or f_label, 'friction')}"
            prev_f = self._threads.get(f_id)
            occ = int((prev_f.metadata.get("occurrence_count", 0) if prev_f else 0)) + 1
            if kind == "friction_resolved" or explicit_status == "resolved":
                f_status = "resolved"
                f_clear = True
            else:
                f_status = explicit_status or ("blocked" if (blocker or occ >= 2 or kind in {"oom", "voice_oom", "blocked", "refused"}) else "active")
                f_clear = False
            f_thread = self._upsert(
                entity_id=f_id,
                entity_type="FRICTION",
                label=f_label,
                ts=ts,
                status=f_status,
                source_record_id=source_record_id,
                source_sha256=source_sha256,
                epistemic_tag=epistemic_tag,
                last_verified_state=summary or f"{f_label} ({occ}x)",
                blocker=blocker or ("" if f_clear else (summary or f_label)),
                clear_blockers=f_clear,
                event_row=event_row,
                metadata_updates={"occurrence_count": occ, "repo": repo, "window_app": win_app},
            )
            touched.append(f_thread)
            self._link_pair(repo_thread, f_thread, weight=1.0, reason="friction")
            for ft in file_threads:
                self._link_pair(ft, f_thread, weight=1.3, reason="causes_friction")

        # Generic session topic / explicit entity fallback.
        if topic and not touched:
            e_type = str(ev.get("entity_type") or "SESSION_TOPIC")
            if e_type not in ENTITY_TYPES:
                e_type = "SESSION_TOPIC"
            prefix = "topic" if e_type == "SESSION_TOPIC" else e_type.casefold()
            s_thread = self._upsert(
                entity_id=f"{prefix}:{_slug(topic, 'topic')}",
                entity_type=e_type,
                label=topic,
                ts=ts,
                status=explicit_status or ("blocked" if blocker else "active"),
                source_record_id=source_record_id,
                source_sha256=source_sha256,
                epistemic_tag=epistemic_tag,
                last_verified_state=summary or topic,
                blocker=blocker,
                clear_blockers=(explicit_status == "resolved"),
                event_row=event_row,
                metadata_updates={"repo": repo, "window_app": win_app},
            )
            touched.append(s_thread)
            self._link_pair(repo_thread, s_thread, weight=1.0, reason="session_topic")
            for ft in file_threads:
                self._link_pair(ft, s_thread, weight=1.1, reason="session_topic")
        elif topic and touched:
            # Link any already-touched threads to an explicitly named topic if it isn't already created.
            topic_id = f"topic:{_slug(topic, 'topic')}"
            if all(t.entity_id != topic_id for t in touched) and kind not in {
                "goal_created", "add_goal", "goal_updated", "goal_completed", "complete_goal",
                "goal_blocked", "goal_stalled", "decision", "architecture_decision",
                "stance_override", "alias_approved", "note", "add_note",
                "friction", "oom", "voice_oom", "error", "failure", "blocked",
                "refused", "recurring_failure", "friction_resolved",
                "test_run", "run_tests", "tests", "test_result", "test_failure",
                "window_transition", "desktop_context", "desktop_window", "focus_window",
            }:
                s_thread = self._upsert(
                    entity_id=topic_id,
                    entity_type="SESSION_TOPIC",
                    label=topic,
                    ts=ts,
                    status=explicit_status or "active",
                    source_record_id=source_record_id,
                    source_sha256=source_sha256,
                    epistemic_tag=epistemic_tag,
                    last_verified_state=summary or topic,
                    blocker=blocker,
                    event_row=event_row,
                    metadata_updates={"repo": repo},
                )
                for other in list(touched):
                    self._link_pair(s_thread, other, weight=1.0, reason="session_topic")
                touched.append(s_thread)

        # Link co-occurring touched non-repo threads to each other when >1 touched in one turn.
        non_repo = [t for t in touched if t.entity_type != "REPO"]
        if len(non_repo) > 1:
            anchor = non_repo[0]
            for other in non_repo[1:]:
                self._link_pair(anchor, other, weight=1.0, reason=kind or "co_occurred")

        if persist and touched:
            self.save()
        self._last_update_ms = round((time.perf_counter() - started) * 1000.0, 4)
        return touched

    # -- ACT-R activation dynamics ---------------------------------------
    def base_activation(self, thread: EntityThread, *, now: float | None = None) -> float:
        """Exact ACT-R Base-Level Learning B_i(t) with O(1) bounded older summary."""
        t = self._now(now)
        d = self.decay_d
        total = 0.0

        recent = thread.access_times
        if recent:
            for tj in recent:
                age = max(t - float(tj), self.eps)
                total += age ** (-d)
        elif thread.older_access_count == 0:
            age = max(t - float(thread.last_seen_ts or thread.created_ts or t), self.eps)
            total += age ** (-d)

        m = thread.older_access_count
        if m > 0:
            a_low = max(t - float(thread.older_last_ts), self.eps)
            a_high = max(t - float(thread.older_first_ts), self.eps)
            if a_high < a_low:
                a_high = a_low
            span = a_high - a_low
            if span <= 1e-9:
                total += m * (a_low ** (-d))
            elif abs(1.0 - d) <= 1e-9:
                total += m * (math.log(a_high / a_low) / span)
            else:
                integral = (a_high ** (1.0 - d) - a_low ** (1.0 - d)) / (1.0 - d)
                total += m * (integral / span)

        return math.log(max(total, 1e-12))

    def _resolve_context_cues(self, context: dict | None) -> list[tuple[str, float, bool]]:
        """Return list of ``(cue_entity_id, weight_W_k, allow_self_full)`` from working context."""
        if not context:
            return []
        cues: dict[str, tuple[float, bool]] = {}

        def add_channel(matched_ids: list[str], total_weight: float, allow_self: bool) -> None:
            unique = list(dict.fromkeys(cid for cid in matched_ids if cid in self._threads))
            if not unique:
                return
            per_cue = total_weight / len(unique)
            for cid in unique:
                prev_w, prev_self = cues.get(cid, (0.0, False))
                cues[cid] = (prev_w + per_cue, prev_self or allow_self)

        # 1. Active repo (ambient container -> allow_self=False so it boosts children, not itself over work).
        repo = str(context.get("repo") or "").strip()
        if repo:
            repo_id = f"repo:{_slug(repo, 'repo')}"
            if repo_id in self._threads:
                add_channel([repo_id], 1.0, False)
            else:
                low_repo = repo.casefold()
                matches = [
                    t.entity_id for t in self._threads.values()
                    if t.entity_type == "REPO" and t.label.casefold() == low_repo
                ]
                add_channel(matches, 1.0, False)

        # 2. Mentioned files.
        raw_files = context.get("files") or ()
        if isinstance(raw_files, str):
            raw_files = [raw_files]
        file_matches: list[str] = []
        for f in raw_files:
            norm = _norm_path(str(f)).casefold()
            if not norm:
                continue
            direct = f"file:{norm}"
            if direct in self._threads:
                file_matches.append(direct)
                continue
            base = Path(norm).name
            for t in self._threads.values():
                if t.entity_type == "FILE":
                    t_norm = t.label.casefold()
                    if t_norm == norm or Path(t_norm).name == base:
                        file_matches.append(t.entity_id)
        add_channel(file_matches, 1.5, True)

        # 3. Foreground Win32 app / window title.
        app = str(context.get("foreground_app") or "").strip()
        title = str(context.get("foreground_title") or "").strip()
        win_matches: list[str] = []
        if app or title:
            app_stem = Path(app).stem.casefold() if app else ""
            title_tokens = set(_tokens(title))
            for t in self._threads.values():
                if app_stem and (
                    app_stem in t.label.casefold()
                    or Path(str(t.metadata.get("window_app", ""))).stem.casefold() == app_stem
                ):
                    win_matches.append(t.entity_id)
                elif title_tokens and set(_tokens(t.label)) & title_tokens:
                    win_matches.append(t.entity_id)
        add_channel(win_matches, 1.0, True)

        # 4. Active goals.
        active_goals = context.get("active_goals") or ()
        goal_matches: list[str] = []
        for g in active_goals:
            g_id = str(getattr(g, "id", g) or "").strip()
            g_title = str(getattr(g, "title", "") or "").strip()
            if g_id and f"goal:{_slug(g_id, 'goal')}" in self._threads:
                goal_matches.append(f"goal:{_slug(g_id, 'goal')}")
            elif g_title:
                key = f"goal:{_slug(g_title, 'goal')}"
                if key in self._threads:
                    goal_matches.append(key)
        add_channel(goal_matches, 1.0, True)

        # 5. Active intent / utterance / query.
        q_text = " ".join(
            str(context.get(k) or "") for k in ("query", "utterance", "intent") if context.get(k)
        ).strip()
        q_tokens = set(_tokens(q_text))
        if q_tokens:
            q_matches: list[str] = []
            for t in self._threads.values():
                if t.entity_id in q_tokens or t.label.casefold() in q_text.casefold():
                    q_matches.append(t.entity_id)
                    continue
                t_tokens = set(_tokens(f"{t.label} {t.last_verified_state} {' '.join(t.open_blockers)}"))
                if q_tokens & t_tokens:
                    q_matches.append(t.entity_id)
            add_channel(q_matches, 2.0, True)

        # 6. Explicit cue entity IDs if provided by callers/tests.
        for cid in (context.get("cues") or context.get("entity_ids") or ()):
            if cid in self._threads:
                prev_w, prev_self = cues.get(cid, (0.0, False))
                cues[cid] = (prev_w + 1.0, True)

        return [(cid, w, allow_self) for cid, (w, allow_self) in cues.items()]

    def spreading_activation(
        self,
        thread: EntityThread,
        cues: list[tuple[str, float, bool]],
    ) -> tuple[float, tuple[str, ...]]:
        if not cues:
            return 0.0, ()
        total = 0.0
        reasons: list[str] = []
        for cue_id, w_k, allow_self in cues:
            cue = self._threads.get(cue_id)
            if cue is None:
                continue
            if cue_id == thread.entity_id:
                s_ki = self.s_max if allow_self else (0.25 * self.s_max)
                total += w_k * s_ki
                reasons.append(f"direct:{cue.label}")
                continue
            edge = next((e for e in cue.linked_entities if e.get("target_id") == thread.entity_id), None)
            if edge is None:
                continue
            fan_k = max(1, len(cue.linked_entities))
            s_ki = _spreading_strength(fan_k, self.s_max)
            edge_w = float(edge.get("weight", 1.0))
            total += w_k * min(1.5, max(0.25, edge_w)) * s_ki
            reasons.append(f"{edge.get('reason', 'linked')}:{cue.label}(fan={fan_k})")
        return total, tuple(reasons)

    def score_threads(
        self,
        context: dict | None = None,
        *,
        now: float | None = None,
        limit: int = 10,
        entity_types: Iterable[str] | None = None,
        statuses: Iterable[str] | None = None,
    ) -> list[ScoredThread]:
        t_now = self._now(now)
        cues = self._resolve_context_cues(context)
        type_filter = set(entity_types) if entity_types is not None else None
        status_filter = set(statuses) if statuses is not None else None

        scored: list[ScoredThread] = []
        for thread in self._threads.values():
            if type_filter is not None and thread.entity_type not in type_filter:
                continue
            if status_filter is not None and thread.status not in status_filter:
                continue
            base = self.base_activation(thread, now=t_now)
            spread, reasons = self.spreading_activation(thread, cues)
            activation = base + spread
            age_s = max(0.0, t_now - float(thread.last_seen_ts or thread.created_ts))
            scored.append(
                ScoredThread(
                    thread=thread,
                    activation=round(activation, 6),
                    base_activation=round(base, 6),
                    spreading_activation=round(spread, 6),
                    age_seconds=round(age_s, 3),
                    iso_last_seen=_iso_utc(thread.last_seen_ts),
                    reasons=reasons,
                )
            )
        scored.sort(key=lambda item: (item.activation, -item.age_seconds, item.thread.entity_id), reverse=True)
        return scored[: max(0, int(limit))] if limit is not None else scored

    # -- /threads, /why, continuity recall -------------------------------
    @staticmethod
    def _is_stalled_or_friction(scored: ScoredThread) -> bool:
        thread = scored.thread
        if thread.status in {"stalled", "blocked", "reversed"} or thread.entity_type == "FRICTION":
            return True
        return (
            thread.status == "active"
            and thread.entity_type in {"GOAL", "SESSION_TOPIC"}
            and scored.age_seconds >= STALE_THRESHOLD_SECONDS
        )

    def format_threads(
        self,
        context: dict | None = None,
        *,
        now: float | None = None,
        limit: int = 8,
    ) -> str:
        t_now = self._now(now)
        if not self._threads:
            return "No tracked entity threads yet."
        active_statuses = ("active", "stalled", "blocked", "reversed")
        ranked = self.score_threads(context, now=t_now, limit=limit, statuses=active_statuses)
        if not ranked:
            ranked = self.score_threads(context, now=t_now, limit=limit)
        lines = [f"Active and stalled threads ({len(ranked)} of {len(self._threads)}):"]
        for idx, item in enumerate(ranked, 1):
            t = item.thread
            status_tag = t.status
            if t.status == "active" and self._is_stalled_or_friction(item):
                status_tag = "stalled"
            age_str = _format_age(item.age_seconds)
            state = f" | {t.last_verified_state}" if t.last_verified_state else ""
            blockers = f" | blocker: {t.open_blockers[0]}" if t.open_blockers else ""
            lines.append(
                f"{idx}. [{t.entity_type}] {t.label} ({status_tag}, A={item.activation:+.2f}, "
                f"{age_str} at {item.iso_last_seen}){state}{blockers}"
            )
        return "\n".join(lines)

    def _match_topic(self, topic: str, context: dict | None, now: float) -> tuple[EntityThread | None, float]:
        clean = (topic or "").strip()
        if not clean or not self._threads:
            return None, 0.0
        low = clean.casefold()
        slugged = _slug(clean, "")
        q_tokens = set(_tokens(clean))
        scored_all = {s.thread.entity_id: s for s in self.score_threads(context, now=now, limit=len(self._threads))}

        best_thread: EntityThread | None = None
        best_score = 0.0
        for thread in self._threads.values():
            match_score = 0.0
            if thread.entity_id.casefold() == low or thread.label.casefold() == low:
                match_score = 10.0
            elif slugged and thread.entity_id.endswith(f":{slugged}"):
                match_score = 8.0
            elif low in thread.label.casefold() or low in thread.entity_id.casefold():
                match_score = 6.0
            elif q_tokens:
                t_tokens = set(_tokens(f"{thread.label} {thread.entity_id} {thread.last_verified_state}"))
                overlap = q_tokens & t_tokens
                if overlap:
                    match_score = 3.0 * (len(overlap) / max(1, len(q_tokens)))
            if match_score <= 0.0:
                continue
            act = scored_all[thread.entity_id].activation if thread.entity_id in scored_all else 0.0
            total = match_score + 0.05 * act
            if best_thread is None or total > best_score:
                best_score = total
                best_thread = thread
        return best_thread, best_score

    def explain_topic(
        self,
        topic: str,
        *,
        context: dict | None = None,
        now: float | None = None,
    ) -> TopicExplanation:
        t_now = self._now(now)
        clean = (topic or "").strip()
        if not clean:
            return TopicExplanation(
                topic="",
                matched=False,
                thread=None,
                activation=None,
                iso_last_seen="",
                age_text="",
                last_verified_state="",
                open_blockers=(),
                linked=(),
                events=(),
                provenance=(),
                text="Specify a topic to explain, for example /why voice_io.py.",
            )

        thread, _ = self._match_topic(clean, context, t_now)
        if thread is None:
            return TopicExplanation(
                topic=clean,
                matched=False,
                thread=None,
                activation=None,
                iso_last_seen="",
                age_text="",
                last_verified_state="",
                open_blockers=(),
                linked=(),
                events=(),
                provenance=(),
                text=f"No verified thread matches '{_safe_slot(clean, limit=64)}'.",
            )

        cues = self._resolve_context_cues(context)
        base = self.base_activation(thread, now=t_now)
        spread, _ = self.spreading_activation(thread, cues)
        activation = round(base + spread, 6)
        age_s = max(0.0, t_now - float(thread.last_seen_ts or thread.created_ts))
        age_text = _format_age(age_s)
        iso_seen = _iso_utc(thread.last_seen_ts)

        linked_scored: list[ScoredThread] = []
        for edge in thread.linked_entities:
            target = self._threads.get(str(edge.get("target_id", "")))
            if target is None:
                continue
            t_base = self.base_activation(target, now=t_now)
            t_spread, t_reasons = self.spreading_activation(target, cues)
            t_age = max(0.0, t_now - float(target.last_seen_ts or target.created_ts))
            linked_scored.append(
                ScoredThread(
                    thread=target,
                    activation=round(t_base + t_spread, 6),
                    base_activation=round(t_base, 6),
                    spreading_activation=round(t_spread, 6),
                    age_seconds=round(t_age, 3),
                    iso_last_seen=_iso_utc(target.last_seen_ts),
                    reasons=t_reasons or (str(edge.get("reason", "linked")),),
                )
            )
        linked_scored.sort(
            key=lambda s: (
                1 if s.thread.entity_type in {"DECISION", "FRICTION", "GOAL"} else 0,
                s.activation,
            ),
            reverse=True,
        )

        prov_list = [{
            "entity_id": thread.entity_id,
            "source_record_id": thread.source_record_id,
            "source_sha256": thread.source_sha256,
            "sha8": (thread.source_sha256 or thread.content_sha256())[:8],
            "epistemic_tag": thread.epistemic_tag,
        }]
        for item in linked_scored[:4]:
            lt = item.thread
            prov_list.append({
                "entity_id": lt.entity_id,
                "source_record_id": lt.source_record_id,
                "source_sha256": lt.source_sha256,
                "sha8": (lt.source_sha256 or lt.content_sha256())[:8],
                "epistemic_tag": lt.epistemic_tag,
            })

        events = tuple(thread.event_history[-5:])
        blockers = tuple(thread.open_blockers)
        state = thread.last_verified_state or f"status {thread.status}"

        parts = [
            f"[{thread.entity_type}] {thread.label} ({thread.status}, seen {age_text} on {iso_seen}, "
            f"A={activation:+.2f} [B={base:+.2f}, S={spread:+.2f}])",
            f"Verified state: {state}",
        ]
        if blockers:
            parts.append("Open blockers: " + "; ".join(blockers))
        if linked_scored:
            linked_str = "; ".join(
                f"{s.thread.entity_type}:{s.thread.label} ({s.thread.status})"
                for s in linked_scored[:4]
            )
            parts.append(f"Linked threads: {linked_str}")
        if events:
            ev_str = "; ".join(
                f"{e.get('iso', '')} {e.get('kind', '')} - {e.get('summary', '')}"
                for e in events[-3:]
            )
            parts.append(f"Recent events: {ev_str}")
        parts.append(
            f"Provenance: {thread.epistemic_tag} ({thread.source_record_id or thread.entity_id}, "
            f"sha {(thread.source_sha256 or thread.content_sha256())[:8]})"
        )

        return TopicExplanation(
            topic=clean,
            matched=True,
            thread=thread,
            activation=activation,
            iso_last_seen=iso_seen,
            age_text=age_text,
            last_verified_state=state,
            open_blockers=blockers,
            linked=tuple(linked_scored),
            events=events,
            provenance=tuple(prov_list),
            text="\n".join(parts),
        )

    def format_why(
        self,
        topic: str,
        *,
        context: dict | None = None,
        now: float | None = None,
    ) -> str:
        return self.explain_topic(topic, context=context, now=now).text

    def continuity_recall(
        self,
        query: str = "",
        context: dict | None = None,
        *,
        now: float | None = None,
        limit: int = 3,
    ) -> ContinuityRecall:
        t_now = self._now(now)
        clean_query = (query or "").strip()

        # Check if user specifically asked "what happened with <X>?"
        specific_topic = ""
        for pat in _SPECIFIC_QUERY_PATTERNS:
            m = pat.search(clean_query)
            if m:
                specific_topic = _safe_slot(m.group(1), limit=80)
                break

        if specific_topic:
            matched_thread, _ = self._match_topic(specific_topic, context, t_now)
            if matched_thread is None:
                return ContinuityRecall(
                    threads=(),
                    top_thread=None,
                    stalled_or_friction=(),
                    hud_cue="",
                    summary=f"I don't have a verified thread for '{specific_topic}' yet.",
                )

        effective_ctx = dict(context or {})
        if clean_query and "query" not in effective_ctx:
            effective_ctx["query"] = clean_query

        if not self._threads:
            return ContinuityRecall(
                threads=(),
                top_thread=None,
                stalled_or_friction=(),
                hud_cue="",
                summary="I haven't logged any project or goal threads yet.",
            )

        all_scored = self.score_threads(effective_ctx, now=t_now, limit=len(self._threads))
        # Prefer non-REPO work threads when present, unless a specific REPO was explicitly queried.
        non_resolved = [s for s in all_scored if s.thread.status != "resolved"]
        pool = non_resolved or all_scored
        if specific_topic:
            matched_thread, _ = self._match_topic(specific_topic, effective_ctx, t_now)
            if matched_thread is not None:
                pool = sorted(
                    pool if any(s.thread.entity_id == matched_thread.entity_id for s in pool) else all_scored,
                    key=lambda s: (1 if s.thread.entity_id == matched_thread.entity_id else 0, s.activation),
                    reverse=True,
                )
        elif not clean_query or not specific_topic:
            work_pool = [s for s in pool if s.thread.entity_type != "REPO"]
            if work_pool:
                pool = work_pool

        top_list = tuple(pool[: max(1, int(limit))])
        top = top_list[0] if top_list else None

        active_repo = str(effective_ctx.get("repo") or "").strip().casefold()
        stalled_list = tuple(
            s for s in (non_resolved or all_scored)
            if self._is_stalled_or_friction(s)
            and (
                not active_repo
                or s.spreading_activation > 0.0
                or str(s.thread.metadata.get("repo", "")).casefold() == active_repo
            )
        )
        if not stalled_list:
            stalled_list = tuple(s for s in (non_resolved or all_scored) if self._is_stalled_or_friction(s))
        # The ambient REPO container inherits "blocked" from its children; the
        # HUD cue should name the concrete work thread, not the container.
        stalled_work = tuple(s for s in stalled_list if s.thread.entity_type != "REPO")
        if stalled_work:
            stalled_list = stalled_work

        hud_cue = ""
        if stalled_list:
            cue_item = stalled_list[0]
            has_context = bool(effective_ctx.get("repo") or effective_ctx.get("foreground_app") or effective_ctx.get("files"))
            if not has_context or cue_item.spreading_activation > 0.0 or (
                active_repo and str(cue_item.thread.metadata.get("repo", "")).casefold() == active_repo
            ):
                kind_label = "Friction" if cue_item.thread.entity_type == "FRICTION" else "Stalled"
                hud_cue = _safe_slot(
                    f"{kind_label}: {cue_item.thread.label} ({_format_age(cue_item.age_seconds, compact=True)})",
                    limit=96,
                )

        if top is None:
            summary = "I haven't logged any project or goal threads yet."
        else:
            t = top.thread
            age_text = _format_age(top.age_seconds)
            state = t.last_verified_state or f"status is {t.status}"
            summary = f"You last worked on {t.label} on {top.iso_last_seen} ({age_text}), where {state}."
            if t.open_blockers:
                summary += f" Open blocker is {t.open_blockers[0]}."

        return ContinuityRecall(
            threads=top_list,
            top_thread=top,
            stalled_or_friction=stalled_list,
            hud_cue=hud_cue,
            summary=summary,
        )

    def stats(self) -> dict:
        t_now = self._now()
        scored = self.score_threads(now=t_now, limit=1)
        top = scored[0] if scored else None
        return {
            "thread_count": len(self._threads),
            "active_count": sum(1 for t in self._threads.values() if t.status == "active"),
            "stalled_count": sum(1 for t in self._threads.values() if t.status == "stalled"),
            "blocked_count": sum(1 for t in self._threads.values() if t.status == "blocked"),
            "friction_count": sum(1 for t in self._threads.values() if t.entity_type == "FRICTION"),
            "top_activation": top.activation if top is not None else 0.0,
            "top_label": top.thread.label if top is not None else "",
            "last_update_ms": self._last_update_ms,
            "integrity_errors": len(self._integrity_errors),
        }
