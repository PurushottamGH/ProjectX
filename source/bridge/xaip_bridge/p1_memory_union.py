"""Pillar 3: Self-built local associative hippocampus with strict Ring 0 dereference gate.

Combines four purely local signals (zero external models, zero PyTorch):
  (a) Dense local semantic embeddings (dim=128): word/subword + char 3-4 gram
      TF-IDF -> local PPMI co-occurrence expansion + pure-NumPy randomized
      truncated SVD / orthogonal random projection -> contrastive InfoNCE
      projection matrix trained strictly on local Mind + WorldModel links.
  (b) BM25 lexical scoring over local tokens and subwords.
  (c) ACT-R activation weighting A_i(t) from WorldModel (with local base-level
      decay fallback for unlinked records).
  (d) Modern Hopfield associative retrieval: softmax(beta * K @ q) @ V over
      normalized episode/record keys and context-blended values.

Security invariant (Strict Dereference Gate):
  P1's candidate index stores NO raw payload text at rest and emits ONLY
  ``CandidateHit(record_id, store_kind, expected_sha256, association_score,
  reason_link, ...)``. Before any hit enters ResponsePlan, StanceEngine, or
  spoken output, ``dereference_and_verify()`` looks up the authoritative
  record live in Ring 0 / Mind / WorldModel storage, recomputes its exact
  content SHA-256, checks against secrets/redactions and unverified flags, and
  attaches an authoritative ``epistemic_tag``. Any missing, tampered,
  hash-mismatched, redacted/secret, or unverified candidate is dropped
  immediately and increments ``dereference_rejected_count``.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from xaip_bridge.code_inspector import is_sensitive_path
from xaip_bridge.native_memory import HEX_SECRET

EPISTEMIC_TAGS = (
    "verified_execution",
    "ring0_fact",
    "owner_goal",
    "owner_note",
    "world_thread",
    "reflection",
)

_RING0_BUCKETS: dict[str, tuple[str, str]] = {
    "FACT|": ("ring0_fact", "ring0_fact"),
    "RELATION|": ("ring0_relation", "ring0_fact"),
    "PHRASE|": ("ring0_phrase", "ring0_fact"),
    "CONCEPT|": ("ring0_concept", "verified_execution"),
    "TOOL|": ("ring0_tool", "verified_execution"),
    "SCHEMA|": ("ring0_schema", "verified_execution"),
}

_STORE_TO_RING0_PREFIX: dict[str, str] = {
    store_kind: prefix for prefix, (store_kind, _) in _RING0_BUCKETS.items()
}

_STORE_TO_TAG: dict[str, str] = {
    **{store_kind: tag for store_kind, tag in _RING0_BUCKETS.values()},
    "owner_goal": "owner_goal",
    "owner_note": "owner_note",
    "reflection": "reflection",
    "corpus": "verified_execution",
    "episode": "verified_execution",
    "world_thread": "world_thread",
}

_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
    "did", "do", "does", "done", "for", "from", "had", "has", "have", "how",
    "i", "if", "in", "into", "is", "it", "its", "me", "my", "no", "not", "of",
    "on", "or", "our", "so", "that", "the", "their", "them", "then", "there",
    "these", "they", "this", "those", "to", "was", "we", "were", "what",
    "when", "where", "which", "who", "why", "will", "with", "you", "your",
})

_SECRET_PATTERNS = (
    re.compile(r"\bbearer\s+[A-Za-z0-9._\-]{8,}", re.I),
    re.compile(r"\b(?:password|passwd|pwd|api[_ -]?key|secret|token|credential|auth[_ -]?key)\s*[:=]\s*\S+", re.I),
    re.compile(r"\b(?:sk-(?:proj-)?|gh[pousr]_|AIza|AKIA)[A-Za-z0-9_\-]{8,}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"<REDACTED>", re.I),
    re.compile(r"\b[A-Z][A-Z0-9_]{2,}=\S{6,}"),
)

_UNVERIFIED_STATUSES = frozenset({
    "unverified",
    "contested",
    "invalidated",
    "superseded",
    "rejected",
    "forged",
})

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_CAMEL_RE = re.compile(r"([a-z0-9])([A-Z])|([A-Z]+)([A-Z][a-z])")

_MAX_VOCAB_WORDS = 512
_CHAR_BINS = 256
_DEFAULT_DIM = 128
_BM25_K1 = 1.5
_BM25_B = 0.75


@dataclass(frozen=True)
class CandidateHit:
    """Pointer-only candidate emitted by P1 associative retrieval (never raw text)."""

    record_id: str
    store_kind: str
    expected_sha256: str
    association_score: float
    reason_link: str
    dense_score: float = 0.0
    bm25_score: float = 0.0
    hopfield_score: float = 0.0
    actr_activation: float = 0.0


@dataclass(frozen=True)
class VerifiedMemoryHit:
    """Authoritatively dereferenced, SHA-256-verified memory hit."""

    record_id: str
    store_kind: str
    sha256: str
    epistemic_tag: str
    text: str
    timestamp: float
    iso_date: str
    association_score: float
    hopfield_score: float
    actr_activation: float
    reason_link: str
    verified: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MemoryRecallResult:
    """Complete verified recall response for `/recall` and conversational recall."""

    query: str
    hits: tuple[VerifiedMemoryHit, ...]
    rejected_count: int
    latency_ms: float
    formatted: str


@dataclass(frozen=True)
class _IndexSlot:
    """Compact structural metadata retained in P1 index (zero raw text stored)."""

    record_id: str
    store_kind: str
    expected_sha256: str
    timestamp: float
    base_actr: float
    doc_len: int
    token_counts: tuple[tuple[int, int], ...]
    linked_record_ids: tuple[str, ...]
    short_id: str


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _canonical_sha256(payload: Any) -> str:
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _iso_utc(timestamp: float) -> str:
    if not isinstance(timestamp, (int, float)) or not math.isfinite(timestamp) or timestamp <= 0.0:
        return ""
    try:
        return datetime.fromtimestamp(float(timestamp), tz=timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
    except (OSError, OverflowError, ValueError):
        return ""


def _split_camel(text: str) -> str:
    return _CAMEL_RE.sub(lambda m: f"{m.group(1) or m.group(3)} {m.group(2) or m.group(4)}", text)


def _tokenize(text: str, *, drop_stopwords: bool = True) -> list[str]:
    if not text:
        return []
    raw_words = re.findall(r"[A-Za-z0-9_]+", text)
    tokens: list[str] = []
    for raw in raw_words:
        low = raw.lower()
        if len(low) >= 2 and (not drop_stopwords or low not in _STOPWORDS):
            tokens.append(low)
        expanded = _split_camel(raw).replace("_", " ")
        for sub in expanded.split():
            sub_low = sub.lower()
            if (
                sub_low != low
                and len(sub_low) >= 2
                and (not drop_stopwords or sub_low not in _STOPWORDS)
            ):
                tokens.append(sub_low)
    return tokens


def _char_grams(text: str) -> list[tuple[int, float]]:
    compact = re.sub(r"[^a-z0-9]+", "", (text or "").lower())
    if len(compact) < 3:
        return []
    bins: dict[int, float] = {}
    for size in (3, 4):
        for idx in range(len(compact) - size + 1):
            gram = compact[idx : idx + size].encode("utf-8")
            digest = hashlib.blake2b(gram, digest_size=4).digest()
            val = int.from_bytes(digest, "little")
            bucket = val % _CHAR_BINS
            sign = 1.0 if ((val >> 8) & 1) == 0 else -1.0
            bins[bucket] = bins.get(bucket, 0.0) + sign
    return list(bins.items())


def _contains_secret_or_redaction(text: str) -> bool:
    if not text:
        return False
    if HEX_SECRET.search(text):
        return True
    for pattern in _SECRET_PATTERNS:
        if pattern.search(text):
            return True
    for word in text.split():
        # Keep a leading dot: dotfiles such as ".env" and ".brain-key" are
        # exactly the names that must never reach the index. Stripping the dot
        # first silently turned them into harmless-looking words.
        cleaned = word.strip(",:;'\"`()[]{}").rstrip(".")
        if not cleaned:
            continue
        if "." in cleaned or "/" in cleaned or "\\" in cleaned:
            if is_sensitive_path(cleaned):
                return True
            lowered = cleaned.casefold()
            if lowered in {".env", ".brain-key"} or lowered.startswith(".env."):
                return True
    return False


def _clean_text(text: str, *, max_chars: int = 320) -> str:
    cleaned = re.sub(r"[\x00-\x1f\x7f\ufeff]+", " ", str(text or ""))
    collapsed = re.sub(r"\s+", " ", cleaned).strip()
    return collapsed[:max_chars]


def _normalize_rows(mat: np.ndarray) -> np.ndarray:
    if mat.size == 0:
        return mat.astype(np.float32, copy=False)
    norms = np.linalg.norm(mat, axis=-1, keepdims=True)
    safe = np.where(norms > 1e-8, norms, 1.0)
    out = mat / safe
    zero_mask = (norms <= 1e-8).squeeze(-1) if mat.ndim > 1 else (norms <= 1e-8)
    if np.any(zero_mask):
        if mat.ndim == 1:
            return np.zeros_like(mat, dtype=np.float32)
        out[zero_mask] = 0.0
    return out.astype(np.float32, copy=False)


def _normalize_vec(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-8:
        return np.zeros_like(vec, dtype=np.float32)
    return (vec / norm).astype(np.float32, copy=False)


def _softmax(logits: np.ndarray) -> np.ndarray:
    if logits.size == 0:
        return logits.astype(np.float32, copy=False)
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_vals = np.exp(np.clip(shifted, -40.0, 40.0))
    denom = np.sum(exp_vals, axis=-1, keepdims=True)
    return (exp_vals / np.where(denom > 1e-12, denom, 1.0)).astype(np.float32, copy=False)


def _actr_base(ts: float, now_ts: float, eps: float = 1.0, d: float = 0.5) -> float:
    if ts <= 0.0:
        return -2.0
    dt = max(now_ts - ts, eps)
    return float(math.log(dt ** (-d)))


def _sigmoid_actr(activation: float) -> float:
    clamped = max(-20.0, min(20.0, 0.35 * float(activation)))
    return 1.0 / (1.0 + math.exp(-clamped))


class P1MemoryUnion:
    """Self-built local associative memory union gated by live Ring 0 / Mind verification."""

    def __init__(
        self,
        client=None,
        memory=None,
        world_model=None,
        *,
        dim: int = _DEFAULT_DIM,
        beta: float = 6.0,
        now_fn: Callable[[], float] | None = None,
        seed: int = 0,
    ):
        self.client = client
        self.memory = memory
        self.world_model = world_model
        self.dim = max(16, int(dim))
        self.beta = max(0.1, float(beta))
        self._now_fn = now_fn or time.time
        self._seed = int(seed)

        # Pointer-only index state (NO raw text stored after refresh completes)
        self._slots: list[_IndexSlot] = []
        self._vocab: dict[str, int] = {}
        self._idf: np.ndarray = np.zeros(0, dtype=np.float32)
        self._postings: dict[int, list[tuple[int, int]]] = {}
        self._avgdl: float = 1.0
        self._w_proj: np.ndarray = np.zeros((0, self.dim), dtype=np.float32)
        self._m_contrast: np.ndarray = np.eye(self.dim, dtype=np.float32)
        self._k_hop: np.ndarray = np.zeros((0, self.dim), dtype=np.float32)
        self._v_hop: np.ndarray = np.zeros((0, self.dim), dtype=np.float32)
        self._store_counts: dict[str, int] = {}
        self._id_to_idx: dict[str, int] = {}

        # Live source reference for snapshot mode vs live client mode
        self._ring0_source_mode: str = "none"
        self._ring0_snapshot_ref: dict[str, Any] | None = None

        # Telemetry & security counters
        self.dereference_rejected_count: int = 0
        self.unverified_leaks: int = 0
        self.last_query_ms: float = 0.0
        self._last_refresh_ts: float = 0.0
        self._verify_cache: dict[str, Any] | None = None
        self._ring0_index: dict[tuple[str, str], tuple[dict, str]] | None = None

    # -- extraction helpers (used during indexing & live dereference) -----
    @staticmethod
    def _extract_ring0_text(prefix: str, record: dict[str, Any]) -> str:
        content = record.get("content") if isinstance(record.get("content"), dict) else record
        if prefix == "FACT|":
            parts = [str(content.get("text") or "")]
            if isinstance(content.get("data"), dict):
                parts.append(
                    " ".join(f"{k} {v}" for k, v in sorted(content["data"].items()))
                )
            # "file" is provenance, not content: it stays available as a link and
            # in the verified metadata, but must not create lexical recall hits.
            return _clean_text(" ".join(part for part in parts if part))
        if prefix == "RELATION|":
            q = str(content.get("question") or "")
            rows = content.get("rows")
            row_txt = json.dumps(rows, sort_keys=True, ensure_ascii=True)[:180] if rows else ""
            return _clean_text(f"{q} {row_txt}")
        if prefix == "CONCEPT|":
            return _clean_text(
                f"{content.get('name', '')} {content.get('template', '')} "
                f"{' '.join(content.get('keywords') or [])}"
            )
        if prefix == "TOOL|":
            return _clean_text(
                f"{content.get('name', '')} {content.get('source', '')[:200]}"
            )
        if prefix == "SCHEMA|":
            return _clean_text(
                f"{content.get('name', '')} {content.get('template', '')} "
                f"{json.dumps(content, sort_keys=True, ensure_ascii=True)[:180]}"
            )
        if prefix == "PHRASE|":
            return _clean_text(
                f"{content.get('utterance', '')} -> {content.get('canonical', content.get('canonical_command', ''))}"
            )
        return _clean_text(str(content.get("text") or record.get("text") or ""))

    @staticmethod
    def _is_ring0_record_verified(prefix: str, record: dict[str, Any]) -> bool:
        if not isinstance(record, dict):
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
        return True

    @staticmethod
    def _extract_ring0_ts(record: dict[str, Any]) -> float:
        for key in ("timestamp", "ts", "created_at"):
            val = record.get(key)
            if isinstance(val, (int, float)) and math.isfinite(val) and val > 0:
                return float(val)
        return 0.0

    @staticmethod
    def _undone_tx_ids(memory) -> set[str]:
        undone: set[str] = set()
        if memory is None:
            return undone
        try:
            for row in memory.episodes():
                if isinstance(row, dict) and row.get("undone_tx_id"):
                    undone.add(str(row["undone_tx_id"]))
        except Exception:
            pass
        try:
            for row in memory.corpus():
                if isinstance(row, dict) and row.get("tx_id") and (
                    row.get("undone")
                    or row.get("reverted")
                    or row.get("outcome") in {"undone", "reverted"}
                ):
                    undone.add(str(row["tx_id"]))
        except Exception:
            pass
        return undone

    @staticmethod
    def _is_corpus_verified(row: dict[str, Any], undone_tx_ids: set[str]) -> bool:
        if not isinstance(row, dict):
            return False
        if row.get("verified") is not True:
            return False
        outcome = str(row.get("outcome") or "").strip().lower()
        if outcome not in {"ok", "completed", "done", ""}:
            return False
        if str(row.get("ring") or "") == "R3":
            return False
        if row.get("resolved_intent") == "unknown":
            return False
        if row.get("undone") or row.get("reverted"):
            return False
        tx_id = row.get("tx_id")
        if tx_id and str(tx_id) in undone_tx_ids:
            return False
        return True

    @staticmethod
    def _is_episode_verified(row: dict[str, Any], undone_tx_ids: set[str]) -> bool:
        if not isinstance(row, dict):
            return False
        if row.get("executed") is not True:
            return False
        outcome = str(row.get("outcome") or "").strip().lower()
        if outcome not in {"ok", "completed", "done", ""}:
            return False
        if str(row.get("ring") or "") == "R3":
            return False
        tx_id = row.get("tx_id")
        if tx_id and str(tx_id) in undone_tx_ids:
            return False
        return True

    @staticmethod
    def _extract_thread_text(thread: Any) -> str:
        parts = [
            str(getattr(thread, "entity_type", "")),
            str(getattr(thread, "label", "")),
            str(getattr(thread, "status", "")),
            str(getattr(thread, "last_verified_state", "")),
        ]
        blockers = getattr(thread, "open_blockers", None) or []
        if blockers:
            parts.append("blockers " + " ".join(str(b) for b in blockers))
        for edge in (getattr(thread, "linked_entities", None) or [])[:8]:
            if isinstance(edge, dict):
                # Edge ids/labels describe the link; "reason" is a provenance
                # tag (for example voice_buffer_oom) and must not leak into
                # lexical scoring as if it were remembered content.
                parts.append(
                    str(
                        edge.get("target_label")
                        or edge.get("label")
                        or edge.get("entity_id")
                        or edge.get("target_id")
                        or ""
                    )
                )
        for ev in (getattr(thread, "event_history", None) or [])[-6:]:
            if isinstance(ev, dict):
                parts.append(str(ev.get("summary") or ""))
                parts.append(str(ev.get("kind") or ""))
        return _clean_text(" ".join(p for p in parts if p))

    @staticmethod
    def _thread_sha256(thread: Any) -> str:
        method = getattr(thread, "content_sha256", None)
        if callable(method):
            return str(method())
        to_dict = getattr(thread, "to_dict", None)
        if callable(to_dict):
            return _canonical_sha256(to_dict())
        return ""

    def _safe_ring0_fetch(self) -> dict[str, Any] | None:
        if self.client is None:
            return None
        try:
            data = self.client.memory()
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    def _gather_records(
        self,
        *,
        client_snapshot: dict[str, Any] | None,
        now_ts: float,
    ) -> tuple[list[dict[str, Any]], dict[str, float]]:
        """Collect authoritative snapshots exclusively for indexing."""
        records: list[dict[str, Any]] = []
        thread_activations: dict[str, float] = {}

        # 1) Ring 0 memory snapshot
        ring0_data: dict[str, Any] | None = None
        if client_snapshot is not None:
            self._ring0_source_mode = "snapshot"
            self._ring0_snapshot_ref = client_snapshot
            ring0_data = client_snapshot
        elif self.client is not None:
            self._ring0_source_mode = "client"
            self._ring0_snapshot_ref = None
            ring0_data = self._safe_ring0_fetch()
        else:
            self._ring0_source_mode = "none"
            self._ring0_snapshot_ref = None

        if isinstance(ring0_data, dict):
            for prefix, (store_kind, _tag) in _RING0_BUCKETS.items():
                entries = ring0_data.get(prefix)
                if not isinstance(entries, list):
                    continue
                for entry in entries:
                    if isinstance(entry, dict) and isinstance(entry.get("record"), dict):
                        record = entry["record"]
                        declared_sha = entry.get("sha256")
                        actual_sha = _canonical_sha256(record)
                        if declared_sha and str(declared_sha) != actual_sha:
                            continue
                    elif isinstance(entry, dict):
                        record = entry
                        actual_sha = _canonical_sha256(record)
                    else:
                        continue
                    if not self._is_ring0_record_verified(prefix, record):
                        continue
                    rec_id = str(record.get("id") or f"{prefix}{actual_sha[:16]}")
                    text = self._extract_ring0_text(prefix, record)
                    if not text or _contains_secret_or_redaction(text):
                        continue
                    ts = self._extract_ring0_ts(record)
                    links: list[str] = []
                    src_sha = ""
                    content = record.get("content") if isinstance(record.get("content"), dict) else {}
                    if content.get("file"):
                        links.append(str(content["file"]))
                    if content.get("source_sha256"):
                        src_sha = str(content["source_sha256"])
                        links.append(src_sha)
                    records.append({
                        "record_id": rec_id,
                        "store_kind": store_kind,
                        "expected_sha256": actual_sha,
                        "timestamp": ts,
                        "text": text,
                        "links": tuple(links),
                        "short_id": rec_id,
                    })

        # 2) Mind records (goals, notes, reflections, verified corpus & episodes)
        if self.memory is not None:
            integrity = {}
            try:
                integrity = self.memory.integrity() or {}
            except Exception:
                integrity = {}

            if integrity.get("goals", True):
                try:
                    for goal in self.memory.goals():
                        gdict = goal.to_dict() if hasattr(goal, "to_dict") else dict(goal)
                        gid = str(gdict.get("id") or "")
                        if not gid:
                            continue
                        rec_id = f"goal:{gid}"
                        text = _clean_text(
                            f"{gdict.get('title', '')} {gdict.get('project', '')} "
                            f"{gdict.get('blocker', '')} {gdict.get('status', '')}"
                        )
                        if not text or _contains_secret_or_redaction(text):
                            continue
                        links = [gid]
                        if gdict.get("project"):
                            links.append(f"project:{gdict['project']}")
                        records.append({
                            "record_id": rec_id,
                            "store_kind": "owner_goal",
                            "expected_sha256": _canonical_sha256(gdict),
                            "timestamp": float(gdict.get("updated_at") or gdict.get("created_at") or 0.0),
                            "text": text,
                            "links": tuple(links),
                            "short_id": gid,
                        })
                except Exception:
                    pass

            if integrity.get("notes", True):
                try:
                    for note in self.memory.notes():
                        ndict = note.to_dict() if hasattr(note, "to_dict") else dict(note)
                        nid = str(ndict.get("id") or "")
                        if not nid:
                            continue
                        rec_id = f"note:{nid}"
                        tags = [str(t) for t in (ndict.get("tags") or []) if t]
                        text = _clean_text(f"{ndict.get('text', '')} {' '.join(tags)}")
                        if not text or _contains_secret_or_redaction(text):
                            continue
                        links = [nid] + [f"tag:{t.lower()}" for t in tags]
                        records.append({
                            "record_id": rec_id,
                            "store_kind": "owner_note",
                            "expected_sha256": _canonical_sha256(ndict),
                            "timestamp": float(ndict.get("created_at") or 0.0),
                            "text": text,
                            "links": tuple(links),
                            "short_id": nid,
                        })
                except Exception:
                    pass

            if self._reflections_disk_ok():
                try:
                    for idx, refl in enumerate(self.memory.reflections()):
                        if not isinstance(refl, dict):
                            continue
                        raw_id = str(refl.get("id") or f"reflection-{idx}")
                        rec_id = raw_id if raw_id.startswith("reflection:") else f"reflection:{raw_id}"
                        wins = " ".join(
                            str(w.get("utterance", ""))
                            for w in (refl.get("wins") or [])
                            if isinstance(w, dict)
                        )
                        revs = " ".join(
                            str(r.get("utterance", ""))
                            for r in (refl.get("reversals") or [])
                            if isinstance(r, dict)
                        )
                        focus = " ".join(str(f) for f in (refl.get("top_focus_areas") or []))
                        text = _clean_text(f"{refl.get('summary', '')} {focus} {wins} {revs}")
                        if not text or _contains_secret_or_redaction(text):
                            continue
                        links = [raw_id] + [f"focus:{f.lower()}" for f in (refl.get("top_focus_areas") or [])]
                        records.append({
                            "record_id": rec_id,
                            "store_kind": "reflection",
                            "expected_sha256": _canonical_sha256(refl),
                            "timestamp": float(refl.get("timestamp") or 0.0),
                            "text": text,
                            "links": tuple(links),
                            "short_id": raw_id,
                        })
                except Exception:
                    pass

            undone_tx_ids = self._undone_tx_ids(self.memory)
            try:
                for idx, row in enumerate(self.memory.corpus()):
                    if not self._is_corpus_verified(row, undone_tx_ids):
                        continue
                    utterance = str(row.get("utterance") or "")
                    reply = str(row.get("grounded_reply") or "")
                    if _contains_secret_or_redaction(utterance) or _contains_secret_or_redaction(reply):
                        continue
                    text = _clean_text(
                        f"{utterance} {row.get('resolved_intent', '')} {reply} {row.get('outcome', '')}"
                    )
                    if not text:
                        continue
                    rec_id = f"corpus:{idx}"
                    links = []
                    if row.get("tx_id"):
                        links.append(f"tx:{row['tx_id']}")
                    records.append({
                        "record_id": rec_id,
                        "store_kind": "corpus",
                        "expected_sha256": _canonical_sha256(row),
                        "timestamp": float(row.get("ts") or 0.0),
                        "text": text,
                        "links": tuple(links),
                        "short_id": rec_id,
                    })
            except Exception:
                pass

            try:
                for idx, row in enumerate(self.memory.episodes()):
                    if not self._is_episode_verified(row, undone_tx_ids):
                        continue
                    utterance = str(row.get("utterance") or "")
                    outcome = str(row.get("outcome") or "")
                    window = str(row.get("window") or "")
                    if (
                        _contains_secret_or_redaction(utterance)
                        or _contains_secret_or_redaction(outcome)
                        or _contains_secret_or_redaction(window)
                    ):
                        continue
                    text = _clean_text(
                        f"{utterance} {row.get('intent', '')} {outcome} {window}"
                    )
                    if not text:
                        continue
                    rec_id = f"episode:{idx}"
                    links = []
                    if row.get("tx_id"):
                        links.append(f"tx:{row['tx_id']}")
                    if row.get("workspace"):
                        links.append(f"ws:{row['workspace']}")
                    records.append({
                        "record_id": rec_id,
                        "store_kind": "episode",
                        "expected_sha256": _canonical_sha256(row),
                        "timestamp": float(row.get("ts") or 0.0),
                        "text": text,
                        "links": tuple(links),
                        "short_id": rec_id,
                    })
            except Exception:
                pass

        # 3) WorldModel entity threads + live ACT-R activations
        if self.world_model is not None:
            try:
                threads = list(self.world_model.all_threads())
            except Exception:
                threads = []
            try:
                scored = self.world_model.score_threads(
                    context=None, now=now_ts, limit=max(len(threads) + 16, 64)
                )
                for item in scored:
                    t = getattr(item, "thread", None)
                    eid = getattr(t, "entity_id", None) if t is not None else None
                    act = getattr(item, "activation", None)
                    if eid and isinstance(act, (int, float)) and math.isfinite(act):
                        thread_activations[str(eid)] = float(act)
            except Exception:
                pass

            for thread in threads:
                eid = str(getattr(thread, "entity_id", "") or "")
                if not eid:
                    continue
                tag = str(getattr(thread, "epistemic_tag", "world_thread") or "world_thread")
                if tag.lower() in _UNVERIFIED_STATUSES:
                    continue
                sha = self._thread_sha256(thread)
                if not _SHA256_RE.fullmatch(sha):
                    continue
                text = self._extract_thread_text(thread)
                if not text or _contains_secret_or_redaction(text):
                    continue
                links: list[str] = [eid]
                src_id = str(getattr(thread, "source_record_id", "") or "")
                if src_id:
                    links.append(src_id)
                for edge in getattr(thread, "linked_entities", None) or []:
                    if isinstance(edge, dict):
                        target = edge.get("entity_id") or edge.get("target_id")
                        if target:
                            links.append(str(target))
                records.append({
                    "record_id": eid,
                    "store_kind": "world_thread",
                    "expected_sha256": sha,
                    "timestamp": float(getattr(thread, "last_seen_ts", 0.0) or 0.0),
                    "text": text,
                    "links": tuple(links),
                    "short_id": eid,
                })

        return records, thread_activations

    def _reflections_disk_ok(self) -> bool:
        if self.memory is None or not hasattr(self.memory, "mind_dir"):
            return True
        path = Path(self.memory.mind_dir) / "reflections.json"
        if not path.is_file():
            return True
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        if not isinstance(payload, dict):
            return False
        items = payload.get("items")
        if not isinstance(items, list):
            return False
        expected = payload.get("digest")
        if expected and expected != _canonical_sha256(items):
            return False
        expected_state = payload.get("state_digest")
        if expected_state:
            state_body = {
                "last_reflected_episode_index": payload.get("last_reflected_episode_index", 0),
                "dismissed_nudges": payload.get("dismissed_nudges", []),
                "items": items,
                "pending_alias_candidates": payload.get("pending_alias_candidates", []),
                "dismissed_alias_candidates": payload.get("dismissed_alias_candidates", []),
            }
            if expected_state != _canonical_sha256(state_body):
                return False
        return True

    # -- local associative training (SVD + PPMI + contrastive) ------------
    def _build_positive_pairs(
        self,
        records: list[dict[str, Any]],
        doc_tokens: list[Counter[int]],
        idf_arr: np.ndarray,
    ) -> dict[int, dict[int, float]]:
        n = len(records)
        adj: dict[int, dict[int, float]] = defaultdict(dict)
        if n < 2:
            return adj

        def add_edge(i: int, j: int, w: float) -> None:
            if i == j or w <= 0.0:
                return
            adj[i][j] = max(adj[i].get(j, 0.0), w)
            adj[j][i] = max(adj[j].get(i, 0.0), w)

        # 1) Explicit record/entity/tag/project/tx links
        bucket_by_key: dict[str, list[int]] = defaultdict(list)
        for idx, rec in enumerate(records):
            bucket_by_key[rec["record_id"]].append(idx)
            if rec["short_id"]:
                bucket_by_key[rec["short_id"]].append(idx)
            for link in rec["links"]:
                if link:
                    bucket_by_key[link].append(idx)

        for indices in bucket_by_key.values():
            if len(indices) < 2 or len(indices) > 24:
                continue
            for a_pos in range(len(indices)):
                for b_pos in range(a_pos + 1, len(indices)):
                    add_edge(indices[a_pos], indices[b_pos], 1.0)

        # 2) Temporal adjacency within episodes / corpus / world threads (<= 600s)
        timed = [
            (rec["timestamp"], idx)
            for idx, rec in enumerate(records)
            if rec["timestamp"] > 0.0
        ]
        timed.sort()
        for pos in range(len(timed)):
            ts_i, idx_i = timed[pos]
            for nxt in range(pos + 1, min(len(timed), pos + 5)):
                ts_j, idx_j = timed[nxt]
                delta = abs(ts_j - ts_i)
                if delta <= 600.0:
                    weight = 0.85 * math.exp(-delta / 300.0)
                    add_edge(idx_i, idx_j, weight)
                else:
                    break

        # 3) High-IDF lexical bridge pairs (2-hop associative chaining)
        if idf_arr.size > 0:
            median_idf = float(np.median(idf_arr))
            inv: dict[int, list[int]] = defaultdict(list)
            for idx, counts in enumerate(doc_tokens):
                for wid in counts:
                    if idf_arr[wid] >= median_idf:
                        inv[wid].append(idx)
            for indices in inv.values():
                if len(indices) < 2 or len(indices) > 16:
                    continue
                for a_pos in range(len(indices)):
                    for b_pos in range(a_pos + 1, len(indices)):
                        add_edge(indices[a_pos], indices[b_pos], 0.45)

        return adj

    def _randomized_svd_basis(
        self,
        matrix: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Pure-NumPy randomized SVD producing an orthonormal (V, dim) projection."""
        v_dim = matrix.shape[1]
        dim = self.dim
        omega = rng.standard_normal((v_dim, dim)).astype(np.float32)
        if matrix.shape[0] > 0:
            y = matrix @ omega
            q_mat, _ = np.linalg.qr(y, mode="reduced")
            b_mat = q_mat.T @ matrix  # (k, V)
            _, _, vt = np.linalg.svd(b_mat, full_matrices=False)
            u_svd = vt.T.astype(np.float32)  # (V, k)
        else:
            u_svd = np.zeros((v_dim, 0), dtype=np.float32)

        k = u_svd.shape[1]
        if k < dim:
            rand_cols = rng.standard_normal((v_dim, dim - k)).astype(np.float32)
            if k > 0:
                rand_cols = rand_cols - u_svd @ (u_svd.T @ rand_cols)
            q_extra, _ = np.linalg.qr(rand_cols, mode="reduced")
            u_full = np.hstack([u_svd, q_extra])
        else:
            u_full = u_svd[:, :dim]

        if u_full.shape[1] < dim:
            pad = rng.standard_normal((v_dim, dim - u_full.shape[1])).astype(np.float32)
            u_full = np.hstack([u_full, pad])
        q_orth, _ = np.linalg.qr(u_full[:, :dim], mode="reduced")
        if q_orth.shape[1] < dim:
            extra = np.zeros((v_dim, dim - q_orth.shape[1]), dtype=np.float32)
            q_orth = np.hstack([q_orth, extra])
        return q_orth.astype(np.float32, copy=False)

    def _train_contrastive(
        self,
        e_docs: np.ndarray,
        adj: dict[int, dict[int, float]],
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Train (dim, dim) contrastive projection strictly on local Mind+WorldModel pairs."""
        dim = self.dim
        m_mat = np.eye(dim, dtype=np.float32)
        n = e_docs.shape[0]
        if n < 3 or not adj:
            return m_mat

        p_adj = np.zeros((n, n), dtype=np.float32)
        for i, nbrs in adj.items():
            total = sum(nbrs.values())
            if total > 0.0:
                for j, w in nbrs.items():
                    p_adj[i, j] = float(w / total)

        pos_rows = np.where(p_adj.sum(axis=1) > 0.0)[0]
        if pos_rows.size == 0:
            return m_mat

        tau = 0.25
        lr = 0.35
        reg = 0.08
        eye = np.eye(dim, dtype=np.float32)

        for _ in range(20):
            if n <= 256:
                batch_idx = np.arange(n)
            else:
                # Keep contrastive training sub-5ms even for large corpora
                choose_pos = pos_rows
                if choose_pos.size > 128:
                    choose_pos = rng.choice(choose_pos, size=128, replace=False)
                rest = rng.choice(n, size=min(128, n), replace=False)
                batch_idx = np.unique(np.concatenate([choose_pos, rest]))

            e_b = e_docs[batch_idx]
            p_b = p_adj[np.ix_(batch_idx, batch_idx)]
            row_sums = p_b.sum(axis=1, keepdims=True)
            active = (row_sums > 1e-6).squeeze(-1)
            if not np.any(active):
                break
            p_b = np.where(row_sums > 1e-6, p_b / np.where(row_sums > 1e-6, row_sums, 1.0), 0.0)

            z_b = _normalize_rows(e_b @ m_mat.T)
            logits = (z_b @ z_b.T) / tau
            np.fill_diagonal(logits, -1e9)
            probs = _softmax(logits)

            diff = probs - p_b
            diff[~active] = 0.0
            grad_z = (diff @ z_b) / tau
            grad_m = (grad_z.T @ e_b) / max(1, int(np.sum(active))) + reg * (m_mat - eye)
            m_mat = (m_mat - lr * grad_m).astype(np.float32)

        return m_mat

    def refresh(
        self,
        *,
        client_snapshot: dict[str, Any] | None = None,
        now: float | None = None,
    ) -> int:
        """Index Ring 0, Mind, and WorldModel into compact local associative memory."""
        now_ts = float(self._now_fn() if now is None else now)
        self._last_refresh_ts = now_ts
        records, thread_activations = self._gather_records(
            client_snapshot=client_snapshot, now_ts=now_ts
        )

        n = len(records)
        if n == 0:
            self._slots = []
            self._vocab = {}
            self._idf = np.zeros(0, dtype=np.float32)
            self._postings = {}
            self._avgdl = 1.0
            self._w_proj = np.zeros((0, self.dim), dtype=np.float32)
            self._m_contrast = np.eye(self.dim, dtype=np.float32)
            self._k_hop = np.zeros((0, self.dim), dtype=np.float32)
            self._v_hop = np.zeros((0, self.dim), dtype=np.float32)
            self._store_counts = {}
            self._id_to_idx = {}
            return 0

        # Local tokenization (transient texts stay strictly inside refresh())
        raw_tokens_list = [_tokenize(rec["text"], drop_stopwords=True) for rec in records]
        df_counter: Counter[str] = Counter()
        for toks in raw_tokens_list:
            for tok in set(toks):
                df_counter[tok] += 1

        # Select top _MAX_VOCAB_WORDS tokens prioritizing informative local df
        ranked_words = sorted(
            df_counter.items(),
            key=lambda pair: (-pair[1], pair[0]),
        )[:_MAX_VOCAB_WORDS]
        vocab = {word: idx for idx, (word, _) in enumerate(ranked_words)}
        n_words = len(vocab)
        v_dim = n_words + _CHAR_BINS

        idf_list = [
            math.log(1.0 + (n - df_counter[word] + 0.5) / (df_counter[word] + 0.5))
            for word, _ in ranked_words
        ]
        idf_arr = np.array(idf_list, dtype=np.float32)

        doc_word_counts: list[Counter[int]] = []
        postings: dict[int, list[tuple[int, int]]] = defaultdict(list)
        x_mat = np.zeros((n, v_dim), dtype=np.float32)
        total_len = 0

        for idx, (rec, toks) in enumerate(zip(records, raw_tokens_list)):
            counts: Counter[int] = Counter()
            for tok in toks:
                wid = vocab.get(tok)
                if wid is not None:
                    counts[wid] += 1
            doc_word_counts.append(counts)
            doc_len = max(1, len(toks))
            total_len += doc_len
            for wid, tf in counts.items():
                postings[wid].append((idx, tf))
                x_mat[idx, wid] = (1.0 + math.log(tf)) * float(idf_arr[wid])
            for bucket, weight in _char_grams(rec["text"]):
                x_mat[idx, n_words + bucket] = 0.45 * weight

        x_mat = _normalize_rows(x_mat)

        # Positive links for co-occurrence expansion + contrastive alignment + Hopfield V
        adj = self._build_positive_pairs(records, doc_word_counts, idf_arr)

        # Word/feature co-occurrence PPMI matrix (computed transiently, folded into W_proj)
        cooccur = (x_mat.T @ x_mat).astype(np.float32)
        if adj:
            a_mat = np.zeros((n, n), dtype=np.float32)
            for i, nbrs in adj.items():
                for j, w in nbrs.items():
                    a_mat[i, j] = w
            cooccur += 1.25 * (x_mat.T @ a_mat @ x_mat)
        np.maximum(cooccur, 0.0, out=cooccur)
        np.fill_diagonal(cooccur, 0.0)
        row_sum = cooccur.sum(axis=1, keepdims=True)
        total_sum = float(cooccur.sum()) + 1e-8
        denom_pmi = np.maximum(row_sum @ row_sum.T, 1e-8)
        pmi = np.log(np.maximum((cooccur * total_sum) / denom_pmi, 1e-8))
        ppmi = np.maximum(0.0, pmi).astype(np.float32)
        ppmi_sum = ppmi.sum(axis=1, keepdims=True)
        p_ppmi = np.where(ppmi_sum > 1e-8, ppmi / np.where(ppmi_sum > 1e-8, ppmi_sum, 1.0), 0.0)

        deg_sqrt = np.sqrt(np.maximum(row_sum, 1e-8))
        sym_co = cooccur / np.maximum(deg_sqrt @ deg_sqrt.T, 1e-8)
        sym_sum = sym_co.sum(axis=1, keepdims=True)
        p_sym = np.where(sym_sum > 1e-8, sym_co / np.where(sym_sum > 1e-8, sym_sum, 1.0), 0.0)
        p_row = (0.5 * p_ppmi + 0.5 * p_sym).astype(np.float32)

        rng = np.random.default_rng(self._seed)
        aug_matrix = np.vstack([x_mat, 0.55 * p_row]).astype(np.float32, copy=False)
        w_basis = self._randomized_svd_basis(aug_matrix, rng)
        expand = (0.55 * np.eye(v_dim, dtype=np.float32) + 0.45 * p_row).astype(np.float32)
        w_proj = (expand @ w_basis).astype(np.float32)

        e_docs = _normalize_rows(x_mat @ w_proj)
        m_contrast = self._train_contrastive(e_docs, adj, rng)
        k_hop = _normalize_rows(e_docs @ m_contrast.T)

        # Contextualized Hopfield memory values V blend self + linked neighbors
        v_hop = k_hop.copy()
        for i, nbrs in adj.items():
            if not nbrs:
                continue
            nbr_indices = list(nbrs.keys())
            nbr_weights = np.array([nbrs[j] for j in nbr_indices], dtype=np.float32)
            nbr_weights /= max(float(nbr_weights.sum()), 1e-8)
            nbr_vec = (nbr_weights[:, None] * k_hop[nbr_indices]).sum(axis=0)
            v_hop[i] = _normalize_vec(0.65 * k_hop[i] + 0.35 * nbr_vec)

        # Store ONLY compact structural slots (drop all raw strings!)
        slots: list[_IndexSlot] = []
        store_counts: Counter[str] = Counter()
        for idx, rec in enumerate(records):
            store_kind = rec["store_kind"]
            store_counts[store_kind] += 1
            rec_id = rec["record_id"]
            if rec_id in thread_activations:
                base_actr = thread_activations[rec_id]
            else:
                linked_acts = [
                    thread_activations[link]
                    for link in rec["links"]
                    if link in thread_activations
                ]
                base_actr = max(linked_acts) if linked_acts else _actr_base(rec["timestamp"], now_ts)
            slots.append(
                _IndexSlot(
                    record_id=rec_id,
                    store_kind=store_kind,
                    expected_sha256=rec["expected_sha256"],
                    timestamp=rec["timestamp"],
                    base_actr=float(base_actr),
                    doc_len=max(1, len(raw_tokens_list[idx])),
                    token_counts=tuple(sorted(doc_word_counts[idx].items())),
                    linked_record_ids=tuple(rec["links"]),
                    short_id=rec["short_id"],
                )
            )

        self._slots = slots
        self._id_to_idx = {slot.record_id: idx for idx, slot in enumerate(slots)}
        self._vocab = vocab
        self._idf = idf_arr
        self._postings = dict(postings)
        self._avgdl = float(total_len) / max(1, n)
        self._w_proj = w_proj
        self._m_contrast = m_contrast
        self._k_hop = k_hop
        self._v_hop = v_hop
        self._store_counts = dict(store_counts)
        return n

    # -- P1 candidate search (returns pointers only) ----------------------
    def _encode_query(self, query: str) -> tuple[np.ndarray, list[int]]:
        n_words = len(self._vocab)
        v_dim = n_words + _CHAR_BINS
        x_q = np.zeros(v_dim, dtype=np.float32)
        toks = _tokenize(query, drop_stopwords=True)
        q_wids: list[int] = []
        q_counts: Counter[int] = Counter()
        for tok in toks:
            wid = self._vocab.get(tok)
            if wid is not None:
                q_counts[wid] += 1
                q_wids.append(wid)
        for wid, tf in q_counts.items():
            x_q[wid] = (1.0 + math.log(tf)) * float(self._idf[wid])
        for bucket, weight in _char_grams(query):
            x_q[n_words + bucket] = 0.45 * weight
        x_q = _normalize_vec(x_q)
        e_q = _normalize_vec(x_q @ self._w_proj)
        q_vec = _normalize_vec(e_q @ self._m_contrast.T)
        return q_vec, q_wids

    def _live_actr_map(self, query: str, now_ts: float) -> dict[str, float]:
        if self.world_model is None:
            return {}
        try:
            n_threads = max(len(self._slots), 32)
            scored = self.world_model.score_threads(
                context={"query": query}, now=now_ts, limit=n_threads
            )
        except Exception:
            return {}
        mapping: dict[str, float] = {}
        for item in scored:
            t = getattr(item, "thread", None)
            eid = getattr(t, "entity_id", None) if t is not None else None
            act = getattr(item, "activation", None)
            if eid and isinstance(act, (int, float)) and math.isfinite(act):
                mapping[str(eid)] = float(act)
            src = getattr(t, "source_record_id", None) if t is not None else None
            if src and isinstance(act, (int, float)) and math.isfinite(act):
                mapping[str(src)] = max(mapping.get(str(src), -1e9), float(act))
        return mapping

    def search_candidates(
        self,
        query: str,
        *,
        limit: int = 8,
        now: float | None = None,
    ) -> list[CandidateHit]:
        """Search P1 associative memory returning pointer-only CandidateHits."""
        started = time.perf_counter()
        value = (query or "").strip()
        n = len(self._slots)
        if not value or n == 0 or limit <= 0:
            self.last_query_ms = round((time.perf_counter() - started) * 1000.0, 3)
            return []

        now_ts = float(self._now_fn() if now is None else now)
        q_vec, q_wids = self._encode_query(value)

        # (a) Dense cosine similarity + (d) Modern Hopfield retrieval step
        raw_dense = self._k_hop @ q_vec
        dense_scores = np.maximum(0.0, raw_dense)

        logits = self.beta * raw_dense
        attn = _softmax(logits)
        q_hop = _normalize_vec(attn @ self._v_hop)
        peak_dense = float(np.max(dense_scores)) if dense_scores.size > 0 else 0.0
        hop_gate = min(1.0, peak_dense / 0.18) if peak_dense > 0.0 else 0.0
        hopfield_scores = np.maximum(0.0, self._k_hop @ q_hop) * hop_gate
        top_bridge_idx = int(np.argmax(attn)) if attn.size > 0 else -1
        top_bridge_attn = float(attn[top_bridge_idx]) if top_bridge_idx >= 0 else 0.0

        # (b) BM25 lexical scoring via inverted posting lists
        bm25_raw = np.zeros(n, dtype=np.float32)
        if q_wids:
            avgdl = max(self._avgdl, 1.0)
            for wid in set(q_wids):
                idf = float(self._idf[wid])
                for doc_idx, tf in self._postings.get(wid, ()):
                    dl = self._slots[doc_idx].doc_len
                    denom = tf + _BM25_K1 * (1.0 - _BM25_B + _BM25_B * dl / avgdl)
                    bm25_raw[doc_idx] += idf * tf * (_BM25_K1 + 1.0) / max(denom, 1e-9)

        peak_bm25 = float(np.max(bm25_raw)) if bm25_raw.size > 0 else 0.0
        if peak_bm25 > 0.0:
            bm25_norm = 0.5 * (bm25_raw / (bm25_raw + 1.5)) + 0.5 * (bm25_raw / peak_bm25)
        else:
            bm25_norm = np.zeros(n, dtype=np.float32)

        # (c) Live ACT-R activation A_i(t) from WorldModel
        live_actr = self._live_actr_map(value, now_ts)

        rows: list[tuple] = []
        has_vocab_match = bool(q_wids)
        base_assoc = np.zeros(n, dtype=np.float32)
        components: list[tuple | None] = [None] * n

        for idx, slot in enumerate(self._slots):
            d_s = float(dense_scores[idx])
            h_s = float(hopfield_scores[idx])
            b_s = float(bm25_norm[idx])

            # Suppress pure orthogonal noise when no vocab or associative overlap exists
            if b_s <= 0.0:
                min_assoc = 0.12 if has_vocab_match else 0.22
                if max(d_s, h_s) < min_assoc:
                    continue

            actr_val = live_actr.get(slot.record_id)
            if actr_val is None:
                for link in slot.linked_record_ids:
                    if link in live_actr:
                        actr_val = live_actr[link]
                        break
            if actr_val is None:
                actr_val = (
                    slot.base_actr
                    if self.world_model is not None and slot.store_kind == "world_thread"
                    else _actr_base(slot.timestamp, now_ts)
                )

            actr_weight = _sigmoid_actr(actr_val)
            semantic = 0.34 * d_s + 0.36 * h_s + 0.30 * b_s
            assoc_score = semantic * (0.72 + 0.45 * actr_weight)

            reasons: list[str] = []
            if b_s >= 0.15:
                reasons.append("bm25")
            if d_s >= 0.15:
                reasons.append("dense")
            if h_s >= 0.18:
                if top_bridge_idx >= 0 and top_bridge_idx != idx and top_bridge_attn >= 0.08:
                    reasons.append(f"hopfield(via={self._slots[top_bridge_idx].record_id})")
                else:
                    reasons.append("hopfield")
            if actr_val > -0.5 or slot.store_kind == "world_thread":
                reasons.append("actr")
            reason_link = "+".join(reasons) if reasons else "associative"

            base_assoc[idx] = assoc_score
            components[idx] = (d_s, b_s, h_s, float(actr_val), reason_link)
        # One-hop associative propagation over curated provenance links. This is
        # what lets a friction thread surface from the corpus record it points
        # at even when the query shares no words with the thread itself.
        boosted_assoc = base_assoc.copy()
        if self._id_to_idx:
            for idx, slot in enumerate(self._slots):
                if components[idx] is None or slot.store_kind not in {"world_thread", "reflection", "episode"}:
                    continue
                best = 0.0
                for link in slot.linked_record_ids:
                    nbr = self._id_to_idx.get(link)
                    if nbr is not None and nbr != idx:
                        candidate = float(base_assoc[nbr])
                        if candidate > best:
                            best = candidate
                if best > 0.0:
                    boosted_assoc[idx] = float(base_assoc[idx]) + 0.55 * best

        for idx, comp in enumerate(components):
            if comp is None:
                continue
            d_s, b_s, h_s, actr_val, reason_link = comp
            slot = self._slots[idx]
            rows.append(
                (
                    -float(boosted_assoc[idx]),
                    -h_s,
                    slot.record_id,
                    idx,
                    d_s,
                    b_s,
                    h_s,
                    actr_val,
                    reason_link,
                )
            )

        rows.sort()
        self.last_query_ms = round((time.perf_counter() - started) * 1000.0, 3)
        out: list[CandidateHit] = []
        for neg_assoc, _neg_hop, record_id, idx, d_s, b_s, h_s, actr_val, reason_link in rows[:limit]:
            slot = self._slots[idx]
            out.append(
                CandidateHit(
                    record_id=record_id,
                    store_kind=slot.store_kind,
                    expected_sha256=slot.expected_sha256,
                    association_score=round(-neg_assoc, 6),
                    reason_link=reason_link,
                    dense_score=round(d_s, 6),
                    bm25_score=round(b_s, 6),
                    hopfield_score=round(h_s, 6),
                    actr_activation=round(actr_val, 4),
                )
            )
        return out

    # -- Mandatory Strict Ground-Truth Dereference Gate -------------------
    def _reject(self) -> None:
        self.dereference_rejected_count += 1

    def _cached_store(self, key: str, loader: Callable[[], Any]) -> Any:
        """Read a live store once per dereference pass, never across turns."""
        cache = getattr(self, "_verify_cache", None)
        if cache is None:
            return loader()
        if key not in cache:
            cache[key] = loader()
        return cache[key]

    def _cached_json(self, path: Path) -> Any:
        return self._cached_store(f"json:{path}", lambda: json.loads(path.read_text(encoding="utf-8")))

    def _cached_disk_items(self, path: Path, prefix: str) -> dict[str, dict] | None:
        """Parse and digest-check one Mind JSON file once per dereference pass."""

        def load():
            payload = self._cached_json(path)
            items = payload.get("items") if isinstance(payload, dict) else None
            if not isinstance(items, list):
                return None
            if payload.get("digest") and payload.get("digest") != _canonical_sha256(items):
                return None
            return {
                f"{prefix}:{it.get('id', '')}": it
                for it in items
                if isinstance(it, dict)
            }

        return self._cached_store(f"disk:{path}:{prefix}", load)

    def _live_ring0_lookup(
        self,
        ring0_cache: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        if ring0_cache is not None:
            return ring0_cache
        if self._ring0_source_mode == "snapshot":
            return self._ring0_snapshot_ref if isinstance(self._ring0_snapshot_ref, dict) else None
        if self._ring0_source_mode == "client" or self.client is not None:
            return self._safe_ring0_fetch()
        return None

    def _verify_goal(self, record_id: str, expected_sha: str) -> tuple[str, float, dict[str, Any]] | None:
        if self.memory is None:
            return None
        try:
            if self._cached_store("integrity", self.memory.integrity).get("goals", True) is False:
                return None
            goals = self._cached_store("goals", self.memory.goals)
            matched_obj = next(
                (g for g in goals if f"goal:{getattr(g, 'id', '')}" == record_id),
                None,
            )
            if matched_obj is None:
                return None
            matched = matched_obj.to_dict() if hasattr(matched_obj, "to_dict") else dict(matched_obj)
        except Exception:
            return None

        # Cross-check live disk file if present so silent disk tampering is rejected
        matched_sha = _canonical_sha256(matched)
        if hasattr(self.memory, "mind_dir"):
            disk_path = Path(self.memory.mind_dir) / "goals.json"
            if disk_path.is_file():
                try:
                    disk_index = self._cached_disk_items(disk_path, "goal")
                    if disk_index is None:
                        return None
                    disk_match = disk_index.get(record_id)
                    if disk_match is None or _canonical_sha256(disk_match) != matched_sha:
                        return None
                except (OSError, ValueError):
                    return None

        if not hmac.compare_digest(matched_sha, expected_sha):
            return None

        title = str(matched.get("title") or "")
        project = str(matched.get("project") or "")
        blocker = str(matched.get("blocker") or "")
        status = str(matched.get("status") or "active")
        if any(_contains_secret_or_redaction(v) for v in (title, project, blocker, status)):
            return None

        extra = f" [project={project}]" if project else ""
        if blocker:
            extra += f" [blocker={blocker}]"
        text = _clean_text(f"Goal ({status}): {title}{extra}")
        if not text:
            return None
        ts = float(matched.get("updated_at") or matched.get("created_at") or 0.0)
        return text, ts, {"status": status, "priority": matched.get("priority", "normal"), "project": project}

    def _verify_note(self, record_id: str, expected_sha: str) -> tuple[str, float, dict[str, Any]] | None:
        if self.memory is None:
            return None
        try:
            if self._cached_store("integrity", self.memory.integrity).get("notes", True) is False:
                return None
            notes = self._cached_store("notes", self.memory.notes)
            matched_obj = next(
                (n for n in notes if f"note:{getattr(n, 'id', '')}" == record_id),
                None,
            )
            if matched_obj is None:
                return None
            matched = matched_obj.to_dict() if hasattr(matched_obj, "to_dict") else dict(matched_obj)
        except Exception:
            return None

        matched_sha = _canonical_sha256(matched)
        if hasattr(self.memory, "mind_dir"):
            disk_path = Path(self.memory.mind_dir) / "notes.json"
            if disk_path.is_file():
                try:
                    disk_index = self._cached_disk_items(disk_path, "note")
                    if disk_index is None:
                        return None
                    disk_match = disk_index.get(record_id)
                    if disk_match is None or _canonical_sha256(disk_match) != matched_sha:
                        return None
                except (OSError, ValueError):
                    return None

        if not hmac.compare_digest(matched_sha, expected_sha):
            return None

        body = str(matched.get("text") or "")
        tags = [str(t) for t in (matched.get("tags") or []) if t]
        if _contains_secret_or_redaction(body) or any(_contains_secret_or_redaction(t) for t in tags):
            return None
        text = _clean_text(body)
        if not text:
            return None
        ts = float(matched.get("created_at") or 0.0)
        return text, ts, {"tags": tags}

    def _verify_reflection(self, record_id: str, expected_sha: str) -> tuple[str, float, dict[str, Any]] | None:
        if self.memory is None or not self._reflections_disk_ok():
            return None
        try:
            reflections = list(self._cached_store("reflections", self.memory.reflections))
        except Exception:
            return None

        matched = None
        for idx, refl in enumerate(reflections):
            if not isinstance(refl, dict):
                continue
            raw_id = str(refl.get("id") or f"reflection-{idx}")
            canon_id = raw_id if raw_id.startswith("reflection:") else f"reflection:{raw_id}"
            if canon_id == record_id:
                matched = refl
                break
        if matched is None:
            return None

        actual_sha = _canonical_sha256(matched)
        if not hmac.compare_digest(actual_sha, expected_sha):
            return None

        summary = str(matched.get("summary") or "")
        focus = [str(f) for f in (matched.get("top_focus_areas") or [])]
        if _contains_secret_or_redaction(summary) or any(_contains_secret_or_redaction(f) for f in focus):
            return None
        for bucket in ("wins", "reversals"):
            for item in matched.get(bucket) or []:
                if isinstance(item, dict) and _contains_secret_or_redaction(str(item.get("utterance", ""))):
                    return None
        text = _clean_text(summary)
        if not text:
            return None
        ts = float(matched.get("timestamp") or 0.0)
        return text, ts, {"top_focus_areas": focus}

    def _verify_corpus(self, record_id: str, expected_sha: str) -> tuple[str, float, dict[str, Any]] | None:
        if self.memory is None or not record_id.startswith("corpus:"):
            return None
        try:
            idx = int(record_id.split(":", 1)[1])
        except ValueError:
            return None
        try:
            rows = list(self._cached_store("corpus", self.memory.corpus))
        except Exception:
            return None
        if idx < 0 or idx >= len(rows):
            return None
        row = rows[idx]
        undone = self._cached_store("undone_tx", lambda: self._undone_tx_ids(self.memory))
        if not self._is_corpus_verified(row, undone):
            return None

        actual_sha = _canonical_sha256(row)
        if not hmac.compare_digest(actual_sha, expected_sha):
            return None

        utterance = str(row.get("utterance") or "")
        reply = str(row.get("grounded_reply") or "")
        if _contains_secret_or_redaction(utterance) or _contains_secret_or_redaction(reply):
            return None
        text = _clean_text(reply or utterance)
        if not text:
            return None
        ts = float(row.get("ts") or 0.0)
        return text, ts, {"intent": row.get("resolved_intent", ""), "ring": row.get("ring", "R0")}

    def _verify_episode(self, record_id: str, expected_sha: str) -> tuple[str, float, dict[str, Any]] | None:
        if self.memory is None or not record_id.startswith("episode:"):
            return None
        try:
            idx = int(record_id.split(":", 1)[1])
        except ValueError:
            return None
        try:
            rows = list(self._cached_store("episodes", self.memory.episodes))
        except Exception:
            return None
        if idx < 0 or idx >= len(rows):
            return None
        row = rows[idx]
        undone = self._cached_store("undone_tx", lambda: self._undone_tx_ids(self.memory))
        if not self._is_episode_verified(row, undone):
            return None

        actual_sha = _canonical_sha256(row)
        if not hmac.compare_digest(actual_sha, expected_sha):
            return None

        utterance = str(row.get("utterance") or "")
        outcome = str(row.get("outcome") or "")
        window = str(row.get("window") or "")
        if any(_contains_secret_or_redaction(v) for v in (utterance, outcome, window)):
            return None
        text = _clean_text(f"{utterance} ({row.get('intent', 'episode')}: {outcome})")
        if not text:
            return None
        ts = float(row.get("ts") or 0.0)
        return text, ts, {"intent": row.get("intent", ""), "ring": row.get("ring", "R0")}

    def _verify_world_thread(self, record_id: str, expected_sha: str) -> tuple[str, float, dict[str, Any]] | None:
        if self.world_model is None:
            return None
        try:
            thread = self.world_model.get_thread(record_id)
        except Exception:
            return None
        if thread is None:
            return None
        tag = str(getattr(thread, "epistemic_tag", "world_thread") or "world_thread")
        if tag.lower() in _UNVERIFIED_STATUSES:
            return None

        actual_sha = self._thread_sha256(thread)
        if not _SHA256_RE.fullmatch(actual_sha):
            return None
        if not hmac.compare_digest(actual_sha, expected_sha):
            return None

        label = str(getattr(thread, "label", "") or "")
        state = str(getattr(thread, "last_verified_state", "") or "")
        blockers = [str(b) for b in (getattr(thread, "open_blockers", None) or [])]
        if (
            _contains_secret_or_redaction(label)
            or _contains_secret_or_redaction(state)
            or any(_contains_secret_or_redaction(b) for b in blockers)
        ):
            return None
        for ev in getattr(thread, "event_history", None) or []:
            if isinstance(ev, dict) and _contains_secret_or_redaction(str(ev.get("summary", ""))):
                return None

        status = str(getattr(thread, "status", "active") or "active")
        etype = str(getattr(thread, "entity_type", "THREAD") or "THREAD")
        summary = f"[{etype}] {label} ({status})"
        if state:
            summary += f": {state}"
        if blockers:
            summary += f" | blockers: {', '.join(blockers[:2])}"
        text = _clean_text(summary)
        if not text:
            return None
        ts = float(getattr(thread, "last_seen_ts", 0.0) or getattr(thread, "created_ts", 0.0) or 0.0)
        return text, ts, {
            "entity_type": etype,
            "status": status,
            "source_record_id": getattr(thread, "source_record_id", ""),
        }

    def _build_ring0_index(self, payload: dict[str, Any]) -> dict[tuple[str, str], tuple[dict, str]]:
        """Index one Ring 0 snapshot by (prefix, record_id) so each hit is O(1)."""
        index: dict[tuple[str, str], tuple[dict, str]] = {}
        for prefix, entries in payload.items():
            if not isinstance(entries, list):
                continue
            prefix_key = str(prefix)
            for entry in entries:
                if isinstance(entry, dict) and isinstance(entry.get("record"), dict):
                    record = entry["record"]
                    declared_sha = entry.get("sha256")
                elif isinstance(entry, dict):
                    record = entry
                    declared_sha = None
                else:
                    continue
                actual_sha = _canonical_sha256(record)
                if declared_sha and str(declared_sha) != actual_sha:
                    continue
                rec_id = str(record.get("id") or f"{prefix_key}{actual_sha[:16]}")
                index.setdefault((prefix_key, rec_id), (record, actual_sha))
        return index

    def _verify_ring0(
        self,
        store_kind: str,
        record_id: str,
        expected_sha: str,
        ring0_payload: dict[str, Any] | None,
    ) -> tuple[str, float, dict[str, Any]] | None:
        prefix = _STORE_TO_RING0_PREFIX.get(store_kind)
        if prefix is None or not isinstance(ring0_payload, dict):
            return None
        entries = ring0_payload.get(prefix)
        if not isinstance(entries, list):
            return None

        matched_record = None
        matched_sha = ""
        index = getattr(self, "_ring0_index", None)
        if index is not None:
            hit = index.get((prefix, record_id))
            if hit is None:
                return None
            matched_record, matched_sha = hit
        else:
            for entry in entries:
                if isinstance(entry, dict) and isinstance(entry.get("record"), dict):
                    record = entry["record"]
                    actual_sha = _canonical_sha256(record)
                    declared_sha = entry.get("sha256")
                    if declared_sha and str(declared_sha) != actual_sha:
                        continue
                elif isinstance(entry, dict):
                    record = entry
                    actual_sha = _canonical_sha256(record)
                else:
                    continue

                rec_id = str(record.get("id") or f"{prefix}{actual_sha[:16]}")
                if rec_id == record_id:
                    matched_record = record
                    matched_sha = actual_sha
                    break

        if matched_record is None or not matched_sha:
            return None
        if not self._is_ring0_record_verified(prefix, matched_record):
            return None
        if not hmac.compare_digest(matched_sha, expected_sha):
            return None

        text = self._extract_ring0_text(prefix, matched_record)
        if not text or _contains_secret_or_redaction(text):
            return None
        ts = self._extract_ring0_ts(matched_record)
        content = matched_record.get("content") if isinstance(matched_record.get("content"), dict) else {}
        return text, ts, {
            "ring0_prefix": prefix,
            "file": str(content.get("file") or ""),
            "epistemic_status": content.get("epistemic_status") or matched_record.get("epistemic_status", ""),
        }

    def dereference_and_verify(
        self,
        candidates: Sequence[CandidateHit],
        *,
        limit: int | None = None,
    ) -> list[VerifiedMemoryHit]:
        """Strictly dereference candidate pointers against live Ring 0 / Mind / WorldModel."""
        if not candidates:
            return []

        needs_ring0 = any(
            isinstance(c, CandidateHit) and c.store_kind in _STORE_TO_RING0_PREFIX
            for c in candidates
        )
        ring0_payload = self._live_ring0_lookup(None) if needs_ring0 else None

        verified_hits: list[VerifiedMemoryHit] = []
        seen_keys: set[tuple[str, str]] = set()
        self._verify_cache = {}
        self._ring0_index = self._build_ring0_index(ring0_payload) if isinstance(ring0_payload, dict) else None

        for candidate in candidates:
            if not isinstance(candidate, CandidateHit):
                self._reject()
                continue
            record_id = candidate.record_id
            store_kind = candidate.store_kind
            expected_sha = candidate.expected_sha256

            if (
                not isinstance(record_id, str)
                or not record_id
                or not isinstance(store_kind, str)
                or store_kind not in _STORE_TO_TAG
                or not isinstance(expected_sha, str)
                or not _SHA256_RE.fullmatch(expected_sha)
                or not isinstance(candidate.association_score, (int, float))
                or not math.isfinite(candidate.association_score)
            ):
                self._reject()
                continue

            epistemic_tag = _STORE_TO_TAG[store_kind]
            if epistemic_tag not in EPISTEMIC_TAGS:
                self._reject()
                continue

            if store_kind in _STORE_TO_RING0_PREFIX:
                outcome = self._verify_ring0(store_kind, record_id, expected_sha, ring0_payload)
            elif store_kind == "owner_goal":
                outcome = self._verify_goal(record_id, expected_sha)
            elif store_kind == "owner_note":
                outcome = self._verify_note(record_id, expected_sha)
            elif store_kind == "reflection":
                outcome = self._verify_reflection(record_id, expected_sha)
            elif store_kind == "corpus":
                outcome = self._verify_corpus(record_id, expected_sha)
            elif store_kind == "episode":
                outcome = self._verify_episode(record_id, expected_sha)
            elif store_kind == "world_thread":
                outcome = self._verify_world_thread(record_id, expected_sha)
            else:
                outcome = None

            if outcome is None:
                self._reject()
                continue

            text, ts, meta = outcome
            if not text or _contains_secret_or_redaction(text):
                self._reject()
                continue

            dedup_key = (store_kind, record_id)
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)

            verified_hits.append(
                VerifiedMemoryHit(
                    record_id=record_id,
                    store_kind=store_kind,
                    sha256=expected_sha,
                    epistemic_tag=epistemic_tag,
                    text=text,
                    timestamp=float(ts),
                    iso_date=_iso_utc(ts),
                    association_score=float(candidate.association_score),
                    hopfield_score=float(candidate.hopfield_score),
                    actr_activation=float(candidate.actr_activation),
                    reason_link=str(candidate.reason_link or ""),
                    verified=True,
                    metadata=meta,
                )
            )
            if limit is not None and len(verified_hits) >= max(1, int(limit)):
                break

        self._verify_cache = None
        self._ring0_index = None
        return verified_hits

    # -- public recall API & /recall formatting ---------------------------
    def _format_hits(
        self,
        query: str,
        hits: Sequence[VerifiedMemoryHit],
        rejected_count: int,
        latency_ms: float,
    ) -> str:
        if not hits:
            return (
                f'Recall for "{query}": no verified records matched '
                f"({rejected_count} unverified dropped, {latency_ms:.2f} ms)."
            )
        lines = [
            f'Recall for "{query}" ({len(hits)} verified hit'
            f"{'s' if len(hits) != 1 else ''}, {rejected_count} dropped, {latency_ms:.2f} ms):"
        ]
        for idx, hit in enumerate(hits, start=1):
            date_part = hit.iso_date or "undated"
            lines.append(
                f"{idx}. [VERIFIED | {hit.epistemic_tag}] {hit.text}\n"
                f"   provenance={hit.record_id} sha={hit.sha256[:8]} | "
                f"score={hit.association_score:.3f} "
                f"(hopfield={hit.hopfield_score:.3f}, act_r={hit.actr_activation:.2f}) | "
                f"{date_part} | via={hit.reason_link}"
            )
        return "\n".join(lines)

    def recall(
        self,
        query: str,
        *,
        limit: int = 5,
        now: float | None = None,
    ) -> MemoryRecallResult:
        """Retrieve associative candidates and enforce strict live dereference."""
        started = time.perf_counter()
        before_rejected = self.dereference_rejected_count
        candidates = self.search_candidates(query, limit=max(limit * 2, limit), now=now)
        verified = self.dereference_and_verify(candidates, limit=limit)[:limit]

        # Runtime invariant: zero unverified hits ever leave P1MemoryUnion
        safe_hits = tuple(
            hit
            for hit in verified
            if hit.verified is True
            and hit.epistemic_tag in EPISTEMIC_TAGS
            and _SHA256_RE.fullmatch(hit.sha256) is not None
        )
        leaked = len(verified) - len(safe_hits)
        if leaked > 0:
            self.unverified_leaks += leaked

        rejected_delta = self.dereference_rejected_count - before_rejected
        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
        self.last_query_ms = latency_ms
        formatted = self._format_hits(query, safe_hits, rejected_delta, latency_ms)
        return MemoryRecallResult(
            query=query,
            hits=safe_hits,
            rejected_count=rejected_delta,
            latency_ms=latency_ms,
            formatted=formatted,
        )

    def format_recall(
        self,
        query: str,
        *,
        limit: int = 5,
        now: float | None = None,
    ) -> str:
        """Format `/recall <query>` output with VERIFIED badges, provenance, and scores."""
        return self.recall(query, limit=limit, now=now).formatted

    def _estimate_ram_bytes(self) -> int:
        total = (
            self._idf.nbytes
            + self._w_proj.nbytes
            + self._m_contrast.nbytes
            + self._k_hop.nbytes
            + self._v_hop.nbytes
        )
        total += sys.getsizeof(self._slots)
        for slot in self._slots:
            total += sys.getsizeof(slot) + len(slot.token_counts) * 32
        total += sys.getsizeof(self._vocab) + len(self._vocab) * 48
        total += sys.getsizeof(self._postings) + sum(
            64 + len(vals) * 24 for vals in self._postings.values()
        )
        return int(total)

    def stats(self) -> dict[str, Any]:
        ram_bytes = self._estimate_ram_bytes()
        return {
            "indexed_records": len(self._slots),
            "dim": self.dim,
            "ram_bytes": ram_bytes,
            "ram_mib": round(ram_bytes / 1048576.0, 4),
            "dereference_rejected_count": self.dereference_rejected_count,
            "unverified_leaks": self.unverified_leaks,
            "last_query_ms": self.last_query_ms,
            "store_counts": dict(self._store_counts),
        }
