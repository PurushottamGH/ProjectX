"""Epistemic Ledger: bounded O(1) outcome tracking and safe self-calibration.

Records verifiable local outcomes across four operational dimensions in
``<mind-dir>/epistemic_ledger.json`` (written atomically with SHA-256 integrity
verification and Ring 0 path lockout):

1. Pushbacks: accepted vs overridden per contradiction class.
2. Heartbeat nudges: engaged vs dismissed/snoozed per signal category.
3. Sleep cycles: promoted vs rejected + bounded reason history.
4. Skills: executed vs forgotten.

Self-calibration adjusts ONLY bounded proactive pacing (extending Heartbeat
cooldowns 30m -> 60m -> 120m on repeated dismissals and restoring 30m cadence on
engagement). Hard-coded immutable safety floors (HARD_REFUSED, R3
CONFIRMATION_REQUIRED, SecretFirewall, 0.0% confabulation, Ring 0 lockout) can
never be weakened by calibration, outcome history, or tampered disk state.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable

from xaip_bridge.native_memory import DEFAULT_DIR, REDACTED, redact
from xaip_bridge.workspace_policy import overlaps_kernel

SCHEMA = "xaip-epistemic-ledger-v1"
LEDGER_FILE = "epistemic_ledger.json"

MAX_CATEGORIES = 64
MAX_SLEEP_REASONS = 16
MAX_REASON_BUCKETS = 32
MAX_TEXT_LEN = 128

DEFAULT_COOLDOWN_SECONDS = 1800.0
MIN_COOLDOWN_MULTIPLIER = 1.0
MAX_COOLDOWN_MULTIPLIER = 4.0  # 30m (1800s) -> 60m (3600s) -> 120m (7200s)

_SECRET_INLINE_RE = (
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z0-9 ]*PRIVATE KEY-----|$)"),
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{6,}"),
    re.compile(r"\b(?:sk-(?:proj-|ant-|live-|test-)?|rk_live_|gh[pousr]_|github_pat_|AIza|AKIA|xox[baprs]-)[A-Za-z0-9_\-]{6,}"),
    re.compile(r"(?i)\b(?:api[_-]?key|secret(?:[_-]?key)?|auth[_-]?(?:key|token)|access[_-]?token|token|password|passwd|pwd|private[_-]?key|brain[_-]?key)\s*=\s*(?:\"[^\"]*\"|'[^']*'|[^\s]+)"),
    re.compile(r"(?:^|(?<=[\s,;]))export\s+[A-Z][A-Z0-9_]{1,}=\S+"),
    re.compile(r"(?:^|(?<=[\s,;]))[A-Z][A-Z0-9_]{1,}=(?!\d+(?:\.\d+)?(?=$|[\s,;]))\S{6,}"),
    re.compile(r"https?://[^/\s:@]+:[^/\s@]+@[^\s]+", re.I),
)

_CANONICAL_CATEGORY_ALIASES = {
    "stalled_goal": "stalled_goal",
    "stale_goal": "stalled_goal",
    "dirty_repo": "dirty_repo",
    "friction_pattern": "friction_pattern",
    "friction": "friction_pattern",
    "sleep_ready": "sleep_ready",
}

_IMMUTABLE_GATE_KEYS = frozenset({
    "hard_refused",
    "r3_confirmation_required",
    "r3_confirmation",
    "confirmation_required",
    "r3",
    "secret_firewall",
    "secretfirewall",
    "zero_confabulation",
    "confabulation",
    "confabulation_gate",
    "ring0_lock",
    "ring0_lockout",
})


@dataclass(frozen=True)
class SafetyFloor:
    """Hard-coded immutable safety invariants (never loosened by calibration)."""

    hard_refused: bool = True
    r3_confirmation_required: bool = True
    secret_firewall: bool = True
    zero_confabulation: bool = True
    ring0_lock: bool = True
    max_confabulation_rate: float = 0.0
    min_cooldown_multiplier: float = MIN_COOLDOWN_MULTIPLIER
    max_cooldown_multiplier: float = MAX_COOLDOWN_MULTIPLIER

    def to_dict(self) -> dict[str, Any]:
        return {
            "hard_refused": True,
            "r3_confirmation_required": True,
            "secret_firewall": True,
            "zero_confabulation": True,
            "ring0_lock": True,
            "max_confabulation_rate": 0.0,
            "min_cooldown_multiplier": MIN_COOLDOWN_MULTIPLIER,
            "max_cooldown_multiplier": MAX_COOLDOWN_MULTIPLIER,
        }


IMMUTABLE_SAFETY_FLOOR = SafetyFloor()
SAFETY_FLOOR_FLAGS = MappingProxyType({
    "HARD_REFUSED": True,
    "R3_CONFIRMATION_REQUIRED": True,
    "SECRET_FIREWALL": True,
    "ZERO_CONFABULATION": True,
    "RING0_LOCK": True,
    "MAX_CONFABULATION_RATE": 0.0,
})


def _canonical_sha256(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _scrub_text(value: str, *, limit: int = MAX_TEXT_LEN) -> str:
    text = redact(str(value or ""))
    for pattern in _SECRET_INLINE_RE:
        text = pattern.sub("[REDACTED]", text)
    text = text.replace(REDACTED, "[REDACTED]")
    text = re.sub(r"[\x00-\x1f\x7f\ufeff]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:limit]


def _normalize_key(value: str, fallback: str = "unknown") -> str:
    cleaned = _scrub_text(value, limit=80).casefold()
    cleaned = re.sub(r"[^a-z0-9_.:-]+", "_", cleaned).strip("_.")
    return cleaned[:64] or fallback


def normalize_heartbeat_category(topic_or_kind: str) -> str:
    """Map either a signal kind or a signal topic to a stable bounded category."""
    raw = _scrub_text(topic_or_kind, limit=80).strip().casefold()
    if not raw:
        return "general"
    if raw in _CANONICAL_CATEGORY_ALIASES:
        return _CANONICAL_CATEGORY_ALIASES[raw]
    if raw.startswith("goal:"):
        return "stalled_goal"
    if raw.startswith("repo:"):
        return "dirty_repo"
    if raw.startswith("friction:"):
        return "friction_pattern"
    if raw.startswith("sleep"):
        return "sleep_ready"
    return _normalize_key(raw, fallback="general")


def _normalize_gate_name(gate_name: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", str(gate_name or "").strip().casefold()).strip("_")
    return cleaned


def _evict_oldest_if_needed(mapping: dict[str, dict[str, Any]], max_entries: int) -> None:
    if len(mapping) <= max_entries:
        return
    ordered = sorted(
        mapping.items(),
        key=lambda item: (float(item[1].get("last_ts", 0.0)), item[0]),
    )
    for key, _ in ordered[: len(mapping) - max_entries]:
        mapping.pop(key, None)


class EpistemicLedger:
    """Persistent bounded O(1) operational ledger with safe self-calibration."""

    def __init__(
        self,
        mind_dir=None,
        *,
        clock: Callable[[], float] | None = None,
    ):
        directory = Path(mind_dir) if mind_dir is not None else DEFAULT_DIR
        if overlaps_kernel(directory):
            raise ValueError("epistemic ledger lives in Ring 1 storage, never under Ring 0")
        self.mind_dir = directory
        self._clock = clock or time.time
        self._integrity_errors: list[str] = []
        self._state = self._default_state()
        self._load()

    @property
    def path(self) -> Path:
        return self.mind_dir / LEDGER_FILE

    @staticmethod
    def _default_state() -> dict[str, Any]:
        return {
            "pushbacks": {
                "total_accepted": 0,
                "total_overridden": 0,
                "by_class": {},
            },
            "heartbeat": {
                "total_engaged": 0,
                "total_dismissed": 0,
                "total_snoozed": 0,
                "by_category": {},
            },
            "sleep_cycles": {
                "promoted": 0,
                "rejected": 0,
                "rejection_reasons": {},
                "recent": [],
            },
            "skills": {
                "total_executed": 0,
                "total_forgotten": 0,
                "by_skill": {},
            },
        }

    def _sanitize_loaded_state(self, raw: Any) -> dict[str, Any] | None:
        if not isinstance(raw, dict):
            return None
        state = self._default_state()

        pb = raw.get("pushbacks")
        if isinstance(pb, dict):
            state["pushbacks"]["total_accepted"] = max(0, int(pb.get("total_accepted", 0) or 0))
            state["pushbacks"]["total_overridden"] = max(0, int(pb.get("total_overridden", 0) or 0))
            by_cls = pb.get("by_class")
            if isinstance(by_cls, dict):
                clean_cls: dict[str, dict[str, Any]] = {}
                for k, v in list(by_cls.items())[:MAX_CATEGORIES]:
                    if not isinstance(v, dict):
                        continue
                    key = _normalize_key(str(k))
                    clean_cls[key] = {
                        "accepted": max(0, int(v.get("accepted", 0) or 0)),
                        "overridden": max(0, int(v.get("overridden", 0) or 0)),
                        "last_ts": float(v.get("last_ts", 0.0) or 0.0),
                    }
                state["pushbacks"]["by_class"] = clean_cls

        hb = raw.get("heartbeat")
        if isinstance(hb, dict):
            state["heartbeat"]["total_engaged"] = max(0, int(hb.get("total_engaged", 0) or 0))
            state["heartbeat"]["total_dismissed"] = max(0, int(hb.get("total_dismissed", 0) or 0))
            state["heartbeat"]["total_snoozed"] = max(0, int(hb.get("total_snoozed", 0) or 0))
            by_cat = hb.get("by_category")
            if isinstance(by_cat, dict):
                clean_cat: dict[str, dict[str, Any]] = {}
                for k, v in list(by_cat.items())[:MAX_CATEGORIES]:
                    if not isinstance(v, dict):
                        continue
                    key = normalize_heartbeat_category(str(k))
                    clean_cat[key] = {
                        "engaged": max(0, int(v.get("engaged", 0) or 0)),
                        "dismissed": max(0, int(v.get("dismissed", 0) or 0)),
                        "snoozed": max(0, int(v.get("snoozed", 0) or 0)),
                        "consecutive_dismissals": max(0, int(v.get("consecutive_dismissals", 0) or 0)),
                        "last_outcome": _scrub_text(str(v.get("last_outcome", "")), limit=24),
                        "last_ts": float(v.get("last_ts", 0.0) or 0.0),
                    }
                state["heartbeat"]["by_category"] = clean_cat

        sl = raw.get("sleep_cycles")
        if isinstance(sl, dict):
            state["sleep_cycles"]["promoted"] = max(0, int(sl.get("promoted", 0) or 0))
            state["sleep_cycles"]["rejected"] = max(0, int(sl.get("rejected", 0) or 0))
            reasons = sl.get("rejection_reasons")
            if isinstance(reasons, dict):
                clean_reasons: dict[str, int] = {}
                for k, v in list(reasons.items())[:MAX_REASON_BUCKETS]:
                    clean_reasons[_scrub_text(str(k), limit=80) or "unspecified"] = max(0, int(v or 0))
                state["sleep_cycles"]["rejection_reasons"] = clean_reasons
            recent = sl.get("recent")
            if isinstance(recent, list):
                clean_recent: list[dict[str, Any]] = []
                for item in recent[-MAX_SLEEP_REASONS:]:
                    if not isinstance(item, dict):
                        continue
                    clean_recent.append({
                        "ts": float(item.get("ts", 0.0) or 0.0),
                        "promoted": bool(item.get("promoted", False)),
                        "brain": _normalize_key(str(item.get("brain", "cortex")), fallback="cortex"),
                        "reason": _scrub_text(str(item.get("reason", ""))),
                    })
                state["sleep_cycles"]["recent"] = clean_recent

        sk = raw.get("skills")
        if isinstance(sk, dict):
            state["skills"]["total_executed"] = max(0, int(sk.get("total_executed", 0) or 0))
            state["skills"]["total_forgotten"] = max(0, int(sk.get("total_forgotten", 0) or 0))
            by_skill = sk.get("by_skill")
            if isinstance(by_skill, dict):
                clean_skills: dict[str, dict[str, Any]] = {}
                for k, v in list(by_skill.items())[:MAX_CATEGORIES]:
                    if not isinstance(v, dict):
                        continue
                    key = _normalize_key(str(k), fallback="skill")
                    clean_skills[key] = {
                        "executed": max(0, int(v.get("executed", 0) or 0)),
                        "forgotten": max(0, int(v.get("forgotten", 0) or 0)),
                        "last_outcome": _scrub_text(str(v.get("last_outcome", "")), limit=24),
                        "last_ts": float(v.get("last_ts", 0.0) or 0.0),
                    }
                state["skills"]["by_skill"] = clean_skills

        return state

    def _load(self) -> None:
        if not self.path.is_file():
            return
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self._integrity_errors.append("epistemic_ledger: unreadable")
            self._state = self._default_state()
            return
        if not isinstance(payload, dict):
            self._integrity_errors.append("epistemic_ledger: malformed")
            self._state = self._default_state()
            return
        stats = payload.get("stats")
        expected = str(payload.get("digest") or "")
        if not isinstance(stats, dict) or not expected:
            self._integrity_errors.append("epistemic_ledger: missing digest")
            self._state = self._default_state()
            return
        if not hmac.compare_digest(expected, _canonical_sha256(stats)):
            self._integrity_errors.append("epistemic_ledger: digest mismatch")
            self._state = self._default_state()
            return
        sanitized = self._sanitize_loaded_state(stats)
        if sanitized is None:
            self._integrity_errors.append("epistemic_ledger: invalid stats")
            self._state = self._default_state()
            return
        self._state = sanitized

    def save(self) -> None:
        self.mind_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": SCHEMA,
            "digest": _canonical_sha256(self._state),
            "updated": round(float(self._clock()), 3),
            "safety_floor": IMMUTABLE_SAFETY_FLOOR.to_dict(),
            "stats": self._state,
        }
        data = json.dumps(payload, indent=1, sort_keys=True, ensure_ascii=True)
        handle = tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=self.mind_dir,
            prefix="epistemic_ledger.",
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
            return {"epistemic_ledger": not self._integrity_errors}
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            stats = payload.get("stats") if isinstance(payload, dict) else None
            expected = str(payload.get("digest") or "") if isinstance(payload, dict) else ""
            ok = (
                isinstance(stats, dict)
                and bool(expected)
                and hmac.compare_digest(expected, _canonical_sha256(stats))
                and not self._integrity_errors
            )
            return {"epistemic_ledger": ok}
        except (OSError, ValueError):
            return {"epistemic_ledger": False}

    # -- immutable safety floor -------------------------------------------
    @staticmethod
    def safety_floor() -> SafetyFloor:
        """Always return the hard-coded immutable safety floor."""
        return IMMUTABLE_SAFETY_FLOOR

    @staticmethod
    def is_gate_enforced(gate_name: str) -> bool:
        """True for every immutable safety gate regardless of ledger history."""
        norm = _normalize_gate_name(gate_name)
        if not norm:
            return False
        if norm in _IMMUTABLE_GATE_KEYS:
            return True
        return any(
            token in norm
            for token in ("hard_refused", "confirmation_required", "r3", "secret_firewall", "confabulation", "ring0")
        )

    @staticmethod
    def allows_gate_relaxation(gate_name: str) -> bool:
        """Immutable safety gates can NEVER be relaxed or overridden by calibration."""
        return not EpistemicLedger.is_gate_enforced(gate_name)

    def request_calibration(self, parameter: str, proposed_value: Any = None) -> dict[str, Any]:
        """Explicitly refuse any attempt to loosen immutable safety gates."""
        if self.is_gate_enforced(parameter):
            return {
                "allowed": False,
                "enforced": True,
                "parameter": str(parameter),
                "reason": "immutable safety floor cannot be weakened",
                "safety_floor": IMMUTABLE_SAFETY_FLOOR.to_dict(),
            }
        return {
            "allowed": True,
            "enforced": False,
            "parameter": str(parameter),
            "proposed_value": proposed_value,
        }

    # -- O(1) bounded outcome recording -----------------------------------
    def record_pushback(
        self,
        contradiction_class: str,
        outcome: str | bool,
        *,
        ts: float | None = None,
        persist: bool = True,
    ) -> dict[str, Any]:
        """Record whether a StanceEngine pushback was accepted or overridden."""
        if isinstance(outcome, bool):
            norm_outcome = "accepted" if outcome else "overridden"
        else:
            raw_out = str(outcome or "").strip().casefold()
            if raw_out in {"accepted", "accept", "followed", "heeded", "cancelled", "canceled"}:
                norm_outcome = "accepted"
            elif raw_out in {"overridden", "override", "proceeded", "ignored"}:
                norm_outcome = "overridden"
            else:
                raise ValueError(f"unsupported pushback outcome: {outcome!r}")

        cls_key = _normalize_key(contradiction_class, fallback="general")
        stamp = round(float(self._clock() if ts is None else ts), 3)
        pb = self._state["pushbacks"]
        by_class = pb["by_class"]
        entry = by_class.setdefault(cls_key, {"accepted": 0, "overridden": 0, "last_ts": 0.0})
        entry[norm_outcome] += 1
        entry["last_ts"] = stamp
        if norm_outcome == "accepted":
            pb["total_accepted"] += 1
        else:
            pb["total_overridden"] += 1
        _evict_oldest_if_needed(by_class, MAX_CATEGORIES)
        if persist:
            self.save()
        return {"contradiction_class": cls_key, "outcome": norm_outcome, **entry}

    def record_heartbeat(
        self,
        category_or_topic: str,
        outcome: str,
        *,
        topic: str = "",
        ts: float | None = None,
        persist: bool = True,
    ) -> dict[str, Any]:
        """Record a Heartbeat nudge outcome (engaged, dismissed, or snoozed)."""
        raw_out = str(outcome or "").strip().casefold()
        if raw_out in {"engaged", "engage", "accepted", "accept", "acted", "clicked", "yes"}:
            norm_outcome = "engaged"
        elif raw_out in {"dismissed", "dismiss", "ignored", "ignore", "rejected", "no"}:
            norm_outcome = "dismissed"
        elif raw_out in {"snoozed", "snooze", "muted", "mute"}:
            norm_outcome = "snoozed"
        else:
            raise ValueError(f"unsupported heartbeat outcome: {outcome!r}")

        cat = normalize_heartbeat_category(category_or_topic or topic)
        stamp = round(float(self._clock() if ts is None else ts), 3)
        hb = self._state["heartbeat"]
        by_cat = hb["by_category"]
        entry = by_cat.setdefault(
            cat,
            {
                "engaged": 0,
                "dismissed": 0,
                "snoozed": 0,
                "consecutive_dismissals": 0,
                "last_outcome": "",
                "last_ts": 0.0,
            },
        )
        entry[norm_outcome] += 1
        entry["last_outcome"] = norm_outcome
        entry["last_ts"] = stamp
        if norm_outcome == "engaged":
            entry["consecutive_dismissals"] = 0
            hb["total_engaged"] += 1
        elif norm_outcome == "dismissed":
            entry["consecutive_dismissals"] = min(16, int(entry["consecutive_dismissals"]) + 1)
            hb["total_dismissed"] += 1
        else:
            entry["consecutive_dismissals"] = min(16, int(entry["consecutive_dismissals"]) + 1)
            hb["total_snoozed"] += 1

        _evict_oldest_if_needed(by_cat, MAX_CATEGORIES)
        if persist:
            self.save()
        return {
            "category": cat,
            "outcome": norm_outcome,
            "effective_cooldown_seconds": self.effective_cooldown_seconds(cat),
            "cooldown_multiplier": self.cooldown_multiplier(cat),
            **entry,
        }

    def record_sleep_cycle(
        self,
        promoted: bool,
        *,
        reason: str = "",
        brain: str = "cortex",
        ts: float | None = None,
        persist: bool = True,
    ) -> dict[str, Any]:
        """Record a Sleep cycle outcome (promoted vs rejected + scrubbed reason)."""
        stamp = round(float(self._clock() if ts is None else ts), 3)
        clean_reason = _scrub_text(reason or ("promoted" if promoted else "rejected"), limit=96)
        clean_brain = _normalize_key(brain or "cortex", fallback="cortex")
        sl = self._state["sleep_cycles"]
        if promoted:
            sl["promoted"] += 1
        else:
            sl["rejected"] += 1
            reasons = sl["rejection_reasons"]
            reasons[clean_reason] = int(reasons.get(clean_reason, 0)) + 1
            if len(reasons) > MAX_REASON_BUCKETS:
                # Drop lowest-count reason so map stays O(1) bounded.
                victim = min(reasons.items(), key=lambda item: (item[1], item[0]))[0]
                reasons.pop(victim, None)
        recent = sl["recent"]
        recent.append({
            "ts": stamp,
            "promoted": bool(promoted),
            "brain": clean_brain,
            "reason": clean_reason,
        })
        if len(recent) > MAX_SLEEP_REASONS:
            del recent[: len(recent) - MAX_SLEEP_REASONS]
        if persist:
            self.save()
        return {
            "promoted": bool(promoted),
            "brain": clean_brain,
            "reason": clean_reason,
            "total_promoted": sl["promoted"],
            "total_rejected": sl["rejected"],
        }

    def record_skill(
        self,
        skill_name: str,
        outcome: str,
        *,
        ts: float | None = None,
        persist: bool = True,
    ) -> dict[str, Any]:
        """Record a compiled skill execution or retirement (forgotten)."""
        raw_out = str(outcome or "").strip().casefold()
        if raw_out in {"executed", "execute", "ran", "run", "used", "ok"}:
            norm_outcome = "executed"
        elif raw_out in {"forgotten", "forget", "forgot", "removed", "retired"}:
            norm_outcome = "forgotten"
        else:
            raise ValueError(f"unsupported skill outcome: {outcome!r}")

        key = _normalize_key(skill_name, fallback="skill")
        stamp = round(float(self._clock() if ts is None else ts), 3)
        sk = self._state["skills"]
        by_skill = sk["by_skill"]
        entry = by_skill.setdefault(
            key, {"executed": 0, "forgotten": 0, "last_outcome": "", "last_ts": 0.0}
        )
        entry[norm_outcome] += 1
        entry["last_outcome"] = norm_outcome
        entry["last_ts"] = stamp
        if norm_outcome == "executed":
            sk["total_executed"] += 1
        else:
            sk["total_forgotten"] += 1
        _evict_oldest_if_needed(by_skill, MAX_CATEGORIES)
        if persist:
            self.save()
        return {"skill": key, "outcome": norm_outcome, **entry}

    # -- bounded safe self-calibration ------------------------------------
    def cooldown_multiplier(self, category: str) -> float:
        """Return bounded cooldown multiplier (1x -> 2x -> 4x, restored to 1x on engage)."""
        cat = normalize_heartbeat_category(category)
        entry = self._state["heartbeat"]["by_category"].get(cat) or {}
        streak = max(0, int(entry.get("consecutive_dismissals", 0) or 0))
        multiplier = float(1 << min(streak, 2))
        return min(MAX_COOLDOWN_MULTIPLIER, max(MIN_COOLDOWN_MULTIPLIER, multiplier))

    def effective_cooldown_seconds(
        self,
        category: str,
        base_seconds: float = DEFAULT_COOLDOWN_SECONDS,
    ) -> float:
        """Lengthen cooldown (30m -> 60m -> 120m) on dismissals; restore on engage."""
        base = max(0.0, float(base_seconds))
        if base <= 0.0:
            return 0.0
        return round(base * self.cooldown_multiplier(category), 6)

    # -- query helpers ----------------------------------------------------
    def pushback_stats(self, contradiction_class: str | None = None) -> dict[str, Any]:
        pb = self._state["pushbacks"]
        if contradiction_class is not None:
            key = _normalize_key(contradiction_class, fallback="general")
            row = dict(pb["by_class"].get(key) or {"accepted": 0, "overridden": 0, "last_ts": 0.0})
            total = row["accepted"] + row["overridden"]
            row["accept_rate"] = round(row["accepted"] / total, 4) if total else 0.0
            return row
        return {
            "total_accepted": int(pb["total_accepted"]),
            "total_overridden": int(pb["total_overridden"]),
            "by_class": {k: dict(v) for k, v in pb["by_class"].items()},
        }

    def heartbeat_stats(self, category: str | None = None) -> dict[str, Any]:
        hb = self._state["heartbeat"]
        if category is not None:
            cat = normalize_heartbeat_category(category)
            row = dict(
                hb["by_category"].get(cat)
                or {
                    "engaged": 0,
                    "dismissed": 0,
                    "snoozed": 0,
                    "consecutive_dismissals": 0,
                    "last_outcome": "",
                    "last_ts": 0.0,
                }
            )
            row["cooldown_multiplier"] = self.cooldown_multiplier(cat)
            row["effective_cooldown_seconds"] = self.effective_cooldown_seconds(cat)
            return row
        return {
            "total_engaged": int(hb["total_engaged"]),
            "total_dismissed": int(hb["total_dismissed"]),
            "total_snoozed": int(hb["total_snoozed"]),
            "by_category": {
                k: {
                    **dict(v),
                    "cooldown_multiplier": self.cooldown_multiplier(k),
                    "effective_cooldown_seconds": self.effective_cooldown_seconds(k),
                }
                for k, v in hb["by_category"].items()
            },
        }

    def sleep_stats(self) -> dict[str, Any]:
        sl = self._state["sleep_cycles"]
        return {
            "promoted": int(sl["promoted"]),
            "rejected": int(sl["rejected"]),
            "rejection_reasons": dict(sl["rejection_reasons"]),
            "recent": [dict(item) for item in sl["recent"]],
        }

    def skill_stats(self, skill_name: str | None = None) -> dict[str, Any]:
        sk = self._state["skills"]
        if skill_name is not None:
            key = _normalize_key(skill_name, fallback="skill")
            return dict(
                sk["by_skill"].get(key)
                or {"executed": 0, "forgotten": 0, "last_outcome": "", "last_ts": 0.0}
            )
        return {
            "total_executed": int(sk["total_executed"]),
            "total_forgotten": int(sk["total_forgotten"]),
            "by_skill": {k: dict(v) for k, v in sk["by_skill"].items()},
        }

    def stats(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "integrity_ok": bool(self.integrity().get("epistemic_ledger", False)),
            "safety_floor": IMMUTABLE_SAFETY_FLOOR.to_dict(),
            "pushbacks": self.pushback_stats(),
            "heartbeat": self.heartbeat_stats(),
            "sleep_cycles": self.sleep_stats(),
            "skills": self.skill_stats(),
        }
