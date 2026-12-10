"""Cognitive heartbeat: grounded, respectful proactivity for ProjectX v31.0.

The heartbeat is the one part of the companion allowed to speak first. It is
built to be boring and safe:

* every nudge carries a verified evidence reference (a live record digest or a
  live repo-state digest) and one concise sentence of grounded fact - never a
  guess, never a summary of unverified chat;
* the interrupt gate is deliberately strict. It stays silent while the owner is
  typing, in a coding flow window, in a fullscreen app, inside quiet hours,
  inside the cooldown, over the daily budget, or on a snoozed/muted topic;
* when it cannot speak it parks the cue as a passive indicator instead. It
  writes files and returns telemetry; it never pops, never prints, never
  raises into a caller.

State is one small JSON document under the Ring 1 mind directory, written
atomically. There are no threads, no timers inside the object, and no unbounded
collections: the caller ticks when it likes and RSS does not creep.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

from xaip_bridge.epistemic_ledger import EpistemicLedger, normalize_heartbeat_category
from xaip_bridge.temporal_format import format_relative_time
from xaip_bridge.workspace_policy import overlaps_kernel

# Processes that mean "the owner is building something"; a nudge mid-flow is
# an interruption even before the idle check fires.
CODING_PROCESSES = frozenset({
    "code", "devenv", "pycharm64", "windowsterminal", "powershell", "cmd",
})

STATE_FILE = "heartbeat_state.json"
MAX_PENDING = 8          # passive cue backlog is a bounded ring
MAX_TOPICS = 32          # snoozes/mutes are bounded, oldest dropped
MAX_SIGNALS = 8          # per-tick signal ceiling keeps tick() O(1)-ish

_IS_WINDOWS = os.name == "nt"


@dataclass(frozen=True)
class HeartbeatSignal:
    """One grounded observation the heartbeat may deliver or park."""

    kind: str          # "stalled_goal" | "dirty_repo" | "friction_pattern" | "sleep_ready"
    evidence_ref: str  # 64-hex digest of the live record or repo state
    text: str          # one concise sentence, grounded, no speculation
    topic: str         # snooze/mute key, e.g. "goal:ship-v31"


@dataclass(frozen=True)
class InterruptDecision:
    allow: bool
    reason: str        # "ok" | "typing" | "flow_window" | "fullscreen" | "quiet_hours"
                       # | "cooldown" | "daily_budget" | "snoozed" | "muted" | "no_signal"
    idle_seconds: float
    detail: dict


# --------------------------------------------------------------------------
# Win32 seams - own bounded wrappers, injectable for deterministic tests.
# --------------------------------------------------------------------------
class _LASTINPUTINFO(ctypes.Structure):
    _fields_ = [("cbSize", ctypes.c_uint), ("dwTime", ctypes.c_uint)]


try:
    _RECT = ctypes.wintypes.RECT
except Exception:  # pragma: no cover - non-Windows import stays possible
    _RECT = None


def default_idle_seconds() -> float:
    """Seconds since the last keyboard/mouse input (0.0 when unavailable)."""
    if not _IS_WINDOWS:
        return 0.0
    try:
        info = _LASTINPUTINFO()
        info.cbSize = ctypes.sizeof(_LASTINPUTINFO)
        if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(info)):
            return 0.0
        delta = ctypes.windll.kernel32.GetTickCount() - info.dwTime
        if delta < 0:  # GetTickCount wraps every ~49.7 days
            delta += 1 << 32
        return max(0.0, delta / 1000.0)
    except Exception:  # noqa: BLE001 - an unavailable probe is never fatal
        return 0.0


def default_foreground_fullscreen() -> bool:
    """True when the foreground window covers the primary monitor."""
    if not _IS_WINDOWS or _RECT is None:
        return False
    try:
        hwnd = ctypes.windll.user32.GetForegroundWindow()
        if not hwnd:
            return False
        rect = _RECT()
        if not ctypes.windll.user32.GetWindowRect(hwnd, ctypes.byref(rect)):
            return False
        width = ctypes.windll.user32.GetSystemMetrics(0)   # SM_CXSCREEN
        height = ctypes.windll.user32.GetSystemMetrics(1)  # SM_CYSCREEN
        if width <= 0 or height <= 0:
            return False
        return (rect.right - rect.left) >= width and (rect.bottom - rect.top) >= height
    except Exception:  # noqa: BLE001
        return False


def _sha256_json(payload) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()


class CognitiveHeartbeat:
    """Featherweight proactivity daemon tick - O(1) state, zero threads."""

    def __init__(
        self,
        *,
        mind_dir,
        world_model=None,
        registry=None,
        dev_hands=None,
        wake_buffer=None,
        ledger: EpistemicLedger | None = None,
        idle_seconds_fn: Callable[[], float] | None = None,
        foreground_fn: Callable[[], tuple[str, str]] | None = None,
        fullscreen_fn: Callable[[], bool] | None = None,
        clock: Callable[[], float] | None = None,
        now_fn: Callable[[], float] | None = None,
        tick_interval: float = 60.0,
        min_pause_s: float = 45.0,
        cooldown_s: float = 1800.0,
        daily_budget: int = 3,
        quiet_hours: tuple[int, int] = (23, 7),
        sleep_ready_threshold: int = 12,
    ):
        directory = Path(mind_dir)
        if overlaps_kernel(directory):
            raise ValueError("heartbeat state lives in Ring 1 storage, never under Ring 0")
        self.mind_dir = directory
        self.world_model = world_model
        self.registry = registry
        self.dev_hands = dev_hands
        self.wake_buffer = wake_buffer
        self._idle = idle_seconds_fn or default_idle_seconds
        self._foreground = foreground_fn
        self._fullscreen = fullscreen_fn or default_foreground_fullscreen
        self._clock = clock or time.time
        self._now = now_fn or self._clock
        self.tick_interval = max(1.0, float(tick_interval))
        self.min_pause_s = max(0.0, float(min_pause_s))
        self.cooldown_s = max(0.0, float(cooldown_s))
        self.daily_budget = max(0, int(daily_budget))
        self.quiet_hours = (int(quiet_hours[0]), int(quiet_hours[1]))
        self.sleep_ready_threshold = max(1, int(sleep_ready_threshold))
        # Set by the HUD surface while the owner is literally talking to us.
        self.hud_open = False
        self.ledger = ledger if ledger is not None else EpistemicLedger(directory, clock=self._now)
        self._state = self._load_state()
        self._pending: list[HeartbeatSignal] = []

    # -- persistence ------------------------------------------------------
    @property
    def path(self) -> Path:
        return self.mind_dir / STATE_FILE

    def _default_state(self) -> dict:
        return {
            "last_nudge_ts": 0.0,
            "day": "",
            "nudges_today": 0,
            "snoozes": {},
            "mutes": [],
            "category_last_nudge_ts": {},
            "topic_kinds": {},
        }

    def _load_state(self) -> dict:
        state = self._default_state()
        try:
            if self.path.is_file():
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    for key in state:
                        if key in loaded:
                            state[key] = loaded[key]
        except Exception:  # noqa: BLE001 - corrupt state resets, never raises
            return self._default_state()
        return state

    def _save_state(self) -> None:
        try:
            self.mind_dir.mkdir(parents=True, exist_ok=True)
            payload = json.dumps(self._state, sort_keys=True)
            handle = tempfile.NamedTemporaryFile(
                "w", encoding="utf-8", dir=self.mind_dir,
                prefix="heartbeat_state.", suffix=".tmp", delete=False,
            )
            try:
                with handle:
                    handle.write(payload)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(handle.name, self.path)
            except BaseException:
                Path(handle.name).unlink(missing_ok=True)
                raise
        except Exception:  # noqa: BLE001 - telemetry loss must never raise
            pass

    # -- helpers ----------------------------------------------------------
    def _roll_day(self, now: float) -> None:
        day = datetime.fromtimestamp(now).date().isoformat()
        if self._state.get("day") != day:
            self._state["day"] = day
            self._state["nudges_today"] = 0

    def _safe_idle(self) -> float:
        try:
            return max(0.0, float(self._idle()))
        except Exception:  # noqa: BLE001
            return 0.0

    def _safe_foreground(self) -> tuple[str, str]:
        """(title, process_exe) - process at index 1, or ("", "") stubbed."""
        if self._foreground is None:
            return "", ""
        try:
            window = self._foreground()
            title = str(window[0] if len(window) > 0 else "")
            process = str(window[1] if len(window) > 1 else "")
            return title, process
        except Exception:  # noqa: BLE001
            return "", ""

    def _safe_fullscreen(self) -> bool:
        try:
            return bool(self._fullscreen())
        except Exception:  # noqa: BLE001
            # Fail closed: an unverifiable fullscreen state is treated as
            # fullscreen, so a broken probe can only ever cost us a nudge,
            # never interrupt the owner.
            return True

    def _in_quiet_hours(self, now: float) -> bool:
        hour = datetime.fromtimestamp(now).hour
        start, end = self.quiet_hours
        if start == end:
            return False
        if start < end:
            return start <= hour < end
        return hour >= start or hour < end

    def _filter_signals(
        self, signals: list[HeartbeatSignal], now: float
    ) -> tuple[list[HeartbeatSignal], str]:
        """Drop snoozed/muted topics; return (deliverable, blocked_kind)."""
        snoozes = self._state.get("snoozes") or {}
        mutes = set(self._state.get("mutes") or [])
        fresh_snoozes = {}
        for topic, until in snoozes.items():
            try:
                if float(until) > now:
                    fresh_snoozes[str(topic)] = float(until)
            except (TypeError, ValueError):
                continue
        if len(fresh_snoozes) != len(snoozes):
            self._state["snoozes"] = dict(
                sorted(fresh_snoozes.items(), key=lambda item: item[1])[-MAX_TOPICS:]
            )
        deliverable: list[HeartbeatSignal] = []
        seen: set[str] = set()
        blocked = ""
        for signal in signals:
            if signal.topic in fresh_snoozes:
                blocked = "snoozed"
                continue
            if signal.topic in mutes:
                blocked = "muted"
                continue
            if signal.topic in seen:
                continue
            seen.add(signal.topic)
            deliverable.append(signal)
        return deliverable, blocked

    # -- grounded signals -------------------------------------------------
    def evaluate_signals(self, now: float | None = None) -> list[HeartbeatSignal]:
        """The four grounded signals, each carrying a live evidence digest."""
        now = self._now() if now is None else float(now)
        signals: list[HeartbeatSignal] = []
        signals.extend(self._stalled_goal_signals(now))
        signals.extend(self._dirty_repo_signals(now))
        signals.extend(self._friction_signals(now))
        signals.extend(self._sleep_ready_signals(now))
        return signals[:MAX_SIGNALS]

    def _stalled_goal_signals(self, now: float) -> list[HeartbeatSignal]:
        if self.world_model is None:
            return []
        try:
            scored = self.world_model.score_threads(now=now, limit=8)
        except Exception:  # noqa: BLE001
            return []
        out: list[HeartbeatSignal] = []
        for thread in scored:
            if thread.thread.entity_type != "GOAL":
                continue
            if not self.world_model._is_stalled_or_friction(thread):
                continue
            label = str(thread.thread.label or "an unnamed goal")
            age = format_relative_time(thread.thread.last_seen_ts, datetime.fromtimestamp(now))
            evidence = str(thread.thread.content_sha256() or "")
            out.append(HeartbeatSignal(
                kind="stalled_goal",
                evidence_ref=evidence,
                text=f"The goal '{label}' was last touched {age}.",
                # entity_id is already "goal:g1" - using it directly keeps the
                # snooze/mute key stable and unprefixed.
                topic=str(thread.thread.entity_id),
            ))
            if len(out) >= 2:
                break
        return out

    def _dirty_repo_signals(self, now: float) -> list[HeartbeatSignal]:
        if self.registry is None:
            return []
        try:
            snapshots = self.registry.inspect_all()
        except Exception:  # noqa: BLE001
            return []
        out: list[HeartbeatSignal] = []
        for snapshot in snapshots or ():
            if not isinstance(snapshot, dict) or snapshot.get("error"):
                continue
            dirty = int(snapshot.get("dirty_count") or 0)
            if dirty <= 0 or snapshot.get("is_clean"):
                continue
            name = str(snapshot.get("name") or Path(str(snapshot.get("path") or "")).name or "the repo")
            evidence = _sha256_json({
                "name": name,
                "branch": str(snapshot.get("branch") or ""),
                "dirty_count": dirty,
                "modified": [str(item) for item in (snapshot.get("modified_sample") or [])][:5],
                "inspected_at": snapshot.get("inspected_at"),
            })
            out.append(HeartbeatSignal(
                kind="dirty_repo",
                evidence_ref=evidence,
                text=f"{name} has {dirty} uncommitted change"
                     f"{'s' if dirty != 1 else ''} sitting idle.",
                topic=f"repo:{name}",
            ))
            if len(out) >= 2:
                break
        return out

    def _friction_signals(self, now: float) -> list[HeartbeatSignal]:
        if self.world_model is None:
            return []
        try:
            scored = self.world_model.score_threads(now=now, limit=8)
        except Exception:  # noqa: BLE001
            return []
        out: list[HeartbeatSignal] = []
        for thread in scored:
            if thread.thread.entity_type != "FRICTION":
                continue
            blockers = list(thread.thread.open_blockers or ())
            detail = str(blockers[0]) if blockers else str(thread.thread.label or "the same step")
            evidence = str(thread.thread.content_sha256() or "")
            out.append(HeartbeatSignal(
                kind="friction_pattern",
                evidence_ref=evidence,
                text=f"You have hit '{detail[:96]}' more than once on this thread.",
                topic=str(thread.thread.entity_id),
            ))
            if len(out) >= 2:
                break
        return out

    def _sleep_ready_signals(self, now: float) -> list[HeartbeatSignal]:
        if self.wake_buffer is None:
            return []
        try:
            stats = self.wake_buffer.stats()
        except Exception:  # noqa: BLE001
            return []
        verified = int(stats.get("verified") or 0)
        if verified < self.sleep_ready_threshold:
            return []
        evidence = _sha256_json({"stored": int(stats.get("stored") or 0), "verified": verified})
        return [HeartbeatSignal(
            kind="sleep_ready",
            evidence_ref=evidence,
            text=f"{verified} verified turns are ready for sleep consolidation.",
            topic="sleep_ready",
        )]

    # -- calibration & cooldown helpers -----------------------------------
    def effective_cooldown_seconds(self, category: str | None = None) -> float:
        """Calibrated cooldown for ``category`` from the epistemic ledger."""
        if self.cooldown_s <= 0.0:
            return 0.0
        if not category or self.ledger is None:
            return self.cooldown_s
        try:
            eff = float(
                self.ledger.effective_cooldown_seconds(category, base_seconds=self.cooldown_s)
            )
            return max(self.cooldown_s, eff)
        except Exception:  # noqa: BLE001 - a faulty ledger never breaks decide/tick
            return self.cooldown_s

    def _cooldown_remaining(self, now: float, category: str | None = None) -> tuple[float, float]:
        last_global = float(self._state.get("last_nudge_ts") or 0.0)
        global_rem = max(0.0, self.cooldown_s - (now - last_global))
        if not category:
            return global_rem, self.cooldown_s
        cat = normalize_heartbeat_category(category)
        cat_eff = self.effective_cooldown_seconds(cat)
        cat_map = self._state.get("category_last_nudge_ts") or {}
        if cat in cat_map:
            last_cat = float(cat_map[cat] or 0.0)
        elif not cat_map and last_global > 0.0:
            last_cat = last_global
        else:
            last_cat = 0.0
        cat_rem = max(0.0, cat_eff - (now - last_cat)) if last_cat > 0.0 else 0.0
        return max(global_rem, cat_rem), max(self.cooldown_s, cat_eff)

    def record_outcome(self, topic_or_kind: str, outcome: str) -> dict:
        """Record owner feedback ('engaged'|'dismissed'|'snoozed') in the epistemic ledger."""
        raw = str(topic_or_kind or "").strip()
        resolved_kind = ""
        for sig in self._pending:
            if sig.topic == raw or sig.kind == raw:
                resolved_kind = sig.kind
                break
        if not resolved_kind:
            topic_kinds = self._state.get("topic_kinds") or {}
            if raw in topic_kinds:
                resolved_kind = str(topic_kinds[raw])
        category = normalize_heartbeat_category(resolved_kind or raw)
        if self.ledger is None:
            self.ledger = EpistemicLedger(self.mind_dir, clock=self._now)
        res = self.ledger.record_heartbeat(category, outcome, topic=raw, ts=self._now())
        res["effective_cooldown_s"] = self.effective_cooldown_seconds(category)
        return res

    # -- the interrupt gate -------------------------------------------------
    def decide(
        self,
        now: float | None = None,
        *,
        has_signal: bool = False,
        category: str | None = None,
    ) -> InterruptDecision:
        """May a nudge fire right now? Silence is the default answer."""
        now = self._now() if now is None else float(now)
        idle = self._safe_idle()
        title, process = self._safe_foreground()
        fullscreen = self._safe_fullscreen()
        hour = datetime.fromtimestamp(now).hour
        cooldown_rem, effective_cd = self._cooldown_remaining(now, category=category)
        detail = {
            "idle_seconds": idle,
            "process": process,
            "title": title,
            "fullscreen": fullscreen,
            "hour": hour,
            "cooldown_remaining": cooldown_rem,
            "effective_cooldown_s": effective_cd,
            "nudges_today": int(self._state.get("nudges_today") or 0),
        }
        if category:
            detail["category"] = normalize_heartbeat_category(category)
        if not has_signal:
            return InterruptDecision(False, "no_signal", idle, detail)
        if fullscreen:
            return InterruptDecision(False, "fullscreen", idle, detail)
        if self._in_quiet_hours(now):
            return InterruptDecision(False, "quiet_hours", idle, detail)
        if detail["cooldown_remaining"] > 0:
            return InterruptDecision(False, "cooldown", idle, detail)
        if int(self._state.get("nudges_today") or 0) >= self.daily_budget:
            return InterruptDecision(False, "daily_budget", idle, detail)
        if idle < self.min_pause_s:
            if not self.hud_open:
                # A deliberately opened HUD means the owner is talking to us;
                # any other mid-keystroke moment is an interruption.
                if process.casefold() in CODING_PROCESSES:
                    return InterruptDecision(False, "flow_window", idle, detail)
                return InterruptDecision(False, "typing", idle, detail)
        return InterruptDecision(True, "ok", idle, detail)

    # -- one tick -----------------------------------------------------------
    def tick(self, now: float | None = None) -> dict:
        """Evaluate, gate, deliver at most one nudge - or park every cue."""
        now = self._now() if now is None else float(now)
        try:
            self._roll_day(now)
            try:
                signals = self.evaluate_signals(now=now)
            except Exception:  # noqa: BLE001 - evaluation failure is silence
                signals = []
            if signals:
                topic_kinds = dict(self._state.get("topic_kinds") or {})
                for sig in signals:
                    topic_kinds[sig.topic] = sig.kind
                if len(topic_kinds) > MAX_TOPICS:
                    for key in list(topic_kinds)[: len(topic_kinds) - MAX_TOPICS]:
                        topic_kinds.pop(key, None)
                self._state["topic_kinds"] = topic_kinds

            deliverable, blocked = self._filter_signals(signals, now)
            chosen: HeartbeatSignal | None = None
            if not deliverable and signals:
                decision = InterruptDecision(
                    False, blocked or "snoozed", self._safe_idle(),
                    {"suppressed": len(signals)},
                )
            elif deliverable:
                ready = next(
                    (
                        sig for sig in deliverable
                        if self._cooldown_remaining(now, category=sig.kind)[0] <= 0.0
                    ),
                    None,
                )
                chosen = ready if ready is not None else deliverable[0]
                decision = self.decide(now, has_signal=True, category=chosen.kind)
            else:
                decision = self.decide(now, has_signal=False)
            delivered: list[HeartbeatSignal] = []
            if decision.allow and chosen is not None:
                delivered = [chosen]
                self._state["last_nudge_ts"] = now
                cat = normalize_heartbeat_category(chosen.kind)
                cat_ts = dict(self._state.get("category_last_nudge_ts") or {})
                cat_ts[cat] = now
                if len(cat_ts) > MAX_TOPICS:
                    cat_ts = dict(sorted(cat_ts.items(), key=lambda item: item[1])[-MAX_TOPICS:])
                self._state["category_last_nudge_ts"] = cat_ts
                self._state["nudges_today"] = int(self._state.get("nudges_today") or 0) + 1
                self._save_state()
            kept = [signal for signal in signals if signal not in delivered]
            merged: list[HeartbeatSignal] = []
            for signal in kept + self._pending:
                if any(old.topic == signal.topic for old in merged):
                    continue
                merged.append(signal)
            self._pending = merged[-MAX_PENDING:]
            return {"delivered": delivered, "parked": list(self._pending), "decision": decision}
        except Exception:  # noqa: BLE001 - a tick may never raise into a caller
            return {
                "delivered": [],
                "parked": list(self._pending),
                "decision": InterruptDecision(False, "no_signal", 0.0, {}),
            }

    # -- passive surface -----------------------------------------------------
    def pending_cues(self) -> list[HeartbeatSignal]:
        return list(self._pending)

    def dismiss(self, topic: str | None = None) -> dict:
        if topic is None:
            cleared = len(self._pending)
            self._pending = []
        else:
            before = len(self._pending)
            self._pending = [signal for signal in self._pending if signal.topic != topic]
            cleared = before - len(self._pending)
        return {"cleared": cleared, "pending": len(self._pending)}

    def snooze(self, topic: str, hours: float) -> dict:
        until = self._now() + max(0.0, float(hours)) * 3600.0
        snoozes = dict(self._state.get("snoozes") or {})
        snoozes[str(topic)] = until
        self._state["snoozes"] = dict(
            sorted(snoozes.items(), key=lambda item: item[1])[-MAX_TOPICS:]
        )
        self._save_state()
        return {"topic": str(topic), "until": until, "snoozes": len(self._state["snoozes"])}

    def mute(self, topic: str) -> dict:
        mutes = [str(item) for item in (self._state.get("mutes") or [])]
        if str(topic) not in mutes:
            mutes.append(str(topic))
        self._state["mutes"] = mutes[-MAX_TOPICS:]
        self._save_state()
        return {"topic": str(topic), "muted": True, "mutes": len(self._state["mutes"])}

    def unmute(self, topic: str) -> dict:
        mutes = [str(item) for item in (self._state.get("mutes") or []) if str(item) != str(topic)]
        self._state["mutes"] = mutes
        self._save_state()
        return {"topic": str(topic), "muted": False, "mutes": len(mutes)}

    def status(self) -> dict:
        now = self._now()
        self._roll_day(now)
        decision = self.decide(now)
        calibrated = {}
        if self.ledger is not None:
            try:
                by_cat = self.ledger.heartbeat_stats().get("by_category") or {}
                calibrated = {
                    cat: float(info.get("effective_cooldown_seconds", self.cooldown_s))
                    for cat, info in by_cat.items()
                }
            except Exception:  # noqa: BLE001
                calibrated = {}
        return {
            "last_nudge_ts": float(self._state.get("last_nudge_ts") or 0.0),
            "nudges_today": int(self._state.get("nudges_today") or 0),
            "daily_budget": self.daily_budget,
            "pending": [signal.text for signal in self._pending],
            "idle_seconds": decision.idle_seconds,
            "decision": decision.reason,
            "calibrated_cooldowns": calibrated,
        }