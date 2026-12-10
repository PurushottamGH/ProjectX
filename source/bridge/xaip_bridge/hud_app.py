"""Frameless dark ProjectX HUD companion, controller, secret redactor, and CLI.

Separates headless-testable ``HudController`` (background worker queue,
focus-capture preservation, opt-in clipboard + secret redactor, R3
confirmation/refusal state, and lazy voice lifecycle orchestration) from the
optional Tkinter frameless dark UI (``HudWindow``) and Win32 tray loop.
"""

from __future__ import annotations

import argparse
import contextlib
import inspect
import io
import json
import queue
import re
import signal
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from xaip_bridge import win32_context
from xaip_bridge.blast_gate import CONFIRMATION_REQUIRED, HARD_REFUSED
from xaip_bridge.voice_io import rss_mib
from xaip_bridge.voice_lifecycle import DEGRADED_LOW_MEM, LOW_MEM_MESSAGE, VoiceLifecycleManager
from xaip_bridge.win32_context import DesktopContext, context_kind
from xaip_bridge.win32_tray import DEFAULT_HOTKEY, ForegroundSnapshot, Win32Tray, format_tooltip

if False:  # pragma: no cover - type-checking only
    from xaip_bridge.live_chat import BridgeSession, TurnResult
    from xaip_bridge.xaip_client import XAIPClient

REDACTED = "<REDACTED>"

# Secret patterns stripped from opt-in clipboard text before entering context/logs.
_PEM_BLOCK_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z0-9 ]*PRIVATE KEY-----|$)"
)
_BEARER_RE = re.compile(r"(?i)\b(Bearer)\s+[A-Za-z0-9._~+/=-]{6,}")
_API_KEY_RE = re.compile(
    r"\b(?:"
    r"sk-(?:proj-|live-|test-)?[A-Za-z0-9_-]{8,}|"
    r"gh[pousr]_[A-Za-z0-9_]{8,}|"
    r"AIza[0-9A-Za-z_-]{8,}|"
    r"AKIA[0-9A-Z]{8,}"
    r")\b"
)
_HEX_SECRET_RE = re.compile(r"\b[0-9a-fA-F]{24,}\b")
_ENV_LINE_RE = re.compile(
    r"(?:^|(?<=[\s,;]))(?:export\s+)?[A-Z][A-Z0-9_]{1,}\s*=\s*(?:\"[^\"]*\"|'[^']*'|[^\s]+)"
)
_SECRET_ASSIGN_RE = re.compile(
    r"(?i)(?:^|(?<=[\s,;]))"
    r"(?:api[_-]?key|secret(?:[_-]?key)?|auth[_-]?token|access[_-]?token|token|"
    r"password|passwd|pwd|private[_-]?key|brain[_-]?key)"
    r"\s*=\s*(?:\"[^\"]*\"|'[^']*'|[^\s]+)"
)

HUD_PALETTE = {
    "bg": "#0f141b",
    "surface": "#171e28",
    "surface_alt": "#1f2835",
    "border": "#2a3647",
    "text": "#e6edf3",
    "muted": "#8b949e",
    "accent": "#2f81f7",
    "accent_hover": "#388bfd",
    "ok_bg": "#1b3b2b",
    "ok_fg": "#56d364",
    "confirm_bg": "#4d3800",
    "confirm_fg": "#f0b429",
    "blocked_bg": "#5a1d24",
    "blocked_fg": "#ff7b72",
    "error_bg": "#4a2226",
    "error_fg": "#ff9d94",
    "clarify_bg": "#1c334d",
    "clarify_fg": "#79c0ff",
    "scroll_track": "#0f141c",
    "scroll_thumb": "#2a3444",
    "scroll_thumb_hover": "#3d5069",
    "eyes_on_bg": "#123a44",
    "eyes_on_fg": "#39c5cf",
    "placeholder_fg": "#67707d",
}

INPUT_PLACEHOLDER = "Ask ProjectX, /brief, /eyes, or press Ctrl+M to speak..."

# Brief-query phrasing lives in live_chat.is_brief_query (shared CLI/HUD).
VOICE_IDLE_POLL_S = 5.0

_STOP = object()


def redact_secrets(text: str | None) -> str:
    """Strip PEM keys, .env KEY=val, Bearer tokens, API keys, and >=24 hex tokens."""
    if not text:
        return ""
    cleaned = str(text)
    cleaned = _PEM_BLOCK_RE.sub(REDACTED, cleaned)
    cleaned = _BEARER_RE.sub(lambda m: f"{m.group(1)} {REDACTED}", cleaned)
    cleaned = _API_KEY_RE.sub(REDACTED, cleaned)
    cleaned = _ENV_LINE_RE.sub(REDACTED, cleaned)
    cleaned = _SECRET_ASSIGN_RE.sub(REDACTED, cleaned)
    cleaned = _HEX_SECRET_RE.sub(REDACTED, cleaned)
    return cleaned


def evaluate_turn_badge(
    status: str, confirmation_armed: bool
) -> tuple[str, bool]:
    """Return ``(badge_text, show_confirm_buttons)`` enforcing R3 safety rules."""
    normalized = (status or "ok").strip().lower()
    if normalized == HARD_REFUSED:
        return "Blocked", False
    if normalized == CONFIRMATION_REQUIRED:
        return "CONFIRMATION_REQUIRED", bool(confirmation_armed)
    if normalized == "clarify":
        return "CLARIFY", False
    if normalized in {"error", "refused", "unverified", "air_gapped"}:
        return normalized.upper(), False
    return "OK", False


@dataclass(frozen=True)
class HudEvent:
    """Thread-safe UI event emitted by ``HudController``'s worker thread."""

    kind: str
    message: str = ""
    user_text: str = ""
    status: str = "ok"
    ring: str = "R0"
    intent: str = "chat"
    badge_text: str = "OK"
    confirmation_armed: bool = False
    show_confirm_buttons: bool = False
    context: dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0
    voice_state: str = "COLD"
    router: str = "rules"
    rss_mib: float = 0.0


class HudController:
    """Headless-testable state machine and non-blocking worker for the HUD."""

    def __init__(
        self,
        session: Any,
        *,
        voice_manager: VoiceLifecycleManager | None = None,
        desktop: DesktopContext | None = None,
        allow_clipboard: bool = False,
        clipboard_fn: Callable[[], str | None] | None = None,
        rss_fn: Callable[[], float] | None = None,
        hud_title: str = "ProjectX HUD",
        start_worker: bool = True,
    ) -> None:
        self.session = session
        self.voice_manager = voice_manager
        self.desktop = desktop if desktop is not None else getattr(session, "desktop", None)
        self._clipboard_fn = clipboard_fn or win32_context.clipboard_text
        self._rss_fn = rss_fn or rss_mib
        self._hud_title = hud_title

        self._lock = threading.RLock()
        self._allow_clipboard = bool(allow_clipboard)
        self._foreground = ForegroundSnapshot()
        self._own_hwnds: set[int] = set()
        self._last_clipboard: str | None = None
        self._last_turn_context: dict[str, Any] = {}
        self._last_status: str = "ok"
        self._badge_text: str = "READY"
        self._confirmation_armed: bool = False
        self._show_confirm_buttons: bool = False
        self._busy: bool = False
        self._pending_jobs: int = 0
        self._history: list[HudEvent] = []
        self._event_log: list[str] = []

        self.eyes: Any = None

        self._task_queue: queue.Queue[Any] = queue.Queue()
        self._event_queue: queue.Queue[HudEvent] = queue.Queue()
        self._idle_cv = threading.Condition(self._lock)
        self._worker: threading.Thread | None = None
        self._closed = False
        if start_worker:
            self.start()

    # -- lifecycle ----------------------------------------------------------
    def start(self) -> None:
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                return
            self._closed = False
            self._worker = threading.Thread(
                target=self._worker_loop, name="xaip-hud-worker", daemon=True
            )
            self._worker.start()

    def close(self, timeout: float = 1.5) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            worker = self._worker
            self._worker = None
        if worker is not None:
            self._task_queue.put(_STOP)
            if worker is not threading.current_thread():
                worker.join(timeout=timeout)

    def __enter__(self) -> HudController:
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    # -- properties ---------------------------------------------------------
    @property
    def allow_clipboard(self) -> bool:
        with self._lock:
            return self._allow_clipboard

    @property
    def foreground(self) -> ForegroundSnapshot:
        with self._lock:
            return self._foreground

    @property
    def own_hwnds(self) -> set[int]:
        with self._lock:
            return set(self._own_hwnds)

    @property
    def last_context(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._last_turn_context)

    @property
    def last_clipboard(self) -> str | None:
        with self._lock:
            return self._last_clipboard

    @property
    def badge_text(self) -> str:
        with self._lock:
            return self._badge_text

    @property
    def last_status(self) -> str:
        with self._lock:
            return self._last_status

    @property
    def confirmation_armed(self) -> bool:
        with self._lock:
            return self._confirmation_armed

    @property
    def show_confirm_buttons(self) -> bool:
        with self._lock:
            return self._show_confirm_buttons

    @property
    def busy(self) -> bool:
        with self._lock:
            return self._busy

    @property
    def history(self) -> list[HudEvent]:
        with self._lock:
            return list(self._history)

    @property
    def event_log(self) -> list[str]:
        with self._lock:
            return list(self._event_log)

    def add_own_hwnd(self, hwnd: int) -> None:
        if hwnd:
            with self._lock:
                self._own_hwnds.add(int(hwnd))

    # -- focus & clipboard context ------------------------------------------
    def on_hud_opened(self, snapshot: ForegroundSnapshot | None) -> ForegroundSnapshot:
        """Record external foreground window captured BEFORE the HUD opened."""
        with self._lock:
            if snapshot is not None and (snapshot.process or snapshot.title):
                is_own_hwnd = snapshot.hwnd and snapshot.hwnd in self._own_hwnds
                is_own_title = snapshot.title == self._hud_title
                is_shell_tray = (
                    getattr(snapshot, "window_class", "") == "Shell_TrayWnd"
                    or snapshot.title == "Shell_TrayWnd"
                )
                if not is_own_hwnd and not is_own_title and not is_shell_tray:
                    self._foreground = snapshot
            self._last_turn_context = self._build_context_locked(read_clipboard=False)
            return self._foreground

    def set_allow_clipboard(self, enabled: bool) -> str | None:
        """Enable/disable opt-in clipboard reading; redacts immediately when enabled."""
        with self._lock:
            self._allow_clipboard = bool(enabled)
            if not self._allow_clipboard:
                self._last_clipboard = None
                self._last_turn_context = self._build_context_locked(read_clipboard=False)
                self._emit_event(
                    HudEvent(
                        kind="clipboard",
                        message="Clipboard access disabled.",
                        context=dict(self._last_turn_context),
                        voice_state=self.voice_state(),
                        router=self.router_name(),
                        rss_mib=self.current_rss_mib(),
                    )
                )
                return None

        redacted = self.read_clipboard_safe()
        with self._lock:
            self._last_turn_context = self._build_context_locked(read_clipboard=False)
            self._emit_event(
                HudEvent(
                    kind="clipboard",
                    message=(
                        "Clipboard enabled (secrets redacted)."
                        if redacted
                        else "Clipboard enabled (empty)."
                    ),
                    context=dict(self._last_turn_context),
                    voice_state=self.voice_state(),
                    router=self.router_name(),
                    rss_mib=self.current_rss_mib(),
                )
            )
        return redacted

    def toggle_clipboard(self) -> bool:
        """Toggle opt-in clipboard access and return the new enabled state."""
        with self._lock:
            target = not self._allow_clipboard
        self.set_allow_clipboard(target)
        return target

    def read_clipboard_safe(self) -> str | None:
        """Read clipboard ONLY when opted in, stripping secrets before storage."""
        with self._lock:
            if not self._allow_clipboard:
                return None
        try:
            raw = self._clipboard_fn()
        except Exception:
            raw = None
        redacted = redact_secrets(raw) if raw else None
        if redacted == "":
            redacted = None
        with self._lock:
            self._last_clipboard = redacted
        return redacted

    def _build_context_locked(self, *, read_clipboard: bool) -> dict[str, Any]:
        snap = self._foreground
        clip = self._last_clipboard
        if read_clipboard and self._allow_clipboard:
            try:
                raw = self._clipboard_fn()
            except Exception:
                raw = None
            clip = redact_secrets(raw) if raw else None
            if clip == "":
                clip = None
            self._last_clipboard = clip
        elif not self._allow_clipboard:
            clip = None
        return {
            "foreground_hwnd": snap.hwnd,
            "foreground_app": snap.process,
            "foreground_title": snap.title,
            "foreground_heading": snap.heading,
            "clipboard": clip,
        }

    def build_turn_context(self) -> dict[str, Any]:
        """Return current captured focus + opt-in redacted clipboard context."""
        with self._lock:
            ctx = self._build_context_locked(read_clipboard=self._allow_clipboard)
            self._last_turn_context = dict(ctx)
            return ctx

    # -- telemetry helpers --------------------------------------------------
    def active_context_label(self) -> str:
        with self._lock:
            return self._foreground.heading or "(no external window)"

    def router_name(self) -> str:
        c2 = getattr(self.session, "cortex_v2", None)
        if c2 is not None and getattr(c2, "active", False):
            return "cortex_v2"
        micro = getattr(self.session, "micro", None)
        if micro is not None and getattr(micro, "active", False):
            return "micro_cortex"
        return "rules"

    def _realizer_model(self) -> Any:
        vr = getattr(self.session, "voice_realizer", None)
        if vr is not None:
            return vr
        realizer = getattr(self.session, "_realizer", None)
        return getattr(realizer, "neural_realizer", None) if realizer is not None else None

    def realizer_active(self) -> bool:
        vr = self._realizer_model()
        return bool(vr is not None and getattr(vr, "active", False))

    @staticmethod
    def _precision_label(model: Any) -> str:
        """Concise ``INT8``/``FP32`` label for an active model, else ``""``."""
        if model is None or not getattr(model, "active", False):
            return ""
        if getattr(model, "int8_active", False):
            return "INT8"
        precision = str(getattr(model, "precision", "") or "")
        if precision.startswith("INT8"):
            return "INT8"
        if precision.startswith("FP32"):
            return "FP32"
        return ""

    def router_label(self) -> str:
        """Short header label, e.g. ``cortex_v2·INT8 | VR1·INT8``."""
        base = self.router_name()
        if base == "cortex_v2":
            model = getattr(self.session, "cortex_v2", None)
        elif base == "micro_cortex":
            model = getattr(self.session, "micro", None)
        else:
            model = None
        precision = self._precision_label(model)
        label = f"{base}\u00b7{precision}" if precision else base
        if self.realizer_active():
            vr_precision = self._precision_label(self._realizer_model())
            label += f" | VR1\u00b7{vr_precision}" if vr_precision else " | VR1"
        return label

    def voice_state(self) -> str:
        if self.voice_manager is None:
            return "COLD"
        return str(self.voice_manager.state)

    def current_rss_mib(self) -> float:
        try:
            return float(self._rss_fn())
        except Exception:
            return 0.0

    def tooltip_text(self) -> str:
        router = self.router_name()
        router_lbl = {
            "cortex_v2": "Cortex-v2",
            "micro_cortex": "Micro-Cortex",
            "rules": "Rules",
        }.get(router, "Rules")
        if self.realizer_active():
            router_lbl = f"{router_lbl} + VR1"
        text = format_tooltip(f"{router_lbl} active", self.voice_state())
        heartbeat = getattr(self.session, "heartbeat", None)
        if heartbeat is not None:
            try:
                pending = heartbeat.pending_cues()
            except Exception:  # noqa: BLE001 - a tooltip may never fail
                pending = []
            if pending:
                text = f"{text} | cue: {pending[0].topic}"
        return text

    def status_bar_text(self) -> str:
        c2 = getattr(self.session, "cortex_v2", None)
        micro = getattr(self.session, "micro", None)
        base_model = c2 if self.router_name() == "cortex_v2" else micro
        base_precision = self._precision_label(base_model)
        router_part = self.router_name()
        if base_precision:
            router_part = f"{router_part}\u00b7{base_precision}"
        vr_part = ""
        if self.realizer_active():
            vr_precision = self._precision_label(self._realizer_model())
            vr_label = "VoiceRealizer-v1"
            if vr_precision:
                vr_label = f"{vr_label}\u00b7{vr_precision}"
            vr_part = f" | Realizer: {vr_label}"
        cue_part = ""
        world_model = getattr(self.session, "world_model", None)
        if world_model is not None:
            try:
                cue = world_model.continuity_recall("", limit=1).hud_cue
            except Exception:  # noqa: BLE001 - HUD status must never fail
                cue = ""
            if cue:
                cue_part = f" | {cue}"
        return (
            f"ProjectX v32.1.1 | {self.active_context_label()} | "
            f"Router: {router_part}{vr_part}{cue_part} | Voice: {self.voice_state()} | "
            f"{self.current_rss_mib():.1f} MiB"
        )

    # -- Workspace Eyes switch (one shared instance) -----------------------
    def _ensure_eyes(self) -> Any:
        """Return the shared ``WorkspaceEyes``, creating/adopting it once.

        The same instance is mirrored onto ``session.eyes`` so the HUD pill,
        ``/eyes`` commands, and deictic session queries all see one switch.
        Default is OFF (opt-in); creation never enables it.
        """
        eyes = getattr(self, "eyes", None)
        if eyes is None:
            eyes = getattr(self.session, "eyes", None)
            if eyes is None:
                from xaip_bridge.workspace_eyes import WorkspaceEyes

                eyes = WorkspaceEyes()
            self.eyes = eyes
        try:
            self.session.eyes = eyes
        except Exception:
            pass
        return eyes

    def eyes_enabled(self) -> bool:
        """Current Eyes switch without creating the inspector (peek only)."""
        eyes = getattr(self, "eyes", None) or getattr(self.session, "eyes", None)
        return bool(eyes is not None and getattr(eyes, "enabled", False))

    def set_eyes_enabled(self, enabled: bool) -> bool:
        return bool(self._ensure_eyes().set_enabled(bool(enabled)))

    def toggle_eyes(self) -> bool:
        return bool(self._ensure_eyes().toggle())

    def startup_card_text(self) -> str:
        """Grounded first-run card shown instead of a blank transcript."""
        lines = [
            f"ProjectX v32.1.1 - {self.router_label()} | Voice: {self.voice_state()} "
            f"| {self.current_rss_mib():.1f} MiB",
            "Ready. Try /brief for a grounded check-in, /eyes to inspect this workspace,",
            "/teach to teach a skill, or press Ctrl+M to speak.",
            "Eyes and clipboard stay OFF until you enable them (local, secret-redacted).",
        ]
        active = self.active_context_label()
        if active and active != "(no external window)":
            lines.append(f"Active: {active}")
        heartbeat = getattr(self.session, "heartbeat", None)
        if heartbeat is not None:
            try:
                pending = heartbeat.pending_cues()
            except Exception:
                pending = []
            if pending:
                topic = getattr(pending[0], "topic", "") or str(pending[0])
                lines.append(f"Heartbeat cue waiting: {topic}")
        return "\n".join(lines)

    # -- queue submission ---------------------------------------------------
    def _enqueue(self, kind: str, payload: Any = None) -> bool:
        with self._lock:
            if self._closed:
                return False
            self._pending_jobs += 1
            self._busy = True
        self._emit_event(
            HudEvent(
                kind="busy",
                message="Working...",
                badge_text=self.badge_text,
                confirmation_armed=self.confirmation_armed,
                show_confirm_buttons=self.show_confirm_buttons,
                voice_state=self.voice_state(),
                router=self.router_name(),
                rss_mib=self.current_rss_mib(),
            )
        )
        self._task_queue.put((kind, payload))
        return True

    def submit(self, text: str) -> bool:
        """Enqueue a text turn on the background worker (never blocks caller)."""
        cleaned = (text or "").strip()
        if not cleaned or cleaned == INPUT_PLACEHOLDER:
            return False
        return self._enqueue("turn", cleaned)

    def trigger_brief(self) -> bool:
        """Enqueue a ``/brief`` turn on the background worker (one click)."""
        return self._enqueue("turn", "/brief")

    def trigger_voice_turn(self, seconds: float = 5.0) -> bool:
        """Enqueue one Push-to-Talk voice turn on the background worker."""
        return self._enqueue("voice_turn", float(seconds))

    def toggle_voice_models(self) -> bool:
        """Warm or unload voice models on the background worker."""
        return self._enqueue("toggle_voice", None)

    def run_diagnostics(self) -> bool:
        """Enqueue local Cortex/Voice diagnostics on the background worker."""
        return self._enqueue("diagnostics", None)

    def confirm_pending(self) -> bool:
        """Enqueue explicit confirmation for a pending R3 action."""
        return self._enqueue("turn", "confirm")

    def cancel_pending(self) -> bool:
        """Enqueue cancellation for a pending R3 action."""
        return self._enqueue("turn", "cancel")

    def drain_events(self) -> list[HudEvent]:
        """Drain pending UI events without blocking."""
        events: list[HudEvent] = []
        while True:
            try:
                events.append(self._event_queue.get_nowait())
            except queue.Empty:
                break
        return events

    def wait_idle(self, timeout: float = 2.0) -> bool:
        """Block up to ``timeout`` seconds until queued worker jobs finish."""
        deadline = time.monotonic() + max(0.0, float(timeout))
        with self._idle_cv:
            while self._pending_jobs > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._idle_cv.wait(timeout=remaining)
        return True

    # -- worker execution ---------------------------------------------------
    def _emit_event(self, event: HudEvent) -> None:
        with self._lock:
            if event.kind in {"turn", "diagnostics", "voice", "error"}:
                self._history.append(event)
                if event.user_text:
                    self._event_log.append(f"You: {redact_secrets(event.user_text)}")
                if event.message:
                    self._event_log.append(f"ProjectX: {redact_secrets(event.message)}")
        self._event_queue.put(event)

    def _worker_loop(self) -> None:
        while True:
            item = self._task_queue.get()
            if item is _STOP:
                self._task_queue.task_done()
                break
            kind, payload = item
            try:
                if kind == "turn":
                    self._execute_text_turn(str(payload))
                elif kind == "voice_turn":
                    self._execute_voice_turn(float(payload))
                elif kind == "toggle_voice":
                    self._execute_toggle_voice()
                elif kind == "diagnostics":
                    self._execute_diagnostics()
            except Exception as error:  # noqa: BLE001 - worker never dies
                self._apply_result_state(
                    message=f"Internal error: {error}",
                    user_text="",
                    status="error",
                    ring="R0",
                    intent="error",
                    confirmation_armed=False,
                    context=self.build_turn_context(),
                )
            finally:
                self._task_queue.task_done()
                with self._idle_cv:
                    self._pending_jobs = max(0, self._pending_jobs - 1)
                    if self._pending_jobs == 0:
                        self._busy = False
                        self._idle_cv.notify_all()

    def _apply_result_state(
        self,
        *,
        message: str,
        user_text: str,
        status: str,
        ring: str,
        intent: str,
        confirmation_armed: bool,
        context: dict[str, Any],
        latency_ms: float = 0.0,
    ) -> HudEvent:
        if status == HARD_REFUSED:
            confirmation_armed = False
        badge_text, show_confirm = evaluate_turn_badge(status, confirmation_armed)
        with self._lock:
            self._last_status = status
            self._badge_text = badge_text
            self._confirmation_armed = bool(confirmation_armed) and show_confirm
            self._show_confirm_buttons = show_confirm
            self._last_turn_context = dict(context)
        event = HudEvent(
            kind="turn",
            message=message,
            user_text=user_text,
            status=status,
            ring=ring,
            intent=intent,
            badge_text=badge_text,
            confirmation_armed=self._confirmation_armed,
            show_confirm_buttons=show_confirm,
            context=dict(context),
            latency_ms=latency_ms,
            voice_state=self.voice_state(),
            router=self.router_name(),
            rss_mib=self.current_rss_mib(),
        )
        self._emit_event(event)
        return event

    def _handle_slash_command(self, text: str, context: dict[str, Any]) -> bool:
        parts = text.strip().split(maxsplit=1)
        cmd = parts[0].casefold()
        if cmd == "/cortex":
            self._execute_diagnostics(user_text=text, context=context)
            return True
        if cmd == "/quant":
            from xaip_bridge.live_chat import _quant_line

            msg = "\n".join(
                [
                    _quant_line("Cortex-v2", getattr(self.session, "cortex_v2", None)),
                    _quant_line("VoiceRealizer-v1", self._realizer_model()),
                ]
            )
            self._apply_result_state(
                message=msg,
                user_text=text,
                status="ok",
                ring="R0",
                intent="quant",
                confirmation_armed=False,
                context=context,
            )
            return True
        if cmd == "/context":
            snap = self.foreground
            clip_state = "on" if self.allow_clipboard else "off"
            msg = (
                f"Active window: {snap.heading or '(none)'} | "
                f"Router: {self.router_name()} | Clipboard: {clip_state}"
            )
            self._apply_result_state(
                message=msg,
                user_text=text,
                status="ok",
                ring="R0",
                intent="context",
                confirmation_armed=False,
                context=context,
            )
            return True
        if cmd == "/voice":
            arg = parts[1].strip().casefold() if len(parts) > 1 else "status"
            if arg == "warm":
                outcome = (
                    self.voice_manager.warm()
                    if self.voice_manager is not None
                    else {"message": "Voice is unavailable."}
                )
                msg = str(outcome.get("message") or self.voice_state())
            elif arg == "unload":
                outcome = (
                    self.voice_manager.unload(reason="hud")
                    if self.voice_manager is not None
                    else {"message": "Voice is unavailable."}
                )
                msg = str(outcome.get("message") or self.voice_state())
            else:
                msg = (
                    self.voice_manager.format_status(refresh_memory=True)
                    if self.voice_manager is not None
                    else "voice: unavailable"
                )
            self._apply_result_state(
                message=msg,
                user_text=text,
                status="ok",
                ring="R0",
                intent="voice",
                confirmation_armed=False,
                context=context,
            )
            return True
        if cmd == "/brief":
            self._execute_brief(user_text=text, context=context)
            return True
        if cmd == "/eyes":
            from xaip_bridge.workspace_eyes import WorkspaceEyes

            eyes = self._ensure_eyes()
            arg = parts[1].strip().casefold() if len(parts) > 1 else ""
            if arg in {"on", "off"}:
                enabled = eyes.set_enabled(arg == "on")
                msg = f"Workspace eyes: {'on' if enabled else 'off'}."
            elif arg == "status":
                msg = f"Workspace eyes: {'on' if eyes.enabled else 'off'}."
            else:
                snapshot = eyes.inspect(
                    window_title=str(context.get("foreground_title") or ""),
                    process_name=str(context.get("foreground_app") or ""),
                    clipboard_text=str(context.get("clipboard") or ""),
                    registry=getattr(self.session, "registry", None),
                    force=True,
                    query="/eyes",
                )
                msg = WorkspaceEyes.format_snapshot(snapshot)
            self._apply_result_state(
                message=msg,
                user_text=text,
                status="ok",
                ring="R0",
                intent="eyes",
                confirmation_armed=False,
                context=context,
            )
            return True

        # Full slash-command parity: every remaining user-facing command runs
        # through the shared CLI dispatcher on this (background worker) thread,
        # so /teach, /skills, /sleep, /recall, /causes, ... behave identically
        # in the HUD and at the prompt without ever freezing the UI thread.
        from xaip_bridge.live_chat import _handle_command

        self._ensure_eyes()  # one shared switch for dispatcher /eyes paths
        captured = io.StringIO()
        try:
            with contextlib.redirect_stdout(captured):
                handled = _handle_command(
                    text,
                    self.session,
                    getattr(self.session, "client", None),
                    getattr(self.session, "cortex", None),
                    getattr(self.session, "habits", None),
                    self.desktop or getattr(self.session, "desktop", None),
                )
        except SystemExit:
            self._apply_result_state(
                message="Use Quit ProjectX in the tray menu to exit.",
                user_text=text,
                status="ok",
                ring="R0",
                intent="quit",
                confirmation_armed=False,
                context=context,
            )
            return True
        except Exception as error:  # noqa: BLE001 - a command may never kill the HUD
            self._apply_result_state(
                message=f"{cmd} failed: {error}",
                user_text=text,
                status="error",
                ring="R0",
                intent="error",
                confirmation_armed=False,
                context=context,
            )
            return True
        if not handled:
            return False
        message = captured.getvalue().strip()
        self._apply_result_state(
            message=message or "Done.",
            user_text=text,
            status="ok",
            ring="R0",
            intent=f"cmd_{cmd[1:]}",
            confirmation_armed=False,
            context=context,
        )
        return True

    def _execute_brief(self, *, user_text: str, context: dict[str, Any]) -> None:
        from xaip_bridge.live_chat import _brief_surface_text

        msg = _brief_surface_text(self.session)
        self._apply_result_state(
            message=msg or "brief: nothing needs your attention right now.",
            user_text=user_text,
            status="ok",
            ring="R0",
            intent="brief",
            confirmation_armed=False,
            context=context,
        )

    def _execute_text_turn(self, text: str) -> None:
        context = self.build_turn_context()
        if text.startswith("/") and self._handle_slash_command(text, context):
            return

        kind = context_kind(text)
        if kind == "window" and self.foreground.heading:
            snap = self.foreground
            if snap.process and snap.title:
                reply = f'You are in {snap.process} - the window is "{snap.title}".'
            else:
                reply = f"You are in {snap.process or snap.title}."
            self._apply_result_state(
                message=reply,
                user_text=text,
                status="ok",
                ring="R0",
                intent="context",
                confirmation_armed=False,
                context=context,
            )
            return

        if kind == "clipboard":
            if not self.allow_clipboard:
                self._apply_result_state(
                    message=(
                        "Clipboard access is disabled. Toggle Clipboard ON or pass "
                        "--allow-clipboard to share redacted clipboard text."
                    ),
                    user_text=text,
                    status="ok",
                    ring="R0",
                    intent="context",
                    confirmation_armed=False,
                    context=context,
                )
                return
            clip = context.get("clipboard")
            reply = (
                f'Your clipboard (redacted) starts with: "{clip[:180]}"'
                if clip
                else "I couldn't read anything text-shaped from the clipboard right now."
            )
            self._apply_result_state(
                message=reply,
                user_text=text,
                status="ok",
                ring="R0",
                intent="context",
                confirmation_armed=False,
                context=context,
            )
            return

        # Deictic Workspace Eyes queries ("what broke here?", "explain this
        # error") inspect this one turn without flipping the opt-in switch,
        # honouring the existing WorkspaceEyes single-turn contract.
        from xaip_bridge.workspace_eyes import WorkspaceEyes, is_eyes_query

        if is_eyes_query(text):
            eyes = self._ensure_eyes()
            snapshot = eyes.inspect(
                window_title=str(context.get("foreground_title") or ""),
                process_name=str(context.get("foreground_app") or ""),
                clipboard_text=str(context.get("clipboard") or ""),
                registry=getattr(self.session, "registry", None),
                force=False,
                query=text,
            )
            self._apply_result_state(
                message=WorkspaceEyes.format_snapshot(snapshot),
                user_text=text,
                status=HARD_REFUSED if getattr(snapshot, "blocked", False) else "ok",
                ring="R0",
                intent="eyes",
                confirmation_armed=False,
                context=context,
            )
            return

        from xaip_bridge.live_chat import is_brief_query

        if is_brief_query(text):
            self._execute_brief(user_text=text, context=context)
            return

        cortex = getattr(self.session, "cortex", None)
        if cortex is not None:
            cortex.context = dict(context)

        result: TurnResult = self.session.handle(text)
        status = str(getattr(result, "status", "ok") or "ok")
        armed = bool(getattr(result, "confirmation_armed", False))
        if status == HARD_REFUSED:
            armed = False
        self._apply_result_state(
            message=str(getattr(result, "reply", "")),
            user_text=text,
            status=status,
            ring=str(getattr(result, "ring", "R0")),
            intent=str(getattr(result, "intent", "chat")),
            confirmation_armed=armed,
            context=context,
            latency_ms=float(getattr(result, "latency_ms", 0.0)),
        )

    def _execute_voice_turn(self, seconds: float) -> None:
        context = self.build_turn_context()
        if self.voice_manager is None:
            self._apply_result_state(
                message="Voice lifecycle manager is unavailable in this session.",
                user_text="",
                status="unavailable",
                ring="R0",
                intent="voice",
                confirmation_armed=False,
                context=context,
            )
            return

        heard = self.voice_manager.transcribe(seconds=seconds)
        if heard.get("status") == "degraded_low_mem" or self.voice_manager.state == DEGRADED_LOW_MEM:
            self._apply_result_state(
                message=str(heard.get("message") or LOW_MEM_MESSAGE),
                user_text="",
                status="degraded_low_mem",
                ring="R0",
                intent="voice",
                confirmation_armed=False,
                context=context,
            )
            return

        spoken = str(heard.get("text") or "").strip()
        if heard.get("status") != "ok" or not spoken:
            reason = str(heard.get("reason") or "(I didn't hear anything)")
            self._apply_result_state(
                message=reason,
                user_text="",
                status=str(heard.get("status") or "unavailable"),
                ring="R0",
                intent="voice",
                confirmation_armed=False,
                context=context,
            )
            return

        self._execute_text_turn(spoken)

    def _execute_toggle_voice(self) -> None:
        context = self.build_turn_context()
        if self.voice_manager is None:
            self._emit_event(
                HudEvent(
                    kind="voice",
                    message="Voice lifecycle manager is unavailable.",
                    context=context,
                    voice_state="COLD",
                    router=self.router_name(),
                    rss_mib=self.current_rss_mib(),
                )
            )
            return
        if self.voice_manager.is_warm:
            outcome = self.voice_manager.unload(reason="tray")
        else:
            outcome = self.voice_manager.warm()
        self._emit_event(
            HudEvent(
                kind="voice",
                message=str(outcome.get("message") or self.voice_state()),
                status=str(outcome.get("status") or "ok"),
                context=context,
                voice_state=self.voice_state(),
                router=self.router_name(),
                rss_mib=self.current_rss_mib(),
            )
        )

    def _execute_diagnostics(
        self, *, user_text: str = "/cortex", context: dict[str, Any] | None = None
    ) -> None:
        ctx = context if context is not None else self.build_turn_context()
        lines = [
            f"Router: {self.router_name()} | RSS: {self.current_rss_mib():.1f} MiB",
            f"Context: {self.active_context_label()}",
        ]
        c2 = getattr(self.session, "cortex_v2", None)
        if c2 is not None:
            c2_active = bool(getattr(c2, "active", False))
            c2_sha = (getattr(c2, "meta", None) or {}).get("weights_sha256", "")
            c2_line = f"Cortex-v2: {'active' if c2_active else 'inactive'}"
            if c2_sha:
                c2_line += f" | sha256={c2_sha}"
            if getattr(c2, "error", ""):
                c2_line += f" ({c2.error})"
            lines.append(c2_line)
        vr = getattr(self.session, "voice_realizer", None)
        realizer = getattr(self.session, "_realizer", None)
        if vr is None and realizer is not None:
            vr = getattr(realizer, "neural_realizer", None)
        vr_active = bool(vr is not None and getattr(vr, "active", False))
        vr_sha = (getattr(vr, "meta", None) or {}).get("weights_sha256", "") if vr is not None else ""
        fallbacks = getattr(realizer, "neural_fallback_count", 0) if realizer is not None else 0
        vr_line = f"VoiceRealizer-v1: {'active' if vr_active else 'inactive'}"
        if vr_sha:
            vr_line += f" | sha256={vr_sha}"
        vr_line += f" | fallbacks={fallbacks}"
        if vr is not None and getattr(vr, "error", ""):
            vr_line += f" ({vr.error})"
        lines.append(vr_line)
        micro = getattr(self.session, "micro", None)
        if micro is not None:
            status_fn = getattr(micro, "status", None)
            st = (
                status_fn()
                if callable(status_fn)
                else {"active": getattr(micro, "active", False)}
            )
            lines.append(
                f"Micro-Cortex: {'active' if st.get('active') else 'inactive'}"
            )
        if self.voice_manager is not None:
            lines.append(self.voice_manager.format_status(refresh_memory=True))
        self._emit_event(
            HudEvent(
                kind="diagnostics",
                message="\n".join(lines),
                user_text=user_text,
                status="ok",
                ring="R0",
                intent="diagnostics",
                badge_text="OK",
                confirmation_armed=False,
                show_confirm_buttons=False,
                context=ctx,
                voice_state=self.voice_state(),
                router=self.router_name(),
                rss_mib=self.current_rss_mib(),
            )
        )


# -- Tkinter frameless dark HUD --------------------------------------------
class DarkScrollbar:
    """Slim dark canvas scrollbar replacing the bright-white native bar.

    Drop-in ``yscrollcommand``/``command`` partner for ``tk.Text.yview``:
    ``set(first, last)`` redraws a muted slate thumb on a near-black track
    (thumb hidden when everything fits), drags emit ``moveto``, trough
    clicks page, and mousewheel emits ``scroll`` units. Pure canvas, so it
    renders identically live and in headless tests.
    """

    def __init__(self, tk_module: Any, parent: Any, *, command: Callable | None = None) -> None:
        self._tk = tk_module
        self._command = command
        self._first = 0.0
        self._last = 1.0
        self._drag_offset: float | None = None
        self._thumb_top = 0.0
        self._thumb_bottom = 0.0
        self.canvas = tk_module.Canvas(
            parent,
            width=10,
            highlightthickness=0,
            bd=0,
            relief="flat",
            bg=HUD_PALETTE["scroll_track"],
        )
        self.canvas.bind("<Configure>", lambda _e: self._redraw())
        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_motion)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        self.canvas.bind("<Enter>", lambda _e: self._redraw(hover=True))
        self.canvas.bind("<Leave>", lambda _e: self._redraw())
        self.canvas.bind("<MouseWheel>", self.on_mousewheel)

    # -- geometry passthroughs ---------------------------------------------
    def pack(self, **kwargs: Any) -> None:
        self.canvas.pack(**kwargs)

    def pack_forget(self) -> None:
        self.canvas.pack_forget()

    def configure(self, **kwargs: Any) -> None:
        if "command" in kwargs:
            self._command = kwargs.pop("command")
        if kwargs:
            self.canvas.configure(**kwargs)

    def bind_mousewheel(self, widget: Any) -> None:
        widget.bind("<MouseWheel>", self.on_mousewheel)

    # -- tk.Scrollbar-compatible API ----------------------------------------
    def set(self, first: Any, last: Any) -> None:
        try:
            self._first = float(first)
            self._last = float(last)
        except (TypeError, ValueError):
            return
        self._redraw()

    def get(self) -> tuple[float, float]:
        return self._first, self._last

    def _redraw(self, *, hover: bool = False) -> None:
        try:
            height = int(self.canvas.winfo_height())
            width = int(self.canvas.winfo_width()) or 10
        except Exception:
            return
        self.canvas.delete("thumb")
        if height <= 4 or self._last - self._first >= 1.0:
            self._thumb_top = 0.0
            self._thumb_bottom = 0.0
            return
        top = max(0.0, min(1.0, self._first)) * height
        bottom = max(0.0, min(1.0, self._last)) * height
        if bottom - top < 18:
            bottom = min(float(height), top + 18)
        self._thumb_top, self._thumb_bottom = top, bottom
        fill = HUD_PALETTE["scroll_thumb_hover"] if hover else HUD_PALETTE["scroll_thumb"]
        inset = 1
        self.canvas.create_rectangle(
            inset, top, max(inset + 1, width - inset), bottom,
            fill=fill, outline="", tags="thumb",
        )

    # -- interaction ---------------------------------------------------------
    def _emit(self, *args: Any) -> None:
        if self._command is not None:
            self._command(*args)

    def _on_press(self, event: Any) -> None:
        y = float(event.y)
        if self._thumb_top <= y <= self._thumb_bottom and self._last - self._first < 1.0:
            self._drag_offset = y - self._thumb_top
        else:
            height = max(1.0, float(self.canvas.winfo_height() or 1))
            self._emit("scroll", -1 if y < self._thumb_top else 1, "pages")
            self._drag_offset = None
            _ = height

    def _on_motion(self, event: Any) -> None:
        if self._drag_offset is None:
            return
        height = float(self.canvas.winfo_height() or 0)
        if height <= 0:
            return
        frac = (float(event.y) - self._drag_offset) / height
        self._emit("moveto", max(0.0, min(1.0, frac)))

    def _on_release(self, _event: Any) -> None:
        self._drag_offset = None
        self._redraw()

    def on_mousewheel(self, event: Any) -> str:
        try:
            delta = int(event.delta)
        except (TypeError, ValueError, AttributeError):
            return "break"
        if delta == 0:
            return "break"
        steps = max(1, abs(delta) // 120)
        self._emit("scroll", -steps if delta > 0 else steps, "units")
        return "break"


class HudWindow:
    """Frameless dark Tkinter overlay bound to a ``HudController``."""

    def __init__(
        self,
        controller: HudController,
        *,
        start_hidden: bool = True,
        on_quit: Callable[[], Any] | None = None,
    ) -> None:
        import tkinter as tk

        self._tk = tk
        self.controller = controller
        self._on_quit = on_quit
        self._destroyed = False
        self._visible = False
        self._passive_cues = 0
        self._drag_origin: tuple[int, int] | None = None

        self.root = tk.Tk()
        if start_hidden:
            self.root.withdraw()
        self.root.title("ProjectX HUD")
        self.root.overrideredirect(True)
        self.root.configure(bg=HUD_PALETTE["border"], padx=1, pady=1)

        try:
            self.root.update_idletasks()
            hwnd = int(self.root.winfo_id())
            self.controller.add_own_hwnd(hwnd)
        except Exception:
            pass

        shell = tk.Frame(self.root, bg=HUD_PALETTE["bg"])
        shell.pack(fill="both", expand=True)

        # Status bar
        header = tk.Frame(shell, bg=HUD_PALETTE["surface"], padx=10, pady=6)
        header.pack(fill="x")
        header.bind("<ButtonPress-1>", self._start_drag)
        header.bind("<B1-Motion>", self._on_drag)

        self._title_label = tk.Label(
            header,
            text="ProjectX v32.1.1",
            fg=HUD_PALETTE["text"],
            bg=HUD_PALETTE["surface"],
            font=("Segoe UI", 10, "bold"),
        )
        self._title_label.pack(side="left")

        self._status_label = tk.Label(
            header,
            text="",
            fg=HUD_PALETTE["muted"],
            bg=HUD_PALETTE["surface"],
            font=("Segoe UI", 9),
        )
        self._status_label.pack(side="left", padx=(10, 8))

        self._badge_label = tk.Label(
            header,
            text="READY",
            fg=HUD_PALETTE["ok_fg"],
            bg=HUD_PALETTE["ok_bg"],
            font=("Segoe UI", 8, "bold"),
            padx=8,
            pady=2,
        )
        self._badge_label.pack(side="right")

        # Control strip
        controls = tk.Frame(shell, bg=HUD_PALETTE["surface_alt"], padx=10, pady=4)
        controls.pack(fill="x")

        self._context_label = tk.Label(
            controls,
            text="",
            fg=HUD_PALETTE["text"],
            bg=HUD_PALETTE["surface_alt"],
            font=("Segoe UI", 8),
            anchor="w",
        )
        self._context_label.pack(side="left", fill="x", expand=True)

        self._clipboard_btn = tk.Button(
            controls,
            text="",
            command=self._on_toggle_clipboard,
            bg=HUD_PALETTE["surface"],
            fg=HUD_PALETTE["muted"],
            relief="flat",
            font=("Segoe UI", 8),
            padx=8,
            pady=2,
        )
        self._clipboard_btn.pack(side="right", padx=(6, 0))

        self._voice_btn = tk.Button(
            controls,
            text="Voice (Ctrl+M)",
            command=self._on_voice_button,
            bg=HUD_PALETTE["surface"],
            fg=HUD_PALETTE["text"],
            relief="flat",
            font=("Segoe UI", 8),
            padx=8,
            pady=2,
        )
        self._voice_btn.pack(side="right", padx=(6, 0))

        self._hide_btn = tk.Button(
            controls,
            text="Hide (Esc)",
            command=self.hide,
            bg=HUD_PALETTE["surface"],
            fg=HUD_PALETTE["muted"],
            relief="flat",
            font=("Segoe UI", 8),
            padx=8,
            pady=2,
        )
        self._hide_btn.pack(side="right", padx=(6, 0))

        self._eyes_btn = tk.Button(
            controls,
            text="Eyes: OFF",
            command=self._on_toggle_eyes,
            bg=HUD_PALETTE["surface"],
            fg=HUD_PALETTE["muted"],
            relief="flat",
            font=("Segoe UI", 8),
            padx=8,
            pady=2,
        )
        self._eyes_btn.pack(side="right", padx=(6, 0))

        self._brief_btn = tk.Button(
            controls,
            text="Brief",
            command=self._on_brief_button,
            bg=HUD_PALETTE["surface"],
            fg=HUD_PALETTE["text"],
            relief="flat",
            font=("Segoe UI", 8),
            padx=8,
            pady=2,
        )
        self._brief_btn.pack(side="right", padx=(6, 0))

        # Scrollable grounded output
        output_frame = tk.Frame(shell, bg=HUD_PALETTE["bg"], padx=10, pady=8)
        output_frame.pack(fill="both", expand=True)

        self._output = tk.Text(
            output_frame,
            height=13,
            width=82,
            wrap="word",
            bg=HUD_PALETTE["bg"],
            fg=HUD_PALETTE["text"],
            insertbackground=HUD_PALETTE["text"],
            relief="flat",
            font=("Segoe UI", 10),
            state="disabled",
        )
        self._scrollbar = DarkScrollbar(tk, output_frame, command=self._output.yview)
        self._output.configure(yscrollcommand=self._scrollbar.set)
        self._scrollbar.pack(side="right", fill="y")
        self._scrollbar.bind_mousewheel(self._output)
        self._output.pack(side="left", fill="both", expand=True)

        # Restrained dark-theme transcript tags (user / reply / safety states).
        self._output.tag_configure("user", foreground=HUD_PALETTE["clarify_fg"])
        self._output.tag_configure("reply", foreground=HUD_PALETTE["text"])
        self._output.tag_configure(
            "pushback", foreground=HUD_PALETTE["confirm_fg"], font=("Segoe UI", 10, "bold")
        )
        self._output.tag_configure(
            "confirm", foreground=HUD_PALETTE["confirm_fg"], font=("Segoe UI", 10, "bold")
        )
        self._output.tag_configure(
            "blocked", foreground=HUD_PALETTE["blocked_fg"], font=("Segoe UI", 10, "bold")
        )
        self._output.tag_configure(
            "redacted", foreground=HUD_PALETTE["blocked_fg"], font=("Segoe UI", 10, "bold")
        )
        self._output.tag_configure("muted", foreground=HUD_PALETTE["muted"])
        self._output.tag_configure("startup", foreground=HUD_PALETTE["muted"])
        self._output.tag_configure("diagnostics", foreground=HUD_PALETTE["muted"])
        self._output.tag_configure("voice", foreground=HUD_PALETTE["clarify_fg"])

        # R3 Confirm / Cancel bar (hidden unless confirmation_required & armed)
        self._confirm_frame = tk.Frame(shell, bg=HUD_PALETTE["confirm_bg"], padx=10, pady=6)
        self._confirm_prompt = tk.Label(
            self._confirm_frame,
            text="Irreversible action armed. Confirm or cancel:",
            fg=HUD_PALETTE["confirm_fg"],
            bg=HUD_PALETTE["confirm_bg"],
            font=("Segoe UI", 9, "bold"),
        )
        self._confirm_prompt.pack(side="left")

        self._cancel_btn = tk.Button(
            self._confirm_frame,
            text="Cancel",
            command=self.controller.cancel_pending,
            bg=HUD_PALETTE["surface"],
            fg=HUD_PALETTE["text"],
            relief="flat",
            padx=10,
            pady=2,
        )
        self._cancel_btn.pack(side="right", padx=(6, 0))

        self._confirm_btn = tk.Button(
            self._confirm_frame,
            text="Confirm",
            command=self.controller.confirm_pending,
            bg=HUD_PALETTE["confirm_fg"],
            fg="#111111",
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            padx=10,
            pady=2,
        )
        self._confirm_btn.pack(side="right")

        # Single-line input bar
        input_frame = tk.Frame(shell, bg=HUD_PALETTE["surface"], padx=10, pady=8)
        input_frame.pack(fill="x", side="bottom")

        self._entry = tk.Entry(
            input_frame,
            bg=HUD_PALETTE["surface_alt"],
            fg=HUD_PALETTE["text"],
            insertbackground=HUD_PALETTE["text"],
            relief="flat",
            font=("Segoe UI", 10),
        )
        self._entry.pack(fill="x", ipady=5)
        self._entry.bind("<Return>", self._on_submit)
        self._entry.bind("<Escape>", lambda _e: self.hide())
        self._entry.bind("<Control-m>", self._on_voice_shortcut)
        self._entry.bind("<Control-M>", self._on_voice_shortcut)
        self._entry.bind("<FocusIn>", self._on_entry_focus_in)
        self._entry.bind("<FocusOut>", self._on_entry_focus_out)
        self._entry.bind("<KeyPress>", self._on_entry_keypress)
        self.root.bind("<Escape>", lambda _e: self.hide())
        self.root.bind("<Control-m>", self._on_voice_shortcut)
        self.root.bind("<Control-M>", self._on_voice_shortcut)

        self._placeholder_active = False
        self._placeholder_show()
        self._show_startup_card()

        self._position_window()
        self.refresh_chrome()
        if not start_hidden:
            self.show()

    @property
    def hwnd(self) -> int:
        if self._destroyed:
            return 0
        try:
            return int(self.root.winfo_id())
        except Exception:
            return 0

    @property
    def visible(self) -> bool:
        return self._visible and not self._destroyed

    @property
    def badge_text(self) -> str:
        return str(self._badge_label.cget("text"))

    @property
    def confirm_visible(self) -> bool:
        if self._destroyed:
            return False
        return bool(self._confirm_frame.winfo_manager())

    def _position_window(self) -> None:
        try:
            sw = self.root.winfo_screenwidth()
            sh = self.root.winfo_screenheight()
            w, h = 720, 420
            x = max(20, (sw - w) // 2)
            y = max(20, int(sh * 0.22))
            self.root.geometry(f"{w}x{h}+{x}+{y}")
        except Exception:
            pass

    def _start_drag(self, event) -> None:
        self._drag_origin = (event.x_root - self.root.winfo_x(), event.y_root - self.root.winfo_y())

    def _on_drag(self, event) -> None:
        if self._drag_origin is None:
            return
        dx, dy = self._drag_origin
        self.root.geometry(f"+{event.x_root - dx}+{event.y_root - dy}")

    # -- input placeholder (never submitted as user input) -------------------
    def _placeholder_show(self) -> None:
        self._entry.delete(0, "end")
        self._entry.insert(0, INPUT_PLACEHOLDER)
        self._entry.configure(fg=HUD_PALETTE["placeholder_fg"])
        self._placeholder_active = True

    def _placeholder_clear(self) -> None:
        if getattr(self, "_placeholder_active", False):
            self._entry.delete(0, "end")
            self._entry.configure(fg=HUD_PALETTE["text"])
            self._placeholder_active = False

    def _on_entry_focus_in(self, _event=None) -> None:
        self._placeholder_clear()

    def _on_entry_focus_out(self, _event=None) -> None:
        if not self._entry.get().strip():
            self._placeholder_show()

    def _on_entry_keypress(self, _event=None) -> None:
        if getattr(self, "_placeholder_active", False):
            self._placeholder_clear()

    def _show_startup_card(self) -> None:
        if self._destroyed:
            return
        if self._output.get("1.0", "end").strip():
            return
        self._output.configure(state="normal")
        self._output.insert("end", self.controller.startup_card_text() + "\n\n", "startup")
        self._output.configure(state="disabled")

    def _on_submit(self, _event=None):
        text = self._entry.get()
        if getattr(self, "_placeholder_active", False):
            # The placeholder is chrome, never input: strip it wherever it
            # sits (a programmatic insert can precede it) and submit nothing
            # when it is all that remains.
            text = text.replace(INPUT_PLACEHOLDER, "").strip()
            if not text:
                return "break"
        else:
            text = text.strip()
            if not text:
                return "break"
        self._entry.delete(0, "end")
        self.controller.submit(text)
        self._placeholder_show()
        return "break"

    def _on_brief_button(self) -> None:
        self.controller.trigger_brief()

    def _on_toggle_eyes(self) -> None:
        self.controller.toggle_eyes()
        self.refresh_chrome()

    def _on_voice_shortcut(self, _event=None):
        self.controller.trigger_voice_turn()
        return "break"

    def _on_voice_button(self) -> None:
        self.controller.trigger_voice_turn()

    def _on_toggle_clipboard(self) -> None:
        self.controller.toggle_clipboard()
        self.refresh_chrome()

    def _append_line(self, prefix: str, text: str, tag: str | None = None) -> None:
        if self._destroyed or not text:
            return
        line_tag = tag or ("user" if prefix == "You" else "reply")
        self._output.configure(state="normal")
        # Tk inserts at "end" *before* the implicit final newline, so the
        # new text begins at "end-1c", not at the "end" index itself.
        start = self._output.index("end-1c")
        if prefix:
            # Bulleted multi-line replies (/brief) start on their own line so
            # the first bullet aligns with the rest of the block.
            separator = "\n" if text.lstrip().startswith("- ") else " "
            self._output.insert("end", f"{prefix}:{separator}", line_tag)
            self._output.insert("end", f"{text}", line_tag)
        else:
            self._output.insert("end", f"{text}", line_tag)
        # SecretFirewall markers burn red wherever they appear in the pane.
        for marker in (REDACTED, "[REDACTED]", "[SecretFirewall"):
            pos = start
            while True:
                found = self._output.search(marker, pos, "end")
                if not found:
                    break
                end_idx = self._output.index(f"{found}+{len(marker)}c")
                self._output.tag_add("redacted", found, end_idx)
                pos = end_idx
        self._output.insert("end", "\n\n")
        self._output.see("end")
        self._output.configure(state="disabled")

    def apply_badge(self, status: str, confirmation_armed: bool) -> tuple[str, bool]:
        """Update status badge & Confirm/Cancel visibility strictly per R3 gate."""
        badge, show_confirm = evaluate_turn_badge(status, confirmation_armed)
        if status == HARD_REFUSED or not show_confirm:
            self._confirm_frame.pack_forget()
        else:
            self._confirm_frame.pack(fill="x", before=self._entry.master)

        # Safety states first: ERROR/BLOCKED are dark red, never green;
        # CONFIRM/PUSHBACK amber; THINKING/WARMING/CLARIFY muted blue;
        # only OK/READY earn the calm green.
        normalized_status = (status or "").strip().lower()
        upper_badge = badge.upper()
        if (
            badge == "Blocked"
            or upper_badge in {"BLOCKED", "ERROR", "REFUSED", "UNVERIFIED", "AIR_GAPPED", "HARD_REFUSED"}
            or normalized_status in {"error", "refused", "unverified", "air_gapped", HARD_REFUSED}
        ):
            bg, fg = HUD_PALETTE["blocked_bg"], HUD_PALETTE["blocked_fg"]
            if upper_badge == "ERROR" or normalized_status == "error":
                bg, fg = HUD_PALETTE["error_bg"], HUD_PALETTE["error_fg"]
        elif (
            upper_badge in {"CONFIRMATION_REQUIRED", "CONFIRM"}
            or normalized_status == CONFIRMATION_REQUIRED
            or normalized_status == "pushback"
        ):
            bg, fg = HUD_PALETTE["confirm_bg"], HUD_PALETTE["confirm_fg"]
        elif upper_badge in {"CLARIFY", "THINKING", "WARMING"} or normalized_status == "clarify":
            bg, fg = HUD_PALETTE["clarify_bg"], HUD_PALETTE["clarify_fg"]
        else:
            bg, fg = HUD_PALETTE["ok_bg"], HUD_PALETTE["ok_fg"]
        self._badge_label.configure(text=badge, bg=bg, fg=fg)
        return badge, show_confirm

    def show_passive_cue(self, count: int) -> None:
        """Passive heartbeat indicator: an amber dot beside the neutral badge."""
        if self._destroyed:
            return
        self._passive_cues = max(0, int(count))
        current = str(self._badge_label.cget("text"))
        if self._passive_cues and current in {"READY", "OK"}:
            self._badge_label.configure(
                text=f"\u25cf {current}",
                bg=HUD_PALETTE["clarify_bg"],
                fg=HUD_PALETTE["clarify_fg"],
            )
        elif not self._passive_cues and current.startswith("\u25cf "):
            self._badge_label.configure(
                text=current[2:],
                bg=HUD_PALETTE["ok_bg"],
                fg=HUD_PALETTE["ok_fg"],
            )

    def refresh_chrome(self) -> None:
        if self._destroyed:
            return
        self._status_label.configure(
            text=(
                f"Router: {self.controller.router_label()} | "
                f"Voice: {self.controller.voice_state()} | "
                f"{self.controller.current_rss_mib():.1f} MiB"
            )
        )
        self._context_label.configure(
            text=f"Active: {self.controller.active_context_label()}"
        )
        clip_on = self.controller.allow_clipboard
        self._clipboard_btn.configure(
            text="Clipboard: ON" if clip_on else "Clipboard: OFF",
            fg=HUD_PALETTE["ok_fg"] if clip_on else HUD_PALETTE["muted"],
        )
        eyes_on = self.controller.eyes_enabled()
        self._eyes_btn.configure(
            text="Eyes: ON" if eyes_on else "Eyes: OFF",
            bg=HUD_PALETTE["eyes_on_bg"] if eyes_on else HUD_PALETTE["surface"],
            fg=HUD_PALETTE["eyes_on_fg"] if eyes_on else HUD_PALETTE["muted"],
        )

    def _apply_event(self, event: HudEvent) -> None:
        if self._destroyed:
            return
        if event.kind == "busy":
            self._badge_label.configure(
                text="THINKING...",
                bg=HUD_PALETTE["clarify_bg"],
                fg=HUD_PALETTE["clarify_fg"],
            )
            return
        if event.kind == "turn":
            if event.user_text:
                self._append_line("You", redact_secrets(event.user_text), "user")
            if event.message:
                if event.status == HARD_REFUSED or "HARD_REFUSED" in event.message:
                    reply_tag = "blocked"
                elif event.status == CONFIRMATION_REQUIRED:
                    reply_tag = "confirm"
                elif event.status == "pushback":
                    reply_tag = "pushback"
                else:
                    reply_tag = "reply"
                self._append_line("ProjectX", redact_secrets(event.message), reply_tag)
            self.apply_badge(event.status, event.confirmation_armed)
        elif event.kind == "diagnostics":
            self._append_line("Diagnostics", event.message, "diagnostics")
            self.apply_badge("ok", False)
        elif event.kind == "voice":
            self._append_line("Voice", event.message, "voice")
        elif event.kind == "clipboard":
            self._append_line("Clipboard", event.message, "muted")
        self.refresh_chrome()

    def show(self, snapshot: ForegroundSnapshot | None = None) -> None:
        """Preserve pre-HUD focus snapshot, then display and focus the HUD."""
        if self._destroyed:
            return
        if snapshot is None:
            # Initial/foreground launches never pass a tray snapshot: capture
            # the real external window *before* we steal focus, walking
            # Z-order past our own HWND and the taskbar when needed.
            try:
                ignore = {self.hwnd} | self.controller.own_hwnds
                hwnd, title, process, window_class = win32_context.external_foreground(
                    ignore, exclude_titles={"ProjectX HUD", "ProjectX Tray"}
                )
                if hwnd:
                    snapshot = ForegroundSnapshot(
                        hwnd=hwnd, title=title, process=process, window_class=window_class
                    )
            except Exception:
                snapshot = None
        self.controller.on_hud_opened(snapshot)
        self.refresh_chrome()
        self.root.deiconify()
        self.root.attributes("-topmost", True)
        self.root.lift()
        self.root.focus_force()
        self._entry.focus_set()
        self._visible = True

    def hide(self) -> None:
        """Hide the HUD without stopping the tray or background daemons."""
        if self._destroyed:
            return
        self.root.withdraw()
        self._visible = False

    def poll_voice_idle(self) -> bool:
        """Poll the voice lifecycle for idle unload; refresh chrome on unload.

        Returns True exactly when this poll unloaded warm voice models, so
        the header drops `Voice: WARM` back to `Voice: COLD` immediately.
        """
        if self._destroyed:
            return False
        manager = getattr(self.controller, "voice_manager", None)
        if manager is None:
            return False
        maybe_unload = getattr(manager, "maybe_unload_idle", None)
        if not callable(maybe_unload):
            return False
        try:
            unloaded = bool(maybe_unload())
        except Exception:  # noqa: BLE001 - polling must never break the HUD loop
            return False
        if unloaded:
            self.refresh_chrome()
        return unloaded

    def pump_once(self) -> None:
        if self._destroyed:
            return
        for event in self.controller.drain_events():
            self._apply_event(event)
        self.refresh_chrome()
        try:
            self.root.update()
        except self._tk.TclError:
            self._destroyed = True

    def destroy(self) -> None:
        if self._destroyed:
            return
        self._destroyed = True
        self._visible = False
        try:
            self.root.destroy()
        except Exception:
            pass


# -- CLI runtime wiring & entrypoint ----------------------------------------
def _load_optional_voice_realizer(mind_dir: str | Path | None = None):
    try:
        from xaip_bridge.native_memory import DEFAULT_DIR
        from xaip_bridge.voice_realizer_runtime import VoiceRealizer
    except ImportError:
        return None
    target_dir = Path(mind_dir) if mind_dir is not None else DEFAULT_DIR
    try:
        return VoiceRealizer(target_dir / "voice_realizer", require_promoted=True)
    except Exception:
        return None


def _build_session(
    args: argparse.Namespace, client: XAIPClient, voice_manager: VoiceLifecycleManager
):
    from xaip_bridge.blast_gate import BlastGate
    from xaip_bridge.cognitive_heartbeat import CognitiveHeartbeat
    from xaip_bridge.cortex_v2_runtime import CortexV2
    from xaip_bridge.habit_compiler import HabitCompiler
    from xaip_bridge.live_chat import MODE_TIERS, BridgeSession
    from xaip_bridge.local_retriever import LocalRetriever
    from xaip_bridge.micro_cortex import MicroCortex
    from xaip_bridge.native_memory import NativeMemory
    from xaip_bridge.native_mind import NativeMind
    from xaip_bridge.p1_memory_union import P1MemoryUnion
    from xaip_bridge.sfg_realizer import SFGRealizer
    from xaip_bridge.skill_compiler import SkillCompiler
    from xaip_bridge.sleep_consolidator import SleepConsolidator
    from xaip_bridge.stance_engine import StanceEngine
    from xaip_bridge.symbolic_masker import SymbolicMasker
    from xaip_bridge.wake_buffer import WakeBuffer
    from xaip_bridge.wake_sleep import WakeSleep
    from xaip_bridge.world_model import WorldModel
    from xaip_bridge.workspace_registry import WorkspaceRegistry, parse_watch_spec

    root = Path(args.root or Path.cwd()).resolve()
    masker = SymbolicMasker(root, tier=MODE_TIERS[args.mode])
    desktop = DesktopContext(root)
    habits = HabitCompiler()
    memory = NativeMemory(args.mind_dir)
    registry = WorkspaceRegistry(memory.mind_dir, active_root=root)

    for spec in args.watch or []:
        try:
            dev_hands = spec.casefold().endswith(":dev")
            name, path, read_only = parse_watch_spec(
                spec[:-4] + ":rw" if dev_hands else spec
            )
            workspace = registry.add(name, path, read_only=read_only, dev_hands=dev_hands)
        except (ValueError, OSError) as error:
            print(f"watch: skipping {spec!r} ({error})")
            continue
        if not read_only and workspace.read_only:
            print(
                f"watch: {workspace.name} is read-only; only the active --root "
                "may be writable"
            )

    retriever = LocalRetriever(memory, root)
    retriever.refresh()
    wake = WakeSleep(memory, registry=registry, root=root, retriever=retriever)
    micro = MicroCortex(memory.mind_dir / "micro_cortex.npz")
    gate = BlastGate(root, registry=registry)
    world_model = WorldModel(memory.mind_dir)
    # Parity with the CLI session: without P1/stance/sleep the HUD silently
    # loses Honest Pushback, /recall, and certified sleep (v32.1.1 Bug 3).
    p1 = P1MemoryUnion(client=client, memory=memory, world_model=world_model)
    try:
        p1.refresh()
    except Exception:  # noqa: BLE001 - recall index is optional at boot
        pass
    stance = StanceEngine(
        world_model=world_model,
        memory=memory,
        registry=registry,
        memory_union=p1,
        blast_gate=gate,
    )
    wake_buffer = WakeBuffer(memory.mind_dir)
    sleep = SleepConsolidator(
        memory.mind_dir, world_model=world_model, buffer=wake_buffer, memory=memory, p1=p1
    )
    heartbeat = CognitiveHeartbeat(
        mind_dir=memory.mind_dir,
        world_model=world_model,
        registry=registry,
        wake_buffer=wake_buffer,
    )
    skills = SkillCompiler(memory.mind_dir, gate=gate, root=root)

    voice_realizer = _load_optional_voice_realizer(memory.mind_dir)
    active_voice_realizer = (
        voice_realizer
        if voice_realizer is not None and getattr(voice_realizer, "active", False)
        else None
    )
    session_kwargs: dict[str, Any] = {
        "voice": voice_manager,
        "speak": bool(args.speak),
        "desktop": desktop,
        "masker": masker,
        "cortex": None,
        "habits": habits,
        "memory": memory,
        "registry": registry,
        "wake": wake,
        "micro": micro,
        "gate": gate,
    }
    init_params = inspect.signature(BridgeSession.__init__).parameters
    if active_voice_realizer is not None and "voice_realizer" in init_params:
        session_kwargs["voice_realizer"] = active_voice_realizer
    for name, value in (
        ("world_model", world_model),
        ("p1", p1),
        ("stance", stance),
        ("wake_buffer", wake_buffer),
        ("sleep", sleep),
        ("heartbeat", heartbeat),
        ("skills", skills),
    ):
        if name in init_params:
            session_kwargs[name] = value

    session = BridgeSession(client, root, **session_kwargs)

    session.cortex_v2 = CortexV2(memory.mind_dir / "cortex_v2", require_promoted=True)
    session.voice_realizer = voice_realizer
    session._realizer = SFGRealizer(neural_realizer=active_voice_realizer)
    session.mind = NativeMind(
        memory,
        retriever,
        root,
        gate=session.gate,
        dispatch=session._dispatch,
        desktop=desktop,
        router=session.router,
        registry=registry,
        wake=wake,
        micro=micro,
    )
    return session, desktop, voice_realizer


def build_arg_parser() -> argparse.ArgumentParser:
    from xaip_bridge.launcher import DEFAULT_BRAIN
    from xaip_bridge.live_chat import DEFAULT_MODE

    parser = argparse.ArgumentParser(
        description="ProjectX v32.1.1 Tray & Frameless HUD Companion"
    )
    parser.add_argument("--root", default=None, help="authorized workspace root")
    parser.add_argument("--url", default="http://127.0.0.1:8765", help="Ring 0 Command Deck")
    parser.add_argument("--mind-dir", default=None, help="native memory directory")
    parser.add_argument("--brain-dir", default=str(DEFAULT_BRAIN), help="Ring 0 brain directory")
    parser.add_argument(
        "--watch",
        action="append",
        default=None,
        metavar="NAME=PATH[:ro|:rw|:dev]",
        help="watch a project (:ro default, :dev enables dev hands)",
    )
    parser.add_argument(
        "--mode",
        default=DEFAULT_MODE,
        choices=["native", "masked", "snippet", "offline"],
        help="privacy tier for the local mind",
    )
    parser.add_argument("--hotkey", default=DEFAULT_HOTKEY, help="global HUD hotkey")
    parser.add_argument("--voice", action="store_true", help="enable voice readiness")
    parser.add_argument("--speak", action="store_true", help="speak replies with Piper")
    parser.add_argument(
        "--voice-idle-seconds",
        type=float,
        default=None,
        help="idle timeout in seconds before unloading voice models",
    )
    parser.add_argument(
        "--allow-clipboard",
        action="store_true",
        help="opt-in to secret-redacted clipboard context",
    )
    parser.add_argument("--no-spawn", action="store_true", help="attach only, never spawn Ring 0")
    parser.add_argument(
        "--smoke-exit-after",
        type=float,
        default=None,
        help="run withdrawn smoke loop for N seconds, print telemetry, and tear down",
    )
    parser.add_argument(
        "--foreground",
        action="store_true",
        help="show the HUD window immediately at startup",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    from xaip_bridge.launcher import Launcher, LauncherError, kernel_reachable
    from xaip_bridge.voice_io import VoiceIO
    from xaip_bridge.workspace_policy import overlaps_kernel
    from xaip_bridge.xaip_client import XAIPClient, XAIPError

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

    args = build_arg_parser().parse_args(argv)
    root = Path(args.root or Path.cwd()).resolve()
    if not root.is_dir():
        print(f"Workspace root does not exist: {root}")
        return 2
    if args.mind_dir and overlaps_kernel(args.mind_dir):
        print("Mind storage must be outside ProjectX.")
        return 2

    launcher = Launcher(args.url, args.brain_dir, probe=kernel_reachable)
    voice_manager = VoiceLifecycleManager(
        VoiceIO(), idle_timeout_s=args.voice_idle_seconds
    )
    client = XAIPClient(args.url)
    controller: HudController | None = None
    hud: HudWindow | None = None
    tray: Win32Tray | None = None
    smoke_telemetry: dict[str, Any] | None = None
    stop_flag = False
    previous_sigint = None
    installed_sigint = False

    try:
        launcher.ensure(allow_spawn=not args.no_spawn)
        client.bootstrap()
        session, desktop, voice_realizer = _build_session(args, client, voice_manager)
        controller = HudController(
            session,
            voice_manager=voice_manager,
            desktop=desktop,
            allow_clipboard=bool(args.allow_clipboard),
        )
        smoke_mode = args.smoke_exit_after is not None
        hud = HudWindow(
            controller,
            start_hidden=smoke_mode or (not args.foreground),
        )

        def _open_hud(snapshot: ForegroundSnapshot) -> None:
            hud.show(snapshot)

        def _quit_app() -> None:
            nonlocal stop_flag
            stop_flag = True

        def _diagnostics() -> None:
            if not smoke_mode:
                hud.show(tray.capture_foreground() if tray else None)
            controller.run_diagnostics()

        tray = Win32Tray(
            hotkey=args.hotkey,
            tooltip=controller.tooltip_text(),
            is_voice_warm=lambda: voice_manager.is_warm,
            on_open_hud=_open_hud,
            on_voice_turn=controller.trigger_voice_turn,
            on_toggle_voice=controller.toggle_voice_models,
            on_diagnostics=_diagnostics,
            on_quit=_quit_app,
            ignore_hwnds=controller.own_hwnds,
        )
        tray.start()
        last_tooltip = controller.tooltip_text()
        next_heartbeat = time.monotonic() + 1.0
        next_voice_poll = time.monotonic() + 1.0

        if threading.current_thread() is threading.main_thread():
            def _on_sigint(signum, frame):
                nonlocal stop_flag
                stop_flag = True
                raise KeyboardInterrupt

            previous_sigint = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGINT, _on_sigint)
            installed_sigint = True

        deadline = (
            time.monotonic() + max(0.0, float(args.smoke_exit_after))
            if smoke_mode
            else None
        )
        while not stop_flag:
            if not tray.pump_once():
                break
            hud.pump_once()
            if session.heartbeat is not None and time.monotonic() >= next_heartbeat:
                session.heartbeat.tick()
                hud.show_passive_cue(len(session.heartbeat.pending_cues()))
                next_heartbeat = time.monotonic() + max(5.0, session.heartbeat.tick_interval)
            if time.monotonic() >= next_voice_poll:
                # Automatic idle unload: poll the lifecycle (cheap, ~free when
                # cold) so WARM drops to COLD and RAM is reclaimed on time
                # even if the manager's own watcher thread is not running.
                hud.poll_voice_idle()
                next_voice_poll = time.monotonic() + VOICE_IDLE_POLL_S
            tip = controller.tooltip_text()
            if tip != last_tooltip:
                tray.update_tooltip(tip)
                last_tooltip = tip
            if deadline is not None and time.monotonic() >= deadline:
                break
            time.sleep(0.015)

        if smoke_mode:
            smoke_telemetry = {
                "ambient_rss_mib": rss_mib(),
                "hotkey": tray.hotkey_label or "unavailable",
                "cortex_v2": bool(session.cortex_v2 and session.cortex_v2.active),
                "voice_realizer": bool(
                    voice_realizer is not None and getattr(voice_realizer, "active", False)
                ),
                "voice_state": voice_manager.state,
                "tray_registered": bool(tray.tray_registered),
                "tray_cleaned": False,
                "heartbeat_pending": (
                    len(session.heartbeat.pending_cues())
                    if session.heartbeat is not None
                    else 0
                ),
            }
        return 0
    except (LauncherError, XAIPError, OSError) as error:
        print(f"hud_app: {error}")
        return 3
    except KeyboardInterrupt:
        return 0
    finally:
        if installed_sigint:
            signal.signal(signal.SIGINT, previous_sigint)
        if tray is not None:
            tray.close()
            if smoke_telemetry is not None:
                smoke_telemetry["tray_cleaned"] = bool(tray.tray_cleaned)
        if hud is not None:
            hud.destroy()
        if controller is not None:
            controller.close()
        voice_manager.close()
        client.close()
        launcher.stop()
        if smoke_telemetry is not None:
            print(json.dumps(smoke_telemetry))


if __name__ == "__main__":
    raise SystemExit(main())
