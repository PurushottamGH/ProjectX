"""Fast headless tests for Win32 tray host, focus capture, redaction, and dark HUD."""

from __future__ import annotations

import ctypes
import signal
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from xaip_bridge.blast_gate import CONFIRMATION_REQUIRED, HARD_REFUSED
from xaip_bridge.hud_app import (
    HUD_PALETTE,
    INPUT_PLACEHOLDER,
    HudController,
    HudEvent,
    HudWindow,
    _build_session,
    build_arg_parser,
    evaluate_turn_badge,
    redact_secrets,
)
from xaip_bridge.win32_context import walk_z_order
from xaip_bridge.live_chat import TurnResult
from xaip_bridge.voice_lifecycle import DEGRADED_LOW_MEM, LOW_MEM_MESSAGE, VoiceLifecycleManager
from xaip_bridge.win32_tray import (
    MENU_DIAGNOSTICS,
    MENU_OPEN_HUD,
    MENU_QUIT,
    MENU_TOGGLE_VOICE,
    MENU_VOICE_TURN,
    MOD_ALT,
    MOD_CONTROL,
    MOD_SHIFT,
    NIM_ADD,
    NIM_DELETE,
    NIM_MODIFY,
    NOTIFYICONDATAW,
    WM_CLOSE,
    WM_HOTKEY,
    WM_NULL,
    WM_RBUTTONUP,
    WM_TRAY_CALLBACK,
    WNDCLASSEXW,
    ForegroundSnapshot,
    Win32Tray,
    format_tooltip,
    parse_hotkey,
)


class FakeWin32API:
    """Headless Win32 API double recording all tray, menu, and hotkey calls."""

    def __init__(
        self,
        *,
        fail_hotkeys: set[tuple[int, int]] | None = None,
        menu_choice: int = 0,
        initial_fg_hwnd: int = 0x1111,
    ) -> None:
        self.fail_hotkeys = set(fail_hotkeys or set())
        self.menu_choice = menu_choice
        self.fg_hwnd = initial_fg_hwnd
        self.next_hwnd = 0x5000
        self.next_menu = 0x9000

        self.calls: list[tuple] = []
        self.notify_calls: list[tuple[int, int, str, int]] = []
        self.register_hotkey_calls: list[tuple[int, int, int, int]] = []
        self.unregister_hotkey_calls: list[tuple[int, int]] = []
        self.menu_items: list[tuple[int, int, str | None]] = []
        self.destroyed_windows: list[int] = []
        self.active_hotkeys: set[tuple[int, int]] = set()
        self.icon_present = False

    def get_module_handle(self) -> int:
        return 0x100000

    def load_default_icon(self) -> int:
        return 0x2000

    def register_class(self, wc: WNDCLASSEXW) -> int:
        self.calls.append(("register_class", wc.lpszClassName, ctypes.sizeof(wc)))
        return 0x42

    def unregister_class(self, class_name: str, hinstance: int) -> bool:
        self.calls.append(("unregister_class", class_name))
        return True

    def create_window(self, class_name: str, title: str, hinstance: int) -> int:
        self.next_hwnd += 1
        self.calls.append(("create_window", class_name, title, self.next_hwnd))
        return self.next_hwnd

    def destroy_window(self, hwnd: int) -> bool:
        self.destroyed_windows.append(hwnd)
        self.calls.append(("destroy_window", hwnd))
        return True

    def def_window_proc(self, hwnd: int, msg: int, wparam: int, lparam: int) -> int:
        return 0

    def shell_notify_icon(self, message: int, data: NOTIFYICONDATAW) -> bool:
        self.notify_calls.append(
            (message, ctypes.sizeof(data), data.szTip, int(data.cbSize))
        )
        self.calls.append(("shell_notify_icon", message, data.szTip))
        if message == NIM_ADD:
            self.icon_present = True
        elif message == NIM_DELETE:
            self.icon_present = False
        return True

    def create_popup_menu(self) -> int:
        self.next_menu += 1
        self.menu_items.clear()
        self.calls.append(("create_popup_menu", self.next_menu))
        return self.next_menu

    def append_menu(
        self, hmenu: int, flags: int, item_id: int, text: str | None
    ) -> bool:
        self.menu_items.append((flags, item_id, text))
        self.calls.append(("append_menu", item_id, text))
        return True

    def destroy_menu(self, hmenu: int) -> bool:
        self.calls.append(("destroy_menu", hmenu))
        return True

    def get_cursor_pos(self) -> tuple[int, int]:
        return (400, 700)

    def set_foreground_window(self, hwnd: int) -> bool:
        self.calls.append(("set_foreground_window", hwnd))
        return True

    def get_foreground_window(self) -> int:
        return self.fg_hwnd

    def track_popup_menu(
        self, hmenu: int, flags: int, x: int, y: int, hwnd: int
    ) -> int:
        self.calls.append(("track_popup_menu", hwnd))
        return self.menu_choice

    def post_message(self, hwnd: int, msg: int, wparam: int, lparam: int) -> bool:
        self.calls.append(("post_message", hwnd, msg))
        return True

    def register_hotkey(
        self, hwnd: int, hotkey_id: int, modifiers: int, vk: int
    ) -> bool:
        self.register_hotkey_calls.append((hwnd, hotkey_id, modifiers, vk))
        if (modifiers, vk) in self.fail_hotkeys:
            return False
        self.active_hotkeys.add((hwnd, hotkey_id))
        return True

    def unregister_hotkey(self, hwnd: int, hotkey_id: int) -> bool:
        self.unregister_hotkey_calls.append((hwnd, hotkey_id))
        self.active_hotkeys.discard((hwnd, hotkey_id))
        return True

    def peek_message(self, msg_ptr, hwnd, min_filter, max_filter, remove_flag) -> bool:
        return False

    def translate_message(self, msg_ptr) -> bool:
        return True

    def dispatch_message(self, msg_ptr) -> int:
        return 0

    def register_window_message(self, name: str) -> int:
        return 0xC001


class FakeSession:
    """Fast deterministic session double supporting slow turns and R3 states."""

    def __init__(self, handler=None) -> None:
        self.cortex_v2 = SimpleNamespace(active=True)
        self.micro = SimpleNamespace(active=False)
        self.cortex = SimpleNamespace(context={})
        self.desktop = object()
        self._handler = handler
        self.calls: list[str] = []

    def handle(self, text: str) -> TurnResult:
        self.calls.append(text)
        if self._handler is not None:
            return self._handler(text)
        return TurnResult(
            reply=f"Handled: {text}",
            ring="R0",
            intent="chat",
            latency_ms=1.0,
            rss_mib=42.0,
            executed=True,
            status="ok",
        )


def test_tray_struct_layout_lifecycle_and_exception_sigint_teardown():
    expected_nid_size = 976 if ctypes.sizeof(ctypes.c_void_p) == 8 else 956
    assert ctypes.sizeof(NOTIFYICONDATAW) == expected_nid_size
    assert ctypes.sizeof(WNDCLASSEXW) == (80 if ctypes.sizeof(ctypes.c_void_p) == 8 else 48)
    assert NOTIFYICONDATAW.szTip.offset == (40 if ctypes.sizeof(ctypes.c_void_p) == 8 else 24)

    api = FakeWin32API(menu_choice=MENU_OPEN_HUD)
    warm = [False]
    tray = Win32Tray(
        api=api,
        is_voice_warm=lambda: warm[0],
        foreground_fn=lambda: ("notes.txt", "notepad.exe"),
    )
    tray.start()
    assert tray.tray_registered is True
    assert api.icon_present is True

    long_tip = format_tooltip("Cortex-v2 active", "warm") + ("x" * 200)
    assert tray.update_tooltip(long_tip) is True
    assert len(tray.tooltip) == 127

    warm[0] = True
    tray.handle_message(tray.hwnd, WM_TRAY_CALLBACK, 1, WM_RBUTTONUP)
    labels = [label for _, item_id, label in api.menu_items if item_id != 0]
    assert labels == [
        "Open HUD (Ctrl+Alt+Space)",
        "Voice Turn (Push-to-Talk)",
        "Unload Voice Models",
        "Diagnostics (/cortex)",
        "Quit ProjectX",
    ]
    idx_fg = next(i for i, c in enumerate(api.calls) if c[0] == "set_foreground_window")
    idx_tpm = next(i for i, c in enumerate(api.calls) if c[0] == "track_popup_menu")
    idx_null = next(
        i for i, c in enumerate(api.calls) if c[:3] == ("post_message", tray.hwnd, WM_NULL)
    )
    assert idx_fg < idx_tpm < idx_null

    tray.close()
    assert [c[0] for c in api.notify_calls] == [NIM_ADD, NIM_MODIFY, NIM_DELETE]
    assert all(size == expected_nid_size and cb == expected_nid_size for _, size, _, cb in api.notify_calls)
    assert tray.tray_registered is False
    assert tray.tray_cleaned is True
    assert api.icon_present is False
    assert not api.active_hotkeys
    assert api.destroyed_windows

    # Teardown on simulated exception inside context manager
    api_exc = FakeWin32API()
    with pytest.raises(RuntimeError, match="boom"):
        with Win32Tray(api=api_exc) as exc_tray:
            assert api_exc.icon_present is True
            raise RuntimeError("boom")
    assert api_exc.icon_present is False
    assert not api_exc.active_hotkeys
    assert exc_tray.tray_cleaned is True
    assert [c[0] for c in api_exc.notify_calls] == [NIM_ADD, NIM_DELETE]

    # Teardown on simulated SIGINT during message pump
    api_sig = FakeWin32API()
    sig_tray = Win32Tray(api=api_sig)

    def _raise_sigint():
        signal.raise_signal(signal.SIGINT)

    sig_tray.run(on_tick=_raise_sigint, poll_sleep_s=0.001)
    assert api_sig.icon_present is False
    assert not api_sig.active_hotkeys
    assert sig_tray.tray_cleaned is True
    assert [c[0] for c in api_sig.notify_calls] == [NIM_ADD, NIM_DELETE]


def test_hotkey_primary_fallback_both_busy_and_unregister():
    spec_primary = parse_hotkey("Ctrl+Alt+Space")
    assert (spec_primary.modifiers, spec_primary.vk) == (MOD_CONTROL | MOD_ALT, 0x20)
    spec_fallback = parse_hotkey("Ctrl+Alt+Shift+P")
    assert (spec_fallback.modifiers, spec_fallback.vk) == (
        MOD_CONTROL | MOD_ALT | MOD_SHIFT,
        ord("P"),
    )

    # Primary busy -> falls back to Ctrl+Alt+Shift+P
    api_fb = FakeWin32API(fail_hotkeys={(MOD_CONTROL | MOD_ALT, 0x20)})
    tray_fb = Win32Tray(api=api_fb)
    tray_fb.start()
    assert tray_fb.hotkey_registered is True
    assert tray_fb.hotkey_label == "Ctrl+Alt+Shift+P"
    assert [c[2:] for c in api_fb.register_hotkey_calls] == [
        (MOD_CONTROL | MOD_ALT, 0x20),
        (MOD_CONTROL | MOD_ALT | MOD_SHIFT, ord("P")),
    ]
    assert tray_fb.build_menu_items()[0][1] == "Open HUD (Ctrl+Alt+Shift+P)"
    hwnd_fb = tray_fb.hwnd
    tray_fb.close()
    assert api_fb.unregister_hotkey_calls == [(hwnd_fb, 1)]
    assert not api_fb.active_hotkeys

    # Both primary and fallback claimed -> degrades gracefully without crashing
    api_both = FakeWin32API(
        fail_hotkeys={
            (MOD_CONTROL | MOD_ALT, 0x20),
            (MOD_CONTROL | MOD_ALT | MOD_SHIFT, ord("P")),
        }
    )
    tray_both = Win32Tray(api=api_both)
    tray_both.start()
    assert tray_both.tray_registered is True
    assert tray_both.hotkey_registered is False
    assert tray_both.hotkey_label == ""
    assert tray_both.build_menu_items()[0][1] == "Open HUD"
    tray_both.close()
    assert tray_both.tray_cleaned is True
    assert api_both.unregister_hotkey_calls == []


def test_focus_captured_before_hud_claims_focus():
    fg_state = {"hwnd": 0x1234, "title": "main.py - Visual Studio Code", "process": "Code.exe"}
    api = FakeWin32API(initial_fg_hwnd=0x1234)
    api.get_foreground_window = lambda: fg_state["hwnd"]  # type: ignore[method-assign]

    session = FakeSession()
    controller = HudController(session, start_worker=True)
    controller.add_own_hwnd(0x9999)

    def _on_open_hud(snapshot: ForegroundSnapshot) -> None:
        controller.on_hud_opened(snapshot)
        # Simulate HUD taking Windows foreground focus immediately on show()
        fg_state["hwnd"] = 0x9999
        fg_state["title"] = "ProjectX HUD"
        fg_state["process"] = "python.exe"
        api.fg_hwnd = 0x9999

    tray = Win32Tray(
        api=api,
        foreground_fn=lambda: (fg_state["title"], fg_state["process"]),
        on_open_hud=_on_open_hud,
        ignore_hwnds=controller.own_hwnds,
    )
    tray.start()
    try:
        # Press global hotkey while VS Code is active
        tray.handle_message(tray.hwnd, WM_HOTKEY, 1, 0)
        assert fg_state["process"] == "python.exe"
        assert controller.foreground == ForegroundSnapshot(
            hwnd=0x1234,
            title="main.py - Visual Studio Code",
            process="Code.exe",
        )
        assert controller.active_context_label() == "Code.exe: main.py - Visual Studio Code"

        assert controller.submit("what window am I in?") is True
        assert controller.wait_idle(1.0) is True
        events = controller.drain_events()
        turn_ev = [ev for ev in events if ev.kind == "turn"][-1]
        assert "Code.exe" in turn_ev.message
        assert "main.py - Visual Studio Code" in turn_ev.message
        assert controller.last_context["foreground_app"] == "Code.exe"
        assert controller.last_context["foreground_title"] == "main.py - Visual Studio Code"
    finally:
        tray.close()
        controller.close()


def test_opt_in_clipboard_disabled_by_default_and_secret_redaction():
    raw_secret = (
        "OPENAI_API_KEY=sk-proj-FAKExxxxxxxxxxxx\n"
        "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig\n"
        "ghp_FAKExxxxxxxxxxxxxxxxxx\n"
        "AIzaFAKExxxxxxxxxxxxxxxxx\n"
        "AKIAIOSFODNN7EXAMPLE\n"
        "brain=0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\n"
        "-----BEGIN PRIVATE KEY-----\nMIIEvQIBADANBgkqhkiG9w0BAQE\n-----END PRIVATE KEY-----\n"
        "safe note: check report.txt"
    )
    redacted = redact_secrets(raw_secret)
    for leaked in (
        "sk-proj-FAKExxxxxxxxxxxx",
        "eyJhbGciOiJIUzI1NiJ9.payload.sig",
        "ghp_FAKExxxxxxxxxxxxxxxxxx",
        "AIzaFAKExxxxxxxxxxxxxxxxx",
        "AKIAIOSFODNN7EXAMPLE",
        "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
        "MIIEvQIBADANBgkqhkiG9w0BAQE",
        "OPENAI_API_KEY=",
    ):
        assert leaked not in redacted
    assert "safe note: check report.txt" in redacted

    clipboard_reads = 0

    def _fake_clipboard() -> str:
        nonlocal clipboard_reads
        clipboard_reads += 1
        return raw_secret

    session = FakeSession()
    controller = HudController(
        session,
        clipboard_fn=_fake_clipboard,
        start_worker=True,
    )
    try:
        # Disabled by default: never reads clipboard
        assert controller.allow_clipboard is False
        assert controller.read_clipboard_safe() is None
        assert controller.submit("what did I copy?") is True
        assert controller.wait_idle(1.0) is True
        assert clipboard_reads == 0
        assert controller.last_context.get("clipboard") is None

        # Enable opt-in clipboard -> reads and strips all secrets before context/log
        assert controller.toggle_clipboard() is True
        assert clipboard_reads == 1
        assert controller.submit("summarize my context") is True
        assert controller.wait_idle(1.0) is True
        assert clipboard_reads == 2

        ctx_clip = controller.last_context.get("clipboard") or ""
        cortex_clip = session.cortex.context.get("clipboard") or ""
        joined_logs = "\n".join(controller.event_log)
        for store in (ctx_clip, cortex_clip, joined_logs):
            assert "sk-proj-FAKExxxxxxxxxxxx" not in store
            assert "eyJhbGciOiJIUzI1NiJ9" not in store
            assert "0123456789abcdef0123456789abcdef" not in store
            assert "OPENAI_API_KEY=" not in store
        assert "safe note: check report.txt" in ctx_clip
    finally:
        controller.close()


def test_r3_badges_hard_refused_hides_confirm_and_nonblocking_worker():
    gate_release = threading.Event()

    def _handle(text: str) -> TurnResult:
        if text == "delete everything":
            return TurnResult(
                reply="Deleting cannot be undone. Say confirm if you really want it.",
                ring="R3",
                intent="delete",
                latency_ms=1.0,
                rss_mib=40.0,
                status=CONFIRMATION_REQUIRED,
                confirmation_armed=True,
            )
        if text == "read .brain-key":
            return TurnResult(
                reply="Blocked: Protected path.",
                ring="R3",
                intent="secret_read",
                latency_ms=1.0,
                rss_mib=40.0,
                status=HARD_REFUSED,
                confirmation_armed=True,  # even if mis-set, HARD_REFUSED must never arm Confirm
            )
        if text == "slow task":
            gate_release.wait(timeout=1.5)
            return TurnResult(
                reply="Slow work finished.",
                ring="R0",
                intent="chat",
                latency_ms=5.0,
                rss_mib=40.0,
                status="ok",
            )
        return TurnResult(reply="ok", ring="R0", intent="chat", latency_ms=1.0, rss_mib=40.0)

    assert evaluate_turn_badge(CONFIRMATION_REQUIRED, True) == ("CONFIRMATION_REQUIRED", True)
    assert evaluate_turn_badge(HARD_REFUSED, True) == ("Blocked", False)

    session = FakeSession(handler=_handle)
    controller = HudController(session, start_worker=True)
    hud = HudWindow(controller, start_hidden=True)
    try:
        assert hud.root.overrideredirect()
        assert hud.confirm_visible is False

        # Confirmation required arms Confirm/Cancel
        controller.submit("delete everything")
        assert controller.wait_idle(1.0) is True
        hud.pump_once()
        assert controller.badge_text == "CONFIRMATION_REQUIRED"
        assert controller.confirmation_armed is True
        assert controller.show_confirm_buttons is True
        assert hud.badge_text == "CONFIRMATION_REQUIRED"
        assert hud.confirm_visible is True

        # HARD_REFUSED hides Confirm button and disarms confirmation
        controller.submit("read .brain-key")
        assert controller.wait_idle(1.0) is True
        hud.pump_once()
        assert controller.badge_text == "Blocked"
        assert controller.confirmation_armed is False
        assert controller.show_confirm_buttons is False
        assert hud.badge_text == "Blocked"
        assert hud.confirm_visible is False

        # Non-blocking background worker: submit returns immediately while task runs
        t0 = time.perf_counter()
        assert controller.submit("slow task") is True
        submit_elapsed = time.perf_counter() - t0
        assert submit_elapsed < 0.05
        hud.pump_once()
        assert controller.busy is True

        gate_release.set()
        assert controller.wait_idle(1.0) is True
        hud.pump_once()
        assert controller.busy is False
        assert controller.history[-1].message == "Slow work finished."

        # Enter entry submit & Esc hides HUD without shutting down controller
        hud._entry.insert(0, "ping")
        assert hud._on_submit() == "break"
        assert controller.wait_idle(1.0) is True
        assert session.calls[-1] == "ping"
        assert hud._on_voice_shortcut() == "break"
        assert controller.wait_idle(1.0) is True
        hud._visible = True
        hud.hide()
        assert hud.visible is False
        assert controller.busy is False

        # Sprint 11.1.1 Bug 6: badge colors — ERROR/BLOCKED dark red (never
        # green), CONFIRM amber, THINKING muted blue, OK calm green (merged
        # here to avoid extra Tk roots destabilizing the suite).
        hud.apply_badge("error", False)
        assert hud.badge_text == "ERROR"
        assert str(hud._badge_label.cget("bg")) == HUD_PALETTE["error_bg"]
        assert str(hud._badge_label.cget("bg")) != HUD_PALETTE["ok_bg"]
        hud.apply_badge(CONFIRMATION_REQUIRED, True)
        assert str(hud._badge_label.cget("bg")) == HUD_PALETTE["confirm_bg"]
        hud.apply_badge("pushback", False)
        assert str(hud._badge_label.cget("bg")) == HUD_PALETTE["confirm_bg"]
        hud._apply_event(HudEvent(kind="busy", message="Working...", badge_text="THINKING..."))
        assert hud.badge_text.startswith("THINKING")
        assert str(hud._badge_label.cget("bg")) == HUD_PALETTE["clarify_bg"]
        hud.apply_badge("ok", False)
        assert str(hud._badge_label.cget("bg")) == HUD_PALETTE["ok_bg"]

        # Bulleted multi-line replies break cleanly after the speaker prefix.
        hud._append_line("ProjectX", "- Active threads: x\n- Next step: y", "reply")
        assert "ProjectX:\n- Active threads: x" in hud._output.get("1.0", "end")
    finally:
        gate_release.set()
        hud.destroy()
        controller.close()


def test_push_to_talk_voice_lifecycle_diagnostics_and_headless_tray():
    class _MiniVoice:
        def __init__(self) -> None:
            self.model_dir = "fake-models"
            self.voice_name = "fake"
            self._piper = None
            self._whisper = None

        def _load_piper(self):
            self._piper = object()
            return self._piper

        def _load_whisper(self):
            self._whisper = object()
            return self._whisper

        def record_utterance(self, seconds: float = 5.0, samplerate: int = 16000):
            return [0.0, 0.1]

        def transcribe_array(self, samples, samplerate: int = 16000) -> dict:
            self._load_whisper()
            return {"status": "ok", "text": "check status"}

        def unload(self) -> dict[str, bool]:
            had = {"piper": self._piper is not None, "whisper": self._whisper is not None}
            self._piper = None
            self._whisper = None
            return had

    mem_ok = {"ok": True}

    def _probe():
        if mem_ok["ok"]:
            return {"avail_phys_mib": 2048.0, "avail_pagefile_mib": 4096.0, "memory_load_pct": 50.0, "total_phys_mib": 8192.0}
        return {"avail_phys_mib": 120.0, "avail_pagefile_mib": 200.0, "memory_load_pct": 95.0, "total_phys_mib": 8192.0}

    vm = VoiceLifecycleManager(_MiniVoice(), memory_probe=_probe, trim_fn=lambda: True, start_watcher=False)
    session = FakeSession()
    controller = HudController(session, voice_manager=vm, start_worker=True)
    try:
        # Healthy Push-to-Talk runs spoken text through session
        assert controller.trigger_voice_turn(seconds=1.0) is True
        assert controller.wait_idle(1.0) is True
        assert session.calls[-1] == "check status"
        assert vm.state == "WARM"

        # Toggle voice models unloads -> COLD, then diagnostics reports status
        assert controller.toggle_voice_models() is True
        assert controller.wait_idle(1.0) is True
        assert vm.state == "COLD"
        assert controller.run_diagnostics() is True
        assert controller.wait_idle(1.0) is True
        diag_events = [e for e in controller.drain_events() if e.kind == "diagnostics"]
        assert diag_events and "Cortex-v2: active" in diag_events[-1].message

        # Low commit/RAM headroom enters DEGRADED_LOW_MEM with grounded text fallback
        mem_ok["ok"] = False
        assert controller.trigger_voice_turn(seconds=1.0) is True
        assert controller.wait_idle(1.0) is True
        assert vm.state == DEGRADED_LOW_MEM
        assert controller.history[-1].message == LOW_MEM_MESSAGE
    finally:
        controller.close()
        vm.close()

    # Headless tray where NIM_ADD returns False keeps hotkey alive & cleans up cleanly
    api_headless = FakeWin32API()
    api_headless.shell_notify_icon = lambda msg, data: False  # type: ignore[method-assign]
    tray_hl = Win32Tray(api=api_headless)
    tray_hl.start()
    assert tray_hl.tray_registered is False
    assert tray_hl.hotkey_registered is True
    tray_hl.close()
    assert tray_hl.tray_cleaned is True
    assert not api_headless.active_hotkeys


# ---------------------------------------------------------------------------
# Sprint 11.1 (v32.1): HUD craft regressions
# ---------------------------------------------------------------------------


def _briefable_session(tmp_path) -> FakeSession:
    session = FakeSession()
    session.memory = SimpleNamespace(mind_dir=str(tmp_path))
    session.world_model = None
    session.registry = None
    session.wake = None
    session.heartbeat = None
    return session


def test_v321_dark_scrollbar_replaces_native_and_syncs():
    session = FakeSession()
    controller = HudController(session, start_worker=True)
    hud = HudWindow(controller, start_hidden=True)
    try:
        widget_types: list[str] = []

        def _walk(widget) -> None:
            widget_types.append(type(widget).__name__)
            for child in widget.winfo_children():
                _walk(child)

        _walk(hud.root)
        assert "Scrollbar" not in widget_types  # no bright-white native bar
        assert "Canvas" in widget_types
        scrollbar = hud._scrollbar
        assert type(scrollbar).__name__ == "DarkScrollbar"

        # set/get round-trip + auto-hide when everything fits
        scrollbar.set(0.0, 1.0)
        assert scrollbar.get() == (0.0, 1.0)
        scrollbar.set(0.25, 0.75)
        assert scrollbar.get() == (0.25, 0.75)

        # Real geometry: thumb drawn, drag emits moveto, trough pages,
        # mousewheel scrolls units in the correct directions.
        hud.root.deiconify()
        hud.root.update_idletasks()
        hud.root.update()
        assert scrollbar.canvas.winfo_height() > 4
        scrollbar.set(0.0, 0.5)
        hud.root.update_idletasks()
        assert scrollbar.canvas.find_all()
        assert 0.0 < scrollbar._thumb_bottom <= scrollbar.canvas.winfo_height()

        emitted: list[tuple] = []
        scrollbar.configure(command=lambda *args: emitted.append(args))
        scrollbar._on_press(SimpleNamespace(y=scrollbar._thumb_top + 5))
        assert scrollbar._drag_offset == 5.0
        scrollbar._on_motion(SimpleNamespace(y=scrollbar._thumb_top + 50))
        assert emitted[-1][0] == "moveto" and 0.0 < emitted[-1][1] < 0.5
        scrollbar._on_release(SimpleNamespace(y=0))
        scrollbar.on_mousewheel(SimpleNamespace(delta=-120))
        assert emitted[-1] == ("scroll", 1, "units")
        scrollbar.on_mousewheel(SimpleNamespace(delta=240))
        assert emitted[-1] == ("scroll", -2, "units")
        scrollbar._on_press(SimpleNamespace(y=scrollbar._thumb_bottom + 30))
        assert emitted[-1] == ("scroll", 1, "pages")
    finally:
        hud.destroy()
        controller.close()


def test_v321_brief_button_runs_brief_async_without_blocking(tmp_path):
    session = _briefable_session(tmp_path)
    controller = HudController(session, start_worker=True)
    hud = HudWindow(controller, start_hidden=True)
    try:
        assert hud._brief_btn.cget("text") == "Brief"
        started = time.perf_counter()
        hud._on_brief_button()
        assert time.perf_counter() - started < 0.05  # click never blocks UI
        assert controller.wait_idle(2.0) is True
        hud.pump_once()
        turns = [e for e in controller.history if e.intent == "brief"]
        assert turns and "Active threads" in turns[-1].message
        assert "/brief" not in session.calls  # handled locally, not via chat
        assert "Active threads" in hud._output.get("1.0", "end")
    finally:
        hud.destroy()
        controller.close()


def test_v321_eyes_pill_default_off_syncs_and_keeps_ring0_lock(tmp_path):
    session = _briefable_session(tmp_path)
    controller = HudController(session, start_worker=True)
    hud = HudWindow(controller, start_hidden=True)
    try:
        # Opt-in default OFF, pill reflects it, nothing created eagerly.
        assert controller.eyes_enabled() is False
        hud.refresh_chrome()
        assert hud._eyes_btn.cget("text") == "Eyes: OFF"

        hud._on_toggle_eyes()
        assert controller.eyes_enabled() is True
        hud.refresh_chrome()
        assert hud._eyes_btn.cget("text") == "Eyes: ON"
        # One shared instance: HUD pill and session /eyes see the same switch.
        assert session.eyes is controller.eyes

        assert controller.submit("/eyes status") is True
        assert controller.wait_idle(2.0) is True
        msgs = [e.message for e in controller.history if e.intent == "eyes"]
        assert msgs and "on" in msgs[-1]

        hud._on_toggle_eyes()
        assert controller.eyes_enabled() is False
        hud.refresh_chrome()
        assert hud._eyes_btn.cget("text") == "Eyes: OFF"

        # Ring 0 stays locked even with eyes on: kernel paths blocked.
        blocked, _reason = controller.eyes.firewall.is_blocked_path(
            r"C:\Users\Example\Documents\ProjectX\brain\brain.json"
        )
        assert blocked is True
    finally:
        hud.destroy()
        controller.close()


def test_v321_startup_card_and_placeholder_never_submits():
    session = FakeSession()
    controller = HudController(session, start_worker=True)
    hud = HudWindow(controller, start_hidden=True)
    try:
        text = hud._output.get("1.0", "end")
        assert "ProjectX v32.1.1" in text
        assert "/brief" in text and "/eyes" in text and "Ctrl+M" in text
        assert hud._output.tag_ranges("startup")

        # Placeholder shows muted, clears on focus, restores on empty blur.
        assert hud._entry.get() == INPUT_PLACEHOLDER
        assert hud._placeholder_active is True
        hud._on_entry_focus_in()
        assert hud._entry.get() == "" and hud._placeholder_active is False
        hud._on_entry_focus_out()
        assert hud._entry.get() == INPUT_PLACEHOLDER

        # Pure placeholder submit is a no-op (never a user message).
        assert hud._on_submit() == "break"
        assert controller.wait_idle(1.0) is True
        assert session.calls == []
        assert controller.submit(INPUT_PLACEHOLDER) is False
        controller.drain_events()

        # Real typed text (after focus cleared the placeholder) submits fine.
        hud._on_entry_focus_in()
        hud._entry.insert(0, "ping")
        assert hud._on_submit() == "break"
        assert controller.wait_idle(1.0) is True
        assert session.calls[-1] == "ping"
        # ...and the placeholder returns for the next turn.
        assert hud._entry.get() == INPUT_PLACEHOLDER
    finally:
        hud.destroy()
        controller.close()


class _PollTestVoice:
    """Minimal fake VoiceIO for the idle-poll lifecycle test (Bug 2)."""

    def __init__(self) -> None:
        self.model_dir = "fake-models"
        self.voice_name = "fake"
        self._piper = None
        self._whisper = None

    def _load_piper(self):
        self._piper = object()
        return self._piper

    def _load_whisper(self):
        self._whisper = object()
        return self._whisper

    def unload(self) -> dict[str, bool]:
        had = {"piper": self._piper is not None, "whisper": self._whisper is not None}
        self._piper = None
        self._whisper = None
        return had


def test_v321_precision_header_and_voice_badge_live():
    session = FakeSession()
    session.cortex_v2 = SimpleNamespace(active=True, int8_active=True)
    session.voice_realizer = SimpleNamespace(active=True, int8_active=True)
    session._realizer = SimpleNamespace(neural_fallback_count=0)
    clock = [1000.0]

    def _probe():
        return {
            "avail_phys_mib": 2048.0,
            "avail_pagefile_mib": 4096.0,
            "memory_load_pct": 50.0,
            "total_phys_mib": 8192.0,
        }

    vm = VoiceLifecycleManager(
        _PollTestVoice(),
        idle_timeout_s=0.15,
        memory_probe=_probe,
        trim_fn=lambda: True,
        clock=lambda: clock[0],
        start_watcher=False,
    )
    controller = HudController(session, voice_manager=vm, start_worker=False)
    hud = HudWindow(controller, start_hidden=True)
    try:
        assert controller.router_label() == "cortex_v2\u00b7INT8 | VR1\u00b7INT8"
        assert "VoiceRealizer-v1\u00b7INT8" in controller.status_bar_text()
        assert controller.status_bar_text().startswith("ProjectX v32.1.1 |")
        assert hud._title_label.cget("text") == "ProjectX v32.1.1"
        hud.refresh_chrome()
        status_text = str(hud._status_label.cget("text"))
        assert "cortex_v2\u00b7INT8" in status_text and "VR1\u00b7INT8" in status_text
        assert "Voice: COLD" in status_text

        # Header badge follows voice lifecycle without a restart.
        assert vm.warm()["ok"] is True
        hud.refresh_chrome()
        assert "Voice: WARM" in str(hud._status_label.cget("text"))

        # Bug 2: HUD idle poll unloads after the 0.15s timeout (fake clock).
        assert hud.poll_voice_idle() is False  # not yet idle
        clock[0] += 1.0
        assert hud.poll_voice_idle() is True
        assert vm.state == "COLD"
        assert "Voice: COLD" in str(hud._status_label.cget("text"))
        assert hud.poll_voice_idle() is False  # already cold: no-op
    finally:
        hud.destroy()
        controller.close()
        vm.close()


def test_v321_deictic_eyes_and_brief_phrases_route_locally(tmp_path):
    session = _briefable_session(tmp_path)
    controller = HudController(session, start_worker=True)
    try:
        for phrase in ("what broke here?", "explain this error"):
            session.calls.clear()
            assert controller.submit(phrase) is True
            assert controller.wait_idle(2.0) is True
            event = [e for e in controller.drain_events() if e.kind == "turn"][-1]
            assert event.intent == "eyes", phrase
            assert session.calls == [], phrase  # never falls through to chat
        # Deictic inspection must not flip the opt-in switch on.
        assert controller.eyes_enabled() is False

        for phrase in ("brief me", "what should I do next?"):
            session.calls.clear()
            assert controller.submit(phrase) is True
            assert controller.wait_idle(2.0) is True
            event = [e for e in controller.drain_events() if e.kind == "turn"][-1]
            assert event.intent == "brief", phrase
            assert "Active threads" in event.message
            assert session.calls == []
    finally:
        controller.close()


def test_v321_transcript_tags_redacted_blocked_and_confirm():
    def _handle(text: str) -> TurnResult:
        if text == "leak":
            return TurnResult(
                reply="your key is sk-proj-FAKExxxxxxxxxxxx ok",
                ring="R0", intent="chat", latency_ms=1.0, rss_mib=40.0, status="ok",
            )
        if text == "read .brain-key":
            return TurnResult(
                reply="HARD_REFUSED: protected path.", ring="R3", intent="read",
                latency_ms=1.0, rss_mib=40.0, status=HARD_REFUSED, confirmation_armed=True,
            )
        return TurnResult(
            reply="really delete?", ring="R3", intent="delete", latency_ms=1.0,
            rss_mib=40.0, status=CONFIRMATION_REQUIRED, confirmation_armed=True,
        )

    session = FakeSession(handler=_handle)
    controller = HudController(session, start_worker=True)
    hud = HudWindow(controller, start_hidden=True)
    try:
        assert controller.submit("leak") is True
        assert controller.wait_idle(1.0) is True
        hud.pump_once()
        pane = hud._output.get("1.0", "end")
        assert "sk-proj-" not in pane and REDACTED_TEXT in pane
        assert hud._output.tag_ranges("redacted")
        assert hud._output.tag_ranges("user")

        assert controller.submit("read .brain-key") is True
        assert controller.wait_idle(1.0) is True
        hud.pump_once()
        assert hud._output.tag_ranges("blocked")
        assert hud.confirm_visible is False  # HARD_REFUSED never shows Confirm

        assert controller.submit("delete everything") is True
        assert controller.wait_idle(1.0) is True
        hud.pump_once()
        assert hud._output.tag_ranges("confirm")
        assert hud.confirm_visible is True
    finally:
        hud.destroy()
        controller.close()


REDACTED_TEXT = "<REDACTED>"


class FakeZOrderAPI(FakeWin32API):
    """Z-order double: FG is own HUD, below it the taskbar, below that VS Code."""

    _NEXT = {0x9999: 0x8888, 0x8888: 0x1234, 0x1234: 0}
    _CLASS = {0x9999: "TkTopLevel", 0x8888: "Shell_TrayWnd", 0x1234: "Chrome_WidgetWin_1"}
    _TITLE_PROCESS = {
        0x9999: ("ProjectX HUD", "python.exe"),
        0x8888: ("", "explorer.exe"),
        0x1234: ("main.py - Visual Studio Code", "Code.exe"),
    }

    def get_foreground_window(self) -> int:
        return 0x9999

    def get_window_next(self, hwnd: int) -> int:
        return self._NEXT.get(int(hwnd), 0)

    def get_window_class(self, hwnd: int) -> str:
        return self._CLASS.get(int(hwnd), "")

    def is_window_visible(self, hwnd: int) -> bool:
        return int(hwnd) in self._NEXT or int(hwnd) == 0x1234

    def window_title_process(self, hwnd: int) -> tuple[str, str]:
        return self._TITLE_PROCESS.get(int(hwnd), ("", ""))


def test_v321_zorder_walk_skips_own_hwnd_and_shell_tray():
    # Direct walk: own HWND + Shell_TrayWnd + invisible entries are skipped.
    chain = {10: 20, 20: 30, 30: 40, 40: 0}
    classes = {10: "TkTopLevel", 20: "Shell_TrayWnd", 30: "HiddenClass", 40: "Chrome_WidgetWin_1"}
    titles = {
        10: ("ProjectX HUD", "python.exe"),
        20: ("", "explorer.exe"),
        30: ("ghost - Invisible", "ghost.exe"),
        40: ("real.py - Visual Studio Code", "Code.exe"),
    }
    found = walk_z_order(
        10,
        next_hwnd_fn=lambda h: chain.get(h, 0),
        class_fn=lambda h: classes.get(h, ""),
        title_process_fn=lambda h: titles.get(h, ("", "")),
        visible_fn=lambda h: h != 30,
        ignore_hwnds={10},
        exclude_titles={"ProjectX HUD"},
    )
    assert found == (40, "real.py - Visual Studio Code", "Code.exe", "Chrome_WidgetWin_1")

    # Tray capture uses the same walk on the live-shaped adapter.
    api = FakeZOrderAPI()
    # The base fake's foreground_fn default would race a second query; give
    # the tray a poisoned legacy fn to prove the walk never consults it.
    tray = Win32Tray(
        api=api,
        foreground_fn=lambda: ("WRONG race title", "wrong.exe"),
        ignore_hwnds={0x9999},
    )
    tray.start()
    try:
        snap = tray.capture_foreground()
        assert snap.hwnd == 0x1234
        assert snap.title == "main.py - Visual Studio Code"
        assert snap.process == "Code.exe"
        assert snap.window_class == "Chrome_WidgetWin_1"

        # Controller accepts the recovered external window...
        session = FakeSession()
        controller = HudController(session, start_worker=False)
        controller.add_own_hwnd(0x9999)
        try:
            controller.on_hud_opened(snap)
            assert controller.active_context_label() == (
                "Code.exe: main.py - Visual Studio Code"
            )
            # ...and still refuses a bare Shell_TrayWnd snapshot.
            controller.on_hud_opened(
                ForegroundSnapshot(
                    hwnd=0x8888, title="", process="explorer.exe",
                    window_class="Shell_TrayWnd",
                )
            )
            assert controller.active_context_label() == (
                "Code.exe: main.py - Visual Studio Code"
            )
        finally:
            controller.close()
    finally:
        tray.close()


def test_v321_quant_command_reports_int8_state():
    class _FakeQuantModel:
        active = True
        int8_active = True
        precision = "INT8+KVCache"

        def quant_info(self) -> dict:
            return {
                "precision": "INT8+KVCache",
                "quant_scheme": "w8a32_per_channel",
                "int8_bytes": 7009086,
                "fp32_bytes": 22062443,
                "quantized_keys": ["a", "b", "c"],
            }

    session = FakeSession()
    session.cortex_v2 = _FakeQuantModel()
    session.voice_realizer = _FakeQuantModel()
    session._realizer = SimpleNamespace(neural_fallback_count=0)
    controller = HudController(session, start_worker=True)
    try:
        assert controller.submit("/quant") is True
        assert controller.wait_idle(2.0) is True
        events = [e for e in controller.drain_events() if e.kind == "turn"]
        assert events and events[-1].intent == "quant"
        assert "Cortex-v2: INT8+KVCache scheme=w8a32_per_channel" in events[-1].message
        assert "VoiceRealizer-v1: INT8+KVCache" in events[-1].message
        assert "int8=7009086B" in events[-1].message
        assert session.calls == []  # answered locally, never via chat/Ring 0
    finally:
        controller.close()


def test_v3211_hud_teach_compiles_skill_via_shared_dispatcher(tmp_path):
    """`/teach` in the HUD routes through the shared slash dispatcher (Bug 1)."""
    import subprocess

    from xaip_bridge.blast_gate import BlastGate
    from xaip_bridge.skill_compiler import SkillCompiler
    from xaip_bridge.workspace_registry import WorkspaceRegistry

    root = tmp_path / "hudws"
    root.mkdir()
    (root / "sample.txt").write_text("sample\n", encoding="utf-8")
    (root / "vault").mkdir()
    subprocess.run(["git", "-C", str(root), "init", "--template=", "-q"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(root), "add", "."], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(root), "-c", "user.email=t@local", "-c", "user.name=T", "commit", "-qm", "init"],
        check=True, capture_output=True,
    )
    mind = tmp_path / "mind"
    registry = WorkspaceRegistry(mind, active_root=root)
    registry.add("hudws", root, read_only=False, dev_hands=True)
    gate = BlastGate(root, registry=registry)
    skills = SkillCompiler(mind, gate=gate, root=root)

    session = _briefable_session(tmp_path)
    session.skills = skills
    session.registry = registry
    session.gate = gate
    session.client = None
    session.habits = None
    session.desktop = object()
    session.cortex = None
    session.state = SimpleNamespace(
        pending_r3_action=None,
        pending_teach_utterance=None,
        pending_reflection_action=None,
        pending_micro_clarification=None,
    )
    session.memory = SimpleNamespace(mind_dir=str(mind))
    controller = HudController(session, start_worker=True)
    try:
        assert controller.submit("/teach morning check => check git status in hudws") is True
        assert controller.wait_idle(3.0) is True
        events = [e for e in controller.history if e.intent == "cmd_teach"]
        assert events and events[-1].intent == "cmd_teach"
        assert "compiled" in events[-1].message
        assert "CLI command" not in events[-1].message
        assert session.calls == []  # dispatcher path, never session.handle chat
        # The compiled skill is matchable for execution by name.
        assert skills.match("morning check") is not None
    finally:
        controller.close()


def test_v3211_hud_slash_skills_via_dispatcher(tmp_path):
    session = _briefable_session(tmp_path)
    session.skills = None
    session.state = SimpleNamespace(
        pending_r3_action=None,
        pending_teach_utterance=None,
        pending_reflection_action=None,
        pending_micro_clarification=None,
    )
    controller = HudController(session, start_worker=True)
    try:
        assert controller.submit("/skills") is True
        assert controller.wait_idle(2.0) is True
        events = [e for e in controller.drain_events() if e.kind == "turn"]
        assert events and events[-1].intent == "cmd_skills"
        assert "not available" in events[-1].message or "No compiled skills" in events[-1].message
    finally:
        controller.close()


def test_v3211_hud_build_session_wires_stance_p1_sleep(tmp_path):
    """HUD session parity with CLI: stance/p1/sleep must be wired (Bug 3)."""
    from xaip_bridge.xaip_client import XAIPClient

    root = tmp_path / "ws"
    root.mkdir()
    args = build_arg_parser().parse_args(
        ["--root", str(root), "--mind-dir", str(tmp_path / "mind")]
    )
    client = XAIPClient("http://127.0.0.1:9")
    session, _desktop, _vr = _build_session(args, client, SimpleNamespace(state="COLD"))
    assert session.stance is not None
    assert session.p1 is not None
    assert session.sleep is not None
    client.close()


def test_v3211_bare_cancel_noop_and_session_deictic_parity(tmp_path):
    """Bare cancel is a crisp no-op; deictic phrases route in the session (Bugs 1/5)."""
    from xaip_bridge.live_chat import BridgeSession

    session = BridgeSession(client=None, root=tmp_path)
    for word in ("cancel", "nevermind", "abort"):
        result = session.handle(word)
        assert result.reply == "Nothing pending to cancel.", word
        assert result.intent == "cancel_noop"
        assert result.status == "ok"

    brief = session.handle("brief me")
    assert brief.intent == "brief"
    assert "brief" in brief.reply.casefold()

    eyes = session.handle("what broke here?")
    assert eyes.intent == "eyes"
    assert eyes.reply
