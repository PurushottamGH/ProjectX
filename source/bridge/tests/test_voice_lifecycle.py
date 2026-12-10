"""Fast deterministic unit tests for Pillar 1 lazy voice lifecycle & RAM guard."""

from __future__ import annotations

import ctypes
import threading
import time
from types import SimpleNamespace

import pytest

from xaip_bridge import voice_lifecycle
from xaip_bridge.voice_io import VoiceIO
from xaip_bridge.voice_lifecycle import (
    COLD,
    DEGRADED_LOW_MEM,
    IDLE_TIMEOUT_ENV,
    LOW_MEM_MESSAGE,
    UNLOADING,
    WARM,
    WARMING,
    MemoryHeadroom,
    VoiceLifecycleManager,
    VoiceState,
    check_memory_headroom,
    trim_working_set,
)


class FakeVoiceIO:
    """In-memory VoiceIO double that never touches ONNX, Whisper, or audio devices."""

    def __init__(self, on_load=None) -> None:
        self.model_dir = "fake-models"
        self.voice_name = "fake-voice"
        self._piper = None
        self._whisper = None
        self._on_load = on_load
        self.load_piper_calls = 0
        self.load_whisper_calls = 0
        self.synth_calls = 0
        self.transcribe_calls = 0
        self.record_calls = 0
        self.unload_calls = 0
        self.stop_playback_calls = 0

    def ready(self) -> dict:
        return {"piper": True, "whisper": True, "microphone": True}

    def _load_piper(self):
        if self._piper is None:
            self.load_piper_calls += 1
            if self._on_load is not None:
                self._on_load("piper")
            self._piper = object()
        return self._piper

    def _load_whisper(self):
        if self._whisper is None:
            self.load_whisper_calls += 1
            if self._on_load is not None:
                self._on_load("whisper")
            self._whisper = object()
        return self._whisper

    def synthesize(self, text: str) -> bytes:
        self._load_piper()
        self.synth_calls += 1
        return b"RIFFfakewav" + text.encode("utf-8")

    def transcribe_bytes(self, data: bytes) -> dict:
        self._load_whisper()
        self.transcribe_calls += 1
        return {"status": "ok", "text": "copy sample", "language": "en", "duration": 0.2}

    def transcribe_array(self, samples, samplerate: int = 16000) -> dict:
        self._load_whisper()
        self.transcribe_calls += 1
        return {"status": "ok", "text": "move file", "language": "en", "duration": 0.2}

    def record_utterance(self, seconds: float = 5.0, samplerate: int = 16000):
        self.record_calls += 1
        return [0.0, 0.1, -0.1]

    def play_wav_bytes(self, data: bytes) -> bool:
        return bool(data)

    def stop_playback(self) -> None:
        self.stop_playback_calls += 1

    def unload(self) -> dict[str, bool]:
        self.unload_calls += 1
        had_piper = self._piper is not None
        had_whisper = self._whisper is not None
        self._piper = None
        self._whisper = None
        return {"piper": had_piper, "whisper": had_whisper}


def _healthy_probe() -> dict:
    return {
        "avail_phys_mib": 2048.0,
        "avail_pagefile_mib": 4096.0,
        "memory_load_pct": 55.0,
        "total_phys_mib": 8192.0,
    }


def test_cold_init_and_env_idle_timeout(monkeypatch):
    monkeypatch.setattr(VoiceIO, "_warm_audio", lambda self: None)
    real_voice = VoiceIO()
    assert real_voice.loaded() == {"piper": False, "whisper": False}
    real_voice._piper = object()
    assert real_voice.loaded() == {"piper": True, "whisper": False}
    assert real_voice.unload() == {"piper": True, "whisper": False}
    assert real_voice.loaded() == {"piper": False, "whisper": False}

    monkeypatch.delenv(IDLE_TIMEOUT_ENV, raising=False)
    fake = FakeVoiceIO()
    mgr = VoiceLifecycleManager(fake, memory_probe=_healthy_probe, start_watcher=False)
    assert mgr.state == COLD == VoiceState.COLD
    assert mgr.is_cold is True
    assert mgr.is_warm is False
    assert mgr.warm_count == 0
    assert mgr.unload_count == 0
    assert mgr.degraded_reason == ""
    assert mgr.last_used_monotonic is None
    assert mgr.idle_timeout_s == 180.0
    assert fake._piper is None and fake._whisper is None
    assert fake.load_piper_calls == 0 and fake.load_whisper_calls == 0

    monkeypatch.setenv(IDLE_TIMEOUT_ENV, "45.5")
    env_mgr = VoiceLifecycleManager(fake, start_watcher=False)
    assert env_mgr.idle_timeout_s == 45.5

    monkeypatch.setenv(IDLE_TIMEOUT_ENV, "not-a-number")
    fallback_mgr = VoiceLifecycleManager(fake, start_watcher=False)
    assert fallback_mgr.idle_timeout_s == 180.0

    explicit_mgr = VoiceLifecycleManager(fake, idle_timeout_s=12.0, start_watcher=False)
    assert explicit_mgr.idle_timeout_s == 12.0
    assert explicit_mgr.play_wav_bytes(b"") is False
    assert explicit_mgr.transcribe_wav("nonexistent_file_xyz.wav")["status"] == "unavailable"

    live = check_memory_headroom()
    assert live.total_phys_mib > 0
    assert 0.0 <= live.memory_load_pct <= 100.0


def test_lazy_warm_and_states():
    observed_states: list[tuple[str, str]] = []
    now = [100.0]

    def on_load(kind: str) -> None:
        observed_states.append((kind, mgr.state))

    fake = FakeVoiceIO(on_load=on_load)
    mgr = VoiceLifecycleManager(
        fake,
        memory_probe=_healthy_probe,
        trim_fn=lambda: True,
        clock=lambda: now[0],
        start_watcher=False,
    )

    wav = mgr.synthesize("Hello")
    assert wav.startswith(b"RIFF")
    assert observed_states == [("piper", WARMING)]
    assert mgr.state == WARM
    assert mgr.warm_count == 1
    assert mgr.last_used_monotonic == 100.0
    assert fake._piper is not None and fake._whisper is None

    now[0] = 105.0
    mgr.synthesize("Again")
    assert fake.load_piper_calls == 1
    assert mgr.warm_count == 1
    assert mgr.last_used_monotonic == 105.0

    now[0] = 110.0
    heard = mgr.transcribe_bytes(wav)
    assert heard["status"] == "ok"
    assert ("whisper", WARMING) in observed_states
    assert mgr.state == WARM
    assert mgr.warm_count == 1
    assert mgr.last_used_monotonic == 110.0
    assert fake._whisper is not None

    already = mgr.warm()
    assert already["ok"] is True
    assert already["state"] == WARM
    assert mgr.warm_count == 1


def test_idle_auto_unload_with_trim_and_gc(monkeypatch):
    gc_calls: list[int] = []
    trim_states: list[str] = []

    monkeypatch.setattr(voice_lifecycle.gc, "collect", lambda: gc_calls.append(1) or 0)

    def fake_trim() -> bool:
        trim_states.append(mgr.state)
        return True

    fake = FakeVoiceIO()
    mgr = VoiceLifecycleManager(
        fake,
        idle_timeout_s=0.15,
        memory_probe=_healthy_probe,
        trim_fn=fake_trim,
    )
    try:
        warm_res = mgr.warm()
        assert warm_res["ok"] is True
        assert mgr.state == WARM
        assert fake._piper is not None and fake._whisper is not None

        started = time.monotonic()
        deadline = started + 0.24
        while time.monotonic() < deadline:
            if mgr.state == COLD:
                break
            time.sleep(0.005)
        elapsed = time.monotonic() - started

        assert mgr.state == COLD
        assert elapsed >= 0.13
        assert fake._piper is None and fake._whisper is None
        assert fake.unload_calls == 1
        assert len(gc_calls) >= 1
        assert trim_states == [UNLOADING]
        assert mgr.unload_count == 1
        assert mgr.warm_count == 1
    finally:
        mgr.stop()
    assert mgr.status()["watcher_running"] is False


def test_degraded_low_mem_on_mocked_global_memory_status_ex(monkeypatch):
    mem_state = {
        "load": 94,
        "total_phys": 8192 * 1048576,
        "avail_phys": 180 * 1048576,
        "avail_pf": 300 * 1048576,
    }

    def fake_gms(ptr):
        struct = ptr.contents
        assert struct.dwLength == ctypes.sizeof(voice_lifecycle.MEMORYSTATUSEX)
        struct.dwMemoryLoad = mem_state["load"]
        struct.ullTotalPhys = mem_state["total_phys"]
        struct.ullAvailPhys = mem_state["avail_phys"]
        struct.ullAvailPageFile = mem_state["avail_pf"]
        return 1

    fake_kernel32 = SimpleNamespace(GlobalMemoryStatusEx=fake_gms)
    monkeypatch.setattr(voice_lifecycle.ctypes, "WinDLL", lambda *a, **kw: fake_kernel32)

    headroom = check_memory_headroom()
    assert isinstance(headroom, MemoryHeadroom)
    assert headroom.ok is False
    assert headroom.avail_phys_mib == 180.0
    assert headroom.avail_pagefile_mib == 300.0
    assert headroom.memory_load_pct == 94.0
    assert headroom.total_phys_mib == 8192.0
    assert "commit" in headroom.reason and "physical" in headroom.reason

    fake = FakeVoiceIO()
    mgr = VoiceLifecycleManager(fake, trim_fn=lambda: True, start_watcher=False)

    warm_res = mgr.warm()
    assert warm_res["ok"] is False
    assert warm_res["state"] == DEGRADED_LOW_MEM
    assert warm_res["message"] == LOW_MEM_MESSAGE
    assert mgr.state == DEGRADED_LOW_MEM
    assert fake._piper is None and fake._whisper is None
    assert fake.load_piper_calls == 0 and fake.load_whisper_calls == 0

    assert mgr.synthesize("hello") == b""
    assert mgr.last_message == LOW_MEM_MESSAGE
    assert fake.synth_calls == 0

    tb = mgr.transcribe_bytes(b"RIFF0000")
    assert tb["status"] == "degraded_low_mem"
    assert tb["text"] == ""
    assert tb["message"] == LOW_MEM_MESSAGE
    assert fake.transcribe_calls == 0

    ta = mgr.transcribe_array([0.1, 0.2])
    assert ta["status"] == "degraded_low_mem"
    assert ta["message"] == LOW_MEM_MESSAGE

    assert mgr.record_utterance() is None
    assert fake.record_calls == 0
    tr = mgr.transcribe()
    assert tr["status"] == "degraded_low_mem"
    assert tr["message"] == LOW_MEM_MESSAGE

    degraded_text = mgr.format_status()
    assert DEGRADED_LOW_MEM in degraded_text
    assert LOW_MEM_MESSAGE in degraded_text

    # Recover once memory pressure clears
    mem_state["avail_phys"] = 2000 * 1048576
    mem_state["avail_pf"] = 3000 * 1048576
    mem_state["load"] = 58
    recovered = mgr.warm()
    assert recovered["ok"] is True
    assert mgr.state == WARM
    assert mgr.degraded_reason == ""
    assert fake._piper is not None and fake._whisper is not None


def test_manual_unload_status_and_win32_working_set_trim(monkeypatch):
    calls: list[tuple] = []

    def fake_get_proc():
        return 42

    def fake_set_ws(hproc, min_sz, max_sz):
        calls.append(("SetProcessWorkingSetSize", hproc, min_sz, max_sz))
        return 1

    def fake_empty_ws(hproc):
        calls.append(("K32EmptyWorkingSet", hproc))
        return 1

    fake_k32 = SimpleNamespace(
        GetCurrentProcess=fake_get_proc,
        SetProcessWorkingSetSize=fake_set_ws,
        K32EmptyWorkingSet=fake_empty_ws,
    )
    monkeypatch.setattr(voice_lifecycle.ctypes, "WinDLL", lambda *a, **kw: fake_k32)
    monkeypatch.setattr(voice_lifecycle.sys, "platform", "win32")

    assert trim_working_set() is True
    assert calls[0][0] == "SetProcessWorkingSetSize" and calls[0][1] == 42
    assert calls[1] == ("K32EmptyWorkingSet", 42)

    fake = FakeVoiceIO()
    with VoiceLifecycleManager(fake, memory_probe=_healthy_probe) as mgr:
        cold_text = mgr.format_status()
        assert "state=COLD" in cold_text
        assert "piper=cold" in cold_text

        mgr.warm()
        snap = mgr.status()
        assert snap["state"] == WARM
        assert snap["piper_loaded"] is True
        assert snap["whisper_loaded"] is True
        assert snap["warm_count"] == 1
        assert snap["watcher_running"] is True
        assert snap["headroom"]["avail_pagefile_mib"] == 4096.0

        warm_text = mgr.format_status()
        assert "state=WARM" in warm_text
        assert "piper=warm" in warm_text
        assert "whisper=warm" in warm_text
        assert "commit_avail=4096 MiB" in warm_text

        res = mgr.unload()
        assert res["ok"] is True
        assert res["unloaded"] is True
        assert res["state"] == COLD
        assert mgr.unload_count == 1
        assert len(calls) >= 4

        again = mgr.unload()
        assert again["unloaded"] is False
        assert mgr.unload_count == 1

    # Barge-in passthrough & thread-safe status check
    errors: list[Exception] = []

    def reader():
        try:
            for _ in range(20):
                mgr.status()
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    t = threading.Thread(target=reader)
    t.start()
    mgr.stop_playback()
    t.join(timeout=1.0)
    assert not errors
    assert fake.stop_playback_calls == 1
