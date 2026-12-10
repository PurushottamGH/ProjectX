"""Lazy voice model lifecycle manager and 8 GB commit-headroom guard.

Wraps :class:`xaip_bridge.voice_io.VoiceIO` with explicit lifecycle states
(``COLD``, ``WARMING``, ``WARM``, ``UNLOADING``, ``DEGRADED_LOW_MEM``),
Win32 ``GlobalMemoryStatusEx`` commit/RAM headroom checks before loading
Piper or faster-whisper, automatic idle unloading after inactivity, and
Win32 working-set trimming on unload.
"""

from __future__ import annotations

import ctypes
import gc
import inspect
import os
import sys
import threading
import time
from ctypes import wintypes
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Callable

from xaip_bridge.voice_io import VoiceIO, rss_mib

BYTES_PER_MIB = 1048576.0
DEFAULT_IDLE_TIMEOUT_S = 180.0
IDLE_TIMEOUT_ENV = "XAIP_BRIDGE_VOICE_IDLE_SECONDS"
DEFAULT_MIN_AVAIL_PAGEFILE_MIB = 450.0
DEFAULT_MIN_AVAIL_PHYS_MIB = 250.0
LOW_MEM_MESSAGE = "Memory is tight right now; staying in text mode."

_UNSET = object()


class VoiceState(StrEnum):
    """Explicit lifecycle states for the lazy voice subsystem."""

    COLD = "COLD"
    WARMING = "WARMING"
    WARM = "WARM"
    UNLOADING = "UNLOADING"
    DEGRADED_LOW_MEM = "DEGRADED_LOW_MEM"


COLD = VoiceState.COLD.value
WARMING = VoiceState.WARMING.value
WARM = VoiceState.WARM.value
UNLOADING = VoiceState.UNLOADING.value
DEGRADED_LOW_MEM = VoiceState.DEGRADED_LOW_MEM.value
VALID_STATES = frozenset(state.value for state in VoiceState)


class MEMORYSTATUSEX(ctypes.Structure):
    """Win32 MEMORYSTATUSEX structure for ``GlobalMemoryStatusEx``."""

    _fields_ = [
        ("dwLength", wintypes.DWORD),
        ("dwMemoryLoad", wintypes.DWORD),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


@dataclass
class MemoryHeadroom:
    """Snapshot of physical and commit memory headroom in MiB."""

    avail_phys_mib: float
    avail_pagefile_mib: float
    memory_load_pct: float
    total_phys_mib: float
    ok: bool
    reason: str = ""


def _evaluate_headroom(
    *,
    avail_phys_mib: float,
    avail_pagefile_mib: float,
    memory_load_pct: float,
    total_phys_mib: float,
    min_avail_pagefile_mib: float,
    min_avail_phys_mib: float,
    forced_ok: bool | None = None,
    forced_reason: str = "",
) -> MemoryHeadroom:
    reasons: list[str] = []
    if avail_pagefile_mib < min_avail_pagefile_mib:
        reasons.append(
            f"low commit headroom ({avail_pagefile_mib:.1f} MiB < {min_avail_pagefile_mib:.1f} MiB)"
        )
    if avail_phys_mib < min_avail_phys_mib:
        reasons.append(
            f"low physical RAM ({avail_phys_mib:.1f} MiB < {min_avail_phys_mib:.1f} MiB)"
        )
    threshold_ok = not reasons
    ok = threshold_ok if forced_ok is None else (bool(forced_ok) and threshold_ok)
    if ok:
        reason = forced_reason or "ok"
    elif reasons:
        reason = "; ".join(reasons)
    else:
        reason = forced_reason or "memory headroom check failed"
    return MemoryHeadroom(
        avail_phys_mib=round(float(avail_phys_mib), 2),
        avail_pagefile_mib=round(float(avail_pagefile_mib), 2),
        memory_load_pct=round(float(memory_load_pct), 1),
        total_phys_mib=round(float(total_phys_mib), 2),
        ok=ok,
        reason=reason,
    )


def _probe_takes_buffer(memory_probe: Callable[..., Any]) -> bool:
    try:
        sig = inspect.signature(memory_probe)
    except (TypeError, ValueError):
        return False
    positional = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    required = [p for p in positional if p.default is inspect.Parameter.empty]
    return len(required) == 1


def _coerce_probe_result(
    raw: Any,
    min_avail_pagefile_mib: float,
    min_avail_phys_mib: float,
) -> MemoryHeadroom:
    if isinstance(raw, MemoryHeadroom):
        return _evaluate_headroom(
            avail_phys_mib=raw.avail_phys_mib,
            avail_pagefile_mib=raw.avail_pagefile_mib,
            memory_load_pct=raw.memory_load_pct,
            total_phys_mib=raw.total_phys_mib,
            min_avail_pagefile_mib=min_avail_pagefile_mib,
            min_avail_phys_mib=min_avail_phys_mib,
            forced_ok=raw.ok,
            forced_reason=raw.reason,
        )
    if isinstance(raw, dict):
        if "avail_phys_mib" in raw or "avail_pagefile_mib" in raw:
            avail_phys = float(raw.get("avail_phys_mib", 0.0))
            avail_pf = float(raw.get("avail_pagefile_mib", 0.0))
            total_phys = float(raw.get("total_phys_mib", 0.0))
            load_pct = float(raw.get("memory_load_pct", 0.0))
        else:
            avail_phys = float(raw.get("ullAvailPhys", 0)) / BYTES_PER_MIB
            avail_pf = float(raw.get("ullAvailPageFile", 0)) / BYTES_PER_MIB
            total_phys = float(raw.get("ullTotalPhys", 0)) / BYTES_PER_MIB
            load_pct = float(raw.get("dwMemoryLoad", 0.0))
        forced_ok = raw["ok"] if "ok" in raw else None
        forced_reason = str(raw.get("reason", ""))
        return _evaluate_headroom(
            avail_phys_mib=avail_phys,
            avail_pagefile_mib=avail_pf,
            memory_load_pct=load_pct,
            total_phys_mib=total_phys,
            min_avail_pagefile_mib=min_avail_pagefile_mib,
            min_avail_phys_mib=min_avail_phys_mib,
            forced_ok=forced_ok,
            forced_reason=forced_reason,
        )
    if hasattr(raw, "ullAvailPhys") or hasattr(raw, "ullAvailPageFile"):
        return _evaluate_headroom(
            avail_phys_mib=float(getattr(raw, "ullAvailPhys", 0)) / BYTES_PER_MIB,
            avail_pagefile_mib=float(getattr(raw, "ullAvailPageFile", 0)) / BYTES_PER_MIB,
            memory_load_pct=float(getattr(raw, "dwMemoryLoad", 0.0)),
            total_phys_mib=float(getattr(raw, "ullTotalPhys", 0)) / BYTES_PER_MIB,
            min_avail_pagefile_mib=min_avail_pagefile_mib,
            min_avail_phys_mib=min_avail_phys_mib,
        )
    if hasattr(raw, "avail_phys_mib") or hasattr(raw, "avail_pagefile_mib"):
        return _evaluate_headroom(
            avail_phys_mib=float(getattr(raw, "avail_phys_mib", 0.0)),
            avail_pagefile_mib=float(getattr(raw, "avail_pagefile_mib", 0.0)),
            memory_load_pct=float(getattr(raw, "memory_load_pct", 0.0)),
            total_phys_mib=float(getattr(raw, "total_phys_mib", 0.0)),
            min_avail_pagefile_mib=min_avail_pagefile_mib,
            min_avail_phys_mib=min_avail_phys_mib,
            forced_ok=getattr(raw, "ok", None),
            forced_reason=str(getattr(raw, "reason", "")),
        )
    return MemoryHeadroom(
        avail_phys_mib=0.0,
        avail_pagefile_mib=0.0,
        memory_load_pct=0.0,
        total_phys_mib=0.0,
        ok=False,
        reason="unsupported memory probe payload",
    )


def check_memory_headroom(
    min_avail_pagefile_mib: float = DEFAULT_MIN_AVAIL_PAGEFILE_MIB,
    min_avail_phys_mib: float = DEFAULT_MIN_AVAIL_PHYS_MIB,
    memory_probe: Callable[..., Any] | None = None,
) -> MemoryHeadroom:
    """Measure available commit (pagefile) and physical RAM headroom.

    Uses Win32 ``kernel32.GlobalMemoryStatusEx`` via ``ctypes`` when
    ``memory_probe`` is omitted. Never raises into the conversation loop.
    """
    try:
        if memory_probe is not None:
            if _probe_takes_buffer(memory_probe):
                status = MEMORYSTATUSEX()
                status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
                ok = memory_probe(ctypes.pointer(status))
                if not ok:
                    return MemoryHeadroom(
                        avail_phys_mib=0.0,
                        avail_pagefile_mib=0.0,
                        memory_load_pct=0.0,
                        total_phys_mib=0.0,
                        ok=False,
                        reason="GlobalMemoryStatusEx probe returned False",
                    )
                return _coerce_probe_result(
                    status, min_avail_pagefile_mib, min_avail_phys_mib
                )
            raw = memory_probe()
            return _coerce_probe_result(raw, min_avail_pagefile_mib, min_avail_phys_mib)

        if sys.platform != "win32":
            return MemoryHeadroom(
                avail_phys_mib=0.0,
                avail_pagefile_mib=0.0,
                memory_load_pct=0.0,
                total_phys_mib=0.0,
                ok=False,
                reason="Win32 GlobalMemoryStatusEx unavailable on this platform",
            )

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        gms = getattr(kernel32, "GlobalMemoryStatusEx", None)
        if gms is None:
            return MemoryHeadroom(
                avail_phys_mib=0.0,
                avail_pagefile_mib=0.0,
                memory_load_pct=0.0,
                total_phys_mib=0.0,
                ok=False,
                reason="GlobalMemoryStatusEx not exported by kernel32",
            )
        try:
            gms.argtypes = [ctypes.POINTER(MEMORYSTATUSEX)]
            gms.restype = wintypes.BOOL
        except (AttributeError, TypeError):
            pass

        status = MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if not gms(ctypes.pointer(status)):
            err = ctypes.get_last_error()
            return MemoryHeadroom(
                avail_phys_mib=0.0,
                avail_pagefile_mib=0.0,
                memory_load_pct=0.0,
                total_phys_mib=0.0,
                ok=False,
                reason=f"GlobalMemoryStatusEx failed (winerror={err})",
            )
        return _coerce_probe_result(status, min_avail_pagefile_mib, min_avail_phys_mib)
    except Exception as error:  # noqa: BLE001 - guard must degrade safely
        return MemoryHeadroom(
            avail_phys_mib=0.0,
            avail_pagefile_mib=0.0,
            memory_load_pct=0.0,
            total_phys_mib=0.0,
            ok=False,
            reason=f"memory probe failed: {error}",
        )


def trim_working_set() -> bool:
    """Trim current process working set pages via Win32 ctypes.

    Invokes ``SetProcessWorkingSetSize(hProc, -1, -1)`` and
    ``K32EmptyWorkingSet(hProc)`` / ``psapi.EmptyWorkingSet(hProc)``.
    Never raises; returns ``True`` when at least one trim call succeeds.
    """
    if sys.platform != "win32":
        return False
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        h_proc = kernel32.GetCurrentProcess()
        trimmed = False

        set_ws = getattr(kernel32, "SetProcessWorkingSetSize", None)
        if set_ws is not None:
            try:
                set_ws.argtypes = [wintypes.HANDLE, ctypes.c_size_t, ctypes.c_size_t]
                set_ws.restype = wintypes.BOOL
            except (AttributeError, TypeError):
                pass
            if set_ws(h_proc, ctypes.c_size_t(-1), ctypes.c_size_t(-1)):
                trimmed = True

        empty_ws = getattr(kernel32, "K32EmptyWorkingSet", None)
        if empty_ws is None:
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            empty_ws = getattr(psapi, "EmptyWorkingSet", None)
        if empty_ws is not None:
            try:
                empty_ws.argtypes = [wintypes.HANDLE]
                empty_ws.restype = wintypes.BOOL
            except (AttributeError, TypeError):
                pass
            if empty_ws(h_proc):
                trimmed = True

        return trimmed
    except Exception:
        return False


def _resolve_idle_timeout(idle_timeout_s: float | None) -> float:
    if idle_timeout_s is not None:
        return max(0.0, float(idle_timeout_s))
    raw = os.environ.get(IDLE_TIMEOUT_ENV, "").strip()
    if raw:
        try:
            return max(0.0, float(raw))
        except ValueError:
            pass
    return DEFAULT_IDLE_TIMEOUT_S


def _compute_poll_interval(idle_timeout_s: float) -> float:
    if idle_timeout_s <= 0.0:
        return 1.0
    if idle_timeout_s < 1.0:
        return max(0.005, min(0.015, idle_timeout_s / 15.0))
    return max(0.05, min(1.0, idle_timeout_s / 10.0))


class VoiceLifecycleManager:
    """Thread-safe lazy lifecycle manager and 8 GB commit guard for ``VoiceIO``."""

    def __init__(
        self,
        voice_io: VoiceIO | None = None,
        idle_timeout_s: float | None = None,
        min_avail_pagefile_mib: float = DEFAULT_MIN_AVAIL_PAGEFILE_MIB,
        min_avail_phys_mib: float = DEFAULT_MIN_AVAIL_PHYS_MIB,
        memory_probe: Callable[..., Any] | None = None,
        trim_fn: Callable[[], Any] | None = None,
        clock: Callable[[], float] | None = None,
        start_watcher: bool = True,
    ) -> None:
        self._voice = voice_io if voice_io is not None else VoiceIO()
        self._lock = threading.RLock()
        self._state: str = COLD
        self._idle_timeout_s: float = _resolve_idle_timeout(idle_timeout_s)
        self._poll_interval: float = _compute_poll_interval(self._idle_timeout_s)
        self._min_avail_pagefile_mib = float(min_avail_pagefile_mib)
        self._min_avail_phys_mib = float(min_avail_phys_mib)
        self._memory_probe = memory_probe
        self._trim_fn = trim_fn
        self._clock = clock

        self._last_used_monotonic: float | None = None
        self._warm_count: int = 0
        self._unload_count: int = 0
        self._degraded_reason: str = ""
        self._last_message: str = ""
        self._last_headroom: MemoryHeadroom | None = None

        self._stop_event = threading.Event()
        self._watcher: threading.Thread | None = None
        if start_watcher:
            self.start()

    # -- context manager / watcher control --------------------------------
    def __enter__(self) -> VoiceLifecycleManager:
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def start(self) -> None:
        """Start the background daemon idle watcher if not already running."""
        with self._lock:
            if self._watcher is not None and self._watcher.is_alive():
                return
            self._stop_event.clear()
            thread = threading.Thread(
                target=self._watch_idle,
                name="xaip-voice-idle-watcher",
                daemon=True,
            )
            self._watcher = thread
            thread.start()

    def stop(self, timeout: float | None = 1.0) -> None:
        """Stop the background idle watcher cleanly without unloading models."""
        self._stop_event.set()
        with self._lock:
            watcher = self._watcher
            self._watcher = None
        if watcher is not None and watcher is not threading.current_thread():
            watcher.join(timeout=timeout)

    def close(self, timeout: float | None = 1.0) -> None:
        """Stop the background idle watcher and unload any resident models."""
        self.stop(timeout=timeout)
        with self._lock:
            if self._state in {WARM, WARMING} or self._has_any_loaded_model():
                self._unload_locked(reason="close")

    def _watch_idle(self) -> None:
        while not self._stop_event.wait(self._poll_interval):
            if self._idle_timeout_s <= 0.0:
                continue
            try:
                self._unload_if_idle()
            except Exception:  # noqa: BLE001 - the watcher must never die silently
                continue

    def maybe_unload_idle(self) -> bool:
        """Unload resident voice models iff the idle timeout has elapsed.

        Public polling hook for hosts without a live watcher thread (HUD/tray
        loop): returns True exactly when this call unloaded the models.
        Never raises.
        """
        try:
            if self._idle_timeout_s <= 0.0:
                return False
            return bool(self._unload_if_idle())
        except Exception:  # noqa: BLE001 - polling must never break the host loop
            return False

    def _unload_if_idle(self) -> bool:
        with self._lock:
            if self._last_used_monotonic is None:
                return False
            if self._state != WARM and not self._has_any_loaded_model():
                return False
            if (self._now() - self._last_used_monotonic) < self._idle_timeout_s:
                return False
            self._unload_locked(reason="idle_timeout")
            return True

    # -- properties & clock -----------------------------------------------
    def _now(self) -> float:
        return float(self._clock()) if self._clock is not None else time.monotonic()

    @property
    def voice_io(self) -> Any:
        return self._voice

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    @property
    def warm_count(self) -> int:
        with self._lock:
            return self._warm_count

    @property
    def unload_count(self) -> int:
        with self._lock:
            return self._unload_count

    @property
    def degraded_reason(self) -> str:
        with self._lock:
            return self._degraded_reason

    @property
    def last_message(self) -> str:
        with self._lock:
            return self._last_message

    @property
    def last_used_monotonic(self) -> float | None:
        with self._lock:
            return self._last_used_monotonic

    @property
    def idle_timeout_s(self) -> float:
        with self._lock:
            return self._idle_timeout_s

    @property
    def is_warm(self) -> bool:
        with self._lock:
            return self._state == WARM

    @property
    def is_cold(self) -> bool:
        with self._lock:
            return self._state == COLD

    @property
    def model_dir(self) -> Path:
        return Path(getattr(self._voice, "model_dir", ""))

    @property
    def voice_name(self) -> str:
        return str(getattr(self._voice, "voice_name", ""))

    @property
    def piper_model(self) -> Path:
        return self._voice.piper_model

    @property
    def whisper_dir(self) -> Path:
        return self._voice.whisper_dir

    # -- internal state helpers -------------------------------------------
    def _is_piper_loaded(self) -> bool:
        return getattr(self._voice, "_piper", None) is not None

    def _is_whisper_loaded(self) -> bool:
        return getattr(self._voice, "_whisper", None) is not None

    def _has_any_loaded_model(self) -> bool:
        return self._is_piper_loaded() or self._is_whisper_loaded()

    def _probe_and_update_headroom(self) -> MemoryHeadroom:
        headroom = check_memory_headroom(
            min_avail_pagefile_mib=self._min_avail_pagefile_mib,
            min_avail_phys_mib=self._min_avail_phys_mib,
            memory_probe=self._memory_probe,
        )
        self._last_headroom = headroom
        return headroom

    def _enter_degraded_locked(self, headroom: MemoryHeadroom) -> dict[str, Any]:
        self._state = DEGRADED_LOW_MEM
        self._degraded_reason = headroom.reason
        self._last_message = LOW_MEM_MESSAGE
        return {
            "status": "degraded_low_mem",
            "text": "",
            "reason": headroom.reason,
            "message": LOW_MEM_MESSAGE,
            "state": DEGRADED_LOW_MEM,
        }

    def _drop_voice_refs(self) -> None:
        if hasattr(self._voice, "unload") and callable(self._voice.unload):
            try:
                self._voice.unload()
            except Exception:
                pass
        if hasattr(self._voice, "_piper"):
            self._voice._piper = None
        if hasattr(self._voice, "_whisper"):
            self._voice._whisper = None

    def _run_with_model(
        self,
        *,
        is_loaded: Callable[[], bool],
        call: Callable[[], Any],
        success_check: Callable[[Any], bool],
        low_mem_return: Callable[[MemoryHeadroom], Any],
    ) -> Any:
        with self._lock:
            if not is_loaded():
                headroom = self._probe_and_update_headroom()
                if not headroom.ok:
                    return low_mem_return(headroom)
                was_warm = (self._state == WARM) and self._has_any_loaded_model()
                self._state = WARMING
                self._degraded_reason = ""
            else:
                was_warm = True
                self._degraded_reason = ""

            try:
                result = call()
                if is_loaded() or success_check(result):
                    self._state = WARM
                    if not was_warm:
                        self._warm_count += 1
                    self._last_used_monotonic = self._now()
                    self._last_message = ""
                else:
                    self._state = WARM if self._has_any_loaded_model() else COLD
                return result
            except Exception:
                self._state = WARM if self._has_any_loaded_model() else COLD
                raise

    # -- public guarded VoiceIO surface -----------------------------------
    def check_headroom(self) -> MemoryHeadroom:
        """Measure and record current memory headroom without loading models."""
        with self._lock:
            return self._probe_and_update_headroom()

    def ready(self) -> dict[str, Any]:
        if hasattr(self._voice, "ready"):
            return self._voice.ready()
        return {
            "piper": self._is_piper_loaded(),
            "whisper": self._is_whisper_loaded(),
            "microphone": False,
        }

    def warm(self, *, piper: bool = True, whisper: bool = True) -> dict[str, Any]:
        """Explicitly warm requested voice models if memory headroom allows."""
        with self._lock:
            need_piper = bool(piper) and not self._is_piper_loaded()
            need_whisper = bool(whisper) and not self._is_whisper_loaded()

            if not need_piper and not need_whisper:
                if self._has_any_loaded_model():
                    self._state = WARM
                    self._last_used_monotonic = self._now()
                    self._degraded_reason = ""
                    self._last_message = "Voice models are already warm."
                    return {
                        "ok": True,
                        "status": "ok",
                        "state": WARM,
                        "message": self._last_message,
                        "reason": "already warm",
                        "piper_loaded": self._is_piper_loaded(),
                        "whisper_loaded": self._is_whisper_loaded(),
                    }

            headroom = self._probe_and_update_headroom()
            if not headroom.ok:
                self._enter_degraded_locked(headroom)
                return {
                    "ok": False,
                    "status": "degraded_low_mem",
                    "state": DEGRADED_LOW_MEM,
                    "message": LOW_MEM_MESSAGE,
                    "reason": headroom.reason,
                    "piper_loaded": self._is_piper_loaded(),
                    "whisper_loaded": self._is_whisper_loaded(),
                }

            was_warm = (self._state == WARM) and self._has_any_loaded_model()
            self._state = WARMING
            self._degraded_reason = ""
            errors: list[str] = []

            if need_piper and hasattr(self._voice, "_load_piper"):
                try:
                    self._voice._load_piper()
                except (OSError, RuntimeError, TypeError, ValueError) as error:
                    errors.append(f"piper: {error}")

            if need_whisper and hasattr(self._voice, "_load_whisper"):
                try:
                    self._voice._load_whisper()
                except (OSError, RuntimeError, TypeError, ValueError) as error:
                    errors.append(f"whisper: {error}")

            piper_ok = self._is_piper_loaded()
            whisper_ok = self._is_whisper_loaded()
            if piper_ok or whisper_ok:
                self._state = WARM
                if not was_warm:
                    self._warm_count += 1
                self._last_used_monotonic = self._now()
                if errors:
                    msg = "; ".join(errors)
                    self._last_message = msg
                    return {
                        "ok": False,
                        "status": "partial",
                        "state": WARM,
                        "message": msg,
                        "reason": msg,
                        "piper_loaded": piper_ok,
                        "whisper_loaded": whisper_ok,
                    }
                self._last_message = "Voice models warm."
                return {
                    "ok": True,
                    "status": "ok",
                    "state": WARM,
                    "message": self._last_message,
                    "reason": "ok",
                    "piper_loaded": piper_ok,
                    "whisper_loaded": whisper_ok,
                }

            self._state = COLD
            msg = "; ".join(errors) if errors else "No voice models loaded."
            self._last_message = msg
            return {
                "ok": False,
                "status": "unavailable",
                "state": COLD,
                "message": msg,
                "reason": msg,
                "piper_loaded": False,
                "whisper_loaded": False,
            }

    def synthesize(self, text: str) -> bytes:
        """Synthesize speech via Piper, checking commit/RAM headroom first."""
        def _on_low_mem(headroom: MemoryHeadroom) -> bytes:
            self._enter_degraded_locked(headroom)
            return b""

        return self._run_with_model(
            is_loaded=self._is_piper_loaded,
            call=lambda: self._voice.synthesize(text),
            success_check=bool,
            low_mem_return=_on_low_mem,
        )

    def transcribe_bytes(self, data: bytes) -> dict[str, Any]:
        """Transcribe WAV bytes via Whisper, checking commit/RAM headroom first."""
        return self._run_with_model(
            is_loaded=self._is_whisper_loaded,
            call=lambda: self._voice.transcribe_bytes(data),
            success_check=lambda res: isinstance(res, dict) and res.get("status") == "ok",
            low_mem_return=self._enter_degraded_locked,
        )

    def transcribe_wav(self, path) -> dict[str, Any]:
        """Transcribe a WAV file, checking memory headroom before warming Whisper."""
        target = Path(path)
        if not target.exists():
            return {"status": "unavailable", "text": "", "reason": "file missing"}
        return self.transcribe_bytes(target.read_bytes())

    def record_utterance(self, seconds: float = 5.0, samplerate: int = 16000):
        """Record push-to-talk audio if memory headroom permits voice capture."""
        with self._lock:
            if not self._is_whisper_loaded():
                headroom = self._probe_and_update_headroom()
                if not headroom.ok:
                    self._enter_degraded_locked(headroom)
                    return None
            if self._state == WARM:
                self._last_used_monotonic = self._now()

        samples = self._voice.record_utterance(seconds, samplerate)

        with self._lock:
            if self._state == WARM:
                self._last_used_monotonic = self._now()
        return samples

    def transcribe_array(self, samples, samplerate: int = 16000) -> dict[str, Any]:
        """Transcribe float32 PCM samples, checking commit/RAM headroom first."""
        with self._lock:
            if samples is None:
                if not self._is_whisper_loaded():
                    headroom = self._probe_and_update_headroom()
                    if not headroom.ok:
                        return self._enter_degraded_locked(headroom)
                return {"status": "unavailable", "text": "", "reason": "no microphone"}
            return self._run_with_model(
                is_loaded=self._is_whisper_loaded,
                call=lambda: self._voice.transcribe_array(samples, samplerate),
                success_check=lambda res: isinstance(res, dict) and res.get("status") == "ok",
                low_mem_return=self._enter_degraded_locked,
            )

    def transcribe(
        self,
        source=_UNSET,
        *,
        seconds: float = 5.0,
        samplerate: int = 16000,
    ) -> dict[str, Any]:
        """Convenience wrapper for recording or transcribing bytes/path/samples."""
        if source is _UNSET:
            samples = self.record_utterance(seconds=seconds, samplerate=samplerate)
            if samples is None and self.state == DEGRADED_LOW_MEM:
                with self._lock:
                    return {
                        "status": "degraded_low_mem",
                        "text": "",
                        "reason": self._degraded_reason,
                        "message": LOW_MEM_MESSAGE,
                        "state": DEGRADED_LOW_MEM,
                    }
            return self.transcribe_array(samples, samplerate=samplerate)
        if source is None:
            return self.transcribe_array(None, samplerate=samplerate)
        if isinstance(source, (bytes, bytearray)):
            return self.transcribe_bytes(bytes(source))
        if isinstance(source, (str, os.PathLike)):
            return self.transcribe_wav(source)
        return self.transcribe_array(source, samplerate=samplerate)

    def play_wav_bytes(self, data: bytes) -> bool:
        """Play WAV bytes without holding the lifecycle lock during blocking I/O."""
        if not data:
            return False
        with self._lock:
            if self._state == WARM:
                self._last_used_monotonic = self._now()
        played = bool(self._voice.play_wav_bytes(data))
        if played:
            with self._lock:
                if self._state == WARM:
                    self._last_used_monotonic = self._now()
        return played

    def stop_playback(self) -> None:
        """Immediately halt playback for low-latency barge-in."""
        self._voice.stop_playback()

    # -- unload & status --------------------------------------------------
    def unload(self, reason: str = "manual") -> dict[str, Any]:
        """Drop all Piper/Whisper references, collect garbage, and trim working set."""
        with self._lock:
            return self._unload_locked(reason=reason)

    def _unload_locked(self, reason: str = "manual") -> dict[str, Any]:
        had_piper = self._is_piper_loaded()
        had_whisper = self._is_whisper_loaded()
        was_active = self._state in {WARM, WARMING} or had_piper or had_whisper

        if not was_active:
            if self._state == DEGRADED_LOW_MEM:
                self._state = COLD
                self._degraded_reason = ""
                self._last_message = ""
            self._drop_voice_refs()
            return {
                "ok": True,
                "status": "already_cold",
                "state": self._state,
                "unloaded": False,
                "piper_unloaded": False,
                "whisper_unloaded": False,
                "trimmed": False,
                "unload_count": self._unload_count,
                "reason": reason,
                "message": "Voice models are already cold.",
            }

        self._state = UNLOADING
        try:
            self._drop_voice_refs()

            gc.collect()
            trim_fn = self._trim_fn if self._trim_fn is not None else trim_working_set
            trimmed = True
            try:
                result = trim_fn()
                if result is not None:
                    trimmed = bool(result)
            except Exception:
                trimmed = False

            self._unload_count += 1
            self._degraded_reason = ""
            self._last_message = f"Voice models unloaded ({reason})."
            return {
                "ok": True,
                "status": "unloaded",
                "state": COLD,
                "unloaded": True,
                "piper_unloaded": had_piper,
                "whisper_unloaded": had_whisper,
                "trimmed": trimmed,
                "unload_count": self._unload_count,
                "reason": reason,
                "message": self._last_message,
            }
        finally:
            self._state = COLD

    def status(self, *, refresh_memory: bool = False) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of voice lifecycle state."""
        with self._lock:
            if refresh_memory:
                self._probe_and_update_headroom()
            idle_seconds: float | None = None
            if self._last_used_monotonic is not None:
                idle_seconds = round(max(0.0, self._now() - self._last_used_monotonic), 3)
            watcher_running = self._watcher is not None and self._watcher.is_alive()
            headroom_dict = (
                asdict(self._last_headroom) if self._last_headroom is not None else None
            )
            return {
                "state": self._state,
                "piper_loaded": self._is_piper_loaded(),
                "whisper_loaded": self._is_whisper_loaded(),
                "warm_count": self._warm_count,
                "unload_count": self._unload_count,
                "degraded_reason": self._degraded_reason,
                "last_message": self._last_message,
                "last_used_monotonic": self._last_used_monotonic,
                "idle_seconds": idle_seconds,
                "idle_timeout_s": self._idle_timeout_s,
                "watcher_running": watcher_running,
                "rss_mib": rss_mib(),
                "headroom": headroom_dict,
            }

    def format_status(self, *, refresh_memory: bool = False) -> str:
        """Format lifecycle telemetry as a human-readable line for ``/voice status``."""
        snap = self.status(refresh_memory=refresh_memory)
        piper_lbl = "warm" if snap["piper_loaded"] else "cold"
        whisper_lbl = "warm" if snap["whisper_loaded"] else "cold"
        parts = [
            f"state={snap['state']}",
            f"piper={piper_lbl}",
            f"whisper={whisper_lbl}",
            f"warm_count={snap['warm_count']}",
            f"unload_count={snap['unload_count']}",
        ]
        if snap["idle_seconds"] is not None:
            parts.append(f"idle={snap['idle_seconds']:.1f}/{snap['idle_timeout_s']:.1f}s")
        else:
            parts.append(f"idle_timeout={snap['idle_timeout_s']:.1f}s")
        parts.append(f"rss={snap['rss_mib']:.1f} MiB")

        headroom = snap.get("headroom")
        if headroom is None and self._memory_probe is None:
            headroom = asdict(
                check_memory_headroom(
                    min_avail_pagefile_mib=self._min_avail_pagefile_mib,
                    min_avail_phys_mib=self._min_avail_phys_mib,
                )
            )
        if isinstance(headroom, dict):
            parts.append(
                f"ram={headroom['avail_phys_mib']:.0f}/{headroom['total_phys_mib']:.0f} MiB"
            )
            parts.append(f"commit_avail={headroom['avail_pagefile_mib']:.0f} MiB")
            parts.append(f"load={headroom['memory_load_pct']:.0f}%")

        if snap["degraded_reason"]:
            parts.append(f"degraded={snap['degraded_reason']}")
        if snap["last_message"]:
            parts.append(f"msg={snap['last_message']!r}")
        return "voice     : " + " | ".join(parts)
