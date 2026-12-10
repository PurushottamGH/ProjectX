"""Natural offline ears and voice.

Piper ONNX (CPU, AVX2) for speech out, faster-whisper ``tiny.en`` for speech in.
No ffmpeg binary is required: PyAV ships its own decoders and we prefer raw
PCM/WAV in memory.
"""

from __future__ import annotations

import ctypes
import io
import os
import threading
import wave
from ctypes import wintypes
from pathlib import Path

MODEL_DIR = Path(
    os.environ.get("XAIP_BRIDGE_MODELS", str(Path.home() / ".venv" / "models"))
)
PIPER_VOICE = os.environ.get("XAIP_BRIDGE_PIPER_VOICE", "en_US-lessac-medium")

# --- process telemetry ---------------------------------------------------
class _PMC(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _memory_probe():
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    function = getattr(kernel32, "K32GetProcessMemoryInfo", None)
    if function is None:
        function = ctypes.WinDLL("psapi").GetProcessMemoryInfo
    function.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PMC), wintypes.DWORD]
    function.restype = wintypes.BOOL
    return kernel32, function


def rss_mib() -> float:
    """Current process working set in MiB (telemetry only, never a gate)."""
    try:
        kernel32, function = _memory_probe()
        counters = _PMC()
        counters.cb = ctypes.sizeof(_PMC)
        function(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb)
        return round(counters.WorkingSetSize / 1048576, 1)
    except Exception:
        return 0.0


# --- natural reply realization -------------------------------------------
def _leaf(value: str) -> str:
    return Path(str(value).replace("\\", "/")).name


def _parent(value: str) -> str:
    return Path(str(value).replace("\\", "/")).parent.name


def _join_names(names: list[str]) -> str:
    unique = list(dict.fromkeys(name for name in names if name))
    if not unique:
        return ""
    if len(unique) == 1:
        return unique[0]
    if len(unique) == 2:
        return f"{unique[0]} and {unique[1]}"
    return ", ".join(unique[:-1]) + f" and {unique[-1]}"


def _changes(result: dict) -> list[dict]:
    """Flatten Ring 0's ``result[].changes[]`` into one list of change records.

    The kernel wraps mutations one level down (a task entry carries
    ``before_score``/``after_score``/``changes``); older flat entries are
    accepted too so the replayer never depends on a single shape.
    """
    changes: list[dict] = []
    for entry in result.get("result") or []:
        if not isinstance(entry, dict):
            continue
        nested = entry.get("changes")
        if isinstance(nested, list):
            changes.extend(
                item for item in nested if isinstance(item, dict) and item.get("kind")
            )
        elif entry.get("kind"):
            changes.append(entry)
    return changes


def realize_reply(result: dict, intent: str = "", spoken_hint: str = "") -> str:
    """Turn verified Ring 0 JSON into one warm spoken sentence.

    Only fields actually present in ``result`` are used; nothing is invented.
    """
    if spoken_hint:
        return spoken_hint

    status = result.get("status")

    if status == "confirmation_required":
        return result.get("message") or "That one needs your explicit confirm."

    if status == "undone":
        return "Undone. That change is reversed."

    if status in {"failed", "error"}:
        message = result.get("message") or "it didn't go through"
        return f"That didn't work: {message}."

    if status == "planned":
        return "I checked that. Nothing has changed yet."

    changes = _changes(result)
    if changes:
        hint = " Say undo if you didn't want that."
        kinds = {change.get("kind") for change in changes}

        if kinds == {"copy"}:
            names = _join_names([_leaf(change.get("source", "")) for change in changes])
            folders = {
                _parent(change.get("destination", ""))
                for change in changes
                if change.get("destination")
            }
            if names and len(folders) == 1:
                return f"Copied {names} into {folders.pop()}.{hint}"

        if kinds == {"move"}:
            names = _join_names([_leaf(change.get("source", "")) for change in changes])
            folders = {
                _parent(change.get("destination", ""))
                for change in changes
                if change.get("destination")
            }
            if names and len(folders) == 1:
                return f"Moved {names} into {folders.pop()}.{hint}"

        if kinds == {"rename"} and len(changes) == 1:
            change = changes[0]
            source = _leaf(change.get("source", ""))
            destination = _leaf(change.get("destination", ""))
            if source and destination:
                return f"Renamed {source} to {destination}.{hint}"

        if len(changes) == 1:
            change = changes[0]
            source = _leaf(change.get("source", "")) if change.get("source") else ""
            destination = change.get("destination", "")
            dest_name = _parent(destination) if destination else ""
            if source and dest_name:
                return f"Done: {source} is now in {dest_name}.{hint}"
        return f"Made {len(changes)} changes.{hint}"

    if status == "completed":
        if intent in {"copy", "move", "rename", "report"}:
            return "Done. Say undo if you didn't want that."
        return "Done."

    return "Done."


class VoiceIO:
    """Lazy-loading Piper + faster-whisper wrapper with graceful degradation."""

    def __init__(self, voice_name: str = PIPER_VOICE, model_dir: Path | None = None):
        self.model_dir = Path(model_dir or MODEL_DIR)
        self.voice_name = voice_name
        self._piper = None
        self._whisper = None
        self._lock = threading.Lock()
        self._model_lock = threading.RLock()
        self._stop = threading.Event()
        # Warm the audio backend once, at construction. Barge-in must never pay
        # a cold import inside its 80 ms cutoff window.
        self._sd = None
        self._np = None
        self._warm_audio()

    def _warm_audio(self) -> None:
        try:
            import numpy
            import sounddevice

            self._np = numpy
            self._sd = sounddevice
        except Exception:
            self._sd = None
            self._np = None

    # -- model paths -----------------------------------------------------
    @property
    def piper_model(self) -> Path:
        return self.model_dir / "piper" / f"{self.voice_name}.onnx"

    @property
    def whisper_dir(self) -> Path:
        return self.model_dir / "whisper-tiny.en"

    def ready(self) -> dict:
        return {
            "piper": self.piper_model.exists(),
            "whisper": (self.whisper_dir / "model.bin").exists(),
            "microphone": self._microphone_available(),
        }

    def loaded(self) -> dict[str, bool]:
        """Return whether Piper and faster-whisper models are currently loaded."""
        with self._model_lock:
            return {
                "piper": self._piper is not None,
                "whisper": self._whisper is not None,
            }

    def unload(self) -> dict[str, bool]:
        """Drop loaded Piper and faster-whisper model references."""
        with self._model_lock:
            had_piper = self._piper is not None
            had_whisper = self._whisper is not None
            self._piper = None
            self._whisper = None
            return {"piper": had_piper, "whisper": had_whisper}

    def _microphone_available(self) -> bool:
        if self._sd is None:
            return False
        try:
            return bool(self._sd.query_devices())
        except Exception:
            return False

    # -- text to speech --------------------------------------------------
    def _load_piper(self):
        with self._model_lock:
            if self._piper is None:
                import json

                import onnxruntime
                from piper import PiperVoice
                from piper.config import PiperConfig

                options = onnxruntime.SessionOptions()
                options.intra_op_num_threads = 1
                options.inter_op_num_threads = 1
                options.enable_cpu_mem_arena = False
                options.enable_mem_pattern = False
                config_path = self.piper_model.with_suffix(".onnx.json")
                config = PiperConfig.from_dict(json.loads(config_path.read_text(encoding="utf-8")))
                if getattr(config.phoneme_type, "value", config.phoneme_type) not in {"espeak", "text"}:
                    raise ValueError("This voice needs a phonemizer outside the local voice bundle")
                self._piper = PiperVoice(
                    config=config,
                    session=onnxruntime.InferenceSession(
                        str(self.piper_model), sess_options=options, providers=["CPUExecutionProvider"]),
                )
            return self._piper

    def synthesize(self, text: str) -> bytes:
        """Return a complete 22.05 kHz mono WAV in memory."""
        voice = self._load_piper()
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as handle:
            voice.synthesize_wav(text, handle)
        return buffer.getvalue()

    # -- speech to text --------------------------------------------------
    def _load_whisper(self):
        with self._model_lock:
            if self._whisper is None:
                from faster_whisper import WhisperModel

                device = os.environ.get("XAIP_BRIDGE_WHISPER_DEVICE", "cpu")
                compute = os.environ.get("XAIP_BRIDGE_WHISPER_COMPUTE", "int8")
                self._whisper = WhisperModel(
                    str(self.whisper_dir), device=device, compute_type=compute,
                    local_files_only=True, cpu_threads=2
                )
            return self._whisper

    def transcribe_bytes(self, data: bytes) -> dict:
        if not (self.whisper_dir / "model.bin").exists():
            return {"status": "unavailable", "text": "", "reason": "model missing"}
        try:
            model = self._load_whisper()
            segments, info = model.transcribe(io.BytesIO(data), language="en", beam_size=1)
            text = " ".join(segment.text.strip() for segment in segments).strip()
            return {
                "status": "ok",
                "text": text,
                "language": getattr(info, "language", "en"),
                "duration": getattr(info, "duration", 0.0),
            }
        except Exception as error:  # noqa: BLE001 - degrade, never crash the loop
            return {"status": "failed", "text": "", "reason": str(error)}

    def transcribe_wav(self, path) -> dict:
        path = Path(path)
        if not path.exists():
            return {"status": "unavailable", "text": "", "reason": "file missing"}
        return self.transcribe_bytes(path.read_bytes())

    # -- playback --------------------------------------------------------
    def play_wav_bytes(self, data: bytes) -> bool:
        if self._sd is None or self._np is None:
            return False
        try:
            np, sd = self._np, self._sd
            with wave.open(io.BytesIO(data)) as handle:
                rate = handle.getframerate()
                channels = handle.getnchannels()
                frames = handle.readframes(handle.getnframes())
            audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
            if channels > 1:
                audio = audio.reshape(-1, channels)
            self._stop.clear()
            with self._lock:
                sd.play(audio, rate)
                sd.wait()
            return True
        except Exception:
            return False

    def stop_playback(self) -> None:
        """Barge-in: cut audio immediately."""
        self._stop.set()
        if self._sd is not None:
            try:
                self._sd.stop()
            except Exception:
                pass

    # -- microphone ------------------------------------------------------
    def record_utterance(self, seconds: float = 5.0, samplerate: int = 16000):
        """Capture one push-to-talk utterance. Returns float32 mono array or None."""
        if self._sd is None or self._np is None:
            return None
        try:
            np, sd = self._np, self._sd
            frames = int(seconds * samplerate)
            recording = sd.rec(frames, samplerate=samplerate, channels=1, dtype="float32")
            sd.wait()
            return np.asarray(recording).reshape(-1)
        except Exception:
            return None

    def transcribe_array(self, samples, samplerate: int = 16000) -> dict:
        if samples is None:
            return {"status": "unavailable", "text": "", "reason": "no microphone"}
        if self._np is None:
            return {"status": "unavailable", "text": "", "reason": "numpy missing"}
        try:
            np = self._np
            buffer = io.BytesIO()
            pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2").tobytes()
            with wave.open(buffer, "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(samplerate)
                handle.writeframes(pcm)
            return self.transcribe_bytes(buffer.getvalue())
        except Exception as error:  # noqa: BLE001
            return {"status": "failed", "text": "", "reason": str(error)}
