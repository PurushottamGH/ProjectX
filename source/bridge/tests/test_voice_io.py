"""Real Piper TTS + faster-whisper loopback, plus natural reply realization.

Marked ``audio``: needs the downloaded models, so it is excluded from the
15-second core gate and run separately.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from xaip_bridge.fuzzy_router import ConversationState, FuzzyRouter
from xaip_bridge.voice_io import (
    MODEL_DIR,
    VoiceIO,
    realize_reply,
    rss_mib,
)

PIPER_MODEL = MODEL_DIR / "piper" / "en_US-lessac-medium.onnx"
WHISPER_DIR = MODEL_DIR / "whisper-tiny.en"

requires_models = pytest.mark.skipif(
    not (PIPER_MODEL.exists() and (WHISPER_DIR / "model.bin").exists()),
    reason="Piper or faster-whisper model not downloaded",
)


def test_realize_reply_strips_full_paths_and_json():
    reply = realize_reply(
        {
            "status": "completed",
            "success": True,
            "tx_id": "tx-1",
            "result": [
                {
                    "kind": "copy",
                    "source": "sample.txt",
                    "destination": r"C:\Users\Example\Desktop\ProjectX_VoiceTest\VoiceCopies\sample.txt",
                }
            ],
        },
        intent="copy",
    )
    assert "sample.txt" in reply
    assert "VoiceCopies" in reply
    assert "C:\\Users" not in reply
    assert "tx-1" not in reply
    assert "undo" in reply.lower()


def test_realize_reply_reads_kernel_changes_nesting():
    """Measured v24.0.1 shape: the mutation sits in result[0].changes[]."""
    reply = realize_reply(
        {
            "status": "completed",
            "success": True,
            "tx_id": "tx-9",
            "result": [
                {
                    "status": "files_committed",
                    "tx_id": "tx-9",
                    "before_score": 0.0,
                    "after_score": 0.25,
                    "changes": [
                        {
                            "kind": "copy",
                            "source": "sample.txt",
                            "destination": "VoiceCopies/sample.txt",
                            "sha256": "0" * 64,
                            "size": 69,
                        }
                    ],
                }
            ],
        },
        intent="copy",
    )
    assert "copied sample.txt into voicecopies" in reply.lower()
    assert "undo" in reply.lower()


def test_realize_reply_summarizes_multiple_changes():
    reply = realize_reply(
        {
            "status": "completed",
            "result": [
                {
                    "changes": [
                        {"kind": "copy", "source": "a.txt", "destination": "backup/a.txt"},
                        {"kind": "copy", "source": "b.txt", "destination": "backup/b.txt"},
                    ]
                }
            ],
        },
        intent="copy",
    )
    assert "a.txt" in reply and "b.txt" in reply and "backup" in reply


def test_realize_reply_never_invents_facts():
    reply = realize_reply({"status": "completed", "success": True}, intent="copy")
    assert "copy" in reply.lower() or "done" in reply.lower()
    assert "sample" not in reply.lower()


@requires_models
@pytest.mark.audio
def test_piper_whisper_loopback(workspace):
    voice = VoiceIO()
    t0 = time.perf_counter()
    wav = voice.synthesize("Copy sample into backup.")
    synth_seconds = time.perf_counter() - t0
    assert wav[:4] == b"RIFF"
    assert len(wav) > 20000

    t0 = time.perf_counter()
    heard = voice.transcribe_bytes(wav)
    stt_seconds = time.perf_counter() - t0
    assert heard["text"].strip()

    plan = FuzzyRouter(workspace).route(heard["text"], ConversationState())[0]
    assert plan.intent == "copy"
    assert plan.ring == "R2"
    assert plan.dest_dir in {"backup", "VoiceCopies"}

    assert synth_seconds < 10.0
    assert stt_seconds < 30.0
    assert rss_mib() > 0
    print(
        "AUDIO_TELEMETRY synth=%.3fs stt=%.3fs rss=%.1fMiB text=%r"
        % (synth_seconds, stt_seconds, rss_mib(), heard["text"])
    )


@requires_models
@pytest.mark.audio
def test_stop_playback_is_immediate():
    voice = VoiceIO()
    started = time.perf_counter()
    voice.stop_playback()
    assert (time.perf_counter() - started) < 0.08


def test_transcribe_absent_file_is_graceful(tmp_path):
    voice = VoiceIO()
    result = voice.transcribe_wav(tmp_path / "missing.wav")
    assert result["status"] == "unavailable"
    assert result["text"] == ""
