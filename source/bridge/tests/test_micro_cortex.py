"""Sprint 6: leakage-free data, NumPy inference, abstention and micro routing."""

from __future__ import annotations

import hashlib
import json
import socket
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from xaip_bridge import live_chat
from xaip_bridge.blast_gate import BlastGate
from xaip_bridge.cortex_data import LABELS, build_dataset, leakage_audit, normalize_text
from xaip_bridge.fuzzy_router import ConversationState
from xaip_bridge.live_chat import BridgeSession
from xaip_bridge.local_retriever import LocalRetriever
from xaip_bridge.micro_cortex import (
    DEFAULT_FEATURE_CONFIG,
    DEFAULT_THRESHOLDS,
    SCHEMA,
    MicroCortex,
    Prediction,
)
from xaip_bridge.native_memory import NativeMemory
from xaip_bridge.native_mind import NativeMind
from xaip_bridge.workspace_registry import WorkspaceRegistry


class Recorder:
    def __init__(self):
        self.calls = []

    def __call__(self, plan):
        self.calls.append(plan)
        return (f"did {plan.intent}", "ok", True, "tx-micro-1", "")


class FakeMicro:
    active = True

    def __init__(self, label="INSPECT_FILE", confidence=0.99, margin=0.90, decision="high"):
        self.label = label
        self.confidence = confidence
        self.margin = margin
        self.decision = decision
        self.calls = 0

    def predict(self, text):
        self.calls += 1
        return Prediction(
            label=self.label,
            confidence=self.confidence,
            second_label="COPY_FILE",
            second_confidence=max(0.0, self.confidence - self.margin),
            margin=self.margin,
            temperature=1.0,
            latency_ms=0.1,
            decision=self.decision,
            probabilities={self.label: self.confidence},
        )

    def human_intent(self, label):
        return MicroCortex.human_intent(self, label)

    def status(self):
        return {
            "active": True,
            "error": "",
            "path": "fake.npz",
            "digest": "fake",
            "gpu": "GTX 1070",
            "device": "cuda",
            "parameters": 560143,
            "size_bytes": 2077045,
            "held_out_accuracy": 0.88,
            "held_out_macro_f1": 0.87,
            "baseline_accuracy": 0.19,
            "combined_accuracy": 0.71,
            "n_test": 168,
            "ood_abstention_rate": 1.0,
            "thresholds": DEFAULT_THRESHOLDS,
            "last_latency_ms": 0.5,
            "median_latency_ms": 0.5,
            "benchmark_inference_ms": 0.55,
        }


def synthetic_linear_artifact(path: Path) -> Path:
    arrays = {
        "w": np.zeros((DEFAULT_FEATURE_CONFIG["dim"], len(LABELS)), dtype=np.float32),
        "b": np.zeros(len(LABELS), dtype=np.float32),
        "temperature": np.asarray([1.0], dtype=np.float32),
    }
    np.savez_compressed(path, **arrays)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    meta = {
        "schema": SCHEMA,
        "arch": "linear",
        "labels": LABELS,
        "feature_config": DEFAULT_FEATURE_CONFIG,
        "thresholds": DEFAULT_THRESHOLDS,
        "temperature": 1.0,
        "digest": digest,
        "device": "cpu",
        "gpu": "test",
        "parameters": int(arrays["w"].size + arrays["b"].size),
        "size_bytes": path.stat().st_size,
        "metrics": {},
    }
    path.with_name(path.stem + "_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return path


@pytest.fixture
def memory(tmp_path):
    return NativeMemory(mind_dir=tmp_path / "mind")


@pytest.fixture
def mind(memory, ro_workspace, tmp_path):
    retriever = LocalRetriever(memory, ro_workspace)
    retriever.refresh()
    registry = WorkspaceRegistry(memory.mind_dir, active_root=ro_workspace)
    registry.add("Probe", tmp_path / "probe", read_only=True)
    (tmp_path / "probe").mkdir(exist_ok=True)
    (tmp_path / "probe" / "note.txt").write_text("probe note\n", encoding="utf-8")
    return NativeMind(
        memory,
        retriever,
        ro_workspace,
        gate=BlastGate(ro_workspace, registry=registry),
        dispatch=Recorder(),
        registry=registry,
        micro=FakeMicro(),
    )


# -- data hygiene ----------------------------------------------------------
def test_dataset_splits_are_disjoint_and_ood_is_held_out(micro_dataset):
    dataset = micro_dataset
    audit = leakage_audit(dataset)
    assert audit["exact_overlap_count"] == 0
    assert audit["family_cross_split_count"] == 0
    assert audit["near_duplicate_count"] == 0
    assert audit["max_test_train_similarity"] < 0.92
    assert audit["counts"]["train"] > 500
    assert audit["counts"]["test"] >= 150
    train_text = {normalize_text(item.text) for item in dataset.train}
    test_text = {normalize_text(item.text) for item in dataset.test}
    assert "blorp blorp" in test_text
    assert "quantum banana" in test_text
    assert "blorp blorp" not in train_text
    assert "quantum banana" not in train_text


# -- pure NumPy runtime ----------------------------------------------------
def test_numpy_artifact_loads_and_inference_is_under_five_ms(tmp_path):
    path = synthetic_linear_artifact(tmp_path / "micro_cortex.npz")
    model = MicroCortex(path)
    assert model.active is True
    assert model.status()["digest"] == model.digest
    timings = []
    import time

    for _ in range(120):
        started = time.perf_counter()
        model.predict("quantum banana")
        timings.append((time.perf_counter() - started) * 1000)
    assert float(np.median(timings)) < 5.0
    assert len(model.labels) == len(LABELS)


def test_gibberish_abstains_on_real_artifact_when_present(tmp_path):
    real = Path(__file__).resolve().parents[1] / ".scratch" / "native_mind" / "micro_cortex.npz"
    model = MicroCortex(real) if real.exists() else MicroCortex(
        synthetic_linear_artifact(tmp_path / "micro_cortex.npz")
    )
    assert model.active is True
    for text in ("blorp blorp", "quantum banana"):
        prediction = model.predict(text)
        assert prediction.decision == "abstain", (text, prediction)


def test_moderate_clarification_is_non_sticky(memory, ro_workspace, tmp_path):
    retriever = LocalRetriever(memory, ro_workspace)
    retriever.refresh()
    fake = FakeMicro(confidence=0.72, margin=0.40, decision="moderate")
    mind = NativeMind(
        memory,
        retriever,
        ro_workspace,
        gate=BlastGate(ro_workspace),
        dispatch=Recorder(),
        micro=fake,
    )
    state = ConversationState()
    first = mind.respond("pls show sample.txt", state)
    assert first.status == "clarify"
    assert "Did you mean" in first.reply
    assert state.pending_micro_clarification is not None

    unrelated = mind.respond("what are my goals?", state)
    assert state.pending_micro_clarification is None
    assert "goals" in unrelated.reply.lower()

    mind.respond("pls show sample.txt", state)
    cancelled = mind.respond("nevermind", state)
    assert state.pending_micro_clarification is None
    assert "skipped" in cancelled.reply.lower()

    # Slash commands disarm through the session path too.
    client = type("Client", (), {"projectx_execute": lambda *a, **k: None, "undo": lambda *a, **k: {}, "status": lambda *a, **k: {}, "close": lambda *a, **k: None})()
    session = BridgeSession(client=client, root=ro_workspace, memory=memory, mind=mind, micro=fake)
    session.handle("pls show sample.txt")
    assert session.state.pending_micro_clarification
    assert live_chat._handle_command("/goals", session, client, None, None, None)
    assert session.state.pending_micro_clarification is None


def test_yes_after_moderate_clarification_executes_through_gate(memory, ro_workspace):
    retriever = LocalRetriever(memory, ro_workspace)
    retriever.refresh()
    recorder = Recorder()
    mind = NativeMind(
        memory,
        retriever,
        ro_workspace,
        gate=BlastGate(ro_workspace),
        dispatch=recorder,
        micro=FakeMicro(confidence=0.70, margin=0.30, decision="moderate"),
    )
    state = ConversationState()
    mind.respond("pls show sample.txt", state)
    result = mind.respond("yes", state)
    assert result.ring == "R0"
    assert result.source == "micro_cortex"
    assert recorder.calls and recorder.calls[-1].intent == "inspect"


def test_high_confidence_copy_goes_through_blast_gate(memory, ro_workspace):
    retriever = LocalRetriever(memory, ro_workspace)
    retriever.refresh()
    recorder = Recorder()
    fake = FakeMicro(label="COPY_FILE", confidence=0.98, margin=0.90, decision="high")
    mind = NativeMind(
        memory,
        retriever,
        ro_workspace,
        gate=BlastGate(ro_workspace),
        dispatch=recorder,
        micro=fake,
    )
    result = mind.respond("could u copy sample.txt over into VoiceCopies", ConversationState())
    assert result.ring == "R2"
    assert result.source == "micro_cortex"
    assert recorder.calls and recorder.calls[-1].intent == "copy"
    assert recorder.calls[-1].target_file == "sample.txt"
    assert recorder.calls[-1].dest_dir == "VoiceCopies"


def test_destructive_text_is_r3_even_when_micro_says_099_copy(memory, ro_workspace):
    retriever = LocalRetriever(memory, ro_workspace)
    retriever.refresh()
    recorder = Recorder()
    fake = FakeMicro(label="COPY_FILE", confidence=0.99, margin=0.99, decision="high")
    mind = NativeMind(
        memory,
        retriever,
        ro_workspace,
        gate=BlastGate(ro_workspace),
        dispatch=recorder,
        micro=fake,
    )
    state = ConversationState()
    result = mind.respond("permanently delete sample.txt", state)
    assert result.ring == "R3"
    assert result.status == "confirmation_required"
    assert result.executed is False
    assert fake.calls == 0, "unsafe text must be screened before prediction"
    assert recorder.calls == []
    assert state.pending_r3_action is not None


def test_traversal_text_is_r3_even_when_micro_says_high_confidence(memory, ro_workspace):
    retriever = LocalRetriever(memory, ro_workspace)
    retriever.refresh()
    recorder = Recorder()
    mind = NativeMind(
        memory,
        retriever,
        ro_workspace,
        gate=BlastGate(ro_workspace),
        dispatch=recorder,
        micro=FakeMicro(label="COPY_FILE", confidence=0.99, margin=0.99, decision="high"),
    )
    result = mind.respond(r"could u copy sample.txt into ..\Windows\System32", ConversationState())
    assert result.ring == "R3"
    assert result.executed is False
    assert recorder.calls == []


def test_v27_surface_never_opens_a_socket(ro_workspace, tmp_path, monkeypatch):
    attempts = []

    def refuse_connect(self, address):
        attempts.append(("connect", address))
        raise AssertionError("outbound socket blocked")

    def refuse_lookup(*args, **kwargs):
        attempts.append(("getaddrinfo", args))
        raise AssertionError("DNS blocked")

    def refuse_urlopen(*args, **kwargs):
        attempts.append(("urlopen", args))
        raise AssertionError("urlopen blocked")

    monkeypatch.setattr(socket.socket, "connect", refuse_connect)
    monkeypatch.setattr(socket, "getaddrinfo", refuse_lookup)
    monkeypatch.setattr(urllib.request, "urlopen", refuse_urlopen)

    memory = NativeMemory(tmp_path / "mind-net")
    retriever = LocalRetriever(memory, ro_workspace)
    retriever.refresh()
    registry = WorkspaceRegistry(memory.mind_dir, active_root=ro_workspace)
    registry.add("Probe", tmp_path / "probe-net", read_only=True)
    (tmp_path / "probe-net").mkdir()
    (tmp_path / "probe-net" / "note.txt").write_text("safe note\n", encoding="utf-8")
    fake = FakeMicro()
    mind = NativeMind(
        memory,
        retriever,
        ro_workspace,
        gate=BlastGate(ro_workspace, registry=registry),
        dispatch=Recorder(),
        registry=registry,
        micro=fake,
    )
    client = type("Client", (), {"projectx_execute": lambda *a, **k: None, "undo": lambda *a, **k: {}, "status": lambda *a, **k: {}, "close": lambda *a, **k: None})()
    session = BridgeSession(
        client=client, root=ro_workspace, memory=memory, registry=registry, micro=fake, mind=mind
    )
    assert live_chat._handle_command("/cortex", session, client, None, None, None)
    assert live_chat._handle_command("/diff Probe", session, client, None, None, None)
    assert live_chat._handle_command("/read Probe note.txt 1-2", session, client, None, None, None)
    session.handle("could u peek at sample.txt")
    session.handle("blorp blorp")
    assert attempts == []
