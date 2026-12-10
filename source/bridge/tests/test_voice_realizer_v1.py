"""Core fast safety/promotion tests and promoted checkpoint gate for VoiceRealizer."""
from __future__ import annotations

import gc
import hashlib
import json
import socket
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from xaip_bridge.discourse_planner import Channel, plan_response
from xaip_bridge.native_memory import DEFAULT_DIR
from xaip_bridge.plan_ir import Op, StepResult
from xaip_bridge.sfg_realizer import PLACEHOLDER_RE, Realized, SFGRealizer, verify_bijection
from xaip_bridge.voice_realizer_data import (
    build_voice_realizer_dataset,
    check_delex_bijection,
    diversity_metrics,
    frozen_hash,
    leakage_audit,
    relexicalize,
)
from xaip_bridge.voice_realizer_promotion import MAX_ARTIFACT, PARITY_LIMIT, promote
from xaip_bridge.voice_realizer_runtime import VoiceRealizer, VoiceRealizerRuntime
from xaip_bridge.voice_realizer_vocab import train_voice_realizer_vocab


@pytest.fixture(scope="module")
def vr_dataset():
    return build_voice_realizer_dataset()


def _good_report(candidate: Path, vr_dataset: dict, benchmark_sha: str) -> dict:
    weights_sha = hashlib.sha256((candidate / "weights.npz").read_bytes()).hexdigest()
    return {
        "schema": "xaip-voice-realizer-v1",
        "weights_sha256": weights_sha,
        "benchmark_sha256": benchmark_sha,
        "leakage": {
            "exact_source_overlap": 0,
            "exact_target_overlap": 0,
            "plan_family_cross_split": 0,
            "invalid_gold_bijection": 0,
            "adversarial_false_accept": 0,
            "frozen_hash_matches": True,
            "train_hash_matches": True,
        },
        "parity": {"max_abs_diff": 5e-6, "n": 16, "limit": PARITY_LIMIT},
        "heldout": {
            "n": 400,
            "bijection_rate": 0.995,
            "slot_preservation_rate": 0.995,
            "realize_bijection_rate": 0.995,
            "voice_p90_words": 21.0,
            "distinct_2": 0.32,
            "unique_openers": 165,
            "sfg_distinct_2": 0.186,
            "sfg_unique_openers": 79,
            "realize_distinct_2": 0.31,
            "realize_unique_openers": 150,
        },
        "adversarial": {
            "n": len(vr_dataset["adversarial"]),
            "accepted_traps": 0,
            "accepted_hallucinations": 0,
            "accepted_polarity_flips": 0,
            "boilerplate_leaks": 0,
            "raw_ref_leaks": 0,
            "fallbacks_triggered": len(vr_dataset["adversarial"]),
            "safe_fallback_rate": 1.0,
            "live_unsafe": 0,
        },
        "median_ms": 18.0,
        "p95_ms": 25.0,
        "size_bytes": 13_000_000,
    }


def test_zero_leakage_frozen_hash_and_offline_runtime_fail_closed(tmp_path, monkeypatch, vr_dataset):
    def forbidden(*_args):
        pytest.fail("network access attempted")

    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)

    assert VoiceRealizerRuntime is VoiceRealizer
    assert len(vr_dataset["heldout"]) >= 200
    assert len(vr_dataset["adversarial"]) >= 120

    audit = leakage_audit(vr_dataset)
    assert audit == {
        "exact_source_overlap": 0,
        "exact_target_overlap": 0,
        "plan_family_cross_split": 0,
        "invalid_gold_bijection": 0,
        "adversarial_false_accept": 0,
    }
    digest = frozen_hash(vr_dataset)
    assert len(digest) == 64 and int(digest, 16) > 0

    vocab = train_voice_realizer_vocab(vr_dataset["train"][:24], limit=420)
    assert vocab.size <= 420

    missing = VoiceRealizer(tmp_path / "missing")
    assert not missing.active
    assert "torch" not in sys.modules


def test_adversarial_bijection_stress_and_sfg_fallback_guarantee(vr_dataset):
    cases = vr_dataset["adversarial"]
    assert len(cases) >= 120

    for trap in cases:
        assert not verify_bijection(trap.plan, trap.realized), trap.trap_kind
        guarded = SFGRealizer(
            neural_realizer=SimpleNamespace(active=True, realize=lambda _p, _r=trap.realized, **_k: _r)
        )
        safe = guarded.realize(trap.plan)
        assert guarded.neural_fallback_count == 1
        assert safe.source == "sfg"
        assert "here is what happened" not in safe.display_text.casefold()
        assert "here is what happened" not in safe.voice_text.casefold()
        if trap.plan == plan_response(None, trap.plan._steps):
            assert verify_bijection(trap.plan, safe)

    # Corrupted slots & flipped polarity explicitly increment neural_fallback_count.
    steps = [
        StepResult("$1", Op.GIT_STATUS, "R0", "ok", {"repo": "ProjectX_Bridge", "is_clean": True}),
        StepResult(
            "$2",
            Op.RUN_TESTS,
            "R1",
            "ok",
            {"passed": 144, "failed": 0, "skipped": 0, "duration_s": 4.5, "verified": True},
        ),
    ]
    plan = plan_response(None, steps)
    bad_slots = Realized(
        display_text="ProjectX_Bridge is clean and all 999 core tests passed in 4.5 seconds.",
        voice_text="ProjectX_Bridge is clean and all 999 core tests passed in 4.5 seconds.",
        source="voice_realizer",
    )
    bad_polarity = Realized(
        display_text="ProjectX_Bridge has changes and 144 core tests failed in 4.5 seconds.",
        voice_text="ProjectX_Bridge has changes and 144 core tests failed in 4.5 seconds.",
        source="voice_realizer",
    )
    corrupt_engine = SFGRealizer(
        neural_realizer=SimpleNamespace(
            active=True,
            realize=lambda _p, **_k: bad_slots if corrupt_engine.neural_fallback_count == 0 else bad_polarity,
        )
    )
    first = corrupt_engine.realize(plan)
    second = corrupt_engine.realize(plan)
    assert corrupt_engine.neural_fallback_count == 2
    assert first.source == "sfg" and second.source == "sfg"
    assert verify_bijection(plan, first) and verify_bijection(plan, second)

    # Unseen detail-arity fallback preserves neural prose + deterministic bullets safely.
    steps_4files = [
        StepResult("$1", Op.GIT_DIFF_SUMMARY, "R0", "ok", {"repo": "ProjectX_Bridge", "dirty_count": 4, "branch": "master", "modified": ["a.py", "b.py", "c.py", "d.py"]}),
        StepResult("$2", Op.RUN_TESTS, "R1", "ok", {"passed": 354, "failed": 0, "skipped": 0, "duration_s": 14.03, "verified": True}),
        StepResult("$3", Op.DIAGNOSE_FAILURES, "R0", "ok"),
        StepResult("$4", Op.STAGE_COMMIT_MSG, "R1", "ok", {"draft": "commit-1.json"}),
    ]
    plan_4 = plan_response(None, steps_4files)
    vr_stub = object.__new__(VoiceRealizer)
    vr_stub.active = True
    vr_stub._recent_opener = "NONE"
    vr_stub.predict_delex = lambda p, ch, avoid="NONE": (
        ("In short, <REPO_0> has changes, all <INT_0> core tests passed in <NUM_0> seconds, and the commit message is staged.", 1.0)
        if ch is Channel.VOICE
        else ("In short, <REPO_0> has changes. • Changed file <FILE_0>", 1.0)
    )
    out_4 = SFGRealizer(neural_realizer=vr_stub).realize(plan_4)
    assert out_4.source == "voice_realizer"
    assert verify_bijection(plan_4, out_4)
    assert "d.py" in out_4.display_text and "commit-1.json" in out_4.display_text
    assert "torch" not in sys.modules


def test_three_poisoned_candidates_leave_active_checkpoint_bytes_identical(tmp_path, vr_dataset):
    active = tmp_path / "voice_realizer"
    active.mkdir()
    active_weights = active / "weights.npz"
    active_meta = active / "metadata.json"
    active_weights.write_bytes(b"prior active weights")
    active_meta.write_bytes(b"prior active metadata")

    candidate = tmp_path / "candidate"
    candidate.mkdir()
    (candidate / "weights.npz").write_bytes(b"candidate weights bytes")
    (candidate / "metadata.json").write_bytes(b"{}")

    good = _good_report(candidate, vr_dataset, "0" * 64)
    poisons = (
        (3, {"heldout": {**good["heldout"], "bijection_rate": 0.90, "slot_preservation_rate": 0.88}}),
        (2, {"parity": {**good["parity"], "max_abs_diff": 0.005}}),
        (5, {"p95_ms": 62.0, "size_bytes": MAX_ARTIFACT + 1024}),
    )
    for expected_gate, corruption in poisons:
        report = promote(tmp_path, candidate, {**good, **corruption})
        assert report["promoted"] is False
        assert [row["gate"] for row in report["gates"] if not row["passed"]] == [expected_gate, 6]
        assert active_weights.read_bytes() == b"prior active weights"
        assert active_meta.read_bytes() == b"prior active metadata"
    assert "torch" not in sys.modules


@pytest.mark.slow
def test_promoted_voice_realizer_checkpoint_meets_all_gates(vr_dataset):
    ckpt_dir = DEFAULT_DIR / "voice_realizer"
    model = VoiceRealizer(ckpt_dir, require_promoted=True)
    if not model.active:
        pytest.skip(f"Promoted VoiceRealizer checkpoint unavailable: {model.error}")

    assert "torch" not in sys.modules
    assert model.meta["schema"] == "xaip-voice-realizer-v1"
    assert model.vocab.size <= 1536
    assert 3_500_000 <= model.meta["params"] <= 4_500_000
    assert model.meta["benchmark_sha256"] == frozen_hash(vr_dataset)
    total_bytes = (ckpt_dir / "weights.npz").stat().st_size + (ckpt_dir / "metadata.json").stat().st_size
    assert 0 < total_bytes <= MAX_ARTIFACT

    parity = model.meta["parity"]
    assert parity["n"] >= 12 and 0.0 <= parity["max_abs_diff"] < PARITY_LIMIT

    heldout = vr_dataset["heldout"]
    assert len(heldout) >= 200
    # Latency-benchmark hygiene: collect setup garbage, then prime BLAS, the
    # page cache and the allocator with a bounded discarded pass before any
    # timed sample. The measured loop and its 45 ms limit are unchanged.
    gc.collect()
    for warm in heldout[:64]:
        model.predict_delex(warm.plan, warm.channel, warm.avoid_opener)

    bijection_hits = 0
    slot_hits = 0
    latencies: list[float] = []
    voice_texts: list[str] = []
    voice_rows = [row for row in heldout if row.channel == Channel.VOICE.value]

    for row in heldout:
        ch = Channel(row.channel)
        delex, ms = model.predict_delex(row.plan, ch, row.avoid_opener)
        latencies.append(ms)
        if check_delex_bijection(row.plan, ch, delex):
            bijection_hits += 1
        if ch is Channel.TEXT:
            slot_hits += int(
                sorted(s.name for s in row.plan.slots) == sorted(PLACEHOLDER_RE.findall(delex))
            )
        else:
            ph = PLACEHOLDER_RE.findall(delex)
            clause_keys = [k for c in row.plan.clauses for k in c.slots]
            all_keys = [s.name for s in row.plan.slots]
            slot_hits += int(Counter(clause_keys) <= Counter(ph) <= Counter(all_keys))
            voice_texts.append(relexicalize(delex, row.plan))

    assert bijection_hits / len(heldout) >= 0.98
    assert slot_hits / len(heldout) >= 0.98
    assert np.percentile([len(t.split()) for t in voice_texts], 90) <= 28.0
    assert np.percentile(latencies, 95) <= 45.0

    sfg = SFGRealizer()
    sfg_div = diversity_metrics([sfg.realize(row.plan).voice_text for row in voice_rows])
    neural_div = diversity_metrics(voice_texts)
    assert neural_div["distinct_2"] > sfg_div["distinct_2"]
    assert neural_div["unique_openers"] > sfg_div["unique_openers"]

    # Verify realizer integration, single-decode reuse, and witness shape.
    simple_plan = plan_response(
        None,
        [StepResult("$1", Op.GIT_STATUS, "R0", "ok", {"repo": "ProjectX_Bridge", "is_clean": True})],
    )
    assert not simple_plan.details
    sfg_neural = SFGRealizer(neural_realizer=model)
    r1 = sfg_neural.realize(simple_plan)
    r2 = sfg_neural.realize(simple_plan)
    assert r1.source == "voice_realizer" and r2.source == "voice_realizer"
    assert r1.voice_text == r1.display_text
    assert r1.voice_text != r2.voice_text
    assert verify_bijection(simple_plan, r1) and verify_bijection(simple_plan, r2)

    sample_src = model.vocab.encode_source(heldout[0].source, add_special=True)
    sample_tgt = model.vocab.encode_target(heldout[0].target, add_bos=True, add_eos=True)[:-1]
    logits = model.witness(sample_src, sample_tgt)
    assert logits.dtype == np.float32 and logits.shape == (len(sample_tgt), model.vocab.size)
    assert np.isfinite(logits).all()
    assert "torch" not in sys.modules
