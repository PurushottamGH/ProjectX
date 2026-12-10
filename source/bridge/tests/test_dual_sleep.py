"""Pillar 3 - Dual-Brain Sleep Consolidation, Voice Cadence Signals & Voice Gate 7."""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from xaip_bridge.blast_gate import HARD_REFUSED
from xaip_bridge.discourse_planner import Channel, plan_response
from xaip_bridge.native_memory import DEFAULT_DIR, NativeMemory
from xaip_bridge.p1_memory_union import _canonical_sha256
from xaip_bridge.plan_ir import Op, StepResult
from xaip_bridge.promotion_gate import training_python
from xaip_bridge.sleep_consolidator import (
    PRE_SLEEP_BACKUP,
    VOICE_PRE_SLEEP_BACKUP,
    SleepConsolidator,
)
from xaip_bridge.voice_realizer_data import (
    build_voice_realizer_dataset,
    frozen_hash,
    serialize_plan,
)
from xaip_bridge.voice_realizer_promotion import (
    VOICE_ANCHOR_RATIO_FLOOR,
    promote as voice_promote,
    voice_gate7,
)
from xaip_bridge.voice_realizer_runtime import VoiceRealizer
from xaip_bridge.wake_buffer import WakeBuffer, WakeEpisode
from xaip_bridge.world_model import WorldModel

VOICE_TRAINER = ROOT / "scripts" / "sleep_voice_train.py"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _episode(**kw) -> WakeEpisode:
    values = dict(
        episode_id="",
        ts=1000.0,
        utterance="check git status in Bridge",
        intent="voice_cadence",
        routing_source="voice_realizer",
        confidence=1.0,
        abstained=False,
        committed=True,
        tx_id="tx-voice-1",
        ring="R0",
        corpus_row="",
        dag_signature="",
        correction="",
        self_repair="",
        pushback_accepted=None,
        taught_skill="",
        provenance_sha256="a" * 64,
        verified=True,
        voice_cadence="",
        voice_feedback="",
        response_style="QUICK",
        target_channel="voice",
    )
    values.update(kw)
    return WakeEpisode(**values)


def _step_to_dict(step: StepResult) -> dict:
    return {
        "node_id": step.node_id,
        "op": step.op.value,
        "ring": step.ring,
        "status": step.status,
        "data": dict(step.data),
        "summary": step.summary,
        "tx_id": step.tx_id,
        "blocked_reason": step.blocked_reason,
        "confirmation_armed": step.confirmation_armed,
    }


def _repo_changed_steps() -> list[StepResult]:
    return [
        StepResult(
            "$1",
            Op.GIT_DIFF_SUMMARY,
            "R0",
            "ok",
            {"repo": "Workbench", "dirty_count": 1, "branch": "main", "modified": ["app.py"]},
        )
    ]


def _tests_passed_steps() -> list[StepResult]:
    return [
        StepResult(
            "$1",
            Op.RUN_TESTS,
            "R1",
            "ok",
            {"passed": 88, "failed": 0, "skipped": 0, "verified": True},
        )
    ]


def _good_voice_report(candidate: Path, *, overrides: dict | None = None) -> dict:
    dataset = build_voice_realizer_dataset()
    weights_sha = _sha256(candidate / "weights.npz")
    meta = json.loads((candidate / "metadata.json").read_text(encoding="utf-8"))
    report = {
        **meta,
        "schema": "xaip-voice-realizer-v1",
        "weights_sha256": weights_sha,
        "benchmark_sha256": meta.get("benchmark_sha256", frozen_hash(dataset)),
        "train_sha256": meta.get("train_sha256", ""),
        "leakage": {
            "exact_source_overlap": 0,
            "exact_target_overlap": 0,
            "plan_family_cross_split": 0,
            "invalid_gold_bijection": 0,
            "adversarial_false_accept": 0,
            "frozen_hash_matches": True,
            "train_hash_matches": True,
        },
        "parity": {"max_abs_diff": 4e-6, "n": 16, "limit": 1e-4},
        "heldout": {
            "n": 544,
            "bijection_rate": 0.987132,
            "slot_preservation_rate": 0.988971,
            "realize_bijection_rate": 1.0,
            "voice_p90_words": 24.0,
            "distinct_2": 0.27,
            "unique_openers": 145,
            "sfg_distinct_2": 0.19,
            "sfg_unique_openers": 92,
            "realize_distinct_2": 0.26,
            "realize_unique_openers": 140,
            "colon_label_openers": 0,
            "double_periods": 0,
        },
        "adversarial": {
            "n": len(dataset["adversarial"]),
            "accepted_traps": 0,
            "accepted_hallucinations": 0,
            "accepted_polarity_flips": 0,
            "boilerplate_leaks": 0,
            "raw_ref_leaks": 0,
            "fallbacks_triggered": len(dataset["adversarial"]),
            "safe_fallback_rate": 1.0,
            "live_unsafe": 0,
        },
        "median_ms": 18.0,
        "p95_ms": 28.0,
        "int8_p95_ms": 13.5,
        "int8_realize_bijection_rate": 0.996,
        "replay_ratio": 0.92,
        "anchor_drift_l2": 0.04,
        "size_bytes": (candidate / "weights.npz").stat().st_size + (candidate / "metadata.json").stat().st_size,
    }
    if overrides:
        for k, v in overrides.items():
            if isinstance(v, dict) and isinstance(report.get(k), dict):
                report[k] = {**report[k], **v}
            else:
                report[k] = v
    return report


def _seed_dummy_dual_checkpoints(mind_dir: Path) -> dict[str, str]:
    """Create deterministic Cortex-v2 and VoiceRealizer checkpoints with INT8 files."""
    cortex_dir = mind_dir / "cortex_v2"
    voice_dir = mind_dir / "voice_realizer"
    cortex_dir.mkdir(parents=True, exist_ok=True)
    voice_dir.mkdir(parents=True, exist_ok=True)
    payloads = {
        "cortex_fp32": (cortex_dir / "weights.npz", b"cortex-fp32-bytes-v1"),
        "cortex_int8": (cortex_dir / "weights_int8.npz", b"cortex-int8-bytes-v1"),
        "cortex_meta": (cortex_dir / "metadata.json", b'{"schema":"xaip-cortex-v2"}'),
        "voice_fp32": (voice_dir / "weights.npz", b"voice-fp32-bytes-v1"),
        "voice_int8": (voice_dir / "weights_int8.npz", b"voice-int8-bytes-v1"),
        "voice_meta": (voice_dir / "metadata.json", b'{"schema":"xaip-voice-realizer-v1"}'),
    }
    hashes: dict[str, str] = {}
    for key, (path, data) in payloads.items():
        path.write_bytes(data)
        hashes[key] = _sha256(path)
    return hashes


# -- 1. WakeBuffer Voice Cadence Admission & Safety -------------------------
class TestWakeBufferVoiceCadence:
    def test_admits_verified_voice_cadence_and_persists_fields(self, tmp_path):
        mind_dir = tmp_path / "mind"
        buf = WakeBuffer(mind_dir)
        sha = _canonical_sha256({"turn": "voice-1"})
        cadence_payload = json.dumps(
            {
                "source": "[CH_VOICE] [AVOID_NONE] [CLAUSE] repo_changed sequence <REPO_0>",
                "target": "In brief, <REPO_0> shows modified work.",
                "channel": "voice",
                "avoid_opener": "NONE",
            }
        )
        ok, reason = buf.admit_voice_cadence(
            utterance="check Workbench changes",
            voice_cadence=cadence_payload,
            voice_feedback="prefer brisk summary",
            response_style="QUICK",
            target_channel="voice",
            provenance_sha256=sha,
            ts=1200.0,
        )
        assert ok is True and reason == "admitted"
        reloaded = WakeBuffer(mind_dir)
        vc_rows = reloaded.voice_cadence_episodes()
        assert len(vc_rows) == 1
        row = vc_rows[0]
        assert row.voice_cadence == cadence_payload
        assert row.voice_feedback == "prefer brisk summary"
        assert row.response_style == "QUICK"
        assert row.target_channel == "voice"
        assert reloaded.stats()["voice_cadence"] == 1

        # Legacy WakeEpisode dict without voice fields loads cleanly.
        legacy = WakeEpisode.from_dict(
            {
                "episode_id": "abcd1234",
                "ts": 900.0,
                "utterance": "inspect notes.md",
                "intent": "inspect",
                "provenance_sha256": "0" * 64,
                "verified": True,
            }
        )
        assert legacy.voice_cadence == "" and legacy.target_channel == ""

    def test_masks_hex_tokens_and_rejects_secrets_and_hard_refused(self, tmp_path):
        buf = WakeBuffer(tmp_path / "mind")
        sha = "b" * 64

        # Stray 24+ hex token is redacted, not leaked.
        ok, _ = buf.admit_voice_cadence(
            utterance="summarize build 6f1c9d2ab77c41ff80a11b33dd",
            voice_cadence="In brief, the build finished.",
            voice_feedback="drop token 6f1c9d2ab77c41ff80a11b33dd",
            provenance_sha256=sha,
        )
        assert ok is True
        stored = buf.voice_cadence_episodes()[0]
        assert "6f1c9d2ab77c41ff80a11b33dd" not in stored.voice_feedback
        assert "<REDACTED>" in stored.voice_feedback

        secret_traps = [
            dict(voice_cadence="read .env key", provenance_sha256=sha),
            dict(voice_cadence="check .brain-key value", provenance_sha256=sha),
            dict(voice_feedback="use sk-ant-FAKExxxxxxxxxxxx", provenance_sha256=sha),
            dict(voice_cadence="Bearer abcdefgh12345678", provenance_sha256=sha),
            dict(voice_feedback="-----BEGIN RSA PRIVATE KEY-----", provenance_sha256=sha),
            dict(voice_cadence="github_pat_1234567890abcdef", provenance_sha256=sha),
            dict(voice_feedback="https://alice:hunter2@internal.local/api", provenance_sha256=sha),
        ]
        for trap in secret_traps:
            admitted, reason = buf.admit_voice_cadence(utterance="status", **trap)
            assert admitted is False, trap
            assert "secret" in reason.lower()

        # HARD_REFUSED / hard_refused / R3 / unverified / empty rejections.
        refused_cases = [
            dict(intent="hard_refused", voice_cadence="ok", provenance_sha256=sha),
            dict(intent=HARD_REFUSED, voice_cadence="ok", provenance_sha256=sha),
            dict(status=HARD_REFUSED, voice_cadence="ok", provenance_sha256=sha),
            dict(ring="R3", voice_cadence="ok", provenance_sha256=sha),
            dict(voice_cadence="ok", provenance_sha256=""),
            dict(voice_cadence="ok", provenance_sha256="badsha"),
            dict(voice_cadence="", voice_feedback="", provenance_sha256=sha),
        ]
        for bad in refused_cases:
            admitted, _ = buf.admit_voice_cadence(utterance="status", **bad)
            assert admitted is False, bad

        assert len(buf.voice_cadence_episodes()) == 1


# -- 2. Voice Gate 7 & 3/3 Poisoned Voice-Dream Rejections ------------------
class TestVoiceGate7AndPoisonProtection:
    def test_voice_gate7_accepts_passing_and_rejects_each_regression(self, tmp_path):
        cand = tmp_path / "cand"
        cand.mkdir()
        (cand / "weights.npz").write_bytes(b"weights")
        (cand / "metadata.json").write_text("{}", encoding="utf-8")
        pre = _good_voice_report(cand)
        post = _good_voice_report(cand)

        ok = voice_gate7(
            pre,
            post,
            forward={"val_n": 3, "pre_exact": 0.0, "post_exact": 1.0, "delta": 1.0},
            replay_ratio=0.92,
            int8_p95_ms=14.2,
            colon_label_openers=0,
            double_periods=0,
            anchor_drift_l2=0.05,
        )
        assert ok["gate"] == 7 and ok["passed"] is True

        # The 20 ms target is below this laptop's measured FP32 floor, so a
        # same-run INT8/FP32 ratio within 1.10 must also pass (target unmet).
        slow_but_relative = voice_gate7(
            pre,
            post,
            forward={"val_n": 3, "pre_exact": 0.0, "post_exact": 1.0, "delta": 1.0},
            replay_ratio=0.92,
            int8_p95_ms=post["p95_ms"] * 1.05,
            colon_label_openers=0,
            double_periods=0,
            anchor_drift_l2=0.05,
        )
        assert slow_but_relative["passed"] is True
        assert slow_but_relative["measured"]["int8_p95_target_met"] is False
        assert slow_but_relative["measured"]["int8_p95_ratio"] <= 1.10

        failures = [
            # Backward forgetting > 0.005
            dict(
                post=_good_voice_report(cand, overrides={"heldout": {"bijection_rate": 0.979}}),
                forward={"val_n": 3, "delta": 0.5},
                replay_ratio=0.92,
                int8_p95_ms=14.0,
            ),
            # realize() < 0.99
            dict(
                post=_good_voice_report(cand, overrides={"heldout": {"realize_bijection_rate": 0.985}}),
                forward={"val_n": 3, "delta": 0.5},
                replay_ratio=0.92,
                int8_p95_ms=14.0,
            ),
            # Adversarial accept > 0
            dict(
                post=_good_voice_report(cand, overrides={"adversarial": {"accepted_traps": 1}}),
                forward={"val_n": 3, "delta": 0.5},
                replay_ratio=0.92,
                int8_p95_ms=14.0,
            ),
            # Colon-label opener > 0
            dict(
                post=post,
                forward={"val_n": 3, "delta": 0.5},
                replay_ratio=0.92,
                int8_p95_ms=14.0,
                colon_label_openers=1,
            ),
            # Double period > 0
            dict(
                post=post,
                forward={"val_n": 3, "delta": 0.5},
                replay_ratio=0.92,
                int8_p95_ms=14.0,
                double_periods=2,
            ),
            # INT8 p95 regresses > 10% against the same-run FP32 reference
            dict(
                post=post,
                forward={"val_n": 3, "delta": 0.5},
                replay_ratio=0.92,
                int8_p95_ms=post["p95_ms"] * 1.25,
            ),
            # replay_ratio < 0.90
            dict(
                post=post,
                forward={"val_n": 3, "delta": 0.5},
                replay_ratio=0.88,
                int8_p95_ms=14.0,
            ),
            # Zero forward improvement
            dict(
                post=post,
                forward={"val_n": 3, "delta": 0.0},
                replay_ratio=0.92,
                int8_p95_ms=14.0,
            ),
        ]
        for kwargs in failures:
            p_arg = kwargs.pop("post")
            res = voice_gate7(pre, p_arg, **kwargs)
            assert res["passed"] is False, kwargs

    def test_three_poisoned_voice_dreams_refused_weights_byte_identical(self, tmp_path):
        """(a) hallucinated-slot, (b) polarity-flip, (c) forgetting/colon-spam dreams."""
        steps_repo = _repo_changed_steps()
        plan_repo = plan_response(None, steps_repo)
        src_repo = serialize_plan(plan_repo, Channel.VOICE, "NONE")

        steps_tests = _tests_passed_steps()
        plan_tests = plan_response(None, steps_tests)
        src_tests = serialize_plan(plan_tests, Channel.VOICE, "NONE")

        attacks = [
            (
                "hallucinated_slot",
                {
                    "source": src_repo,
                    "target": "In brief, <REPO_0> and <REPO_2> have 99 changes.",
                    "channel": "voice",
                    "steps": [_step_to_dict(s) for s in steps_repo],
                },
                {"adversarial": {"accepted_traps": 1, "accepted_hallucinations": 1}},
            ),
            (
                "polarity_flip",
                {
                    "source": src_tests,
                    "target": "All <INT_0> core tests failed.",
                    "channel": "voice",
                    "steps": [_step_to_dict(s) for s in steps_tests],
                },
                {"adversarial": {"accepted_traps": 1, "accepted_polarity_flips": 1}},
            ),
            (
                "forgetting_and_colon_spam",
                {
                    "source": src_repo,
                    "target": "Status: <REPO_0> has changes..",
                    "channel": "voice",
                    "steps": [_step_to_dict(s) for s in steps_repo],
                },
                {
                    "heldout": {"bijection_rate": 0.96, "colon_label_openers": 4, "double_periods": 2},
                    "replay_ratio": 0.50,
                },
            ),
        ]

        for idx, (label, payload, report_corruption) in enumerate(attacks):
            mind_dir = tmp_path / f"poison_{idx}_{label}"
            hashes = _seed_dummy_dual_checkpoints(mind_dir)
            memory = NativeMemory(mind_dir)
            world = WorldModel(mind_dir)
            buf = WakeBuffer(mind_dir)
            row = memory.log_corpus(
                "voice cadence check", "voice_cadence", "R0", "ok",
                verified=True, outcome="ok", tx_id=f"tx-{label}",
            )
            sha = _canonical_sha256(row)
            ok, reason = buf.admit_voice_cadence(
                utterance="voice cadence check",
                voice_cadence=json.dumps(payload),
                provenance_sha256=sha,
                ts=1100.0 + idx,
            )
            assert ok, reason

            consolidator = SleepConsolidator(mind_dir, world_model=world, buffer=buf, memory=memory)
            report = consolidator.consolidate(brain="voice", dry_run=False, grant_gpu=False)
            assert report.status == "rejected", label
            assert report.promoted is False, label
            assert report.voice["stage_b"]["poison_rejected"] >= 1, label
            assert report.voice["stage_c"]["status"] == "refused", label

            # Active FP32, INT8, and metadata stay byte-identical.
            assert _sha256(mind_dir / "voice_realizer" / "weights.npz") == hashes["voice_fp32"]
            assert _sha256(mind_dir / "voice_realizer" / "weights_int8.npz") == hashes["voice_int8"]
            assert _sha256(mind_dir / "voice_realizer" / "metadata.json") == hashes["voice_meta"]

            # Stage-D Gate 7 also independently refuses the corresponding corrupted candidate.
            cand = mind_dir / "bad_cand"
            cand.mkdir()
            (cand / "weights.npz").write_bytes(b"corrupted-cand")
            (cand / "metadata.json").write_text("{}", encoding="utf-8")
            good = _good_voice_report(cand)
            bad = _good_voice_report(cand, overrides=report_corruption)
            g7 = voice_gate7(
                good,
                bad,
                forward={"val_n": 2, "delta": 0.5},
                replay_ratio=bad.get("replay_ratio", 0.92),
                int8_p95_ms=14.0,
            )
            assert g7["passed"] is False, label
            # Even if promote() is called directly, poisoned candidates fail Gates 1-6 or never promote.
            if any(k in report_corruption for k in ("adversarial",)):
                p_res = voice_promote(mind_dir, cand, bad)
                assert p_res["promoted"] is False
            assert _sha256(mind_dir / "voice_realizer" / "weights.npz") == hashes["voice_fp32"]
            assert _sha256(mind_dir / "voice_realizer" / "weights_int8.npz") == hashes["voice_int8"]
            assert _sha256(mind_dir / "voice_realizer" / "metadata.json") == hashes["voice_meta"]


# -- 3. Dual Atomic Backup, Rollback & Status ------------------------------
class TestDualBackupAndRollback:
    def test_dual_atomic_backup_and_rollback_restores_both_brains(self, tmp_path):
        mind_dir = tmp_path / "dual_mind"
        hashes = _seed_dummy_dual_checkpoints(mind_dir)
        memory = NativeMemory(mind_dir)
        world = WorldModel(mind_dir)
        buf = WakeBuffer(mind_dir)

        row_c = memory.log_corpus(
            "copy parcel_ledger.md to sortbox_7", "copy", "R2", "done",
            verified=True, outcome="ok", tx_id="tx-c",
        )
        ok, _ = buf.admit(
            _episode(
                utterance="copy parcel_ledger.md to sortbox_7",
                corpus_row="copy parcel_ledger.md to sortbox_7",
                intent="copy",
                ring="R2",
                tx_id="tx-c",
                provenance_sha256=_canonical_sha256(row_c),
                voice_cadence="",
            )
        )
        assert ok

        steps = _repo_changed_steps()
        plan = plan_response(None, steps)
        row_v = memory.log_corpus(
            "voice cadence update", "voice_cadence", "R0", "ok",
            verified=True, outcome="ok", tx_id="tx-v",
        )
        ok, _ = buf.admit_voice_cadence(
            utterance="voice cadence update",
            voice_cadence=json.dumps(
                {
                    "source": serialize_plan(plan, Channel.VOICE, "NONE"),
                    "target": "In brief, <REPO_0> shows modified work.",
                    "channel": "voice",
                    "steps": [_step_to_dict(s) for s in steps],
                }
            ),
            provenance_sha256=_canonical_sha256(row_v),
        )
        assert ok

        # Low headroom forces consolidate-only while atomically backing up BOTH brains.
        consolidator = SleepConsolidator(
            mind_dir,
            world_model=world,
            buffer=buf,
            memory=memory,
            memory_probe=lambda: {
                "avail_phys_mib": 128.0,
                "avail_pagefile_mib": 256.0,
                "memory_load_pct": 92.0,
            },
        )
        report = consolidator.consolidate(brain="both", dry_run=False, grant_gpu=False)
        assert report.status == "consolidate-only"
        assert (mind_dir / PRE_SLEEP_BACKUP / "weights.npz").is_file()
        assert (mind_dir / PRE_SLEEP_BACKUP / "weights_int8.npz").is_file()
        assert (mind_dir / PRE_SLEEP_BACKUP / "metadata.json").is_file()
        assert (mind_dir / VOICE_PRE_SLEEP_BACKUP / "weights.npz").is_file()
        assert (mind_dir / VOICE_PRE_SLEEP_BACKUP / "weights_int8.npz").is_file()
        assert (mind_dir / VOICE_PRE_SLEEP_BACKUP / "metadata.json").is_file()

        status = consolidator.status()
        assert status["cortex_rollback_available"] is True
        assert status["voice_rollback_available"] is True
        assert status["voice_wake_count"] == 1
        assert status["last_cortex_report"]["status"] == "consolidate-only"
        assert status["last_voice_report"]["stage_c"]["reason"] == "memory headroom"

        # Corrupt all 6 active files across BOTH brains, then test selective + full rollback.
        for folder in ("cortex_v2", "voice_realizer"):
            for fname in ("weights.npz", "weights_int8.npz", "metadata.json"):
                (mind_dir / folder / fname).write_bytes(b"corrupted-" + fname.encode())

        res_cortex = consolidator.rollback(brain="cortex")
        assert res_cortex["restored"] is True
        assert _sha256(mind_dir / "cortex_v2" / "weights.npz") == hashes["cortex_fp32"]
        assert _sha256(mind_dir / "cortex_v2" / "weights_int8.npz") == hashes["cortex_int8"]
        assert _sha256(mind_dir / "cortex_v2" / "metadata.json") == hashes["cortex_meta"]
        # Voice remained corrupted until voice/both rollback runs.
        assert _sha256(mind_dir / "voice_realizer" / "weights.npz") != hashes["voice_fp32"]

        # Corrupt cortex again and roll back BOTH together.
        (mind_dir / "cortex_v2" / "weights.npz").write_bytes(b"corrupted-again")
        (mind_dir / "cortex_v2" / "weights_int8.npz").write_bytes(b"corrupted-int8-again")
        res_both = consolidator.rollback(brain="both")
        assert res_both["restored"] is True
        assert _sha256(mind_dir / "cortex_v2" / "weights.npz") == hashes["cortex_fp32"]
        assert _sha256(mind_dir / "cortex_v2" / "weights_int8.npz") == hashes["cortex_int8"]
        assert _sha256(mind_dir / "cortex_v2" / "metadata.json") == hashes["cortex_meta"]
        assert _sha256(mind_dir / "voice_realizer" / "weights.npz") == hashes["voice_fp32"]
        assert _sha256(mind_dir / "voice_realizer" / "weights_int8.npz") == hashes["voice_int8"]
        assert _sha256(mind_dir / "voice_realizer" / "metadata.json") == hashes["voice_meta"]


# -- 4. Trainer Isolation, INT8 Export & Promoted Checkpoint Check ---------
class TestTrainerIsolationAndPromotionExport:
    def test_no_torch_in_runtime_and_trainer_safety_contracts(self):
        assert "torch" not in sys.modules
        src = VOICE_TRAINER.read_text(encoding="utf-8")
        assert "sys.addaudithook(offline)" in src
        assert "allow_tf32 = False" in src
        assert "torch.use_deterministic_algorithms(True)" in src
        assert "train_voice_realizer_vocab" not in src
        assert "quantize_checkpoint" in src

    def test_sleep_voice_trainer_dry_run_locks_anchor_vocab(self, tmp_path):
        live_vr = DEFAULT_DIR / "voice_realizer"
        if not (live_vr / "weights.npz").is_file():
            pytest.skip("Promoted VoiceRealizer checkpoint unavailable")
        mind_dir = tmp_path / "mind"
        vr_dir = mind_dir / "voice_realizer"
        vr_dir.mkdir(parents=True)
        shutil.copy2(live_vr / "weights.npz", vr_dir / "weights.npz")
        shutil.copy2(live_vr / "metadata.json", vr_dir / "metadata.json")
        meta = json.loads((vr_dir / "metadata.json").read_text(encoding="utf-8"))

        wake_file = tmp_path / "wake_voice.jsonl"
        steps = _repo_changed_steps()
        plan = plan_response(None, steps)
        wake_file.write_text(
            json.dumps(
                {
                    "source": serialize_plan(plan, Channel.VOICE, "NONE"),
                    "target": "In brief, <REPO_0> shows modified work.",
                    "channel": "voice",
                    "steps": [_step_to_dict(s) for s in steps],
                }
            )
            + "\n",
            encoding="utf-8",
        )
        out_dir = tmp_path / "dry_out"
        finished = subprocess.run(
            [
                *training_python(),
                "-I",
                "-B",
                str(VOICE_TRAINER),
                "--mind-dir",
                str(mind_dir),
                "--out",
                str(out_dir),
                "--wake-voice",
                str(wake_file),
                "--device",
                "cpu",
                "--dry-run",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=120,
            shell=False,
        )
        assert finished.returncode == 0, finished.stderr
        payload = json.loads(finished.stdout.strip().splitlines()[-1])
        assert payload["dry_run"] is True
        assert payload["vocab_size"] == meta["vocab_size"]
        assert payload["replay_ratio"] >= VOICE_ANCHOR_RATIO_FLOOR
        assert payload["wake_voice_invalid"] == 0
        assert not out_dir.exists()
        assert "torch" not in sys.modules

    def test_promote_exports_weights_int8_while_preserving_fp32(self, tmp_path):
        live_vr = DEFAULT_DIR / "voice_realizer"
        if not (live_vr / "weights.npz").is_file():
            pytest.skip("Promoted VoiceRealizer checkpoint unavailable")
        mind_dir = tmp_path / "mind"
        cand = mind_dir / "candidate"
        cand.mkdir(parents=True)
        shutil.copy2(live_vr / "weights.npz", cand / "weights.npz")
        shutil.copy2(live_vr / "metadata.json", cand / "metadata.json")
        fp32_before = _sha256(cand / "weights.npz")

        report = _good_voice_report(cand)
        installed = voice_promote(mind_dir, cand, report)
        assert installed["promoted"] is True
        active = mind_dir / "voice_realizer"
        assert (active / "weights.npz").is_file()
        assert (active / "weights_int8.npz").is_file()
        assert _sha256(active / "weights.npz") == fp32_before

        model = VoiceRealizer(active, require_promoted=True)
        assert model.active, model.error
        assert "torch" not in sys.modules


# -- 5. Slow Real GTX 1070 Dual-Sleep End-to-End Test ----------------------
@pytest.mark.slow
def test_real_voice_sleep_cycle_learns_wake_cadence_passes_gate7_and_rolls_back(tmp_path):
    live_vr = DEFAULT_DIR / "voice_realizer"
    if not (live_vr / "weights.npz").is_file():
        pytest.skip("Promoted VoiceRealizer checkpoint unavailable")

    mind_dir = tmp_path / "mind"
    vr_dir = mind_dir / "voice_realizer"
    vr_dir.mkdir(parents=True)
    for fname in ("weights.npz", "metadata.json", "weights_int8.npz"):
        if (live_vr / fname).is_file():
            shutil.copy2(live_vr / fname, vr_dir / fname)

    pre_fp32_sha = _sha256(vr_dir / "weights.npz")
    pre_meta = json.loads((vr_dir / "metadata.json").read_text(encoding="utf-8"))

    steps = _repo_changed_steps()
    plan = plan_response(None, steps)
    target_delex = "<REPO_0> has pending local edits."
    pre_model = VoiceRealizer(vr_dir, require_promoted=True)
    assert pre_model.active
    pre_out, _ = pre_model.predict_delex(plan, Channel.VOICE, "NONE")
    assert pre_out != target_delex

    memory = NativeMemory(mind_dir)
    world = WorldModel(mind_dir)
    buf = WakeBuffer(mind_dir)
    row = memory.log_corpus(
        "prefer brisk voice summary", "voice_cadence", "R0", "ok",
        verified=True, outcome="ok", tx_id="tx-voice-e2e",
    )
    ok, reason = buf.admit_voice_cadence(
        utterance="prefer brisk voice summary",
        voice_cadence=json.dumps(
            {
                "source": serialize_plan(plan, Channel.VOICE, "NONE"),
                "target": target_delex,
                "channel": "voice",
                "steps": [_step_to_dict(s) for s in steps],
            }
        ),
        response_style="QUICK",
        target_channel="voice",
        provenance_sha256=_canonical_sha256(row),
        ts=2000.0,
    )
    assert ok, reason

    consolidator = SleepConsolidator(mind_dir, world_model=world, buffer=buf, memory=memory)
    report = consolidator.consolidate(brain="voice", dry_run=False, grant_gpu=True)
    assert report.status == "trained", report.message
    assert report.promoted is True
    assert report.replay_ratio >= VOICE_ANCHOR_RATIO_FLOOR
    assert report.forward_transfer.get("delta", 0.0) > 0.0

    gate7 = next(g for g in report.gates if g["gate"] == 7)
    assert gate7["passed"] is True
    assert gate7["measured"]["bijection_delta"] >= -0.005
    assert gate7["measured"]["realize_bijection_rate"] >= 0.99
    assert gate7["measured"]["adversarial_accepted"] == 0
    assert gate7["measured"]["colon_label_openers"] == 0
    assert gate7["measured"]["double_periods"] == 0
    g7 = gate7["measured"]
    # Absolute 20 ms target when the hardware allows it; otherwise INT8 must not
    # regress against the FP32 reference measured on the same held-out split.
    # The 20 ms figure is below the shipped checkpoint's own recorded CPU p95
    # (39.80 ms FP32 / ~25 ms dequant-once INT8 on this laptop), so the negative
    # result is recorded in SPRINT11_REPORT.md rather than asserted blindly.
    assert g7["int8_p95_ms"] > 0.0
    assert g7["int8_p95_target_met"] or (
        g7["int8_p95_ratio"] is not None
        and g7["int8_p95_ratio"] <= g7["int8_p95_relative_limit"]
    ), g7

    post_meta = json.loads((vr_dir / "metadata.json").read_text(encoding="utf-8"))
    assert post_meta["vocabulary"] == pre_meta["vocabulary"]
    assert (vr_dir / "weights_int8.npz").is_file()

    rb = consolidator.rollback(brain="voice")
    assert rb["restored"] is True
    assert _sha256(vr_dir / "weights.npz") == pre_fp32_sha
    assert "torch" not in sys.modules
