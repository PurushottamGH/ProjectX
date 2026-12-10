"""Tests for Pillar 1: the persistent ACT-R Entity-Thread World Model.

Covers exact Base-Level Learning math, the bounded older-access summary, the
fan-limited spreading activation, event ingestion and thread typing, atomic
persistence with digest tamper detection, provenance-carrying /why output, the
HUD continuity cue, and secret scrubbing of thread content.
"""

from __future__ import annotations

import json
import math
import statistics
import time

import pytest

from xaip_bridge.world_model import (
    EntityThread,
    WorldModel,
    _safe_slot,
    _spreading_strength,
)

NOW = 1_800_000_000.0


def _thread(entity_id: str, entity_type: str, *, label: str = "", ts: float = NOW - 10.0) -> EntityThread:
    return EntityThread(
        entity_id=entity_id,
        entity_type=entity_type,
        label=label or entity_id,
        created_ts=ts,
        last_seen_ts=ts,
    )


@pytest.fixture
def wm(tmp_path):
    return WorldModel(tmp_path / "mind", now_fn=lambda: NOW)


# -- ACT-R equations -------------------------------------------------------
def test_entity_thread_rejects_unknown_types_and_statuses():
    with pytest.raises(ValueError):
        EntityThread(entity_id="x", entity_type="ALIEN", label="x", created_ts=NOW, last_seen_ts=NOW)
    with pytest.raises(ValueError):
        EntityThread(
            entity_id="x",
            entity_type="FILE",
            label="x",
            created_ts=NOW,
            last_seen_ts=NOW,
            status="archived",
        )


def test_base_activation_equals_exact_actr_bll(wm):
    accesses = [NOW - 10.0, NOW - 100.0, NOW - 1000.0]
    thread = EntityThread(
        entity_id="file:a.py",
        entity_type="FILE",
        label="a.py",
        created_ts=accesses[0],
        last_seen_ts=accesses[-1],
        access_times=accesses,
    )
    expected = math.log(sum((NOW - t) ** -0.5 for t in accesses))
    assert wm.base_activation(thread, now=NOW) == pytest.approx(expected, rel=1e-9)


def test_base_activation_honors_decay_parameter(tmp_path):
    model = WorldModel(tmp_path / "mind", now_fn=lambda: NOW, decay_d=1.0)
    accesses = [NOW - 4.0, NOW - 9.0, NOW - 16.0]
    thread = EntityThread(
        entity_id="file:a.py",
        entity_type="FILE",
        label="a.py",
        created_ts=accesses[0],
        last_seen_ts=accesses[-1],
        access_times=accesses,
    )
    expected = math.log(sum((NOW - t) ** -1.0 for t in accesses))
    assert model.base_activation(thread, now=NOW) == pytest.approx(expected, rel=1e-9)


def test_recent_access_window_is_bounded_and_older_summary_exact(wm):
    thread = _thread("file:a.py", "FILE")
    for offset in range(100):
        thread.record_access(NOW - 1000.0 + offset)

    assert len(thread.access_times) == 16
    assert thread.older_access_count == 84
    assert thread.older_first_ts == pytest.approx(NOW - 1000.0)
    assert thread.older_last_ts == pytest.approx(NOW - 1000.0 + 83)
    assert thread.last_seen_ts == pytest.approx(NOW - 1000.0 + 99)

    # A zero-width older summary is exact: m accesses at the same instant.
    collapsed = EntityThread(
        entity_id="file:b.py",
        entity_type="FILE",
        label="b.py",
        created_ts=NOW - 100.0,
        last_seen_ts=NOW - 100.0,
        older_access_count=5,
        older_first_ts=NOW - 100.0,
        older_last_ts=NOW - 100.0,
    )
    expected = math.log(5 * (100.0 ** -0.5))
    assert wm.base_activation(collapsed, now=NOW) == pytest.approx(expected, rel=1e-9)


def test_bounded_summary_tracks_full_history_within_one_percent(wm):
    accesses = [NOW - 1600.0 + offset for offset in range(1600)]
    thread = _thread("file:a.py", "FILE")
    for stamp in accesses:
        thread.record_access(stamp)

    exact = math.log(sum((NOW - t) ** -0.5 for t in accesses))
    approximate = wm.base_activation(thread, now=NOW)
    assert len(thread.access_times) == 16
    assert thread.older_access_count == 1584
    assert approximate == pytest.approx(exact, rel=0.01)


def test_spreading_strength_fan_effect_is_monotone_and_positive():
    assert _spreading_strength(1, 2.0) == pytest.approx(2.0)
    assert _spreading_strength(4, 2.0) == pytest.approx(2.0 - math.log(4.0))
    high_fan = _spreading_strength(10_000, 2.0)
    assert 0.0 < high_fan < _spreading_strength(4, 2.0)


def test_spreading_activation_uses_fan_limit_and_edge_weights(wm):
    cue = _thread("repo:bridge", "REPO", label="Bridge")
    wm._threads[cue.entity_id] = cue
    targets = []
    for index in range(4):
        target = _thread(f"file:f{index}.py", "FILE", label=f"f{index}.py")
        wm._threads[target.entity_id] = target
        cue.link(target.entity_id, weight=1.0, reason="in_repo")
        targets.append(target)

    spread, reasons = wm.spreading_activation(targets[0], [(cue.entity_id, 1.0, True)])
    assert spread == pytest.approx(2.0 - math.log(4.0))
    assert reasons and reasons[0].startswith("in_repo:Bridge(fan=4)")

    # Ambient channels boost children but not the ambient container itself.
    self_ambient, _ = wm.spreading_activation(cue, [(cue.entity_id, 1.0, False)])
    self_explicit, _ = wm.spreading_activation(cue, [(cue.entity_id, 1.0, True)])
    assert self_ambient == pytest.approx(0.5)
    assert self_explicit == pytest.approx(2.0)


# -- ingestion and typed threads ------------------------------------------
def test_ingest_event_creates_typed_linked_threads_with_provenance(wm):
    touched = wm.ingest_event(
        {
            "kind": "execute",
            "repo": "ProjectX_Bridge",
            "files": ["xaip_bridge/live_chat.py"],
            "goal_id": "g1",
            "topic": "wire /threads",
            "summary": "Executed the approved move",
            "ts": NOW,
        },
        now=NOW,
    )
    repo = wm.get_thread("repo:projectx_bridge")
    file = wm.get_thread("file:xaip_bridge/live_chat.py")
    goal = wm.get_thread("goal:g1")

    assert repo is not None and repo.entity_type == "REPO"
    assert file is not None and file.entity_type == "FILE"
    assert goal is not None and goal.entity_type == "GOAL"
    assert {repo.entity_id, file.entity_id, goal.entity_id} <= {t.entity_id for t in touched}
    assert repo.epistemic_tag == "verified_execution"
    assert len(file.source_sha256) == 64
    assert file.event_history and file.event_history[-1]["kind"] == "execute"
    assert any(edge["target_id"] == file.entity_id and edge["reason"] == "in_repo" for edge in repo.linked_entities)
    assert any(edge["target_id"] == goal.entity_id and edge["reason"] == "repo_goal" for edge in repo.linked_entities)
    assert any(edge["target_id"] == goal.entity_id and edge["reason"] == "goal_file" for edge in file.linked_entities)


def test_test_failure_opens_friction_and_verified_pass_resolves_it(wm):
    wm.ingest_event(
        {
            "kind": "test_run",
            "repo": "Bridge",
            "ts": NOW - 60.0,
            "summary": "3 tests failed",
            "metadata": {"passed": 0, "failed": 3},
        },
        now=NOW,
    )
    friction = wm.get_thread("friction:bridge_test_failures")
    assert friction is not None and friction.entity_type == "FRICTION"
    assert friction.open_blockers
    assert friction.metadata["fail_streak"] == 1

    # A second consecutive failure escalates the friction thread to blocked.
    wm.ingest_event(
        {
            "kind": "test_run",
            "repo": "Bridge",
            "ts": NOW - 45.0,
            "summary": "3 tests still failed",
            "metadata": {"passed": 0, "failed": 3},
        },
        now=NOW,
    )
    friction = wm.get_thread("friction:bridge_test_failures")
    assert friction.status == "blocked"
    assert friction.metadata["fail_streak"] == 2

    wm.ingest_event(
        {
            "kind": "test_run",
            "repo": "Bridge",
            "ts": NOW - 30.0,
            "verified": True,
            "summary": "120 tests passed",
            "metadata": {"passed": 120, "failed": 0},
        },
        now=NOW,
    )
    friction = wm.get_thread("friction:bridge_test_failures")
    assert friction.status == "resolved"
    assert not friction.open_blockers
    assert wm.get_thread("repo:bridge").metadata["pass_streak"] == 1


def test_repeated_undo_marks_file_reversed_and_opens_reversal_friction(wm):
    wm.ingest_event(
        {
            "kind": "move",
            "repo": "Bridge",
            "files": ["notes.txt"],
            "ts": NOW - 100.0,
            "summary": "Moved notes.txt",
            "metadata": {"tx_id": "tx-9"},
        },
        now=NOW,
    )
    wm.ingest_event(
        {
            "kind": "undo",
            "repo": "Bridge",
            "files": ["notes.txt"],
            "ts": NOW - 50.0,
            "summary": "Undid move notes.txt",
            "metadata": {"undone_tx_id": "tx-9"},
        },
        now=NOW,
    )
    file = wm.get_thread("file:notes.txt")
    assert file.status == "reversed"
    assert file.metadata["reversal_count"] == 1
    assert wm.get_thread("friction:reversal_notes_txt") is None

    wm.ingest_event(
        {
            "kind": "undo",
            "repo": "Bridge",
            "files": ["notes.txt"],
            "ts": NOW - 25.0,
            "summary": "Undid another move notes.txt",
            "metadata": {"undone_tx_id": "tx-10"},
        },
        now=NOW,
    )
    reversal = wm.get_thread("friction:reversal_notes_txt")
    assert reversal is not None and reversal.entity_type == "FRICTION"
    assert reversal.status == "blocked"
    assert reversal.metadata["reversal_count"] == 2
    assert wm.get_thread("file:notes.txt").metadata["reversal_count"] == 2


def test_ingest_is_bounded_in_memory(wm):
    timings = []
    for step in range(200):
        started = time.perf_counter()
        wm.ingest_event(
            {"kind": "turn", "repo": "Bridge", "summary": f"step {step}", "ts": NOW + step},
            now=NOW + step,
            persist=False,
        )
        timings.append((time.perf_counter() - started) * 1000.0)
    assert statistics.median(timings) < 5.0


# -- persistence and integrity --------------------------------------------
def test_save_load_roundtrip_and_digest_tamper_detection(tmp_path):
    mind = tmp_path / "mind"
    first = WorldModel(mind, now_fn=lambda: NOW)
    first.ingest_event(
        {
            "kind": "friction",
            "repo": "Bridge",
            "topic": "voice buffer OOM",
            "summary": "Piper allocation failed",
            "ts": NOW - 5.0,
        },
        now=NOW,
    )
    assert first.integrity()["world_model"] is True

    second = WorldModel(mind, now_fn=lambda: NOW)
    assert second.integrity()["world_model"] is True
    assert second.stats()["thread_count"] == first.stats()["thread_count"]
    assert second.get_thread("friction:voice_buffer_oom").source_sha256 == first.get_thread(
        "friction:voice_buffer_oom"
    ).source_sha256

    payload = json.loads((mind / "world_model.json").read_text(encoding="utf-8"))
    payload["threads"][0]["label"] = "tampered label"
    (mind / "world_model.json").write_text(json.dumps(payload), encoding="utf-8")
    third = WorldModel(mind, now_fn=lambda: NOW)
    assert third.integrity()["world_model"] is False
    assert any("digest" in error for error in third._integrity_errors)

    (mind / "world_model.json").write_text("{not json", encoding="utf-8")
    fourth = WorldModel(mind, now_fn=lambda: NOW)
    assert fourth.integrity()["world_model"] is False
    assert any("unreadable" in error for error in fourth._integrity_errors)


# -- explanations and continuity -----------------------------------------
def test_explain_topic_reports_blockers_links_and_provenance(wm):
    wm.ingest_event(
        {
            "kind": "friction",
            "repo": "Bridge",
            "files": ["xaip_bridge/voice_io.py"],
            "topic": "voice buffer OOM",
            "summary": "Piper allocation failed during warmup",
            "blocker": "voice buffer OOM on warm",
            "source_record_id": "tx-42",
            "ts": NOW - 5.0,
        },
        now=NOW,
    )
    explanation = wm.explain_topic("voice buffer OOM", now=NOW)
    assert explanation.matched is True
    assert explanation.thread is not None
    assert explanation.activation is not None
    assert explanation.open_blockers and "OOM" in explanation.open_blockers[0]
    assert "Verified state:" in explanation.text
    assert "Open blockers:" in explanation.text
    assert "Provenance: verified_execution (tx-42, sha " in explanation.text
    assert explanation.provenance[0]["entity_id"] == "friction:voice_buffer_oom"
    assert len(explanation.provenance[0]["sha8"]) == 8


def test_continuity_recall_returns_friction_hud_cue(wm):
    wm.ingest_event(
        {
            "kind": "friction",
            "repo": "Bridge",
            "topic": "voice buffer OOM",
            "summary": "Piper allocation failed during warmup",
            "blocker": "voice buffer OOM on warm",
            "ts": NOW - 5.0,
        },
        now=NOW,
    )
    recall = wm.continuity_recall("", now=NOW)
    assert recall.top_thread is not None
    assert recall.top_thread.thread.entity_id == "friction:voice_buffer_oom"
    assert recall.hud_cue.startswith("Friction: voice buffer OOM")
    assert "You last worked on" in recall.summary

    specific = wm.continuity_recall("what happened with voice buffer OOM?", now=NOW)
    assert specific.top_thread is not None
    assert specific.top_thread.thread.entity_id == "friction:voice_buffer_oom"

    missing = wm.continuity_recall("what happened with quantum chromodynamics?", now=NOW)
    assert missing.top_thread is None
    assert "don't have a verified thread" in missing.summary


def test_stats_reports_typed_counts_and_integrity(wm):
    wm.ingest_event(
        {"kind": "goal_created", "goal_id": "g1", "topic": "ship Sprint 9", "ts": NOW - 10.0},
        now=NOW,
    )
    stats = wm.stats()
    assert stats["thread_count"] >= 1
    assert stats["active_count"] >= 1
    assert stats["friction_count"] == 0
    assert stats["integrity_errors"] == 0
    assert stats["top_label"]


# -- slot hygiene ---------------------------------------------------------
def test_secrets_and_double_periods_are_scrubbed_from_slots(wm):
    secret = "sk-" + "A" * 20
    wm.ingest_event(
        {
            "kind": "note",
            "repo": "Bridge",
            "topic": "api key",
            "summary": f"token {secret} and TOKEN=abcdef123456 done..",
            "ts": NOW,
        },
        now=NOW,
    )
    thread = wm.get_thread("decision:api_key")
    blob = json.dumps(thread.to_dict())
    assert secret not in blob
    assert "abcdef123456" not in blob
    assert ".." not in thread.last_verified_state
    assert ".." not in _safe_slot("Outcome: finished.. now")
