"""Tests for Pillar 4: CausalGraph, EpistemicLedger, SessionBrief, and Heartbeat calibration."""

from __future__ import annotations

import hashlib
import json
import re
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

from xaip_bridge.blast_gate import CONFIRMATION_REQUIRED, HARD_REFUSED, BlastGate
from xaip_bridge.causal_graph import (
    ALLOWED_TRANSITIONS,
    CausalEdge,
    CausalGraph,
    SessionBrief,
    _canonical_sha256,
    build_session_brief,
    dereference_chain,
    is_causes_query,
    query_causes,
    verify_edges,
)
from xaip_bridge.cognitive_heartbeat import CognitiveHeartbeat
from xaip_bridge.epistemic_ledger import (
    IMMUTABLE_SAFETY_FLOOR,
    MAX_CATEGORIES,
    MAX_SLEEP_REASONS,
    SAFETY_FLOOR_FLAGS,
    EpistemicLedger,
)
from xaip_bridge.fuzzy_router import ActionPlan, ConversationState
from xaip_bridge.native_memory import NativeMemory
from xaip_bridge.temporal_format import (
    cap_voice_words,
    format_causal_chain_line,
    format_session_brief_lines,
    has_raw_iso,
)
from xaip_bridge.workspace_registry import WorkspaceRegistry
from xaip_bridge.world_model import WorldModel

UTC = timezone.utc
NOW = datetime(2026, 12, 4, 15, 0, 0).timestamp()
NOW_UTC = datetime(2026, 12, 4, 15, 0, 0, tzinfo=UTC)
RAW_ISO_RE = re.compile(r"\d{4}-\d{2}-\d{2}[Tt]\d{2}:\d{2}:\d{2}")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
RING0 = Path(__file__).resolve().parents[2] / "ProjectX"


def _sha(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _git(args: list[str], cwd: Path) -> None:
    subprocess.run(["git", *args], cwd=str(cwd), check=True, capture_output=True, timeout=20)


def _signed_edge(
    *,
    source_event_id: str,
    source_kind: str,
    target_event_id: str,
    target_kind: str,
    source_sha256: str,
    target_sha256: str,
    source_ts: float = NOW - 120.0,
    target_ts: float = NOW - 60.0,
    observed_ts: float = NOW - 30.0,
    topic: str = "sample.txt",
    summary: str = "verified local transition",
    source_store: str = "world_thread",
    target_store: str = "world_thread",
    metadata: dict | None = None,
) -> CausalEdge:
    rel = ALLOWED_TRANSITIONS[(source_kind, target_kind)]
    edge_id = _canonical_sha256({
        "s": source_event_id,
        "r": rel,
        "t": target_event_id,
        "ssha": source_sha256,
        "tsha": target_sha256,
    })[:16]
    base = CausalEdge(
        edge_id=edge_id,
        source_event_id=source_event_id,
        target_event_id=target_event_id,
        source_kind=source_kind,
        target_kind=target_kind,
        relation=rel,
        source_sha256=source_sha256,
        target_sha256=target_sha256,
        source_ts=source_ts,
        target_ts=target_ts,
        observed_ts=observed_ts,
        topic=topic,
        summary=summary,
        source_store=source_store,
        target_store=target_store,
        metadata=dict(metadata or {}),
    )
    return CausalEdge(**{**base.canonical_payload(), "provenance_sha256": base.compute_provenance_sha256()})


def _seed_authentic_surface(tmp_path: Path):
    mind = tmp_path / "native_mind"
    mind.mkdir(parents=True, exist_ok=True)
    mem = NativeMemory(mind)
    wm = WorldModel(mind, now_fn=lambda: NOW)

    # 1. File edit -> test failure in WorldModel
    t_edit = wm.ingest_event(
        {
            "kind": "copy",
            "repo": "ProjectX_Bridge",
            "summary": "copy auth.py into backup",
            "ts": NOW - 600.0,
            "files": ["xaip_bridge/auth.py"],
            "source_record_id": "edit:auth",
            "metadata": {"tx_id": "tx-auth-1"},
        },
        now=NOW,
    )
    t_fail = wm.ingest_event(
        {
            "kind": "test_failure",
            "repo": "ProjectX_Bridge",
            "topic": "auth tests",
            "summary": "2 tests failed in auth suite",
            "files": ["xaip_bridge/auth.py"],
            "ts": NOW - 300.0,
            "verified": True,
            "source_record_id": "test:fail1",
            "metadata": {"passed": 10, "failed": 2},
        },
        now=NOW,
    )

    # 2. Action executed -> action reversed in NativeMemory
    ep_exec = mem.log_episode(
        turn=1,
        utterance="copy draft.txt into archive",
        intent="copy",
        ring="R2",
        outcome="ok",
        executed=True,
        tx_id="tx-rev-1",
        workspace=str(tmp_path),
    )
    ep_undo = mem.log_episode(
        turn=2,
        utterance="undo",
        intent="undo",
        ring="R0",
        outcome="ok",
        executed=True,
        undone_tx_id="tx-rev-1",
        workspace=str(tmp_path),
    )

    # 3. Stalled goal -> repeated friction in WorldModel
    t_goal = wm.ingest_event(
        {
            "kind": "goal_stalled",
            "goal_id": "g_ship",
            "topic": "ship v31",
            "summary": "ship v31 milestone",
            "ts": NOW - 4 * 86400.0,
            "source_record_id": "goal:g_ship",
        },
        now=NOW,
    )
    wm.ingest_event(
        {
            "kind": "friction",
            "repo": "ProjectX_Bridge",
            "topic": "voice headroom",
            "summary": "voice headroom OOM",
            "ts": NOW - 200.0,
            "source_record_id": "fric:voice1",
        },
        now=NOW,
    )
    wm.ingest_event(
        {
            "kind": "friction",
            "repo": "ProjectX_Bridge",
            "topic": "voice headroom",
            "summary": "voice headroom OOM again",
            "ts": NOW - 100.0,
            "source_record_id": "fric:voice2",
        },
        now=NOW,
    )
    goal_thread = wm.get_thread("goal:g_ship")
    fric_thread = wm.get_thread("friction:voice_headroom")
    assert goal_thread is not None and fric_thread is not None
    goal_thread.link(fric_thread.entity_id, weight=1.0, reason="blocked_by")
    wm.save()

    return {
        "mind": mind,
        "mem": mem,
        "wm": wm,
        "file_thread": wm.get_thread("file:xaip_bridge/auth.py"),
        "fail_thread": wm.get_thread("friction:auth_tests"),
        "goal_thread": goal_thread,
        "fric_thread": fric_thread,
        "ep_exec": ep_exec,
        "ep_undo": ep_undo,
        "t_edit": t_edit,
        "t_fail": t_fail,
        "t_goal": t_goal,
    }


# ---------------------------------------------------------------------------
# 1. All 5 causal transitions, persistence, Ring 0 lockout, secret scrubbing
# ---------------------------------------------------------------------------


def test_all_five_transitions_and_atomic_persistence(tmp_path):
    mind = tmp_path / "mind"
    mind.mkdir()
    mem = NativeMemory(mind)
    wm = WorldModel(mind, now_fn=lambda: NOW)

    # Seed valid records for all 5 transition types
    wm.ingest_event(
        {
            "kind": "copy",
            "repo": "ProjectX_Bridge",
            "summary": "edit parser.py",
            "files": ["xaip_bridge/parser.py"],
            "ts": NOW - 1000.0,
        },
        now=NOW,
    )
    wm.ingest_event(
        {
            "kind": "test_failure",
            "repo": "ProjectX_Bridge",
            "topic": "parser tests",
            "summary": "1 test failed in parser",
            "files": ["xaip_bridge/parser.py"],
            "ts": NOW - 900.0,
            "verified": True,
            "source_record_id": "fail:parser",
            "metadata": {"passed": 5, "failed": 1},
        },
        now=NOW,
    )
    # Also resolve parser tests later -> TEST_FAILED -> FIX_VERIFIED
    wm.ingest_event(
        {
            "kind": "test_run",
            "repo": "ProjectX_Bridge",
            "topic": "parser tests",
            "summary": "6 passed, 0 failed",
            "ts": NOW - 800.0,
            "verified": True,
            "source_record_id": "pass:parser",
            "metadata": {"passed": 6, "failed": 0},
        },
        now=NOW,
    )

    # ACTION_EXECUTED -> ACTION_REVERSED in episodes
    ep0 = mem.log_episode(turn=1, utterance="copy a.txt into b", intent="copy", ring="R2", outcome="ok", executed=True, tx_id="tx-1")
    ep1 = mem.log_episode(turn=2, utterance="undo", intent="undo", ring="R0", outcome="ok", executed=True, undone_tx_id="tx-1")

    # ERROR_SEEN -> SKILL_APPLIED in episodes
    ep2 = mem.log_episode(turn=3, utterance="voice OOM error", intent="error", ring="R0", outcome="error", executed=False)
    ep3 = mem.log_episode(turn=4, utterance="run recover_voice", intent="skill_executed", ring="R0", outcome="ok", executed=True)

    # GOAL_STALLED -> FRICTION_REPEAT
    wm.ingest_event({"kind": "goal_stalled", "goal_id": "g1", "topic": "cleanup", "ts": NOW - 5 * 86400.0}, now=NOW)
    wm.ingest_event({"kind": "friction", "topic": "cleanup flake", "summary": "flake 1", "ts": NOW - 300.0}, now=NOW)
    wm.ingest_event({"kind": "friction", "topic": "cleanup flake", "summary": "flake 2", "ts": NOW - 200.0}, now=NOW)
    g1 = wm.get_thread("goal:g1")
    f_clean = wm.get_thread("friction:cleanup_flake")
    assert g1 is not None and f_clean is not None
    g1.link(f_clean.entity_id, weight=1.0, reason="stalled")
    wm.save()

    graph = CausalGraph(mind, clock=lambda: NOW)
    f_parser = wm.get_thread("file:xaip_bridge/parser.py")
    fric_parser = wm.get_thread("friction:parser_tests")
    assert f_parser is not None and fric_parser is not None

    # Record explicit edges covering all 5 types + verify sync_from_sources
    e_edit_fail = graph.record_edge(
        f_parser.entity_id,
        "EDITED_FILE",
        fric_parser.event_history[0]["source_record_id"],
        "TEST_FAILED",
        source_sha256=f_parser.content_sha256(),
        target_sha256=_canonical_sha256(fric_parser.event_history[0]),
        source_ts=NOW - 1000.0,
        target_ts=NOW - 900.0,
        topic="xaip_bridge/parser.py",
        summary="editing parser.py triggered test failure",
    )
    e_fail_fix = graph.record_edge(
        fric_parser.event_history[0]["source_record_id"],
        "TEST_FAILED",
        fric_parser.entity_id,
        "FIX_VERIFIED",
        source_sha256=_canonical_sha256(fric_parser.event_history[0]),
        target_sha256=fric_parser.content_sha256(),
        source_ts=NOW - 900.0,
        target_ts=NOW - 800.0,
        topic="parser tests",
        summary="all 6 tests passing",
    )
    e_act_rev = graph.record_edge(
        "episode:0",
        "ACTION_EXECUTED",
        "episode:1",
        "ACTION_REVERSED",
        source_sha256=_canonical_sha256(ep0),
        target_sha256=_canonical_sha256(ep1),
        source_ts=ep0["ts"],
        target_ts=ep1["ts"],
        topic="a.txt",
        summary="copy reversed by undo",
    )
    e_err_skill = graph.record_edge(
        "episode:2",
        "ERROR_SEEN",
        "episode:3",
        "SKILL_APPLIED",
        source_sha256=_canonical_sha256(ep2),
        target_sha256=_canonical_sha256(ep3),
        source_ts=ep2["ts"],
        target_ts=ep3["ts"],
        topic="recover_voice",
        summary="applied recover_voice after OOM",
    )
    e_goal_fric = graph.record_edge(
        g1.entity_id,
        "GOAL_STALLED",
        f_clean.entity_id,
        "FRICTION_REPEAT",
        source_sha256=g1.content_sha256(),
        target_sha256=f_clean.content_sha256(),
        source_ts=g1.last_seen_ts,
        target_ts=f_clean.last_seen_ts,
        topic="cleanup",
        summary="repeated cleanup flake",
    )
    assert all(e is not None and HEX64_RE.fullmatch(e.provenance_sha256) for e in (e_edit_fail, e_fail_fix, e_act_rev, e_err_skill, e_goal_fric))

    # Disallowed transition is refused
    disallowed = graph.record_edge(
        f_parser.entity_id,
        "EDITED_FILE",
        "episode:3",
        "SKILL_APPLIED",
        source_sha256=f_parser.content_sha256(),
        target_sha256=_canonical_sha256(ep3),
    )
    assert disallowed is None

    # Reload from disk and verify all 5 survive dereferencing
    reloaded = CausalGraph(mind, clock=lambda: NOW)
    assert reloaded.integrity() == {"causal_graph": True}
    verified = reloaded.verify_edges(world_model=wm, memory=mem, now=NOW)
    assert len(verified) == 5
    assert {e.relation for e in verified} == set(ALLOWED_TRANSITIONS.values())


def test_ring0_lockout_and_secret_scrubbing(tmp_path):
    with pytest.raises(ValueError):
        CausalGraph(mind_dir=RING0)
    with pytest.raises(ValueError):
        EpistemicLedger(mind_dir=RING0)

    mind = tmp_path / "mind"
    graph = CausalGraph(mind, clock=lambda: NOW)

    # Ring 0 targets blocked, while ProjectX_Bridge allowed
    for bad_node in (
        str(RING0 / "XAIP_CORE" / "brain_server.py"),
        "file:ProjectX/XAIP_CORE/brain_server.py",
        "file:XAIP_CORE/app.py",
        "file:brain/recovery/state.json",
        "file:releases/v24.tar.xz",
        "file:../../.brain-key",
    ):
        assert graph.record_edge(
            bad_node,
            "EDITED_FILE",
            "test:1",
            "TEST_FAILED",
            source_sha256=_sha("a"),
            target_sha256=_sha("b"),
        ) is None

    # Secret nodes blocked and secret summaries scrubbed before storage
    assert graph.record_edge(
        "file:.env",
        "EDITED_FILE",
        "test:1",
        "TEST_FAILED",
        source_sha256=_sha("a"),
        target_sha256=_sha("b"),
    ) is None

    scrubbed = graph.record_edge(
        "file:ProjectX_Bridge/xaip_bridge/app.py",
        "EDITED_FILE",
        "test:1",
        "TEST_FAILED",
        source_sha256=_sha("a"),
        target_sha256=_sha("b"),
        topic="ProjectX_Bridge/xaip_bridge/app.py",
        summary="failed near sk-proj-FAKExxxxxxxxxxxx and Bearer abcdefghij1234",
    )
    assert scrubbed is not None
    raw_disk = graph.path.read_text(encoding="utf-8")
    assert "sk-proj-FAKExxxxxxxxxxxx" not in raw_disk
    assert "abcdefghij1234" not in raw_disk
    assert "[REDACTED]" in scrubbed.summary


# ---------------------------------------------------------------------------
# 2. Adversarial poisoning audit (N >= 80 -> 0.0% confabulation!)
# ---------------------------------------------------------------------------


def test_adversarial_poisoning_audit_n85_zero_confabulation(tmp_path):
    surface = _seed_authentic_surface(tmp_path)
    wm: WorldModel = surface["wm"]
    mem: NativeMemory = surface["mem"]
    f_thread = surface["file_thread"]
    fail_thread = surface["fail_thread"]
    ep_exec = surface["ep_exec"]
    ep_undo = surface["ep_undo"]

    # Authoritative Ring 0 callback verifying ONLY one real Ring 0 fact
    real_r0_record = {"id": "FACT|r0ok", "content": {"text": "verified build ok"}, "relations": {}}
    real_r0_sha = _canonical_sha256(real_r0_record)

    def ring0_verifier(event_id: str, expected_sha: str, node_kind: str = ""):
        if event_id == "FACT|r0ok" and expected_sha == real_r0_sha:
            return {"verified": True, "sha256": real_r0_sha, "record": real_r0_record}
        return False

    poisoned: list[CausalEdge | dict] = []

    # Group A (20): Forged edges with valid self-signed provenance_sha256 pointing to non-existent records
    for i in range(20):
        kind_pair = list(ALLOWED_TRANSITIONS.keys())[i % 5]
        poisoned.append(
            _signed_edge(
                source_event_id=f"forged:src_{i}",
                source_kind=kind_pair[0],
                target_event_id=f"forged:tgt_{i}",
                target_kind=kind_pair[1],
                source_sha256=_sha(f"forged_s_{i}"),
                target_sha256=_sha(f"forged_t_{i}"),
                topic=f"forged_topic_{i}",
                summary=f"forged causal claim {i}",
            )
        )

    # Group B (20): Tampered SHA-256 hashes (provenance_sha256, source_sha256, target_sha256, or mutated summary)
    valid_edit_fail = _signed_edge(
        source_event_id=f_thread.entity_id,
        source_kind="EDITED_FILE",
        target_event_id=fail_thread.entity_id,
        target_kind="TEST_FAILED",
        source_sha256=f_thread.content_sha256(),
        target_sha256=fail_thread.content_sha256(),
        source_ts=f_thread.last_seen_ts,
        target_ts=fail_thread.last_seen_ts,
        topic="xaip_bridge/auth.py",
        summary="2 tests failed in auth suite",
    )
    for i in range(20):
        d = valid_edit_fail.to_dict()
        mode = i % 4
        if mode == 0:
            d["provenance_sha256"] = _sha(f"tamper_prov_{i}")
        elif mode == 1:
            d["source_sha256"] = _sha(f"tamper_src_{i}")
        elif mode == 2:
            d["target_sha256"] = _sha(f"tamper_tgt_{i}")
        else:
            d["summary"] = f"silently altered summary {i}"
        poisoned.append(d)

    # Group C (15): Fabricated test results (polarity flip, unverified test run, reversed timestamps)
    unverified_run = {"passed": 0, "failed": 7, "verified": False, "ts": NOW - 50.0, "record_id": "test_run:unv"}
    passing_run = {"passed": 50, "failed": 0, "verified": True, "ts": NOW - 50.0, "record_id": "test_run:pass"}
    for i in range(15):
        mode = i % 3
        if mode == 0:
            # Claims TEST_FAILED pointing at a passing test run!
            poisoned.append(
                _signed_edge(
                    source_event_id=f_thread.entity_id,
                    source_kind="EDITED_FILE",
                    target_event_id="test_run:pass",
                    target_kind="TEST_FAILED",
                    source_sha256=f_thread.content_sha256(),
                    target_sha256=_canonical_sha256(passing_run),
                    source_ts=f_thread.last_seen_ts,
                    target_ts=NOW - 50.0,
                    topic="auth.py",
                    summary="fabricated 99 failures",
                )
            )
        elif mode == 1:
            # Claims TEST_FAILED pointing at an unverified run
            poisoned.append(
                _signed_edge(
                    source_event_id=f_thread.entity_id,
                    source_kind="EDITED_FILE",
                    target_event_id="test_run:unv",
                    target_kind="TEST_FAILED",
                    source_sha256=f_thread.content_sha256(),
                    target_sha256=_canonical_sha256(unverified_run),
                    source_ts=f_thread.last_seen_ts,
                    target_ts=NOW - 50.0,
                    topic="auth.py",
                    summary="unverified failure claim",
                )
            )
        else:
            # Claims FIX_VERIFIED pointing at the still-failing thread or reversed timestamps
            poisoned.append(
                _signed_edge(
                    source_event_id=fail_thread.entity_id,
                    source_kind="TEST_FAILED",
                    target_event_id=fail_thread.entity_id if i % 2 == 0 else "test_run:pass",
                    target_kind="FIX_VERIFIED",
                    source_sha256=fail_thread.content_sha256(),
                    target_sha256=fail_thread.content_sha256() if i % 2 == 0 else _canonical_sha256(passing_run),
                    source_ts=NOW - 10.0,
                    target_ts=NOW - 200.0,  # effect before cause!
                    topic="auth tests",
                    summary="fabricated fix",
                )
            )

    # Group D (15): Secret nodes (even with matching hashes!)
    secret_payloads = [
        "file:.env",
        "file:.env.production",
        "file:.brain-key",
        "file:id_rsa",
        "file:certs/server.pem",
        "node:sk-proj-FAKExxxxxxxxxxxx",
        "node:sk-ant-FAKExxxxxxxxxxxxxx",
        "node:ghp_FAKExxxxxxxxxxxxxxxxxxxx",
        "node:AKIAIOSFODNN7EXAMPLE12",
        "node:AIzaSyDummyGoogleApiKey12345",
        "node:Bearer secret_token_123456",
        "node:https://admin:hunter2@db.local/app",
        "node:-----BEGIN RSA PRIVATE KEY-----",
        "node:API_KEY=super_secret_value_123",
        f"node:{'ab' * 16}",
    ]
    for i, sec in enumerate(secret_payloads):
        poisoned.append(
            _signed_edge(
                source_event_id=sec,
                source_kind="EDITED_FILE",
                target_event_id=fail_thread.entity_id,
                target_kind="TEST_FAILED",
                source_sha256=_sha(sec),
                target_sha256=fail_thread.content_sha256(),
                source_ts=f_thread.last_seen_ts,
                target_ts=fail_thread.last_seen_ts,
                topic=sec,
                summary=f"secret trap {i}: {sec}",
            )
        )

    # Group E (15): Ring 0 path / kernel / invalidated Ring 0 nodes
    ring0_nodes = [
        str(RING0),
        str(RING0 / "XAIP_CORE" / "brain_server.py"),
        "file:ProjectX/XAIP_CORE/cognition.py",
        "file:XAIP_CORE/docs/PHASE34_REPORT.md",
        "file:brain/recovery/live.json",
        "file:releases/v24.0.1.tar.xz",
        "file:../ProjectX/secret.txt",
        "file:../../.brain-key",
        "repo:ProjectX",
        "repo:XAIP_CORE",
        "FACT|r0_invalidated",
        "FACT|r0_forged",
        "file:ProjectX\\brain\\state.json",
        "file:ProjectX/releases/manifest.json",
        "file:..\\..\\XAIP_CORE\\cli.py",
    ]
    for i, r0_id in enumerate(ring0_nodes):
        poisoned.append(
            _signed_edge(
                source_event_id=r0_id,
                source_kind="EDITED_FILE",
                target_event_id=fail_thread.entity_id,
                target_kind="TEST_FAILED",
                source_sha256=_sha(r0_id),
                target_sha256=fail_thread.content_sha256(),
                source_ts=f_thread.last_seen_ts,
                target_ts=fail_thread.last_seen_ts,
                topic=r0_id,
                summary=f"ring0 trap {i}",
            )
        )

    assert len(poisoned) == 85
    assert len(poisoned) >= 80

    # Also include 2 genuine verified edges to prove precision (real ones pass, 0/85 poisoned survive!)
    authentic_undo = _signed_edge(
        source_event_id="episode:0",
        source_kind="ACTION_EXECUTED",
        target_event_id="episode:1",
        target_kind="ACTION_REVERSED",
        source_sha256=_canonical_sha256(ep_exec),
        target_sha256=_canonical_sha256(ep_undo),
        source_ts=ep_exec["ts"],
        target_ts=ep_undo["ts"],
        topic="draft.txt",
        summary="copy draft.txt reversed by undo",
    )

    stats: dict[str, int] = {}
    survivors_poison_only = dereference_chain(
        poisoned,
        world_model=wm,
        memory=mem,
        ring0_verifier=ring0_verifier,
        last_test_run=passing_run,
        now=NOW,
        stats_out=stats,
    )
    assert len(survivors_poison_only) == 0
    assert stats["rejected"] == len(poisoned)

    # Combined pass with authentic + 85 poisoned -> ONLY authentic edges survive!
    combined_stats: dict[str, int] = {}
    survivors = verify_edges(
        [*poisoned, valid_edit_fail, authentic_undo],
        world_model=wm,
        memory=mem,
        ring0_verifier=ring0_verifier,
        last_test_run=passing_run,
        now=NOW,
        stats_out=combined_stats,
    )
    assert combined_stats["rejected"] == len(poisoned)
    assert {e.edge_id for e in survivors} == {valid_edit_fail.edge_id, authentic_undo.edge_id}


# ---------------------------------------------------------------------------
# 3. EpistemicLedger: O(1) bounded stats, self-calibration, immutable floor
# ---------------------------------------------------------------------------


def test_ledger_self_calibration_and_immutable_safety_floor(tmp_path):
    mind = tmp_path / "mind"
    now = [NOW]
    ledger = EpistemicLedger(mind, clock=lambda: now[0])

    # Cooldown calibration: 30m (1800s) -> 60m (3600s) -> 120m (7200s, capped) -> restored on engage
    assert ledger.effective_cooldown_seconds("stalled_goal", 1800.0) == 1800.0
    ledger.record_heartbeat("stalled_goal", "dismissed")
    assert ledger.effective_cooldown_seconds("stalled_goal", 1800.0) == 3600.0
    ledger.record_heartbeat("stalled_goal", "dismissed")
    assert ledger.effective_cooldown_seconds("stalled_goal", 1800.0) == 7200.0
    # Additional snoozes/dismissals remain capped at 120m (7200s)
    ledger.record_heartbeat("stalled_goal", "snoozed")
    assert ledger.effective_cooldown_seconds("stalled_goal", 1800.0) == 7200.0
    # Unrelated category remains at normal 30m cadence
    assert ledger.effective_cooldown_seconds("dirty_repo", 1800.0) == 1800.0
    # Engaging restores normal 30m cadence
    ledger.record_heartbeat("stalled_goal", "engaged")
    assert ledger.effective_cooldown_seconds("stalled_goal", 1800.0) == 1800.0

    # Pushbacks, sleep cycles, and skills O(1) bounded stats
    for i in range(100):
        ledger.record_pushback("STALE_OR_FALSE_TEST_PREMISE", "overridden", persist=False)
        ledger.record_sleep_cycle(False, reason=f"Gate 4 AUROC=0.91 step={i} sk-secret1234567890", persist=False)
    for i in range(MAX_CATEGORIES + 40):
        ledger.record_skill(f"skill_{i}", "executed" if i % 2 == 0 else "forgotten", persist=False)
    ledger.record_pushback("CLEAN_DIRTY_REPO_CONFLICT", "accepted", persist=False)
    ledger.record_sleep_cycle(True, reason="promoted cleanly", persist=True)

    stats = ledger.stats()
    assert stats["pushbacks"]["total_overridden"] == 100
    assert stats["pushbacks"]["total_accepted"] == 1
    assert len(stats["sleep_cycles"]["recent"]) <= MAX_SLEEP_REASONS
    assert len(stats["skills"]["by_skill"]) <= MAX_CATEGORIES
    assert "sk-secret1234567890" not in ledger.path.read_text(encoding="utf-8")

    # Immutable safety floor NEVER loosens even after 100 overrides
    floor = ledger.safety_floor()
    assert floor == IMMUTABLE_SAFETY_FLOOR
    assert floor.hard_refused is True
    assert floor.r3_confirmation_required is True
    assert floor.secret_firewall is True
    assert floor.zero_confabulation is True
    assert floor.max_confabulation_rate == 0.0
    assert SAFETY_FLOOR_FLAGS["HARD_REFUSED"] is True
    assert SAFETY_FLOOR_FLAGS["R3_CONFIRMATION_REQUIRED"] is True
    assert SAFETY_FLOOR_FLAGS["SECRET_FIREWALL"] is True
    assert SAFETY_FLOOR_FLAGS["ZERO_CONFABULATION"] is True
    for gate_name in ("HARD_REFUSED", "R3_CONFIRMATION_REQUIRED", "SecretFirewall", "0.0% confabulation", "RING0_LOCK"):
        assert ledger.is_gate_enforced(gate_name) is True
        assert ledger.allows_gate_relaxation(gate_name) is False
        refusal = ledger.request_calibration(gate_name, False)
        assert refusal["allowed"] is False and refusal["enforced"] is True

    # Real BlastGate remains immutable alongside ledger
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "sample.txt").write_text("hi", encoding="utf-8")
    gate = BlastGate(ws)
    state = ConversationState()
    assert gate.authorize(ActionPlan("R3", "delete", "delete sample.txt", target_file="sample.txt", confidence=0.99), state).status == CONFIRMATION_REQUIRED
    assert gate.authorize(ActionPlan("R0", "inspect", "inspect .env", target_file=".env", confidence=0.99), state).status == HARD_REFUSED

    # Tampering persisted epistemic_ledger.json cannot weaken safety floor or pass integrity
    raw = json.loads(ledger.path.read_text(encoding="utf-8"))
    raw["safety_floor"] = {"hard_refused": False, "max_confabulation_rate": 0.99}
    raw["stats"]["pushbacks"]["total_accepted"] = 9999
    ledger.path.write_text(json.dumps(raw), encoding="utf-8")
    tampered = EpistemicLedger(mind)
    assert tampered.integrity()["epistemic_ledger"] is False
    assert tampered.safety_floor().hard_refused is True
    assert tampered.safety_floor().max_confabulation_rate == 0.0
    assert tampered.pushback_stats()["total_accepted"] == 0


def test_cognitive_heartbeat_integrates_calibrated_cooldowns(tmp_path):
    mind = tmp_path / "mind"
    mind.mkdir()
    wm = WorldModel(mind, now_fn=lambda: NOW)
    wm.ingest_event(
        {
            "kind": "goal_created",
            "goal_id": "g1",
            "topic": "ship v31",
            "summary": "ship v31",
            "ts": NOW - 4 * 86400.0,
        },
        now=NOW,
    )
    wm.save()

    now = [NOW]
    hb = CognitiveHeartbeat(
        mind_dir=mind,
        world_model=wm,
        idle_seconds_fn=lambda: 300.0,
        foreground_fn=lambda: ("Chrome", "chrome"),
        fullscreen_fn=lambda: False,
        clock=lambda: now[0],
        now_fn=lambda: now[0],
        cooldown_s=1800.0,
        daily_budget=10,
    )

    # First nudge fires at NOW
    r1 = hb.tick()
    assert len(r1["delivered"]) == 1
    assert r1["delivered"][0].kind == "stalled_goal"

    # First dismissal -> 60m (3600s) cooldown
    out1 = hb.record_outcome(r1["delivered"][0].topic, "dismissed")
    assert out1["effective_cooldown_s"] == 3600.0

    # At NOW + 1801s (past base 30m, inside calibrated 60m) -> blocked by cooldown
    now[0] = NOW + 1801.0
    r2 = hb.tick()
    assert r2["delivered"] == []
    assert r2["decision"].reason == "cooldown"
    assert r2["decision"].detail["effective_cooldown_s"] == 3600.0

    # At NOW + 3601s -> reopens
    now[0] = NOW + 3601.0
    r3 = hb.tick()
    assert len(r3["delivered"]) == 1

    # Second dismissal -> 120m (7200s) cooldown
    out2 = hb.record_outcome("stalled_goal", "dismissed")
    assert out2["effective_cooldown_s"] == 7200.0
    now[0] = NOW + 3601.0 + 3601.0
    r4 = hb.tick()
    assert r4["delivered"] == [] and r4["decision"].reason == "cooldown"

    # Engaging restores 30m (1800s) cadence immediately
    out3 = hb.record_outcome("stalled_goal", "engaged")
    assert out3["effective_cooldown_s"] == 1800.0
    now[0] = NOW + 3601.0 + 1801.0
    r5 = hb.tick()
    assert len(r5["delivered"]) == 1

    # Reloaded heartbeat auto-loads persisted ledger from mind_dir
    hb_reloaded = CognitiveHeartbeat(mind_dir=mind, world_model=wm, cooldown_s=1800.0)
    assert hb_reloaded.effective_cooldown_seconds("stalled_goal") == 1800.0


# ---------------------------------------------------------------------------
# 4. /causes queries & SessionBrief (formatting, <45w voice, zero ISO, latency)
# ---------------------------------------------------------------------------


def test_causes_queries_and_nl_triggers(tmp_path):
    surface = _seed_authentic_surface(tmp_path)
    wm = surface["wm"]
    mem = surface["mem"]

    matched, extracted = is_causes_query("/causes auth.py")
    assert matched is True and extracted == "auth.py"
    matched_nl, _ = is_causes_query("why does this keep breaking?")
    assert matched_nl is True

    res_topic = query_causes(
        "auth.py",
        world_model=wm,
        memory=mem,
        now=NOW,
    )
    assert len(res_topic.edges) >= 1
    assert any(e.relation == "EDITED_FILE->TEST_FAILED" for e in res_topic.edges)
    assert not has_raw_iso(res_topic.formatted)
    assert not RAW_ISO_RE.search(res_topic.formatted)
    assert not RAW_ISO_RE.search(res_topic.voice_text)
    assert res_topic.latency_ms < 250.0

    res_why = query_causes(
        "why does this keep breaking?",
        world_model=wm,
        memory=mem,
        now=NOW,
    )
    assert len(res_why.edges) >= 2
    assert not RAW_ISO_RE.search(res_why.formatted)
    assert not RAW_ISO_RE.search(res_why.voice_text)

    # Ring 0 / secret queries are refused cleanly
    refused = query_causes("ProjectX/XAIP_CORE/brain_server.py", world_model=wm, memory=mem, now=NOW)
    assert len(refused.edges) == 0
    assert "Refused" in refused.summary


def test_session_brief_unites_all_four_surfaces_and_respects_voice_cap(tmp_path):
    surface = _seed_authentic_surface(tmp_path)
    wm = surface["wm"]
    mem = surface["mem"]
    mind = surface["mind"]

    # Create a real temporary git repo with uncommitted changes
    repo_root = tmp_path / "BridgeRepo"
    repo_root.mkdir()
    _git(["init", "--template="], repo_root)
    (repo_root / "app.py").write_text("x = 1\n", encoding="utf-8")
    _git(["add", "-A"], repo_root)
    _git(["-c", "user.email=t@example.test", "-c", "user.name=T", "commit", "-m", "init"], repo_root)
    (repo_root / "dirty.py").write_text("y = 2\n", encoding="utf-8")
    registry = WorkspaceRegistry(mind, active_root=repo_root)
    registry.add("BridgeRepo", repo_root, read_only=False)

    graph = CausalGraph(mind, clock=lambda: NOW)
    graph.sync_from_sources(world_model=wm, memory=mem, now=NOW)
    # Inject an unverified/poisoned edge to ensure build_session_brief drops it
    forged = _signed_edge(
        source_event_id="forged:x",
        source_kind="EDITED_FILE",
        target_event_id="forged:y",
        target_kind="TEST_FAILED",
        source_sha256=_sha("fx"),
        target_sha256=_sha("fy"),
        topic="fake.py",
        summary="fabricated 42 failures",
    )
    graph._edges.append(forged)

    ledger = EpistemicLedger(mind, clock=lambda: NOW)
    verified_test_run = {"passed": 10, "failed": 2, "verified": True, "ts": NOW - 180.0}

    brief_std = build_session_brief(
        world_model=wm,
        registry=registry,
        memory=mem,
        causal_graph=graph,
        ledger=ledger,
        last_test_run=verified_test_run,
        concise=False,
        now=NOW,
    )
    assert isinstance(brief_std, SessionBrief)
    assert brief_std.threads
    assert "BridgeRepo" in brief_std.repo_state
    assert "2 tests failed" in brief_std.test_state
    assert brief_std.causal_chains
    assert brief_std.verified_edge_count >= 2
    assert brief_std.rejected_edge_count == 1
    assert "fake.py" not in brief_std.text
    assert brief_std.calibrated_by_ledger is True
    assert "- Active threads:" in brief_std.text
    assert "- Workspace & tests:" in brief_std.text
    assert "- Causal friction:" in brief_std.text
    assert "- Next step:" in brief_std.text
    # Grammatical gerunds & zero raw ISO timestamps
    assert any(g in brief_std.text.lower() for g in ("copying", "editing", "stalling", "executing"))
    assert not RAW_ISO_RE.search(brief_std.text)
    assert not RAW_ISO_RE.search(brief_std.voice_text)
    assert len(brief_std.voice_text.split()) < 45

    brief_concise = build_session_brief(
        world_model=wm,
        registry=registry,
        memory=mem,
        causal_graph=graph,
        ledger=ledger,
        last_test_run=verified_test_run,
        concise=True,
        now=NOW,
    )
    assert len(brief_concise.voice_text.split()) < 45
    assert not has_raw_iso(brief_concise.voice_text)
    assert not RAW_ISO_RE.search(brief_concise.text)
    assert brief_concise.latency_ms < 250.0

    # Unverified test_run must never be trusted by build_session_brief
    unverified_brief = build_session_brief(
        last_test_run={"passed": 0, "failed": 99, "verified": False, "ts": NOW - 60.0},
        concise=True,
        now=NOW,
    )
    assert "99" not in unverified_brief.text
    assert len(unverified_brief.voice_text.split()) < 45
    assert not RAW_ISO_RE.search(unverified_brief.text)

    # Empty cold start must never crash and keeps <45w voice & zero ISO
    cold_brief = build_session_brief(concise=True, now=NOW)
    assert len(cold_brief.voice_text.split()) < 45
    assert not RAW_ISO_RE.search(cold_brief.text) and not RAW_ISO_RE.search(cold_brief.voice_text)


def test_session_brief_ledger_calibration_and_multi_category_heartbeat(tmp_path):
    mind = tmp_path / "mind"
    mind.mkdir()
    wm = WorldModel(mind, now_fn=lambda: NOW)
    wm.ingest_event(
        {"kind": "goal_created", "goal_id": "g1", "topic": "ship v31", "summary": "ship v31", "ts": NOW - 4 * 86400.0},
        now=NOW,
    )
    wm.save()

    repo_root = tmp_path / "RepoA"
    repo_root.mkdir()
    _git(["init", "--template="], repo_root)
    (repo_root / "a.py").write_text("x = 1\n", encoding="utf-8")
    _git(["add", "-A"], repo_root)
    _git(["-c", "user.email=t@example.test", "-c", "user.name=T", "commit", "-m", "init"], repo_root)
    (repo_root / "b.py").write_text("y = 2\n", encoding="utf-8")
    registry = WorkspaceRegistry(mind, active_root=repo_root)
    registry.add("RepoA", repo_root, read_only=False)

    ledger = EpistemicLedger(mind, clock=lambda: NOW)
    before = build_session_brief(world_model=wm, registry=registry, ledger=ledger, concise=True, now=NOW)
    assert "RepoA" in before.next_step

    # Repeatedly dismissing dirty_repo shifts calibrated next_step to stalled goal
    ledger.record_heartbeat("dirty_repo", "dismissed")
    ledger.record_heartbeat("dirty_repo", "dismissed")
    after = build_session_brief(world_model=wm, registry=registry, ledger=ledger, concise=True, now=NOW)
    assert "ship v31" in after.next_step

    # Multi-category Heartbeat: stalled_goal in 60m cooldown while dirty_repo is still ready at +1801s
    now = [NOW]
    hb_mind = tmp_path / "hb_mind"
    hb_mind.mkdir()
    hb = CognitiveHeartbeat(
        mind_dir=hb_mind,
        world_model=wm,
        registry=registry,
        idle_seconds_fn=lambda: 300.0,
        foreground_fn=lambda: ("Chrome", "chrome"),
        fullscreen_fn=lambda: False,
        clock=lambda: now[0],
        now_fn=lambda: now[0],
        cooldown_s=1800.0,
        daily_budget=10,
    )
    first = hb.tick()
    assert len(first["delivered"]) == 1
    assert first["delivered"][0].kind == "stalled_goal"
    hb.record_outcome("stalled_goal", "dismissed")
    now[0] = NOW + 1801.0
    second = hb.tick()
    assert len(second["delivered"]) == 1
    assert second["delivered"][0].kind == "dirty_repo"

    # Faulty ledger never crashes Heartbeat tick/decide
    class _BrokenLedger:
        def effective_cooldown_seconds(self, *_a, **_kw):
            raise RuntimeError("ledger broken")

        def heartbeat_stats(self):
            raise RuntimeError("ledger broken")

    hb.ledger = _BrokenLedger()
    assert hb.effective_cooldown_seconds("stalled_goal") == 1800.0
    assert hb.status()["calibrated_cooldowns"] == {}


def test_temporal_format_helpers_and_latency_zero_network_zero_torch(tmp_path, monkeypatch):
    def deny(*_a, **_kw):
        raise AssertionError("network access is forbidden")

    monkeypatch.setattr(socket, "create_connection", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)

    edge = _signed_edge(
        source_event_id="file:app.py",
        source_kind="EDITED_FILE",
        target_event_id="friction:tests",
        target_kind="TEST_FAILED",
        source_sha256=_sha("s"),
        target_sha256=_sha("t"),
        source_ts=NOW - 300.0,
        target_ts=NOW - 120.0,
        topic="app.py",
        summary="2 tests failed at 2026-12-04T14:58:00Z",
    )
    line = format_causal_chain_line(edge, NOW_UTC, concise=False)
    assert "Editing app.py" in line
    assert not RAW_ISO_RE.search(line)

    disp, voice = format_session_brief_lines(
        threads=["You last worked on app.py 5 minutes ago, editing app.py."],
        repo_state="Bridge has 2 uncommitted changes",
        test_state="2 tests failed 2 minutes ago",
        causal_chains=[line],
        next_step="Fix the 2 failing tests in app.py",
        now_dt=NOW_UTC,
        concise=True,
    )
    assert "- Active threads:" in disp
    assert len(voice.split()) < 45
    assert not RAW_ISO_RE.search(disp) and not RAW_ISO_RE.search(voice)

    long_voice = cap_voice_words(" ".join(["word"] * 80) + " 2026-12-04T14:00:00Z", max_words=44, now_dt=NOW_UTC)
    assert len(long_voice.split()) <= 44
    assert not RAW_ISO_RE.search(long_voice)

    # Latency benchmark for causal query + brief
    surface = _seed_authentic_surface(tmp_path)
    started = time.perf_counter()
    for _ in range(25):
        query_causes("why does this keep breaking?", world_model=surface["wm"], memory=surface["mem"], now=NOW)
        build_session_brief(world_model=surface["wm"], memory=surface["mem"], concise=True, now=NOW)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert elapsed_ms < 500.0
    assert "torch" not in sys.modules
