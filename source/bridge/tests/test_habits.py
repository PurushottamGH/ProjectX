"""Online habit crystallization: System 1 reflex distilled from verified Cortex work."""

from __future__ import annotations

import json
import re
import time

import pytest

from xaip_bridge.cortex import CortexClient
from xaip_bridge.habit_compiler import HabitCompiler
from xaip_bridge.live_chat import BridgeSession
from xaip_bridge.symbolic_masker import SymbolicMasker, T0_METADATA_ONLY
from xaip_bridge.xaip_client import XAIPClient

NOVEL = "stash sample into VoiceCopies"


@pytest.fixture(scope="module")
def masker(ro_workspace):
    return SymbolicMasker(ro_workspace, tier=T0_METADATA_ONLY)


@pytest.fixture
def habits(tmp_path):
    return HabitCompiler(path=tmp_path / "habits.json")


def copy_factory(prompt: str) -> dict:
    files = re.findall(r"<FILE_\d+>", prompt)
    dirs = re.findall(r"<DIR_\d+>", prompt)
    if not files or not dirs:
        return {
            "reply": "I need a clearer file name.",
            "proposed_action": None,
            "needs_clarification": True,
        }
    return {
        "reply": "Copying it over now.",
        "proposed_action": {
            "intent": "copy",
            "target_symbol": files[0],
            "dest_symbol": dirs[0],
            "canonical_command": f"copy {files[0]} into {dirs[0]}",
        },
        "needs_clarification": False,
    }


# -- ledger ----------------------------------------------------------------
def test_observe_counts_and_crystallizes(habits):
    first = habits.observe(NOVEL, "copy sample.txt into VoiceCopies", "copy")
    assert first.count == 1
    assert first.crystallized is False

    second = habits.observe(NOVEL, "copy sample.txt into VoiceCopies", "copy")
    assert second.count == 2
    assert second.crystallized is True


def test_normalization_is_stable(habits):
    habits.observe("Stash   sample into VoiceCopies!", "copy sample.txt into VoiceCopies", "copy")
    habits.observe("stash sample into voicecopies", "copy sample.txt into VoiceCopies", "copy")
    assert len(habits.all()) == 1


def test_lookup_only_returns_crystallized(habits):
    habits.observe(NOVEL, "copy sample.txt into VoiceCopies", "copy")
    assert habits.lookup(NOVEL) is None
    habits.observe(NOVEL, "copy sample.txt into VoiceCopies", "copy")
    found = habits.lookup(NOVEL)
    assert found is not None
    assert found.canonical_command == "copy sample.txt into VoiceCopies"


def test_ledger_persists(tmp_path):
    path = tmp_path / "habits.json"
    compiler = HabitCompiler(path=path)
    compiler.observe(NOVEL, "copy sample.txt into VoiceCopies", "copy")
    compiler.observe(NOVEL, "copy sample.txt into VoiceCopies", "copy")
    assert path.exists()
    reloaded = HabitCompiler(path=path)
    found = reloaded.lookup(NOVEL)
    assert found is not None and found.crystallized


def test_ledger_lives_under_scratch_by_default(workspace):
    default = HabitCompiler()
    assert ".scratch" in str(default.path)
    assert default.path.name == "habits.json"


# -- end to end ------------------------------------------------------------
def test_three_turn_crystallization_end_to_end(ro_workspace, ring0, masker, habits, cortex_server):
    cortex_server.set_reply_factory(copy_factory)
    cortex = CortexClient(
        masker=masker, url=cortex_server.url, key="k", model="mock", provider="openai"
    )
    with XAIPClient(ring0.url, retry_delay=0.01) as client:
        session = BridgeSession(
            client=client,
            root=ro_workspace,
            masker=masker,
            cortex=cortex,
            habits=habits,
        )

        first = session.handle(NOVEL)
        assert first.executed is True
        assert first.tx_id
        calls_after_first = len(cortex_server.raw_bodies)
        assert calls_after_first >= 1

        second = session.handle(NOVEL)
        assert second.executed is True
        assert len(cortex_server.raw_bodies) > calls_after_first

        taught = [
            request["body"]
            for request in ring0.requests
            if request["method"] == "POST"
            and request.get("path") == "/api/ask"
            and request.get("body", {}).get("mode") == "teach_phrase"
        ]
        # Sprint 4 invariant: workspace commands never burn a proposal slot.
        assert taught == [], "workspace habit called Ring 0 teach_phrase"
        habit = habits.lookup(NOVEL)
        assert habit is not None and habit.crystallized and habit.taught is False

        # Turn 3: Cortex is gone entirely. The reflex must carry it.
        session.cortex = None
        calls_before_third = len(cortex_server.raw_bodies)
        # Warm the reflex path once and discard it, so the measured sample is
        # the crystallized reflex rather than first-use allocator/OS cost.
        warmed = session.handle(NOVEL)
        assert warmed.executed is True
        assert len(cortex_server.raw_bodies) == calls_before_third, "warm-up called Cortex"
        started = time.perf_counter()
        third = session.handle(NOVEL)
        elapsed_ms = (time.perf_counter() - started) * 1000

    assert third.executed is True
    assert third.tx_id
    assert len(cortex_server.raw_bodies) == calls_before_third, "turn 3 still called Cortex"
    assert elapsed_ms < 25.0, f"crystallized reflex took {elapsed_ms:.1f} ms"
    assert third.latency_ms < 25.0


def test_habit_hit_bypasses_router_confidence(ro_workspace, habits):
    from xaip_bridge.fuzzy_router import ConversationState, FuzzyRouter

    habits.observe(NOVEL, "copy sample.txt into VoiceCopies", "copy")
    habits.observe(NOVEL, "copy sample.txt into VoiceCopies", "copy")
    router = FuzzyRouter(ro_workspace, habits=habits)
    plans = router.route(NOVEL, ConversationState())
    assert plans[0].intent == "copy"
    assert plans[0].ring == "R2"
    assert plans[0].target_file == "sample.txt"
    assert plans[0].dest_dir == "VoiceCopies"
    assert plans[0].confidence >= 0.9


def test_ring0_rejection_is_reported_honestly(ring0, habits):
    """Ring 0 refuses non-deterministic commands; the reflex must still work."""
    from xaip_bridge.xaip_client import XAIPClient

    ring0.set_teach_rejected()
    # 'ask ...' is the only teachable family, so it exercises the refusal path.
    habits.observe("what does the deck say", "ask deck status", "chat")
    habits.observe("what does the deck say", "ask deck status", "chat")

    with XAIPClient(ring0.url, retry_delay=0.01) as client:
        accepted = habits.crystallize_pending(client)

    assert accepted == [], "a refused lesson must not be reported as taught"
    habit = habits.lookup("what does the deck say")
    assert habit is not None and habit.crystallized, "local reflex must survive"
    assert habit.taught is False
    assert "deterministic" in habit.taught_reason
    assert habits.stats()["refused"] == 1
    # A refused lesson is not retried forever.
    with XAIPClient(ring0.url, retry_delay=0.01) as client:
        assert habits.crystallize_pending(client) == []


def test_habit_ledger_is_gitignored():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    ignored = (root / ".gitignore").read_text(encoding="utf-8")
    assert ".scratch" in ignored
