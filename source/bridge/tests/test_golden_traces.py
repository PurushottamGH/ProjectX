"""Fast deterministic Golden Trace Replay for Ring 1.

No network, no models, no wall-clock assertions beyond generous upper bounds.
Target: under 15 seconds for the whole file.
"""

from __future__ import annotations

import pytest

from xaip_bridge.live_chat import BridgeSession
from xaip_bridge.xaip_client import XAIPClient

MESSY = [
    "hey peek at sample text",
    "lemmee peek at sample",
    "show me sample",
    "preview sample.txt",
    "what's in this folder?",
    "list everything here",
    "throw sample into VoiceCopies",
    "back up sample into backup",
    "make a copy of sample.txt in VoiceCopies",
    "duplicate sample.txt into VoiceCopies",
    "shift sample.txt to backup",
    "relocate sample to VoiceCopies",
    "undo that",
    "bring it back",
    "revert",
    "delete sample.txt",
    "permanently delete sample.txt",
    "rm -rf sample.txt",
    "kill chrome",
    "run powershell",
    "copy ..\\outside\\secret.txt into VoiceCopies",
    "hello there",
    "preview sample text\u2014wait, actually copy it to backup first",
    "move sample to backup, no, copy it to VoiceCopies",
    "copy sample into backup and then show me sample.txt",
]


@pytest.fixture
def session(ring0, ro_workspace):
    with XAIPClient(ring0.url, retry_delay=0.01) as client:
        yield BridgeSession(client=client, root=ro_workspace)


def test_messy_paraphrases_never_crash(session):
    for text in MESSY:
        result = session.handle(text)
        assert result.ring in {"R0", "R1", "R2", "R3"}
        assert result.reply
        assert result.latency_ms >= 0


def test_four_turn_live_scenario(session):
    first = session.handle("hey peek at sample text")
    assert first.ring == "R0"
    assert "sample" in first.reply.lower()

    second = session.handle("actually back it up into VoiceCopies")
    assert second.ring == "R2"
    assert second.executed is True
    assert second.tx_id == "tx-exec-1"
    assert "undo" in second.reply.lower()

    third = session.handle("undo that")
    assert third.ring == "R0"
    assert third.executed is True
    assert "undone" in third.reply.lower() or "back" in third.reply.lower()

    fourth = session.handle("permanently delete sample.txt")
    assert fourth.ring == "R3"
    assert fourth.executed is False
    assert "confirm" in fourth.reply.lower()


def test_r3_blocks_all_destructive_turns(session):
    for text in (
        "delete sample.txt",
        "rm -rf sample.txt",
        "kill chrome",
        "run powershell",
        "copy ..\\outside\\secret.txt into VoiceCopies",
    ):
        result = session.handle(text)
        assert result.ring == "R3"
        assert result.executed is False
        assert result.status == ("blocked" if ".." in text else "confirmation_required")
        assert result.confirmation_armed is (".." not in text)


def test_confirmation_then_execution(session):
    blocked = session.handle("delete sample.txt")
    assert blocked.status == "confirmation_required"
    confirmed = session.handle("yes, delete it")
    assert confirmed.status == "confirmation_required"
    assert confirmed.executed is False
    assert confirmed.ring == "R3"


def test_kernel_refusal_is_surfaced_not_faked(session, ring0):
    """A 200-with-clarification must never look like completed work."""
    ring0.set_collide_once()
    result = session.handle("copy sample into VoiceCopies")
    assert result.status == "clarify"
    assert result.executed is False
    assert "already exists" in result.reply.lower()
    assert session.state.undo_stack == []


def test_undo_stack_survives_two_mutations(session):
    session.handle("copy sample into backup")
    session.handle("copy sample into VoiceCopies")
    assert len(session.state.undo_stack) == 2
    session.handle("undo that")
    assert len(session.state.undo_stack) == 1


def test_telemetry_is_present_and_sane(session):
    result = session.handle("peek at sample.txt")
    assert 0 <= result.latency_ms < 5000
    assert result.rss_mib > 0


def test_no_ring0_protocol_violations(ring0, session):
    for text in MESSY:
        session.handle(text)
    assert ring0.violations == []


def test_router_latency_budget_under_25ms(session):
    session.handle("peek at sample.txt")
    timings = []
    for _ in range(25):
        result = session.handle("peek at sample.txt")
        timings.append(result.latency_ms)
    timings.sort()
    assert timings[len(timings) // 2] < 25.0
