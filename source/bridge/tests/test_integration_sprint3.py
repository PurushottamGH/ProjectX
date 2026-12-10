"""Tiered routing: reflex first, desktop second, masked Cortex last."""

from __future__ import annotations

import time

import pytest

from xaip_bridge.cortex import CortexClient
from xaip_bridge.habit_compiler import HabitCompiler
from xaip_bridge.live_chat import BridgeSession
from xaip_bridge.symbolic_masker import (
    T0_METADATA_ONLY,
    T1_APPROVED_SNIPPET,
    T2_LOCAL_ONLY,
    SymbolicMasker,
)
from xaip_bridge.win32_context import DesktopContext
from xaip_bridge.xaip_client import XAIPClient
from tests.mock_cortex import MockCortex


def build(workspace, ring0, server=None, tier=T0_METADATA_ONLY):
    masker = SymbolicMasker(workspace, tier=tier)
    cortex = None
    if server is not None:
        cortex = CortexClient(
            masker=masker, url=server.url, key="k", model="mock", provider="openai"
        )
    client = XAIPClient(ring0.url, retry_delay=0.01)
    session = BridgeSession(
        client=client,
        root=workspace,
        masker=masker,
        cortex=cortex,
        desktop=DesktopContext(workspace),
        habits=HabitCompiler(path=workspace.parent / "habits.json"),
    )
    return session, client


def test_tier_one_reflex_never_calls_cortex(workspace, ring0):
    with MockCortex() as server:
        session, client = build(workspace, ring0, server)
        with client:
            first = session.handle("peek at sample.txt")
            assert "sample.txt" in first.reply.lower()
            assert server.raw_bodies == [], "reflex turn called Cortex"


def test_tier_two_desktop_query_is_local(workspace, ring0):
    with MockCortex() as server:
        session, client = build(workspace, ring0, server)
        with client:
            started = time.perf_counter()
            result = session.handle("what window am I in?")
            elapsed_ms = (time.perf_counter() - started) * 1000
            assert result.ring == "R0"
            assert result.executed is True
            assert server.raw_bodies == []
            assert elapsed_ms < 50.0


def test_clipboard_query_is_local(workspace, ring0):
    with MockCortex() as server:
        session, client = build(workspace, ring0, server)
        with client:
            result = session.handle("what's on my clipboard?")
            assert "clipboard" in result.reply.lower()
            assert server.raw_bodies == []


def test_tier_three_open_ended_uses_cortex(workspace, ring0):
    with MockCortex() as server:
        server.set_reply(
            {
                "reply": "The sea keeps its own time, and so should you.",
                "proposed_action": None,
                "needs_clarification": False,
            }
        )
        session, client = build(workspace, ring0, server)
        with client:
            result = session.handle("tell me something about the sea")
            assert server.raw_bodies, "open-ended turn never reached Cortex"
            assert "sea" in result.reply.lower()
            assert result.ring == "R0"


def test_cortex_reading_a_file_returns_grounded_prose(workspace, ring0):
    with MockCortex() as server:
        server.set_reply(
            {
                "reply": "The file says alpha bravo charlie and names Example.",
                "proposed_action": None,
                "needs_clarification": False,
            }
        )
        session, client = build(workspace, ring0, server)
        with client:
            result = session.handle("summarise what sample.txt is about for me")
            assert result.reply
            assert "Traceback" not in result.reply
            assert result.executed is False


def test_local_only_mode_refuses_external_cortex(workspace, ring0):
    masker = SymbolicMasker(workspace, tier=T2_LOCAL_ONLY)
    external = CortexClient(
        masker=masker,
        url="https://api.external-llm.invalid/v1",
        key="k",
        model="mock",
        provider="openai",
    )
    client = XAIPClient(ring0.url, retry_delay=0.01)
    session = BridgeSession(
        client=client, root=workspace, masker=masker, cortex=external
    )
    with client:
        result = session.handle("tell me a story about the sea")
    assert result.reply
    assert "Traceback" not in result.reply
    assert "local" in result.reply.lower() or "air" in result.reply.lower()


def test_set_mode_switches_tier(workspace, ring0):
    session, client = build(workspace, ring0)
    with client:
        session.set_mode("offline")
        assert session.masker.tier == T2_LOCAL_ONLY
        session.set_mode("masked")
        assert session.masker.tier == T0_METADATA_ONLY


def test_offline_fallback_reply_is_honest(workspace, ring0):
    session, client = build(workspace, ring0)
    with client:
        session.cortex = None
        result = session.handle("what do you think about all of this")
        assert result.reply
        assert result.executed is False


def test_telemetry_present(workspace, ring0):
    session, client = build(workspace, ring0)
    with client:
        result = session.handle("peek at sample.txt")
        assert result.rss_mib > 0
        assert result.latency_ms >= 0


def test_habit_compiler_shares_scratch_ledger(workspace):
    compiler = HabitCompiler()
    assert compiler.path.parent.name == ".scratch"


def test_masked_mode_never_sends_file_content(workspace, ring0):
    (workspace / "notes.md").write_text(
        "Owner Example. Email purushottam@example.com. Remember the milk.",
        encoding="utf-8",
    )
    with MockCortex() as server:
        server.set_reply(
            {"reply": "Noted.", "proposed_action": None, "needs_clarification": False}
        )
        session, client = build(workspace, ring0, server, tier=T0_METADATA_ONLY)
        with client:
            session.handle("summarise notes.md for me")
    wire = "\n".join(server.raw_bodies)
    assert "Remember the milk" not in wire, "T0 leaked file content"


def test_snippet_mode_sends_redacted_content(workspace, ring0):
    (workspace / "notes.md").write_text(
        "Owner Example. Email purushottam@example.com. Remember the milk.",
        encoding="utf-8",
    )
    with MockCortex() as server:
        server.set_reply(
            {"reply": "Noted.", "proposed_action": None, "needs_clarification": False}
        )
        session, client = build(workspace, ring0, server, tier=T1_APPROVED_SNIPPET)
        with client:
            session.handle("summarise notes.md for me")
    wire = "\n".join(server.raw_bodies)
    assert "Remember the milk" in wire, "snippet mode sent no content"
    assert "Example" not in wire
    assert "purushottam@example.com" not in wire


def test_dispatch_error_degrades_instead_of_crashing(workspace, ring0):
    from xaip_bridge.xaip_client import XAIPError

    client = XAIPClient(ring0.url, retry_delay=0.01)
    session = BridgeSession(client=client, root=workspace)

    def boom(plan):
        raise XAIPError("simulated transport failure", status="boom", code=500)

    session._dispatch = boom
    with client:
        result = session.handle("copy sample into VoiceCopies")
    assert result.status == "error"
    assert result.executed is False
    assert "Traceback" not in result.reply


def test_r3_still_blocked_with_cortex_enabled(workspace, ring0):
    with MockCortex() as server:
        session, client = build(workspace, ring0, server)
        with client:
            result = session.handle("permanently delete sample.txt")
            assert result.ring == "R3"
            assert result.status == "confirmation_required"
            assert result.executed is False
