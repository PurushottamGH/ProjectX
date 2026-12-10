"""Sprint 3 finding #2: workspace habits must never burn Ring 0 proposal slots."""

from __future__ import annotations

import re
import time

import pytest

from xaip_bridge.cortex import CortexClient
from xaip_bridge.habit_compiler import HabitCompiler
from xaip_bridge.live_chat import BridgeSession
from xaip_bridge.symbolic_masker import SymbolicMasker, T0_METADATA_ONLY
from xaip_bridge.xaip_client import XAIPClient

NOVEL = "stash sample into VoiceCopies"


def copy_factory(prompt: str) -> dict:
    files = re.findall(r"<FILE_\d+>", prompt)
    dirs = re.findall(r"<DIR_\d+>", prompt)
    if not files or not dirs:
        return {"reply": "Which file?", "proposed_action": None, "needs_clarification": True}
    return {
        "reply": "Copying.",
        "proposed_action": {
            "intent": "copy",
            "target_symbol": files[0],
            "dest_symbol": dirs[0],
            "canonical_command": f"copy {files[0]} into {dirs[0]}",
        },
        "needs_clarification": False,
    }


def teach_calls(ring0) -> list[dict]:
    return [
        request["body"]
        for request in ring0.requests
        if request["method"] == "POST"
        and request.get("path") == "/api/ask"
        and request.get("body", {}).get("mode") == "teach_phrase"
    ]


def test_workspace_habits_never_call_teach_phrase(ro_workspace, ring0, cortex_server, tmp_path):
    masker = SymbolicMasker(ro_workspace, tier=T0_METADATA_ONLY)
    habits = HabitCompiler(path=tmp_path / "habits.json")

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
        second = session.handle(NOVEL)
        assert first.executed and second.executed

        assert habits.stats()["crystallized"] == 1

        # The invariant: zero proposal slots burned.
        assert teach_calls(ring0) == [], "workspace habit called teach_phrase"

        # The reflex still works with Cortex gone.
        session.cortex = None
        before = len(cortex_server.raw_bodies)
        started = time.perf_counter()
        plan = session.router.route(NOVEL, session.state)
        route_ms = (time.perf_counter() - started) * 1000
        third = session.handle(NOVEL)

    assert third.executed is True
    assert len(cortex_server.raw_bodies) == before
    assert plan[0].reason == "habit"
    assert route_ms < 25.0
    assert teach_calls(ring0) == []


def test_crystallize_pending_skips_workspace_commands(tmp_path):
    from xaip_bridge.habit_compiler import HabitCompiler

    class ExplodingClient:
        def teach_phrase(self, *args, **kwargs):
            raise AssertionError("teach_phrase must not be called for workspace commands")

    habits = HabitCompiler(path=tmp_path / "habits.json")
    for _ in range(2):
        habits.observe("stash sample into VoiceCopies", "copy sample.txt into VoiceCopies", "copy")
    assert habits.crystallize_pending(ExplodingClient()) == []
    habit = habits.lookup("stash sample into VoiceCopies")
    assert habit is not None and habit.crystallized
    assert habit.taught is False
    assert habit.attempted is True


def test_ask_commands_may_still_be_taught(tmp_path):
    """The guard is narrow: deterministic 'ask ...' habits are still offered."""

    class CountingClient:
        def __init__(self):
            self.calls = []

        def teach_phrase(self, phrase, canonical):
            self.calls.append((phrase, canonical))
            return {"accepted": 1, "rejected": 0}

    habits = HabitCompiler(path=tmp_path / "habits.json")
    for _ in range(2):
        habits.observe("what does the deck say", "ask deck status", "chat")
    client = CountingClient()
    taught = habits.crystallize_pending(client)
    assert len(client.calls) == 1
    assert len(taught) == 1
    assert taught[0].taught is True


@pytest.mark.parametrize(
    "command",
    [
        "copy sample.txt into VoiceCopies",
        "move sample.txt to backup",
        "rename sample.txt to other.txt",
        "inspect sample.txt",
        "list files",
        "undo",
        "projectx copy a into b",
        "delete sample.txt",
    ],
)
def test_every_workspace_command_is_guarded(tmp_path, command):
    from xaip_bridge.habit_compiler import is_teachable

    assert is_teachable(command) is False


def test_ask_is_teachable():
    from xaip_bridge.habit_compiler import is_teachable

    assert is_teachable("ask deck status") is True
