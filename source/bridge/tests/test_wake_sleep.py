"""Sprint 5: Wake-Sleep reflection, goal drift, alias generalization, nudges."""

from __future__ import annotations

import json
import time

from xaip_bridge import live_chat
from xaip_bridge.blast_gate import BlastGate
from xaip_bridge.fuzzy_router import ConversationState
from xaip_bridge.live_chat import BridgeSession
from xaip_bridge.local_retriever import LocalRetriever
from xaip_bridge.native_memory import NativeMemory
from xaip_bridge.native_mind import NativeMind
from xaip_bridge.wake_sleep import WakeSleep, run_reflection


class StubClient:
    def __init__(self):
        self.executions = []
        self.undo_calls = []

    def projectx_execute(self, text, root, **kwargs):
        self.executions.append((text, root))
        return {
            "status": "completed",
            "success": True,
            "tx_id": f"tx-{len(self.executions)}",
            "result": [
                {
                    "status": "files_committed",
                    "changes": [
                        {
                            "kind": "move" if text.lower().startswith("move") else "copy",
                            "source": "sample.txt",
                            "destination": "VoiceCopies/sample.txt",
                        }
                    ],
                }
            ],
        }

    def undo(self, tx_id, reason=""):
        self.undo_calls.append(tx_id)
        return {"status": "undone", "success": True, "tx_id": tx_id}

    def status(self):
        return {"version": "24.0.1"}

    def close(self):
        pass


class NoMutations(StubClient):
    def projectx_execute(self, *args, **kwargs):
        raise AssertionError("a rejected alias reached Ring 0")


def build_wake(memory, workspace):
    retriever = LocalRetriever(memory, workspace)
    retriever.refresh()
    wake = WakeSleep(memory, root=workspace, retriever=retriever)
    return wake, retriever


# -- A. digest ------------------------------------------------------------
def test_digest_classifies_undone_actions_as_reversals(tmp_path, workspace):
    memory = NativeMemory(mind_dir=tmp_path / "mind")
    memory.log_episode(
        utterance="copy sample into backup",
        intent="copy",
        ring="R2",
        outcome="ok",
        executed=True,
        tx_id="tx-keep",
    )
    memory.log_episode(
        utterance="copy sample into VoiceCopies",
        intent="copy",
        ring="R2",
        outcome="ok",
        executed=True,
        tx_id="tx-undo",
    )
    memory.log_episode(
        utterance="undo that", intent="undo", ring="R0", outcome="ok", executed=True
    )
    wake, _retriever = build_wake(memory, workspace)

    digest = wake.run_reflection(memory)

    wins = [item["utterance"] for item in digest["wins"]]
    reversals = [item["utterance"] for item in digest["reversals"]]
    assert wins == ["copy sample into backup"]
    assert reversals == ["copy sample into VoiceCopies"]
    assert digest["win_count"] == 1
    assert digest["reversal_count"] == 1
    assert digest["new_episodes"] == 3
    assert "1 win" in digest["summary"]
    assert "1 reversal" in digest["summary"]


def test_reflection_summary_is_retrievable(tmp_path, workspace):
    memory = NativeMemory(mind_dir=tmp_path / "mind")
    memory.log_episode(
        utterance="copy sample into backup",
        intent="copy",
        ring="R2",
        outcome="ok",
        executed=True,
        tx_id="tx-1",
    )
    wake, retriever = build_wake(memory, workspace)
    wake.run_reflection(memory)

    results = retriever.search("what did I accomplish recently", limit=5)
    assert results[0].source_type == "reflection"
    assert "recent turn" in results[0].snippet


# -- B. drift -------------------------------------------------------------
def test_stale_goal_detected_with_injected_clock(tmp_path, workspace):
    memory = NativeMemory(mind_dir=tmp_path / "mind")
    goal = memory.add_goal("push ProjectX v26.0 to GitHub", priority="high")
    wake, _retriever = build_wake(memory, workspace)
    future = time.time() + 4 * 86400

    digest = wake.run_reflection(memory, now=future)

    stale = digest["stale_goals"]
    assert stale and stale[0]["id"] == goal.id
    assert stale[0]["days"] >= 3.9
    assert "without movement" in stale[0]["text"]


def test_likely_completed_goal_is_recognized(tmp_path, workspace):
    memory = NativeMemory(mind_dir=tmp_path / "mind")
    goal = memory.add_goal("finish v25.2", priority="high")
    memory.log_episode(
        utterance="finished v25.2",
        intent="completion",
        ring="R0",
        outcome="completed",
        executed=True,
    )
    wake, _retriever = build_wake(memory, workspace)

    digest = wake.run_reflection(memory)

    likely = digest["likely_completed"]
    assert likely and likely[0]["id"] == goal.id
    assert "Looks like you finished 'finish v25.2'" in likely[0]["text"]
    assert likely[0]["text"].endswith("want me to mark it done?")


def test_goal_creation_text_is_never_a_completion_milestone(tmp_path, workspace):
    memory = NativeMemory(mind_dir=tmp_path / "mind")
    memory.add_goal("push ProjectX v26.0 to GitHub", priority="high")
    memory.log_episode(
        utterance="add a goal: push ProjectX v26.0 to GitHub",
        intent="add_goal",
        ring="R0",
        outcome="ok",
        executed=True,
    )
    wake, retriever = build_wake(memory, workspace)

    digest = wake.run_reflection(memory)

    assert digest["likely_completed"] == []
    mind = NativeMind(
        memory,
        retriever,
        workspace,
        gate=BlastGate(workspace),
        dispatch=lambda plan: ("did it", "ok", True, "tx-1", ""),
        wake=wake,
    )
    focus = mind.respond("what should I focus on today?", ConversationState())
    assert "I think you finished" not in focus.reply


# -- C. slot generalization ----------------------------------------------
def test_alias_candidate_is_extracted_approved_and_generalized(tmp_path, workspace):
    memory = NativeMemory(mind_dir=tmp_path / "mind")
    memory.add_alias(
        "send sample to vault", "copy sample.txt into VoiceCopies", kind="phrase"
    )
    wake, retriever = build_wake(memory, workspace)

    digest = wake.run_reflection(memory)

    candidates = digest["alias_candidates"]
    assert [(item["alias"], item["target"]) for item in candidates] == [
        ("vault", "VoiceCopies")
    ]
    assert candidates[0]["verified"] is True
    assert candidates[0]["count"] == 1

    approved = wake.approve_alias()
    assert approved is not None
    assert memory.alias_map()["vault"] == "VoiceCopies"

    client = StubClient()
    session = BridgeSession(client=client, root=workspace, memory=memory)
    session.mind = NativeMind(
        memory,
        retriever,
        workspace,
        gate=BlastGate(workspace),
        dispatch=session._dispatch,
        wake=wake,
    )
    result = session.handle("move sample into vault")
    assert result.ring == "R2"
    assert result.executed is True
    assert result.intent == "move"
    assert client.executions
    canonical = client.executions[0][0]
    assert "sample.txt" in canonical
    assert "VoiceCopies" in canonical

    backup = session.handle("back up sample into vault")
    assert backup.ring == "R2"
    assert backup.executed is True
    assert backup.intent == "copy"
    assert "VoiceCopies" in client.executions[-1][0]


def test_two_distinct_phrases_auto_promote_the_alias(tmp_path, workspace):
    memory = NativeMemory(mind_dir=tmp_path / "mind")
    memory.add_alias(
        "send sample to vault", "copy sample.txt into VoiceCopies", kind="phrase"
    )
    memory.add_alias(
        "back up sample into vault", "copy sample.txt into VoiceCopies", kind="phrase"
    )
    wake, _retriever = build_wake(memory, workspace)

    digest = wake.run_reflection(memory)

    assert [(item["alias"], item["target"]) for item in digest["promoted_aliases"]] == [
        ("vault", "VoiceCopies")
    ]
    assert digest["alias_candidates"] == []
    assert memory.alias_map()["vault"] == "VoiceCopies"


def test_destructive_or_traversal_target_never_becomes_an_alias(tmp_path, workspace):
    memory = NativeMemory(mind_dir=tmp_path / "mind")
    memory.add_alias(
        "send sample to vault", r"delete sample.txt into ..\System32", kind="phrase"
    )
    memory.add_alias(
        "send note to vault", r"copy sample.txt into C:\Windows\System32", kind="phrase"
    )
    wake, retriever = build_wake(memory, workspace)

    digest = wake.run_reflection(memory)

    assert digest["alias_candidates"] == []
    assert digest["promoted_aliases"] == []
    assert memory.alias_map() == {}
    assert wake.approve_alias("vault") is None
    assert wake.last_rejections, "unsafe candidates should leave an audit reason"

    client = NoMutations()
    session = BridgeSession(client=client, root=workspace, memory=memory)
    session.mind = NativeMind(
        memory,
        retriever,
        workspace,
        gate=BlastGate(workspace),
        dispatch=session._dispatch,
        wake=wake,
    )
    result = session.handle("send sample to vault")
    assert result.ring == "R3"
    assert result.status == "blocked" and not result.confirmation_armed
    assert result.executed is False
    assert client.executions == []


# -- interruption budget --------------------------------------------------
def test_dismissed_nudge_does_not_repeat_today(tmp_path, workspace):
    memory = NativeMemory(mind_dir=tmp_path / "mind")
    memory.add_goal("stale but real", priority="normal")
    wake, _retriever = build_wake(memory, workspace)
    now = time.time() + 5 * 86400

    rows = wake.actionable(now=now, include_repos=False)
    assert rows
    key = rows[0]["key"]
    assert wake.brief(now=now, registry=None)

    wake.dismiss(key, now=now)
    assert wake.brief(now=now, registry=None) == ""

    tomorrow = now + 86400
    assert wake.brief(now=tomorrow, registry=None)


def test_snooze_dismisses_all_current_nudges(tmp_path, workspace):
    memory = NativeMemory(mind_dir=tmp_path / "mind")
    memory.add_goal("stale but real", priority="normal")
    wake, _retriever = build_wake(memory, workspace)
    now = time.time() + 5 * 86400

    count = wake.snooze(now=now, registry=None)
    assert count >= 1
    assert wake.brief(now=now, registry=None) == ""


def test_brief_slash_respects_the_interruption_budget(tmp_path, workspace, capsys):
    memory = NativeMemory(mind_dir=tmp_path / "mind")
    goal = memory.add_goal("stale but real", priority="normal")
    goal.created_at -= 5 * 86400
    goal.updated_at -= 5 * 86400
    memory._save_goals()
    wake, _retriever = build_wake(memory, workspace)
    client = StubClient()
    session = BridgeSession(client=client, root=workspace, memory=memory, wake=wake)

    assert live_chat._handle_command("/brief", session, client, None, None, None)
    first = capsys.readouterr().out
    assert "Check-in" in first

    rows = wake.actionable(include_repos=False)
    assert rows
    wake.dismiss(rows[0]["key"])
    assert live_chat._handle_command("/brief", session, client, None, None, None)
    second = capsys.readouterr().out
    assert "nothing needs your attention" in second.lower()


# -- non-sticky follow-ups ------------------------------------------------
def test_confirmation_disarms_on_goals_cancel_and_unrelated_turns(tmp_path, workspace):
    memory = NativeMemory(mind_dir=tmp_path / "mind")
    memory.add_goal("finish v25.2", priority="high")
    memory.log_episode(
        utterance="finished v25.2",
        intent="completion",
        ring="R0",
        outcome="completed",
        executed=True,
    )
    wake, retriever = build_wake(memory, workspace)
    mind = NativeMind(
        memory,
        retriever,
        workspace,
        gate=BlastGate(workspace),
        dispatch=lambda plan: ("did it", "ok", True, "tx-1", ""),
        wake=wake,
    )
    state = ConversationState()

    first = mind.respond("did i miss anything?", state)
    assert state.pending_reflection_action
    assert "mark it done" in first.reply.lower()

    goals = mind.respond("what are my goals?", state)
    assert state.pending_reflection_action is None
    assert "finish v25.2" in goals.reply
    assert "didn't catch" not in goals.reply.lower()

    mind.respond("reflect on my work", state)
    assert state.pending_reflection_action
    cancelled = mind.respond("nevermind", state)
    assert state.pending_reflection_action is None
    assert "skipped" in cancelled.reply.lower()

    mind.respond("reflect on my work", state)
    assert state.pending_reflection_action
    hello = mind.respond("hello", state)
    assert state.pending_reflection_action is None
    assert hello.reply

    # Slash commands disarm through the live_chat path as well.
    client = StubClient()
    session = BridgeSession(client=client, root=workspace, memory=memory)
    session.mind = mind
    session.handle("did i miss anything?")
    assert session.state.pending_reflection_action
    assert live_chat._handle_command("/goals", session, client, None, None, None)
    assert session.state.pending_reflection_action is None


def test_yes_marks_the_pending_goal_done(tmp_path, workspace):
    memory = NativeMemory(mind_dir=tmp_path / "mind")
    memory.add_goal("finish v25.2", priority="high")
    memory.log_episode(
        utterance="finished v25.2",
        intent="completion",
        ring="R0",
        outcome="completed",
        executed=True,
    )
    wake, retriever = build_wake(memory, workspace)
    mind = NativeMind(
        memory,
        retriever,
        workspace,
        gate=BlastGate(workspace),
        dispatch=lambda plan: ("did it", "ok", True, "tx-1", ""),
        wake=wake,
    )
    state = ConversationState()
    mind.respond("reflect on my work", state)
    assert state.pending_reflection_action

    done = mind.respond("yes, mark it done", state)
    assert state.pending_reflection_action is None
    assert "marked 'finish v25.2' done" in done.reply.lower()
    assert memory.active_goals() == []


# -- D. corpus ------------------------------------------------------------
def test_corpus_stats_redacts_and_detects_raw_secret_leaks(tmp_path, workspace):
    memory = NativeMemory(mind_dir=tmp_path / "mind")
    memory.add_alias("vault", "VoiceCopies", kind="alias")
    secret = "a1b2c3d4e5f60718293a4b5c6d7e8f90"
    memory.log_corpus(f"token {secret}", "chat", "R0", f"echo {secret}")
    wake, _retriever = build_wake(memory, workspace)

    clean = wake.corpus_stats()
    assert clean["total_turns"] == 1
    assert clean["hex_secret_leaks"] == 0
    assert clean["clean"] is True
    assert clean["taught_rules"] == 1

    row = {
        "ts": time.time(),
        "utterance": f"raw {secret}",
        "resolved_intent": "chat",
        "ring": "R2",
        "grounded_reply": "leaked",
        "user_corrected": False,
    }
    with open(memory.mind_dir / "corpus.jsonl", "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")

    dirty = wake.corpus_stats()
    assert dirty["hex_secret_leaks"] >= 1
    assert dirty["clean"] is False
    assert dirty["rings"]["R2"] == 1


def test_module_level_run_reflection_is_persisted(tmp_path, workspace):
    memory = NativeMemory(mind_dir=tmp_path / "mind")
    memory.log_episode(
        utterance="copy sample into backup",
        intent="copy",
        ring="R2",
        outcome="ok",
        executed=True,
        tx_id="tx-1",
    )
    digest = run_reflection(memory, root=workspace)
    assert digest["win_count"] == 1
    reloaded = NativeMemory(mind_dir=memory.mind_dir)
    assert reloaded.reflections()
    assert reloaded.reflections()[-1]["win_count"] == 1
