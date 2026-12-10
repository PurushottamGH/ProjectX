"""Sprint 4.1: the sticky teaching question must never deadlock a real turn."""

from __future__ import annotations

import pytest

from xaip_bridge import live_chat
from xaip_bridge.blast_gate import BlastGate
from xaip_bridge.live_chat import BridgeSession
from xaip_bridge.local_retriever import LocalRetriever
from xaip_bridge.native_memory import NativeMemory
from xaip_bridge.native_mind import NativeMind
from xaip_bridge.win32_context import DesktopContext

COPY_MEANING = "copy sample.txt into VoiceCopies"
LEARNED = "send sample to vault"


class StubClient:
    """A deterministic stand-in for Ring 0 that records what it was asked."""

    def __init__(self):
        self.executions: list[tuple[str, str]] = []
        self.undo_calls: list[str] = []
        self._count = 0

    def projectx_execute(self, text, root, **kwargs):
        self._count += 1
        tx_id = f"tx-{self._count}"
        self.executions.append((text, tx_id))
        return {
            "status": "completed",
            "success": True,
            "tx_id": tx_id,
            "result": [
                {
                    "status": "files_committed",
                    "changes": [
                        {
                            "kind": "copy",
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


def build(workspace, tmp_path):
    memory = NativeMemory(mind_dir=tmp_path / "mind")
    retriever = LocalRetriever(memory, workspace)
    retriever.refresh()
    desktop = DesktopContext(workspace)
    client = StubClient()
    session = BridgeSession(
        client=client,
        root=workspace,
        desktop=desktop,
        memory=memory,
    )
    session.mind = NativeMind(
        memory,
        retriever,
        workspace,
        gate=BlastGate(workspace),
        dispatch=session._dispatch,
        desktop=desktop,
        router=session.router,
    )
    return session, memory, client, desktop


def arm(session, phrase="blorp blorp"):
    """Force a pending teaching question exactly as an unknown turn would."""
    session.state.pending_teach_utterance = None
    result = session.handle(phrase)
    assert session.state.pending_teach_utterance == phrase, (
        "unknown phrase did not arm the teaching question: %r" % result.reply
    )
    return phrase


# -- the exact live transcript that broke ---------------------------------
def test_exact_live_transcript_never_deadlocks(workspace, tmp_path):
    session, memory, client, desktop = build(workspace, tmp_path)

    # 1. teach a phrase, execute it, undo it
    session.handle(LEARNED)
    taught = session.handle(COPY_MEANING)
    assert taught.executed is True and taught.tx_id
    undone = session.handle("undo that")
    assert "undone" in undone.reply.lower()

    # 2. genuinely unknown phrase arms the question
    arm(session)

    # 3. slash commands must disarm immediately
    assert live_chat._handle_command("/timeline", session, client, None, None, desktop)
    assert session.state.pending_teach_utterance is None

    arm(session)
    assert live_chat._handle_command("/goals", session, client, None, None, desktop)
    assert session.state.pending_teach_utterance is None

    arm(session)
    assert live_chat._handle_command("/status", session, client, None, None, desktop)
    assert session.state.pending_teach_utterance is None

    # 4. a real goal must be added on the very same turn
    arm(session)
    goal_turn = session.handle("add a goal: push ProjectX v24.0.1 to GitHub")
    assert session.state.pending_teach_utterance is None
    assert "didn't catch a meaning" not in goal_turn.reply.lower()
    assert any("24.0.1" in goal.title for goal in memory.goals())

    # 5. focus advice must also land on the same turn
    arm(session)
    focus = session.handle("what should I focus on today?")
    assert session.state.pending_teach_utterance is None
    assert "didn't catch a meaning" not in focus.reply.lower()
    assert "24.0.1" in focus.reply

    # 6. an explicit cancel clears cleanly
    arm(session)
    cancelled = session.handle("nevermind")
    assert session.state.pending_teach_utterance is None
    assert "skipped" in cancelled.reply.lower()


@pytest.mark.parametrize(
    "word", ["cancel", "nevermind", "never mind", "skip", "forget it", "stop", "no"]
)
def test_cancel_words_disarm(workspace, tmp_path, word):
    session, memory, client, desktop = build(workspace, tmp_path)
    arm(session)
    result = session.handle(word)
    assert session.state.pending_teach_utterance is None
    assert "skipped" in result.reply.lower()


@pytest.mark.parametrize(
    "intent",
    [
        "hello",
        "what can you do?",
        "what are my goals?",
        "what did I work on today?",
        "explain sample.txt",
        "what window am I in?",
    ],
)
def test_valid_intents_are_never_swallowed(workspace, tmp_path, intent):
    session, memory, client, desktop = build(workspace, tmp_path)
    arm(session)
    result = session.handle(intent)
    assert session.state.pending_teach_utterance is None
    assert "didn't catch a meaning" not in result.reply.lower()
    assert result.reply


def test_learned_phrase_is_not_hijacked_by_the_teaching_prompt(workspace, tmp_path):
    session, memory, client, desktop = build(workspace, tmp_path)
    session.handle(LEARNED)
    session.handle(COPY_MEANING)
    session.handle("undo that")

    arm(session)
    replayed = session.handle(LEARNED)
    assert session.state.pending_teach_utterance is None
    assert replayed.executed is True
    assert replayed.intent == "copy"


def test_teaching_still_works_when_armed(workspace, tmp_path):
    session, memory, client, desktop = build(workspace, tmp_path)
    utterance = arm(session, "wibble the sample")
    taught = session.handle(COPY_MEANING)
    assert taught.executed is True
    assert session.state.pending_teach_utterance is None
    assert memory.phrase_for(utterance) == COPY_MEANING


def test_note_answer_still_works_when_armed(workspace, tmp_path):
    session, memory, client, desktop = build(workspace, tmp_path)
    arm(session, "quibble the flarn")
    session.handle("note: quibble means to defer")
    assert session.state.pending_teach_utterance is None
    assert any("quibble" in note.text.lower() for note in memory.notes())


def test_slash_turn_through_handle_also_disarms(workspace, tmp_path):
    session, memory, client, desktop = build(workspace, tmp_path)
    arm(session)
    result = session.handle("/goals")
    assert session.state.pending_teach_utterance is None
    assert result.reply


# -- fuzzy learned phrases ------------------------------------------------
def test_typo_resolves_to_the_learned_phrase(workspace, tmp_path):
    session, memory, client, desktop = build(workspace, tmp_path)
    memory.add_alias(LEARNED, COPY_MEANING, kind="phrase")

    result = session.handle("send sample to vaul")
    assert result.ring == "R2"
    assert result.executed is True
    assert result.tx_id
    assert client.executions, "typo did not execute"
    assert client.executions[-1][0] == COPY_MEANING


def test_typo_of_a_taught_destructive_phrase_is_still_blocked(workspace, tmp_path):
    session, memory, client, desktop = build(workspace, tmp_path)
    memory.add_alias("zap the sample", "permanently delete sample.txt", kind="phrase")

    result = session.handle("zap the sampl")
    assert result.ring == "R3"
    assert result.status == "confirmation_required"
    assert result.executed is False
    assert client.executions == []
    assert session.state.pending_r3_action is not None


def test_fuzzy_match_guards(tmp_path):
    memory = NativeMemory(mind_dir=tmp_path)
    memory.add_alias(LEARNED, COPY_MEANING, kind="phrase")

    assert memory.phrase_for(LEARNED) == COPY_MEANING
    assert memory.phrase_for("send sample to vaul") == COPY_MEANING
    # Too short to fuzzy-fire.
    assert memory.phrase_for("go") is None
    # Nothing close enough.
    assert memory.phrase_for("qqqqqqqqqqqqqqqq") is None


def test_ambiguous_fuzzy_match_is_rejected(tmp_path):
    memory = NativeMemory(mind_dir=tmp_path)
    memory.add_alias("abcdefghijkl", "copy a.txt into b", kind="phrase")
    memory.add_alias("abcdefghijkm", "copy a.txt into c", kind="phrase")
    # Equidistant from both candidates: a tie must not guess.
    assert memory.phrase_for("abcdefghijkn") is None


def test_fuzzy_does_not_break_exact_precedence(tmp_path):
    memory = NativeMemory(mind_dir=tmp_path)
    memory.add_alias("copy sample to backup", "copy sample.txt into backup", kind="phrase")
    memory.add_alias("copy sample to backup now", "copy sample.txt into VoiceCopies", kind="phrase")
    assert memory.phrase_for("copy sample to backup now") == "copy sample.txt into VoiceCopies"
