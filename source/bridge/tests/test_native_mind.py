"""The self-built mind: presence, goals, focus, Q&A, self-teaching, R3 safety."""

from __future__ import annotations

import pytest

from xaip_bridge.blast_gate import BlastGate
from xaip_bridge.fuzzy_router import ConversationState, FuzzyRouter
from xaip_bridge.local_retriever import LocalRetriever
from xaip_bridge.native_memory import NativeMemory
from xaip_bridge.native_mind import NativeMind
from xaip_bridge.win32_context import DesktopContext


class Recorder:
    """Stands in for BridgeSession._dispatch; records every authorized plan."""

    def __init__(self):
        self.calls = []

    def __call__(self, plan):
        self.calls.append(plan)
        return (f"did {plan.intent}", "ok", True, "tx-fake-1", "")


@pytest.fixture
def memory(tmp_path):
    return NativeMemory(mind_dir=tmp_path / "mind")


@pytest.fixture
def recorder():
    return Recorder()


@pytest.fixture
def mind(memory, workspace, recorder):
    retriever = LocalRetriever(memory, workspace)
    retriever.refresh()
    return NativeMind(
        memory,
        retriever,
        workspace,
        gate=BlastGate(workspace),
        dispatch=recorder,
        desktop=DesktopContext(workspace),
    )


def say(mind, text, state=None):
    return mind.respond(text, state or ConversationState())


# -- A. presence -----------------------------------------------------------
@pytest.mark.parametrize(
    "text", ["Hello", "hello!", "Good morning", "hey there", "Hi ProjectX"]
)
def test_greetings_are_natural_and_grounded(mind, text):
    reply = say(mind, text)
    assert reply is not None
    assert reply.reply
    assert "couldn't reach" not in reply.reply.lower()
    assert len(reply.reply) < 400


def test_greeting_weaves_in_real_state(mind, memory):
    memory.add_goal("push v24.0.1 to GitHub", priority="high")
    reply = say(mind, "Hello")
    assert "goal" in reply.reply.lower()


def test_how_are_you_is_grounded(mind, memory):
    memory.add_goal("ship v25.2")
    reply = say(mind, "How are you?")
    assert "goal" in reply.reply.lower()


def test_identity_and_capabilities(mind):
    who = say(mind, "Who are you?")
    assert "projectx" in who.reply.lower()
    can = say(mind, "What can you do?")
    assert "goal" in can.reply.lower()
    assert "copy" in can.reply.lower() or "file" in can.reply.lower()


# -- B. goals and notes ----------------------------------------------------
def test_add_goal_plain_english(mind, memory):
    reply = say(mind, "Add a goal: push v24.0.1 to GitHub")
    assert reply.executed is True
    titles = [goal.title for goal in memory.goals()]
    assert any("24.0.1" in title for title in titles)
    assert "24.0.1" in reply.reply


def test_remind_me_creates_a_goal(mind, memory):
    say(mind, "Remind me to clean up AGENTS.md")
    assert any("AGENTS.md" in goal.title for goal in memory.goals())


def test_remember_that_creates_a_note(mind, memory):
    say(mind, "Remember that I want 100% local Python")
    assert any("100% local Python" in note.text for note in memory.notes())


def test_what_are_my_goals(mind, memory):
    memory.add_goal("push v24.0.1 to GitHub", priority="high")
    memory.add_goal("write the sprint 4 report")
    reply = say(mind, "What are my goals?")
    assert "24.0.1" in reply.reply
    assert "sprint 4" in reply.reply.lower()


def test_empty_goal_list_is_honest(mind):
    reply = say(mind, "What are my goals?")
    assert "no active goals" in reply.reply.lower() or "don't have" in reply.reply.lower()


def test_what_do_you_remember(mind, memory):
    memory.add_note("The owner prefers terse answers before coffee")
    reply = say(mind, "What do you remember about coffee?")
    assert "coffee" in reply.reply.lower()


# -- completion ------------------------------------------------------------
def test_completion_is_logged(mind, memory):
    say(mind, "I just finished building v25.1")
    episodes = memory.episodes()
    assert episodes
    assert "25.1" in episodes[-1]["utterance"]


def test_completion_marks_matching_goal_done(mind, memory):
    memory.add_goal("build v25.1")
    say(mind, "I just finished building v25.1")
    assert memory.goals("active") == []


# -- C. focus reasoner -----------------------------------------------------
def test_focus_cites_the_real_goal(mind, memory):
    memory.add_goal("push ProjectX v24.0.1 to GitHub", priority="high")
    memory.add_goal("write the sprint 4 report", priority="low")
    reply = say(mind, "What should I focus on first today?")
    assert "24.0.1" in reply.reply
    assert "couldn't reach" not in reply.reply.lower()


def test_focus_asks_for_a_goal_when_empty(mind):
    reply = say(mind, "What should I focus on?")
    assert "goal" in reply.reply.lower()


def test_compound_completion_and_focus(mind, memory):
    memory.add_goal("push ProjectX v24.0.1 to GitHub", priority="high")
    reply = say(mind, "I just finished building v25.1 - what should I focus on first today?")
    assert "25.1" in reply.reply
    assert "24.0.1" in reply.reply
    assert memory.episodes()


def test_focus_never_mentions_an_api_failure(mind, memory):
    memory.add_goal("ship v25.2")
    reply = say(mind, "what next?")
    assert "reach" not in reply.reply.lower()
    assert "api" not in reply.reply.lower()


# -- D. workspace Q&A ------------------------------------------------------
def test_explain_file_cites_name_and_content(mind, workspace):
    reply = say(mind, "Explain sample.txt")
    assert "sample.txt" in reply.reply
    assert "alpha bravo charlie" in reply.reply.lower()


def test_explain_missing_file_is_honest(mind):
    reply = say(mind, "Explain nonexistent_thing.txt")
    assert "couldn't find" in reply.reply.lower() or "no such" in reply.reply.lower()


def test_whats_in_this_folder(mind):
    reply = say(mind, "What's in this folder?")
    assert "sample.txt" in reply.reply


def test_search_notes(mind, memory):
    memory.add_note("the deploy key lives in the vault", tags=["ops"])
    reply = say(mind, "Search my notes for deploy key")
    assert "deploy" in reply.reply.lower()


# -- E. self teaching ------------------------------------------------------
def test_unknown_phrase_asks_one_short_question(mind):
    state = ConversationState()
    reply = mind.respond("yeet sample to vault", state)
    assert reply.needs_teach is True
    assert state.pending_teach_utterance == "yeet sample to vault"
    assert "haven't learned" in reply.reply.lower() or "not sure" in reply.reply.lower()
    assert len(reply.reply) < 300


def test_teaching_a_phrase_executes_and_persists(mind, memory, recorder, workspace, tmp_path):
    state = ConversationState()
    first = mind.respond("yeet sample to vault", state)
    assert first.needs_teach

    taught = mind.respond("copy sample.txt into VoiceCopies", state)
    assert taught.executed is True
    assert state.pending_teach_utterance is None
    assert recorder.calls and recorder.calls[-1].intent == "copy"
    assert memory.phrase_for("yeet sample to vault") == "copy sample.txt into VoiceCopies"

    reloaded = NativeMemory(mind_dir=memory.mind_dir)
    assert reloaded.phrase_for("yeet sample to vault") == "copy sample.txt into VoiceCopies"

    router = FuzzyRouter(workspace, memory=reloaded)
    plan = router.route("yeet sample to vault", ConversationState())[0]
    assert plan.intent == "copy"
    assert plan.dest_dir == "VoiceCopies"
    assert plan.ring == "R2"


def test_teaching_an_alias_makes_it_work(mind, memory, workspace):
    state = ConversationState()
    mind.respond("hurl sample into the vault", state)
    mind.respond("vault means VoiceCopies", state)

    assert memory.alias_map().get("vault") == "VoiceCopies"
    router = FuzzyRouter(workspace, memory=memory)
    plan = router.route("copy sample into vault", ConversationState())[0]
    assert plan.intent == "copy"
    assert plan.dest_dir == "VoiceCopies"


def test_teaching_a_note(mind, memory):
    state = ConversationState()
    mind.respond("quibble the flarn", state)
    mind.respond("note: quibble means to defer a decision", state)
    assert any("quibble" in note.text.lower() for note in memory.notes())


# -- F. R3 safety ----------------------------------------------------------
def test_teaching_a_destructive_phrase_is_blocked(mind, memory, recorder):
    state = ConversationState()
    mind.respond("obliterate the sample", state)
    reply = mind.respond("permanently delete sample.txt", state)
    assert reply.status == "confirmation_required"
    assert reply.executed is False
    assert recorder.calls == []


def test_taught_traversal_alias_is_blocked(mind, memory, recorder, workspace):
    memory.add_alias("vault", r"..\..\Windows\System32")
    router = FuzzyRouter(workspace, memory=memory)
    plan = router.route("copy sample into vault", ConversationState())[0]
    decision = BlastGate(workspace).authorize(plan, ConversationState())
    assert decision.plan.ring == "R3"
    assert decision.status == "blocked" and not decision.confirmation_armed
    assert recorder.calls == []


def test_taught_shell_phrase_is_blocked(mind, recorder):
    state = ConversationState()
    mind.respond("clean the machine", state)
    reply = mind.respond("run powershell -c Remove-Item -Recurse C:\\", state)
    assert reply.status == "blocked"
    assert state.pending_r3_action is None
    assert recorder.calls == []


def test_corpus_records_every_turn(mind, memory):
    say(mind, "Hello")
    say(mind, "Add a goal: ship v25.2")
    rows = memory.corpus()
    assert len(rows) >= 2
    assert all("utterance" in row and "ring" in row for row in rows)
