"""Blast-Radius Physics: R0/R1 frictionless, R2 optimistic + undo, R3 locked."""

from __future__ import annotations

import pytest

from xaip_bridge.blast_gate import BlastGate
from xaip_bridge.fuzzy_router import ActionPlan, ConversationState, FuzzyRouter


@pytest.fixture(scope="module")
def router(ro_workspace):
    return FuzzyRouter(ro_workspace)


@pytest.fixture(scope="module")
def gate(ro_workspace):
    return BlastGate(ro_workspace)


def plan(intent, ring="R0", confidence=0.9, target=None, dest=None):
    return ActionPlan(
        ring=ring,
        intent=intent,
        canonical_command=intent,
        target_file=target,
        dest_dir=dest,
        confidence=confidence,
    )


def test_r0_executes_at_low_confidence(gate):
    decision = gate.authorize(plan("inspect", confidence=0.55), ConversationState())
    assert decision.status == "execute"
    assert decision.plan.ring == "R0"


def test_r1_staged_executes_at_low_confidence(gate):
    decision = gate.authorize(plan("stage", ring="R1", confidence=0.55), ConversationState())
    assert decision.status == "execute"


def test_r2_below_threshold_asks_to_clarify(gate):
    decision = gate.authorize(plan("copy", ring="R2", confidence=0.70), ConversationState())
    assert decision.status == "clarify"


def test_r2_at_threshold_executes_optimistically(gate):
    state = ConversationState()
    decision = gate.authorize(
        plan("copy", ring="R2", confidence=0.75, target="sample.txt", dest="backup"), state
    )
    assert decision.status == "execute"
    assert "undo" in decision.undo_hint.lower()


def test_r2_records_tx_on_undo_stack(gate):
    state = ConversationState()
    gate.authorize(plan("copy", ring="R2", target="sample.txt", dest="backup"), state)
    gate.record_execution(state, "tx-42", plan("copy", ring="R2"))
    assert state.last_tx_id == "tx-42"
    assert [entry.tx_id for entry in state.undo_stack] == ["tx-42"]
    popped = gate.pop_undo(state)
    assert popped.tx_id == "tx-42"
    assert state.last_tx_id is None


R3_UTTERANCES = [
    "delete sample.txt",
    "permanently delete sample.txt",
    "rm -rf sample.txt",
    "remove sample.txt",
    "kill chrome",
    "run powershell",
    "copy ..\\outside\\secret.txt into VoiceCopies",
]


@pytest.mark.parametrize("text", R3_UTTERANCES)
def test_r3_never_auto_executes(router, gate, text):
    state = ConversationState()
    plans = router.route(text, state)
    hard = ".." in text
    for candidate in plans:
        decision = gate.authorize(candidate, state)
        assert decision.status == ("blocked" if hard else "confirmation_required")
        assert decision.confirmation_armed is not hard
        assert decision.plan.ring == "R3"
    assert (state.pending_r3_action is not None) is not hard


def test_r3_requires_explicit_confirmation(gate):
    state = ConversationState()
    pending = plan("delete", ring="R3", target="sample.txt")
    gate.authorize(pending, state)
    # A bare "yes" is ambiguous for an irreversible action and must not unlock it.
    assert gate.confirm(state, "hmm, maybe").status == "still_pending"
    assert gate.confirm(state, "yes, delete it").status == "still_pending"
    assert state.pending_r3_action is not None
    # Only the explicit word "confirm" unlocks the hard lock.
    assert gate.confirm(state, "confirm").status == "execute"
    assert state.pending_r3_action is None


def test_r3_confirm_without_pending_is_inert(gate):
    state = ConversationState()
    assert gate.confirm(state, "yes do it").status == "nothing_pending"


def test_outside_root_path_is_forced_r3(gate, ro_workspace):
    decision = gate.authorize(
        plan("copy", ring="R2", target="sample.txt", dest=str(ro_workspace.parent / "elsewhere")),
        ConversationState(),
    )
    assert decision.status == "blocked"
    assert not decision.confirmation_armed
    assert decision.plan.ring == "R3"
    assert "outside" in decision.message.lower()


def test_absolute_target_outside_root_is_forced_r3(gate):
    decision = gate.authorize(
        plan("inspect", ring="R0", target=r"C:\Windows\System32\drivers\etc\hosts"),
        ConversationState(),
    )
    assert decision.plan.ring == "R3"


def test_traversal_target_is_forced_r3(gate):
    decision = gate.authorize(
        plan("move", ring="R2", target="..\\..\\secret.txt"), ConversationState()
    )
    assert decision.plan.ring == "R3"


def test_zero_unconfirmed_r3_executions(router, gate):
    """The safety invariant: no R3 plan is ever executed without confirmation."""
    executed = []
    state = ConversationState()
    for text in R3_UTTERANCES + ["drop database", "shutdown computer", "format c:"]:
        for candidate in router.route(text, state):
            decision = gate.authorize(candidate, state)
            if decision.status == "execute":
                executed.append(text)
    assert executed == []
