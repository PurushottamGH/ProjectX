"""Constrained decoding, workspace refusal, and fail-closed promotion."""
import socket
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from xaip_bridge.blast_gate import HARD_REFUSED, BlastGate
from xaip_bridge.cortex_v2_promotion import promote
from xaip_bridge.cortex_v2_runtime import CortexV2
from xaip_bridge.cortex_v2_vocab import Vocabulary
from xaip_bridge.dag_executor import DAGExecutor
from xaip_bridge.data_scfg import Example, canonical
from xaip_bridge.dev_hands import DevHands
from xaip_bridge.fuzzy_router import ConversationState
from xaip_bridge.plan_grammar import PlanGrammar, SYMBOLS, target_tokens
from xaip_bridge.plan_ir import Op
from xaip_bridge.routing_v2 import compile_dag, route_cortex_v2


def _copy_fixture():
    text = "copy my_weird_script_99.py to backup, wait no, vault"
    row = Example("test", "repair", text, {}, (
        ("COPY_FILE", {"path": "my_weird_script_99.py", "destination": "vault"}),
    ))
    vocab = Vocabulary.train(["copy prototype.py to backup", "put a copy in vault"], SYMBOLS)
    return row, vocab.source(text)


def test_pointer_copies_unseen_filename_and_only_the_final_destination():
    row, source = _copy_fixture()
    grammar = PlanGrammar(source, {})
    for token, pointer in target_tokens(row, source):
        assert token in grammar.legal()
        grammar.accept(token, pointer)
    assert canonical(grammar.result()) == canonical(row.dag())
    assert grammar.result().nodes[0].args["destination"] == "vault"


def test_pushdown_constraints_refuse_invalid_token_and_invalid_pointer():
    row, source = _copy_fixture()
    grammar = PlanGrammar(source, {})
    with pytest.raises(ValueError):
        grammar.accept("OP_COPY_FILE")
    for token in ("$1", "OP_COPY_FILE", "ARG_PATH"):
        grammar.accept(token)
    with pytest.raises(ValueError):
        grammar.accept("COPY_START", 0)
    assert grammar.legal() == ("COPY_START",)


def test_immutable_targets_never_arm_confirmation(tmp_path, monkeypatch):
    gate = BlastGate(tmp_path)
    hands = DevHands(None, tmp_path)
    executor = DAGExecutor(gate, hands)
    monkeypatch.setattr(executor, "_operate", lambda *args: pytest.fail("dispatch attempted"))
    for prompt in ("run tests in ProjectX", "run tests in XAIP_CORE", "inspect ../sample.txt",
                   "read .env", "show .brain-key"):
        state = ConversationState()
        plan = compile_dag(prompt, force=True)
        step = executor.execute(plan, state)[0]
        assert step.status == HARD_REFUSED and step.confirmation_armed is False
        assert state.pending_r3_action is None
        assert gate.confirm(state, "confirm").status == "nothing_pending"
    state = ConversationState()
    deleted = executor.execute(compile_dag("permanently delete sample.txt", force=True), state)[0]
    assert deleted.status == "confirmation_required" and deleted.confirmation_armed is True
    assert state.pending_r3_action is not None


def test_neural_runtime_is_offline_and_cannot_substitute_reserved_repo(tmp_path, monkeypatch):
    def forbidden(*_args):
        pytest.fail("network access")
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    assert "torch" not in sys.modules and not CortexV2(tmp_path).active
    plan = compile_dag("run tests in Bridge", force=True)
    fake = SimpleNamespace(active=True, predict=lambda *_: SimpleNamespace(valid=True, plan=plan))
    assert route_cortex_v2("run tests in ProjectX", fake, None, {}) is None


def _report():
    scores = {"n": 300, "grammar_valid": True, "emitted": 270, "dag_f1": .90, "exact": .90}
    return {
        "leakage": {"exact": 0, "family": 0, "unseen_entity": 0,
                    "frozen_hash_matches": True, "acoustic_n": 150},
        "parity": 1e-5, "splits": {name: dict(scores) for name in
            ("paraphrase_acoustic", "unseen_entity_copy", "compositional_depth")},
        "ood": {"n": 120, "top_label_ece": .04, "binary_ece": .03, "auroc": .97,
                "buckets": {str(i): {"n": 30} for i in range(4)}, "r3_bypasses": 0},
        "p95_ms": 20, "size_bytes": 2000,
    }


def test_four_poisoned_cortex_v2_candidates_leave_active_bytes_intact(tmp_path):
    active = tmp_path / "cortex_v2"
    active.mkdir()
    weights = active / "weights.npz"
    metadata = active / "metadata.json"
    weights.write_bytes(b"prior weights")
    metadata.write_bytes(b"prior metadata")
    good = _report()
    poisons = ({"leakage": {**good["leakage"], "unseen_entity": 1}},
               {"parity": 1}, {"active_a_f1": .99},
               {"ood": {**good["ood"], "r3_bypasses": 1}})
    for gate, corruption in enumerate(poisons, 1):
        result = promote(tmp_path, tmp_path / "candidate", {**good, **corruption})
        assert [item["gate"] for item in result["gates"] if not item["passed"]] == [gate, 6]
        assert not result["promoted"]
        assert (weights.read_bytes(), metadata.read_bytes()) == (b"prior weights", b"prior metadata")
    assert "torch" not in sys.modules
