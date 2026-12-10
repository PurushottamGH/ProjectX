"""Phase 5.2 regressions; original tests remain byte-for-byte MASTER copies."""

import hashlib

import random

from pathlib import Path

import pytest

from xaip.cognition.agent import XAIP

from xaip.environment.xworld import Observation

from xaip.language.interface import DetachedResponder

@pytest.mark.parametrize("value", [(40 + 16 * 41 / 62) / 76, 41 / 62])
def test_claim_accepts_current_capability_with_original_single_citation(value):
    ag = XAIP(3)
    features = {"goal_known": True, "plan_found": True, "plan_len": 2, "n_inferred": 0}
    for i in range(60):
        ag.sm.record_outcome(features, 0.5, 0.5, i >= 20, True, [f"fixture:{i}"])
    # H:1 cites a recorded failure, while the current estimates include all 60 outcomes.
    ag.sm.assert_claim("short_plans_reliable", value, ["H:1"])
    rec = ag.k.store.get("self_model", "C|claim|short_plans_reliable")
    assert rec["content"]["value"] == value and rec["provenance"] == ["H:1"]

@pytest.mark.parametrize("value", [0.0, 0.2, 0.99])
def test_contradictory_claim_is_rejected_without_state_change(value):
    ag = XAIP(7)
    hid = ag.sm.record_outcome({}, 0.5, 0.5, True, True, ["fixture"])
    before = ag.k.full_hash()
    with pytest.raises(ValueError, match="claim value contradicts cited evidence"):
        ag.sm.assert_claim("contradiction", value, [hid])
    assert ag.k.full_hash() == before

def test_cited_posterior_uses_requested_slack():
    ag = XAIP(7)
    hid = ag.sm.record_outcome({}, 0.5, 0.5, True, True, ["fixture"])
    # 0.93 lies within sqrt((2/3)*(1/3)/3), but outside the former denominator-4 slack.
    ag.sm.assert_claim("supported", 0.93, [hid])
    assert ag.k.store.get("self_model", "C|claim|supported")["content"]["value"] == 0.93

def language_agent():
    ag = XAIP(11)
    events = ag.learner.nav_transition("n12345", "go", "n12346", {"next": None}, event="fixture")
    for _ in range(24):
        ag.learner._rule_test("INV", True, events[0], "fixture")
    for i in range(4):
        ag.sm.record_outcome({}, 0.5, 0.5, i < 3, True, [events[0]])
    ag.observe(Observation("nav", "n12345", ("go", "ba"), "n12346"))
    ag.step()
    return ag

@pytest.mark.parametrize("query,intent,expected", [
    ("where are you right now?", "where", "n12345"),
    ("what is my goal?", "goal", "n12346"),
    ("have you been to n12345?", "visited", True),
    ("what happens if i take go from n12345?", "predict", {"next": "n12346", "p": 1.0, "source": "observed"}),
    ("does the inv rule hold?", "rule", {"mean": 0.962, "n": 24, "usable": True}),
    ("how confident are you at navigation?", "selfnav", {"p": 0.667, "n": 4}),
])
def test_exact_natural_english_query_is_grounded(query, intent, expected):
    ag = language_agent()
    result = ag.say(query)
    assert result["intent"] == intent and result["status"] == "ok"
    assert result["answer"] == expected
    if intent in ("where", "goal"):
        field = "node" if intent == "where" else "goal"
        assert ag.k.store.get("working", "current")[field] == expected
    else:
        assert result["evidence"]
        for eid in result["evidence"]:
            assert any(eid in ag.k.store.data[ns] for ns in ("semantic", "episodic", "self_history"))
    detached = DetachedResponder(random.Random(0)).respond(query)
    assert detached["intent"] == intent and detached["evidence"] == []
    assert detached["answer"] != expected

@pytest.mark.parametrize("query,intent", [
    ("what happens if i take go from n99999?", "predict"),
    ("does the inv rule hold?", "rule"),
    ("how confident are you at navigation?", "selfnav"),
])
def test_natural_english_unknown_has_no_fabricated_evidence(query, intent):
    result = XAIP(99).say(query)
    assert result["intent"] == intent and result["status"] == "unknown"
    assert result["answer"] is None and result["evidence"] == []
