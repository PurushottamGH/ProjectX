import copy

import pytest

from xaip.cognition.agent import XAIP

from xaip.environment.xworld import NavWorld, Observation

def edge(ag, s, a, t):
    ag.learner.nav_transition(s, a, t, {"next": None}, event="fixture")

def test_count_only_writes_do_not_repeat_failed_goal_search():
    ag = XAIP(19, {"use_rules": False})
    edge(ag, "n10000", "ba", "n10001")
    edge(ag, "n10001", "ba", "n10000")
    edge(ag, "n10009", "ba", "n10008")
    labels = ("ba", "be")
    ag.observe(Observation("nav", "n10000", labels, "n10009"))
    ag.begin_episode("adaptive")
    edge(ag, "n10000", "ba", "n10001")
    assert ag.step()["expansions"] == 0
    ag.act()
    ag.learn(Observation("nav", "n10002", labels, "n10009"))
    assert ag.step()["expansions"] > 0

def test_frontier_route_is_reused_without_searching_each_known_step():
    ag = XAIP(19, {"use_rules": False})
    for s, a, t in (("n10000", "ba", "n10001"), ("n10000", "be", "n10000"),
                    ("n10001", "ba", "n10002"), ("n10001", "be", "n10001"),
                    ("n10009", "ba", "n10008")):
        edge(ag, s, a, t)
    labels = ("ba", "be")
    ag.observe(Observation("nav", "n10000", labels, "n10009"))
    ag.begin_episode("adaptive")
    assert ag.step()["reason"] == "planner:frontier"
    assert ag.act() == "ba"
    ag.learn(Observation("nav", "n10001", labels, "n10009"))
    decision = ag.step()
    assert decision["action"] == "ba"
    assert decision["expansions"] == 0

def test_unknown_goal_frontier_route_survives_count_only_write():
    ag = XAIP(19, {"use_rules": False})
    for s, a, t in (("n10000", "ba", "n10001"), ("n10000", "be", "n10000"),
                    ("n10001", "ba", "n10002"), ("n10001", "be", "n10001")):
        edge(ag, s, a, t)
    labels = ("ba", "be")
    ag.observe(Observation("nav", "n10000", labels, "n10099"))
    ag.begin_episode("adaptive")
    assert ag.step()["reason"] == "planner:frontier"
    assert ag.act() == "ba"
    ag.learn(Observation("nav", "n10001", labels, "n10099"))
    decision = ag.step()
    assert decision["action"] == "ba"
    assert decision["expansions"] == 0

def test_bounded_frontier_failure_is_retried_from_a_closer_node():
    ag = XAIP(19, {"use_rules": False})
    labels = ("ba", "be")
    for i in range(9):
        edge(ag, f"n{10000+i}", "ba", f"n{10001+i}")
        edge(ag, f"n{10000+i}", "be", f"n{10000+i}")
    ag.observe(Observation("nav", "n10000", labels, "n10099"))
    ag.begin_episode("adaptive")
    assert ag.step()["reason"] == "planner:novelty"
    for node in ("n10001", "n10002"):
        ag.act()
        ag.learn(Observation("nav", node, labels, "n10099"))
        decision = ag.step()
    assert decision["reason"] == "planner:frontier"
    assert decision["action"] == "ba"

@pytest.mark.parametrize("value", [-0.01, 1.01, float("nan"), float("inf"), "invalid", None])
def test_invalid_claim_value_is_rejected_before_write(value):
    ag = XAIP(7)
    hid = ag.sm.record_outcome({}, 0.5, 0.5, True, True, ["fixture"])
    before = ag.k.full_hash()
    with pytest.raises(ValueError, match="invalid claim value"):
        ag.sm.assert_claim("probability", value, [hid])
    assert ag.k.full_hash() == before

@pytest.mark.parametrize("value", [0.0, 0.2, 1.0])
def test_contradicting_claim_value_is_rejected(value):
    """Bug 2 fix: a single True outcome -> Beta posterior 0.667 (slack ~0.236); 0.0/0.2/1.0 contradict it."""
    ag = XAIP(7)
    hid = ag.sm.record_outcome({}, 0.5, 0.5, True, True, ["fixture"])
    before = ag.k.full_hash()
    with pytest.raises(ValueError, match="contradicts cited evidence"):
        ag.sm.assert_claim("probability", value, [hid])
    assert ag.k.full_hash() == before

@pytest.mark.parametrize("value", [0.5, 0.667, 0.85])
def test_valid_claim_values_keep_evidence_contract(value):
    """Claims near the cited evidence's Beta(1,1) posterior (single True -> 0.667, slack ~0.235) accepted."""
    ag = XAIP(7)
    hid = ag.sm.record_outcome({}, 0.5, 0.5, True, True, ["fixture"])
    ag.sm.assert_claim("probability", value, [hid])
    assert ag.k.store.get("self_model", "C|claim|probability")["content"]["value"] == value

def test_slip_contaminated_episode_stores_clean_skill():
    """Bug 1 fix: an episode with stationary slips (t == s) must store only the node-to-node route,
    so a later retrieval executes it with zero expansions (the P10 BLIND seed 3,000,145 failure)."""
    ag = XAIP(7)
    labels = ("ba", "be")
    # Observed model: ba and be move between nodes.
    edge(ag, "n10000", "ba", "n10001")
    edge(ag, "n10001", "be", "n10002")
    # Simulate a successful episode n10000 -> n10002 whose raw action string includes a slip.
    ag.observe(Observation("nav", "n10000", labels, "n10002"))
    ag.begin_episode("adaptive")
    # Step 1: action ba slips (stay at n10000). Step 2: ba moves to n10001. Step 3: be moves to n10002.
    ag.step(); ag.act(); ag.learn(Observation("nav", "n10000", labels, "n10002"))  # slip: t == s
    ag.step(); ag.act(); ag.learn(Observation("nav", "n10001", labels, "n10002"))
    ag.step(); ag.act(); ag.learn(Observation("nav", "n10002", labels, "n10002", done=True))
    ag.end_episode(True)
    rec = ag.k.store.get("procedural", "S|n10000|n10002")
    assert rec is not None, "a skill should be stored"
    # The stored route must be the clean 2-action route (no stationary slip action retained).
    assert len(rec["content"]["actions"]) == 2
    # Retrieval must trace cleanly with zero BFS expansions.
    ag2 = XAIP(7)
    for s, a, t in (("n10000", "ba", "n10001"), ("n10001", "be", "n10002")):
        edge(ag2, s, a, t)
    ag2.learner.nav_episode("n10000", "n10002", True, rec["content"]["actions"], False, ["fixture"],
                            transitions=[["n10000", "ba", "n10001"], ["n10001", "be", "n10002"]])
    ag2.observe(Observation("nav", "n10000", labels, "n10002"))
    d = ag2.begin_episode("adaptive")
    assert d.get("used_skill") is True and d["expansions"] == 0
