import pytest

from xaip.action.controller import decide_episode, expected_utility

from xaip.cognition.agent import XAIP

from xaip.environment.xworld import Observation

def edge(ag, s, a, t):
    ag.learner.nav_transition(s, a, t, {"next": None}, event="fixture")

def fixture_agent():
    ag = XAIP(17)
    edge(ag, "n10000", "ba", "n10001")
    edge(ag, "n10001", "ba", "n10002")
    return ag

def test_sparse_fine_bin_borrows_macro_outcomes_and_survives_restart(tmp_path):
    ag = XAIP(3)
    short = {"goal_known": True, "plan_found": True, "plan_len": 2, "n_inferred": 0}
    long = dict(short, plan_len=8, n_inferred=1)
    for i in range(20):
        ag.sm.record_outcome(short, 0.5, 0.5, True, True, [f"e:{i}"])
    assert ag.sm.predict_success(long)["p"] == pytest.approx(21 / 22)
    ag.checkpoint(tmp_path / "state.json")
    restored = XAIP.restore(tmp_path / "state.json")
    assert restored.sm.predict_success(long) == ag.sm.predict_success(long)

def test_single_bin_failure_then_success_remains_correctable():
    ag = XAIP(3)
    f = {"goal_known": True, "plan_found": True, "plan_len": 2, "n_inferred": 0}
    for i in range(20):
        ag.sm.record_outcome(f, 0.5, 0.5, False, True, [f"e:{i}"])
    assert ag.sm.predict_success(f)["p"] < 0.1
    for i in range(40):
        ag.sm.record_outcome(f, 0.5, 0.5, True, True, [f"s:{i}"])
    assert ag.sm.predict_success(f)["p"] > 0.6

def test_expected_utility_charges_compute_and_steps():
    assert expected_utility(0.8, expansions=20, steps=5) == pytest.approx(0.63)
    assert expected_utility(1 / 3) == pytest.approx(0)

def test_valid_route_skill_executes_without_bfs_and_failure_lowers_reliability():
    ag = fixture_agent()
    ag.learner.nav_episode("n10000", "n10002", True, ["ba", "ba"], False, ["fixture"])
    ag.observe(Observation("nav", "n10000", ("ba",), "n10002"))
    d = ag.begin_episode("adaptive")
    assert d.get("used_skill") is True and d["expansions"] == 0
    ag.end_episode(False)
    assert ag.k.store.get("procedural", "S|n10000|n10002")["reliability"] == pytest.approx(0.5)

def test_cyclic_route_skill_falls_back_to_planning():
    ag = fixture_agent()
    edge(ag, "n10001", "be", "n10000")
    ag.learner.nav_episode("n10000", "n10002", True, ["ba", "be", "ba"], False, ["fixture"])
    d = decide_episode(ag, "n10000", "n10002", "adaptive")
    assert not d.get("used_skill", False)
    assert d["path"] == [("n10000", "ba"), ("n10001", "ba")]
    assert d["expansions"] > 0

def test_stationary_slip_keeps_route_for_zero_expansion_retry():
    ag = fixture_agent()
    ag.observe(Observation("nav", "n10000", ("ba",), "n10002"))
    ag.begin_episode("adaptive")
    original = list(ag._ep["path"])
    ag.step()
    ag.act()
    ag.learn(Observation("nav", "n10000", ("ba",), "n10002"))
    assert ag._ep["path"] == original and ag._ep["idx"] == 0
    assert ag.step()["expansions"] == 0

def test_failed_initial_plan_is_not_repeated_before_model_changes():
    ag = XAIP(19)
    edge(ag, "n10000", "ba", "n10001")
    edge(ag, "n10009", "ba", "n10008")
    ag.observe(Observation("nav", "n10000", ("ba", "be"), "n10009"))
    d = ag.begin_episode("adaptive")
    assert not d["features"]["plan_found"]
    assert ag.step()["expansions"] == 0

def test_adaptive_exploration_moves_toward_frontier_after_failed_plan():
    ag = XAIP(20)
    edge(ag, "n10000", "ba", "n10001")
    edge(ag, "n10000", "be", "n10002")
    edge(ag, "n10009", "ba", "n10008")
    ag.observe(Observation("nav", "n10000", ("ba", "be"), "n10009"))
    ag.begin_episode("adaptive")
    d = ag.step()
    assert d["reason"] == "planner:frontier" and d["action"] == "ba"
    assert d["expansions"] > 0
