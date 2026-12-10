"""The same planning work has already happened before either episode decision."""

from xaip.action.controller import decide_episode, expected_utility, optimistic_p

from xaip.cognition.agent import XAIP

def test_spent_planning_cost_is_charged_to_both_decision_alternatives():
    ag = XAIP(23)
    for i in range(30):
        ag.learner.nav_transition(f"n{10000+i}", "ba", f"n{10001+i}", {"next": None}, event="fixture")
    ag.learner.nav_transition("n20000", "ba", "n20001", {"next": None}, event="fixture")
    features = {"goal_known": True, "plan_found": False, "plan_len": 0, "n_inferred": 0}
    for i in range(300):
        ag.sm.record_outcome(features, 0.5, 0.5, i < 93, True, [f"fixture:{i}"])
    decision = decide_episode(ag, "n10000", "n20000", "adaptive")
    estimate = ag.sm.predict_success(features)
    marginal = expected_utility(optimistic_p(estimate))
    assert marginal > 0
    assert expected_utility(optimistic_p(estimate), decision["expansions"]) < 0
    assert decision["decision"] == "ATTEMPT"
