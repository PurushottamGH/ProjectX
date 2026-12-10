"""Unit tests: memory, world model + rules, planner, self-model, inquiry, controller."""
import math
import random

import pytest

from xaip.action.controller import decide_episode, expected_utility
from xaip.cognition import inquiry as IQ
from xaip.cognition.agent import XAIP
from xaip.environment.xworld import NavWorld
import _runners as R
from xaip.kernel.kernel import Kernel
from xaip.memory.stores import Memory
from xaip.planning.planner import plan
from xaip.world_model.model import WorldModel


# ---------------------------------------------------------------- memory
def test_memory_ops_never_delete_and_require_evidence():
    k = Kernel(1)
    m = Memory(k)
    with pytest.raises(ValueError):
        m.store("LEARNING", "episodic", "x", {}, source="s", provenance=[], reason="r")
    e = m.store("LEARNING", "episodic", "x", {"v": 1}, source="s", provenance=["ev:1"], reason="r")
    b = m.store("LEARNING", "semantic", "belief", {"v": 1}, source="s", provenance=[e], reason="r", key="B|x")
    m.update("LEARNING", "semantic", "B|x", {"v": 2}, reason="u", evidence=[e])
    assert k.store.get("semantic", b)["version"] == 2
    nk = m.supersede("LEARNING", "semantic", "B|x", {"v": 3}, source="s", provenance=[e], reason="better")
    assert k.store.get("semantic", "B|x")["relations"]["superseded_by"] == nk
    assert not Memory.valid(k.store.get("semantic", "B|x")) and Memory.valid(k.store.get("semantic", nk))
    m.invalidate("LEARNING", "semantic", nk, reason="wrong", evidence=[e])
    assert not Memory.valid(k.store.get("semantic", nk))
    with pytest.raises(ValueError):
        m.revise("LEARNING", "semantic", nk, {"v": 4}, reason="nope", evidence=[e])
    m.revise("LEARNING", "semantic", nk, {"v": 4}, reason="revise:fix", evidence=[e])
    assert [r["id"] for r in m.replay()] == [e]
    with pytest.raises(PermissionError):
        m.store("LANGUAGE", "semantic", "b", {}, source="u", provenance=["q"], reason="r")
    assert len(k.store.data["semantic"]) == 2  # nothing removed


# ---------------------------------------------------------------- world model / rules
def _explored(seed, family="torus", steps=150, **kw):
    w = NavWorld(seed, family, 6, 6, n=36, slip=0.1)
    ag = XAIP(seed, kw or None)
    ag.start()
    R.explore(ag, w, steps, "t")
    return ag, w


def test_rules_validated_on_torus_rejected_on_random():
    ag, _ = _explored(11)
    assert ag.wm.usable("INV") and ag.wm.usable("COMM")
    assert not ag.wm.usable("FIX") and not ag.wm.usable("IDEM")
    ag2, _ = _explored(11, "random")
    assert not ag2.wm.usable("INV") and not ag2.wm.usable("COMM")
    assert ag2.wm.inferred() == {}


def test_inferred_edges_mostly_correct_and_never_self_confirming():
    ag, w = _explored(12, steps=80)
    q = R.model_quality(ag, w)
    assert q["inferred"] > 0 and q["inferred_correct"] / q["inferred"] >= 0.9
    # rule tests are counted once per first observation of (node,label)
    n_first = sum(1 for k in ag.k.store.data["semantic"] if k.startswith("T|"))
    assert ag.k.store.get("semantic", "R|FIX")["content"]["n"] == n_first


def test_world_model_incremental_equals_rebuild():
    ag, _ = _explored(13, steps=60)
    a = (dict(ag.wm.facts), dict(ag.wm.inferred()))
    wm2 = WorldModel(ag.k)
    assert (dict(wm2.__dict__.get("facts", {})) or wm2._refresh() or dict(wm2.facts), dict(wm2.inferred())) == a


def test_rules_disabled_config():
    ag, _ = _explored(14, use_rules=False)
    assert ag.wm.inferred() == {}


# ---------------------------------------------------------------- planner
def test_planner_budget_and_correctness():
    ag, w = _explored(15, steps=300)
    nodes = w.truth_nodes()
    for s, g in R.sample_pairs(15, w, 20, "p"):
        pl = plan(ag.wm, s, g, 1000)
        if pl["found"]:
            assert len(pl["path"]) >= w.truth_dist(s, g)
        small = plan(ag.wm, s, g, 2)
        assert small["expansions"] <= 2
    assert plan(ag.wm, nodes[0], nodes[0], 5)["found"]


# ---------------------------------------------------------------- inquiry
def test_inquiry_posterior_and_eig():
    labels = ["a", "b", "c", "d", "e", "f"]
    H = IQ.hypotheses(labels)
    assert len(H) == 15
    post = [1 / 15] * 15
    g_single = IQ.eig(post, H, ("a",), 0.1)
    g_best = max(IQ.eig(post, H, c, 0.1) for c in IQ.experiments(labels))
    assert g_best >= g_single and g_best <= 1.0
    p = IQ.posterior(H, [(("a",), 1), (("a",), 1), (("b",), 0)], 0.1)
    assert abs(sum(p) - 1) < 1e-12
    assert IQ.map_answer(p, H)[0] == "a"
    assert IQ.entropy(post) == pytest.approx(math.log2(15))
    rng = random.Random(0)
    assert IQ.select("heuristic", post, H, labels, 0.1, 7, rng) == ("b",)
    with pytest.raises(ValueError):
        IQ.select("oracle", post, H, labels, 0.1, 0, rng)


# ---------------------------------------------------------------- self-model
def test_self_model_rejects_unsupported_and_corrects_wrong_belief():
    ag = XAIP(3)
    with pytest.raises(ValueError):
        ag.sm.assert_claim("nav_expert", 0.99, [])
    with pytest.raises(ValueError):
        ag.sm.assert_claim("nav_expert", 0.99, ["H:999"])
    f = {"goal_known": True, "plan_found": True, "plan_len": 2, "n_inferred": 0}
    # inject a wrong belief (20 recorded failures, marked as injected evidence) then observe true successes
    for i in range(20):
        ag.sm.record_outcome(f, 0.5, 0.5, False, True, [f"injected:{i}"])
    p0 = ag.sm.predict_success(f)["p"]
    for i in range(40):
        ag.sm.record_outcome(f, 0.5, 0.5, True, True, [f"ev:{i}"])
    p1 = ag.sm.predict_success(f)["p"]
    assert p0 < 0.1 and p1 > 0.6
    hid = ag.k.store.keys("self_history")[0]
    ag.sm.assert_claim("short_plans_reliable", p1, [hid])
    assert ag.k.store.get("self_model", "C|claim|short_plans_reliable")["provenance"] == [hid]


# ---------------------------------------------------------------- controller
def test_controller_modes_and_fixed_budgets():
    ag, w = _explored(16, steps=40)
    unknown = [n for n in w.truth_nodes() if n not in ag.wm.known_nodes()]
    known = sorted(ag.wm.known_nodes())
    s = known[0]
    if unknown:
        assert decide_episode(ag, s, unknown[0], "rule_abstain")["decision"] == "ABSTAIN"
        assert decide_episode(ag, s, unknown[0], "fixed_high")["decision"] == "ATTEMPT"
    d = decide_episode(ag, s, known[-1], "fixed_low")
    assert d["expansions"] <= 10 and d["budget"] == 10
    with pytest.raises(ValueError):
        decide_episode(ag, s, known[-1], "oracle")
    assert expected_utility(1 / 3) == pytest.approx(0.0)
