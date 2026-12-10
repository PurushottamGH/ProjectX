"""v0.2 behavioral contracts; original tests remain unchanged."""
import json
from pathlib import Path

import pytest

from xaip import XAIP
from xaip.action import economics as E
from xaip.action.controller import decide_episode, expected_utility
from xaip.environment.xworld import NavWorld, Observation
from xaip.kernel.kernel import Kernel
from xaip.planning import planner
from xaip.world_model.model import rule_mean


def edge(agent, s, a, t):
    agent.learner.nav_transition(s, a, t, {"next": None}, event="fixture")


def skill(agent, start, goal, actions, reliability=2 / 3):
    key = f"S|{start}|{goal}"
    agent.mem.store("LEARNING", "procedural", "route_skill", {"actions": actions, "succ": 1, "n": 1},
                    key=key, source="fixture", provenance=["fixture"], reason="fixture", reliability=reliability)
    return key


def prior(agent, rule, conf=20, disc=4):
    agent.mem.store("LEARNING", "semantic", "rule_belief", {"conf": conf, "disc": disc, "n": conf + disc},
                    key=f"R|{rule}", source="transfer", provenance=["torus-prior"], reason="transfer")


def test_high_cost_known_found_route_abstains_with_sunk_expansions():
    agent = XAIP(2, {"c_fail": 2.0, "use_rules": False})
    edge(agent, "n10000", "ba", "n10001")
    dec = decide_episode(agent, "n10000", "n10001", "adaptive")
    assert dec["features"]["plan_found"] and dec["features"]["goal_known"]
    assert dec["expansions"] > 0 and dec["path"] == [("n10000", "ba")]
    assert expected_utility(dec["estimate"], dec["expansions"], 1, c_fail=2) < -E.C_EXPANSION * dec["expansions"]
    assert dec["decision"] == "ABSTAIN"
    assert dec["reason"] == "EU(ATTEMPT)<EU(ABSTAIN)"


def finish_known_episode(agent, start, goal, moves):
    agent.observe(Observation("nav", start, ("ba", "be"), goal))
    dec = agent.begin_episode("none")
    traces = []
    for action, destination in moves:
        agent.step()
        assert agent.act() == action
        traces.append(agent.learn(Observation("nav", destination, ("ba", "be"), goal, done=destination == goal)))
    return dec, agent.end_episode(True), traces


def test_learn_two_episodes_then_compose_zero_bfs_with_provenance():
    agent = XAIP(3, {"use_rules": False})
    edge(agent, "n10000", "ba", "n10001")
    edge(agent, "n10001", "be", "n10002")
    finish_known_episode(agent, "n10000", "n10001", [("ba", "n10001")])
    finish_known_episode(agent, "n10001", "n10002", [("be", "n10002")])
    ids = ["S|n10000|n10001", "S|n10001|n10002"]
    dec, summary, traces = finish_known_episode(agent, "n10000", "n10002", [("ba", "n10001"), ("be", "n10002")])
    assert dec["retrieved"] == "+".join(ids)
    assert dec["used_skill"] and dec["expansions"] == 0
    assert summary["success"] and summary["used_skill"] and summary["expansions"] == 0
    assert all(set(ids) <= set(tr["retrieved"]) for tr in traces)
    full = agent.k.store.get("procedural", "S|n10000|n10002")
    assert full["content"]["actions"] == ["ba", "be"] and full["reliability"] >= 0.5
    assert full["provenance"]


def test_direct_skill_ids_survive_step_reset_without_changing_workspace_projection():
    agent = XAIP(3, {"use_rules": False})
    edge(agent, "n10000", "ba", "n10001")
    sid = skill(agent, "n10000", "n10001", ["ba"])
    dec, _, traces = finish_known_episode(agent, "n10000", "n10001", [("ba", "n10001")])
    assert dec["retrieved"] == sid and sid in traces[0]["retrieved"]
    assert sid not in agent.k.store.get("working", "current")["retrieved"]


@pytest.mark.parametrize("bad", ["unreliable", "invalidated", "superseded", "cycle", "unknown"])
def test_composition_rejects_unusable_candidates(bad):
    agent = XAIP(3, {"use_rules": False})
    edge(agent, "n10000", "ba", "n10001")
    edge(agent, "n10001", "be", "n10002")
    sid = skill(agent, "n10000", "n10001", ["ba"], 0.49 if bad == "unreliable" else 0.5)
    second = ["ba", "be"] if bad == "cycle" else (["missing"] if bad == "unknown" else ["be"])
    skill(agent, "n10001", "n10002", second)
    if bad == "cycle":
        edge(agent, "n10001", "ba", "n10000")
    if bad == "invalidated":
        agent.mem.invalidate("LEARNING", "procedural", sid, reason="fixture", evidence=["fixture"])
    if bad == "superseded":
        agent.mem.supersede("LEARNING", "procedural", sid, {"actions": ["ba"]},
                           source="fixture", provenance=["fixture"], reason="fixture")
    dec = decide_episode(agent, "n10000", "n10002", "none")
    assert not dec["used_skill"] and dec["expansions"] > 0


def test_composition_chooses_shortest_then_sorted_mid_and_falls_back_from_failed_direct():
    agent = XAIP(3, {"use_rules": False})
    for s, a, t in [("n10000", "ba", "n10001"), ("n10001", "ba", "n10002"),
                    ("n10002", "ba", "n10003"), ("n10000", "be", "n10004"),
                    ("n10004", "be", "n10003"), ("n10000", "bi", "n10005"), ("n10005", "bi", "n10003")]:
        edge(agent, s, a, t)
    skill(agent, "n10000", "n10003", ["missing"])
    for mid, first, second in [("n10001", ["ba"], ["ba", "ba"]), ("n10004", ["be"], ["be"]),
                               ("n10005", ["bi"], ["bi"])]:
        skill(agent, "n10000", mid, first)
        skill(agent, mid, "n10003", second)
    dec = decide_episode(agent, "n10000", "n10003", "none")
    assert dec["retrieved"] == "S|n10000|n10004+S|n10004|n10003"
    assert dec["path"] == [("n10000", "be"), ("n10004", "be")] and dec["expansions"] == 0


@pytest.mark.parametrize("success", [True, False])
def test_composed_outcome_refreshes_rescued_direct_route_only_on_success(success):
    agent = XAIP(3, {"use_rules": False})
    edge(agent, "n10000", "ba", "n10001")
    edge(agent, "n10001", "be", "n10002")
    direct = skill(agent, "n10000", "n10002", ["missing"])
    first = skill(agent, "n10000", "n10001", ["ba"])
    second = skill(agent, "n10001", "n10002", ["be"])
    before = json.loads(json.dumps(agent.k.store.get("procedural", direct)))
    constituents = [json.loads(json.dumps(agent.k.store.get("procedural", sid))) for sid in (first, second)]
    agent.observe(Observation("nav", "n10000", ("ba", "be"), "n10002"))
    dec = agent.begin_episode("none")
    assert dec["used_skill"] and "+" in dec["retrieved"]
    for destination in (["n10001", "n10002"] if success else ["n10001"]):
        agent.step()
        agent.act()
        agent.learn(Observation("nav", destination, ("ba", "be"), "n10002"))
    agent.end_episode(success)
    after = agent.k.store.get("procedural", direct)
    if success:
        assert after["content"]["actions"] == ["ba", "be"]
        assert decide_episode(agent, "n10000", "n10002", "none")["retrieved"] == direct
    else:
        assert after == before
    assert [agent.k.store.get("procedural", sid) for sid in (first, second)] == constituents


@pytest.mark.parametrize("bad_actions", [["ba"], ["be", "extra"], ["be", "ba"]])
def test_composition_requires_actual_midpoint_and_consumes_each_constituent(bad_actions):
    agent = XAIP(3, {"use_rules": False})
    edge(agent, "n10000", "ba", "n10002")
    edge(agent, "n10000", "be", "n10001")
    edge(agent, "n10001", "ba", "n10002")
    skill(agent, "n10000", "n10001", bad_actions)
    skill(agent, "n10001", "n10002", ["ba"])
    dec = decide_episode(agent, "n10000", "n10002", "none")
    assert not dec["used_skill"] and dec["expansions"] > 0


def test_composition_rejects_early_goal_cycle_even_when_both_skills_are_valid():
    from xaip.action.controller import _trace_skill
    agent = XAIP(3, {"use_rules": False})
    edge(agent, "n10000", "ba", "n10002")
    edge(agent, "n10002", "be", "n10001")
    edge(agent, "n10001", "bi", "n10002")
    ids = [skill(agent, "n10000", "n10001", ["ba", "be"]),
           skill(agent, "n10001", "n10002", ["bi"])]
    assert _trace_skill(agent.wm, "n10000", "n10001", ["ba", "be"], False)
    assert _trace_skill(agent.wm, "n10001", "n10002", ["bi"], False)
    dec = decide_episode(agent, "n10000", "n10002", "none")
    assert not dec["used_skill"] and dec["expansions"] > 0
    assert not set(ids) & set(agent.mem.reads)


def frontier(*args, **kwargs):
    assert hasattr(planner, "epistemic_frontier"), "native epistemic frontier is missing"
    return planner.epistemic_frontier(*args, **kwargs)


def test_epistemic_global_rule_priority_over_local_frontier_and_shortest_transport():
    agent = XAIP(4)
    prior(agent, "INV")
    edge(agent, "n10000", "walk", "n10001")
    edge(agent, "n10002", "back", "n10001")
    agent.learner._pair("probe", "back", "fixture", "fixture")
    dec = frontier(agent.wm, "n10000", ["probe", "walk"], 20, use_inferred=True)
    assert dec["found"] and dec["priority"] == 1
    assert dec["target"] == "n10001" and dec["probe_action"] == "probe" and dec["first_action"] == "walk"
    here = frontier(agent.wm, "n10001", ["probe", "walk"], 20)
    assert here["priority"] == 1 and here["first_action"] == here["probe_action"] == "probe"


def test_epistemic_setup_priority_and_no_inferred_transport():
    agent = XAIP(4)
    edge(agent, "n10000", "walk", "n10001")
    transport_calls = []
    original_edges = agent.wm.edges_from
    def observed_transport(node, use_inferred=True):
        transport_calls.append(use_inferred)
        return original_edges(node, use_inferred)
    agent.wm.edges_from = observed_transport
    dec = frontier(agent.wm, "n10000", ["probe", "walk"], 20)
    assert dec["priority"] == 2 and dec["target"] == "n10001"
    assert transport_calls and not any(transport_calls)
    # A usable inverse rule provides an inferred shortcut to an unreachable test site.
    edge(agent, "n10003", "probe", "n10004")
    prior(agent, "INV")
    edge(agent, "n10002", "back", "n10000")
    agent.learner._pair("probe", "back", "fixture", "fixture")
    assert agent.wm.predict("n10000", "probe")["source"] == "inferred"
    dec = frontier(agent.wm, "n10000", ["probe", "walk"], 20, use_inferred=True)
    assert dec["target"] in {"n10000", "n10001"}


def test_epistemic_budget_empty_frontier_and_deterministic_general_tie():
    agent = XAIP(4)
    assert frontier(agent.wm, "n10000", ["z", "a"], 0) == {"found": False, "expansions": 0}
    dec = frontier(agent.wm, "n10000", ["z", "a"], 1)
    assert dec == {"found": True, "first_action": "a", "target": "n10000", "probe_action": "a",
                   "priority": 3, "expansions": 1}
    assert not frontier(agent.wm, "n10000", [], 4)["found"]
    edge(agent, "n10000", "a", "n10000")
    assert not frontier(agent.wm, "n10000", ["a"], 4)["found"]


@pytest.mark.parametrize("seed", [0, 7, 11, 42])
def test_native_continuous_random_world_falsifies_transferred_torus_priors(seed):
    agent = XAIP(seed, {"epistemic_explore": True})
    prior(agent, "INV")
    prior(agent, "COMM")
    world = NavWorld(seed, "random", n=25, slip=0.0)
    agent.observe(world.reset())
    def forbidden_reset(*args, **kwargs):
        raise AssertionError("epistemic exploration must walk, never teleport")
    world.reset = forbidden_reset
    reasons = []
    for _ in range(700):
        decision = agent.step()
        reasons.append(decision["reason"])
        agent.learn(world.step(agent.act()))
    assert any(r.startswith("explore:epistemic") for r in reasons)
    for r in ("INV", "COMM"):
        content = agent.k.store.get("semantic", f"R|{r}")["content"]
        assert content["n"] > 24 and rule_mean(content) < 0.80
    agent.k.store.verify_integrity()


def test_disabled_config_preserves_legacy_hashes_and_enabled_checkpoint(tmp_path):
    default = Kernel(13)
    disabled = Kernel(13, {"epistemic_explore": False})
    enabled = Kernel(13, {"epistemic_explore": True})
    assert default.config["epistemic_explore"] is False
    assert default.full_hash() == disabled.full_hash() != enabled.full_hash()
    for kernel in (default, enabled):
        path = tmp_path / (str(kernel.config["epistemic_explore"]) + ".json")
        kernel.checkpoint(path)
        restored = Kernel.from_checkpoint(path)
        assert restored.config["epistemic_explore"] == kernel.config["epistemic_explore"]
        assert restored.full_hash() == kernel.full_hash()


