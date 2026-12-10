"""Phase 7 language tests: grounding in memory / world model / action / contradiction / unsupported / persistence."""
from xaip.cognition.agent import XAIP
from xaip.environment.xworld import NavWorld
import _runners as R
from xaip.language.interface import DetachedResponder


def explored(seed=31, steps=60):
    w = NavWorld(seed, "torus", 6, 6, slip=0.0)
    ag = XAIP(seed)
    ag.start()
    R.explore(ag, w, steps, "A")
    return ag, w


def test_memory_and_world_model_grounded_answers():
    ag, w = explored()
    known = sorted(ag.wm.known_nodes())
    unknown = [n for n in w.truth_nodes() if n not in ag.wm.known_nodes()]
    r = ag.say(f"have you visited {known[0]}?")
    assert r["answer"] is True and r["evidence"]
    if unknown:
        assert ag.say(f"have you visited {unknown[0]}")["answer"] is False
    key = next(k for k in ag.k.store.data["semantic"] if k.startswith("T|"))
    _, s, a = key.split("|")
    r = ag.say(f"what happens if i do {a} at {s}")
    assert r["answer"]["next"] == ag.wm.predict(s, a)["next"] and key in r["evidence"]
    assert ag.say("where am i")["answer"] == ag.k.store.get("working", "current")["node"]


def test_answers_causally_depend_on_state():
    ag, w = explored()
    key = next(k for k in ag.k.store.data["semantic"] if k.startswith("T|"))
    _, s, a = key.split("|")
    before = ag.say(f"what happens if i do {a} at {s}")["answer"]["next"]
    other = next(n for n in w.truth_nodes() if n != before and n != s)
    for _ in range(5):  # intervention through the legitimate learning path (observed evidence)
        ag.learner.nav_transition(s, a, other, {"next": before}, event="intervention")
    assert ag.say(f"what happens if i do {a} at {s}")["answer"]["next"] == other


def test_contradiction_and_unsupported_claims_do_not_overwrite_evidence():
    ag, w = explored()
    key = next(k for k in ag.k.store.data["semantic"] if k.startswith("T|"))
    _, s, a = key.split("|")
    truth = ag.wm.predict(s, a)["next"]
    wrong = next(n for n in w.truth_nodes() if n not in (truth, s))
    sem_before = dict(ag.k.store.data["semantic"])
    r = ag.say(f"{a} at {s} leads to {wrong}")
    assert r["status"] == "contradicted"
    assert ag.say(f"{a} at {s} leads to {truth}")["status"] == "consistent"
    unk = [n for n in w.truth_nodes() if n not in ag.wm.known_nodes()] or ["n99999"]
    assert ag.say(f"{a} at {unk[0]} leads to {truth}")["status"] == "unverified"
    assert ag.k.store.data["semantic"] == sem_before
    assert ag.wm.predict(s, a)["next"] == truth
    assert len(ag.k.store.data["claims"]) == 3
    assert ag.say("does rule fix hold")["status"] in ("ok", "unknown")
    fresh = XAIP(99)
    assert fresh.say("does rule inv hold")["status"] == "unknown"
    assert fresh.say("how good are you at navigation")["status"] == "unknown"
    assert fresh.say("please write me a poem")["status"] == "unparsed"


def test_action_conditioned_goto_and_persistence(tmp_path):
    ag, w = explored(steps=120)
    goal = sorted(ag.wm.known_nodes())[-1]
    r = ag.say(f"go to {goal}")
    assert r["status"] == "goal" and r["goal"] == goal
    cur = ag.k.store.get("working", "current")["node"]
    rec = R.goal_episode(ag, w, cur, goal, "none", 30, "L")
    assert rec["success"]
    assert ag.say("how good are you at navigation")["answer"]["n"] == 1
    q = f"what happens if i do {w.truth_labels()[0]} at {goal}"
    a1 = ag.say(q)
    ag.checkpoint(tmp_path / "c.json")
    ag2 = XAIP.restore(tmp_path / "c.json")
    assert ag2.say(q)["answer"] == a1["answer"]


def test_detached_wrapper_has_no_state_access():
    import random
    d = DetachedResponder(random.Random(0))
    assert d.respond("does rule inv hold")["answer"]["n"] == 0
