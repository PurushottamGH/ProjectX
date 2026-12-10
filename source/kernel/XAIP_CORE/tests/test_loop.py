"""Phase 3 core-loop tests: end-to-end trace, component connectivity, determinism, ablations, persistence."""
import pytest

from xaip.cognition.agent import COMPONENTS, XAIP
from xaip.environment.xworld import MechWorld, NavWorld
import _runners as R
from xaip.kernel.kernel import AuditLog

TRACE_FIELDS = ("obs", "pre_hash", "retrieved", "prediction", "decision", "action", "outcome", "pred_error",
                "learning_events", "post_hash")


def session(seed, cfg=None, audit="chain", steps=80, eps=6):
    w = NavWorld(seed, "torus", 6, 6, slip=0.1)
    ag = XAIP(seed, cfg, audit)
    traces = []
    ag.trace_sink = traces.append
    ag.start()
    R.explore(ag, w, steps, "A")
    recs = [R.goal_episode(ag, w, s, g, "adaptive", 30, "B") for s, g in R.sample_pairs(seed, w, eps, "B")]
    return ag, w, traces, recs


def test_end_to_end_trace_fields_and_all_components_connected():
    ag, w, traces, recs = session(21)
    ag.mech_solve(MechWorld(21, 0), "p0", 4)
    ag.say("where am i")
    ag.snapshot()
    assert traces and all(all(f in t for f in TRACE_FIELDS) for t in traces)
    assert all(t["pre_hash"] != t["post_hash"] for t in traces)
    assert all(t["learning_events"] for t in traces)
    assert all(t["prediction"]["uncertainty"] is not None for t in traces)
    assert all(v > 0 for v in ag.active.values()), {c: v for c, v in ag.active.items() if v == 0}
    assert set(ag.active) == set(COMPONENTS)


def test_every_semantic_change_attributable_to_experience():
    ag, *_ = session(22, audit="full")
    ep = ag.k.store.data["episodic"]
    for key, rec in ag.k.store.data["semantic"].items():
        assert rec["provenance"], key
        assert all(p in ep for p in rec["provenance"]), key
    for r in ag.k.audit.records:
        if r["ns"] in ("semantic", "procedural") and r["RESULT"] == "ok":
            assert r["EVIDENCE"] and r["REASON"]
    assert AuditLog.verify_chain(ag.k.audit.records)


def test_full_agent_deterministic_replay():
    a = session(23)
    b = session(23)
    assert a[0].k.full_hash() == b[0].k.full_hash()
    assert a[2] == b[2] and a[3] == b[3]


def test_learning_disabled_writes_nothing_to_learned_stores():
    ag, *_ = session(24, {"learning_enabled": False})
    for ns in ("episodic", "semantic", "procedural"):
        assert ag.k.store.data[ns] == {}, ns


def test_step_order_enforced_and_no_mid_episode_checkpoint(tmp_path):
    w = NavWorld(25, "torus", 5, 5)
    ag = XAIP(25)
    with pytest.raises(RuntimeError):
        ag.step()
    ag.observe(w.reset())
    with pytest.raises(RuntimeError):
        ag.act()
    ag.step()
    with pytest.raises(RuntimeError):
        ag.step()
    ag.learn(w.step(ag.act()))
    n = sorted(ag.wm.known_nodes())
    ag.observe(w.reset(start=n[0], goal=n[-1]))
    ag.begin_episode("none")
    with pytest.raises(RuntimeError):
        ag.checkpoint(tmp_path / "c.json")


def test_agent_checkpoint_restore_equivalence(tmp_path):
    ref, w_ref, tr_ref, rec_ref = session(26, eps=10)
    # same run split by a checkpoint/restore after exploration (new agent object; world continues)
    w = NavWorld(26, "torus", 6, 6, slip=0.1)
    ag = XAIP(26)
    ag.start()
    R.explore(ag, w, 80, "A")
    ag.checkpoint(tmp_path / "a.json")
    ag2 = XAIP.restore(tmp_path / "a.json")
    recs = [R.goal_episode(ag2, w, s, g, "adaptive", 30, "B") for s, g in R.sample_pairs(26, w, 10, "B")]
    assert ag2.k.full_hash() == ref.k.full_hash()
    assert [r["actions"] for r in recs] == [r["actions"] for r in rec_ref]


def test_observability_snapshot_fields():
    ag, *_ = session(27, eps=2)
    s = ag.snapshot()
    for f in ("active_components", "workspace", "goal", "rule_beliefs", "usable_rules", "last_trace", "skills",
              "self_claims", "state_changes", "state_hash"):
        assert f in s
