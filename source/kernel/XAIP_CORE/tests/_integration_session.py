"""Phase 10 integration: one persistent X-AIP agent across separate OS processes (sessions).
Usage: python p10_session.py DIR SESSION [--crash-after-explore]
  session 1: NAV world W1 (torus) explore + goal episodes (adaptive controller) + MECH problems + language; checkpoint
  session 2: restore; language recall of session-1 knowledge; goal episodes in W1; NEW world B (different surface)
             explore + goal episodes; checkpoint
Each session prints one JSON line summary. --crash-after-explore: os._exit(137) mid-session (no checkpoint)."""
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
MASTER = Path(__file__).resolve().parents[1]
from xaip.cognition.agent import XAIP  # noqa: E402
from xaip.environment.xworld import MechWorld, NavWorld  # noqa: E402
import _runners as R  # noqa: E402

SEED = 4_100_000
d, sess = Path(sys.argv[1]), int(sys.argv[2])
crash = "--crash-after-explore" in sys.argv
ck = d / f"session{sess - 1}.json"
w1 = NavWorld(SEED, "torus", 6, 6, slip=0.1)
out = {"session": sess}
if sess == 1:
    ag = XAIP(SEED, audit_mode="full")
    ag.start()
    R.explore(ag, w1, 120, "S1.explore")
    recs = [R.goal_episode(ag, w1, s, g, "adaptive", 20, "S1.goal") for s, g in R.sample_pairs(SEED, w1, 10, "S1")]
    mech = [ag.mech_solve(MechWorld(SEED, j), f"s1p{j}", 4)["success"] for j in range(5)]
    out.update(goal_success=sum(r["success"] for r in recs), mech_success=sum(mech),
               usable_rules=[r for r in ("INV", "COMM", "IDEM", "FIX") if ag.wm.usable(r)])
else:
    ag = XAIP.restore(ck, audit_mode="full")
    ag.start()
    key = sorted(k for k in ag.k.store.data["semantic"] if k.startswith("T|"))[0]
    _, s, a = key.split("|")
    ans = ag.say(f"what happens if i do {a} at {s}")
    out["recall"] = {"answer": ans["answer"], "evidence": ans["evidence"], "rule": ag.say("does rule inv hold")["answer"],
                     "selfnav": ag.say("how good are you at navigation")["answer"]}
    out["usable_rules_at_start"] = [r for r in ("INV", "COMM", "IDEM", "FIX") if ag.wm.usable(r)]
    recs = [R.goal_episode(ag, w1, s_, g, "adaptive", 20, "S2.goal") for s_, g in R.sample_pairs(SEED, w1, 10, "S2")]
    wb = NavWorld(SEED + 1, "torus", 5, 7, slip=0.1, exclude_ids=w1.truth_nodes(), exclude_labels=w1.truth_labels())
    R.explore(ag, wb, 30, "S2.explore")
    if crash:
        os._exit(137)
    q = R.model_quality(ag, wb)
    recsb = [R.goal_episode(ag, wb, s_, g, "none", 8, "S2.goalB") for s_, g in R.sample_pairs(SEED, wb, 10, "S2B")]
    out.update(goal_success=sum(r["success"] for r in recs), b_success=sum(r["success"] for r in recsb),
               b_inferred=q["inferred"], b_inferred_correct=q["inferred_correct"])
ag.say("where am i")
ag.snapshot()
ag.checkpoint(d / f"session{sess}.json")
if sess == 1:
    (d / "audit_s1.jsonl").write_text("\n".join(json.dumps(r, sort_keys=True) for r in ag.k.audit.records))
else:
    (d / f"audit_s{sess}.jsonl").write_text("\n".join(json.dumps(r, sort_keys=True) for r in ag.k.audit.records))
out.update(active=ag.active, full_hash=ag.k.full_hash(), audit_n=ag.k.audit.n, audit_head=ag.k.audit.head,
           lifecycle=[e["type"] for e in ag.k.lifecycle], tick=ag.k.meta["tick"])
print(json.dumps(out, sort_keys=True))
