"""Phase 10 integration: one agent, separate processes, one state model, crash determinism."""
import json
import subprocess
import sys
from pathlib import Path

from xaip.cognition.agent import COMPONENTS, XAIP
from xaip.kernel.kernel import AuditLog
from xaip.kernel.permissions import NAMESPACES

SCRIPT = Path(__file__).resolve().parent / "_integration_session.py"


def run(d, s, *extra):
    p = subprocess.run([sys.executable, "-B", str(SCRIPT), str(d), str(s), *extra], capture_output=True, text=True)
    return p


def test_multi_process_lifelong_agent(tmp_path):
    s1 = run(tmp_path, 1)
    assert s1.returncode == 0, s1.stderr
    o1 = json.loads(s1.stdout)
    s2 = run(tmp_path, 2)
    assert s2.returncode == 0, s2.stderr
    o2 = json.loads(s2.stdout)
    # session 2 language answers are grounded in session-1 evidence
    ep1 = {json.loads(l)["key"] for l in (tmp_path / "audit_s1.jsonl").read_text().splitlines()
           if json.loads(l)["ns"] == "semantic"}
    assert o2["recall"]["answer"] is not None and set(o2["recall"]["evidence"]) & ep1
    assert o2["recall"]["selfnav"]["n"] >= o1["goal_success"] >= 0
    # rules learned in world W1 are usable at the start of session 2 and generate inferences in novel world B
    assert set(o1["usable_rules"]) & {"INV", "COMM"} and not set(o1["usable_rules"]) & {"IDEM", "FIX"}
    assert o2["usable_rules_at_start"] == o1["usable_rules"]
    assert o2["b_inferred"] > 0 and o2["b_inferred_correct"] / o2["b_inferred"] >= 0.9
    # one state model: final checkpoint restores; namespaces unchanged; provenance resolvable; audit continues
    ag = XAIP.restore(tmp_path / "session2.json")
    assert tuple(ag.k.store.data) == NAMESPACES
    assert o2["audit_n"] > o1["audit_n"] and ag.k.full_hash() == o2["full_hash"]
    ep = ag.k.store.data["episodic"]
    assert all(all(p in ep for p in r["provenance"]) for r in ag.k.store.data["semantic"].values())
    a2 = [json.loads(l) for l in (tmp_path / "audit_s2.jsonl").read_text().splitlines()]
    assert a2[0]["i"] == o1["audit_n"] and a2[0]["prev"] == o1["audit_head"]
    assert o2["lifecycle"].count("RESTORE") == 1 and o2["lifecycle"][-1] != "START"
    for o in (o1, o2):
        assert set(o["active"]) == set(COMPONENTS)
    used = {c for o in (o1, o2) for c, v in o["active"].items() if v > 0}
    assert used == set(COMPONENTS), set(COMPONENTS) - used
    a1 = [json.loads(l) for l in (tmp_path / "audit_s1.jsonl").read_text().splitlines()]
    assert AuditLog.verify_chain(a1)


def test_crash_mid_session_then_resume_is_deterministic(tmp_path):
    ref, crash = tmp_path / "ref", tmp_path / "crash"
    ref.mkdir()
    crash.mkdir()
    for d in (ref, crash):
        assert run(d, 1).returncode == 0
    r_ref = json.loads(run(ref, 2).stdout)
    c = run(crash, 2, "--crash-after-explore")
    assert c.returncode == 137 and not (crash / "session2.json").exists()
    r_again = json.loads(run(crash, 2).stdout)
    assert r_again["full_hash"] == r_ref["full_hash"] and r_again["audit_head"] == r_ref["audit_head"]
