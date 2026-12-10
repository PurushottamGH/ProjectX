"""Deterministic synthetic kernel workload used by kernel tests and the kill-recovery worker subprocess."""
from xaip.kernel.kernel import Kernel


def workload_step(k: Kernel):
    t = k.tick()
    a = k.rng("a").random()
    b = k.rng("b").randrange(1000)
    eid = k.publish("step", {"t": t})
    key = f"T|n{b % 17}|x"
    rec = k.store.get("semantic", key) or {"n": 0, "sum": 0.0}
    k.store.write("LEARNING", "semantic", key, {"n": rec["n"] + 1, "sum": round(rec["sum"] + a, 12)},
                  reason="count_update", evidence=[eid], change={"n": 1}, event=eid)
    if t % 3 == 0:
        k.store.write("LEARNING", "episodic", k.new_id("E"), {"t": t, "a": a, "b": b}, reason="experience",
                      evidence=[eid], event=eid)
