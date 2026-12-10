"""EVALUATOR: owns worlds, runs episodes, scores against ground truth, builds raw trial records.
Only module family allowed to call world.truth_* . Never imported by agent packages (static test)."""
from __future__ import annotations

import hashlib
import random
from typing import List

from xaip.action import economics as E
from xaip.cognition import inquiry as IQ


def erng(seed: int, name: str) -> random.Random:
    return random.Random(int(hashlib.sha256(f"{seed}|eval|{name}".encode()).hexdigest()[:16], 16))


def model_quality(agent, world) -> dict:
    """Coverage and correctness of the agent's transition beliefs vs ground truth (evaluator-only)."""
    nodes, labels = world.truth_nodes(), world.truth_labels()
    obs = cor = inf = inf_cor = 0
    infd = agent.wm.inferred()
    for s in nodes:
        for a in labels:
            pr = agent.wm.predict(s, a)
            if pr["source"] == "observed":
                obs += 1
                cor += pr["next"] == world.truth_next(s, a)
            elif pr["source"] == "inferred":
                inf += 1
                inf_cor += pr["next"] == world.truth_next(s, a)
    tot = len(nodes) * len(labels)
    known = agent.wm.known_nodes() & set(nodes)
    return {"pairs": tot, "observed": obs, "observed_correct": cor, "inferred": inf, "inferred_correct": inf_cor,
            "coverage_observed": obs / tot, "coverage_total": (obs + inf) / tot, "nodes_known": len(known),
            "n_nodes": len(nodes), "n_inferred_edges": len(infd)}


def explore(agent, world, steps: int, phase: str, start=None) -> dict:
    agent.set_phase(phase)
    agent.observe(world.reset(start=start))
    errs = 0
    acts = []
    for _ in range(steps):
        agent.step()
        a = agent.act()
        tr = agent.learn(world.step(a))
        errs += tr["pred_error"]
        acts.append(a)
    return {"steps": steps, "pred_errors": errs, "actions": "".join(x[0] for x in acts)}


def sample_pairs(seed: int, world, n: int, name: str) -> List[tuple]:
    r = erng(seed, name)
    nodes = world.truth_nodes()
    out = []
    for _ in range(n):
        s = r.choice(nodes)
        g = r.choice([x for x in nodes if x != s])
        out.append((s, g))
    return out


def goal_episode(agent, world, start: str, goal: str, mode: str, step_limit: int, phase: str) -> dict:
    agent.set_phase(phase)
    pre = agent.k.state_hash()
    agent.observe(world.reset(start=start, goal=goal))
    dec = agent.begin_episode(mode)
    true_d = world.truth_dist(start, goal)
    rec = {"start": start, "goal": goal, "true_dist": true_d, "mode": mode, "decision": dec["decision"],
           "reason": dec["reason"], "estimate": dec.get("estimate"), "estimate_bin": dec.get("estimate_bin"),
           "features": dec.get("features"), "plan_len": len(dec["path"]), "verified": dec["verified"],
           "retrieved_skill": dec.get("retrieved"), "used_skill": bool(dec.get("used_skill", False)), "pre_hash": pre}
    if dec["decision"] == "ABSTAIN":
        rec.update(attempted=False, success=False, steps=0, expansions=dec["expansions"], pred_errors=0,
                   actions="", path_nodes="", n_reads=0,
                   utility=E.utility(False, False, dec["expansions"], 0, c_fail=agent.k.config["c_fail"]), post_hash=agent.k.state_hash())
        return rec
    steps = errs = reads = 0
    acts, nodes = [], [start]
    done = start == goal
    preds = []
    while not done and steps < step_limit:
        agent.step()
        a = agent.act()
        o = world.step(a)
        tr = agent.learn(o)
        steps += 1
        errs += tr["pred_error"]
        reads += len(tr["retrieved"])
        acts.append(a)
        nodes.append(o.node)
        preds.append(tr["prediction"]["source"][0])
        done = o.done
    summ = agent.end_episode(done)
    rec.update(attempted=True, success=bool(done), steps=steps, expansions=summ["expansions"], pred_errors=errs,
               deviations=summ["deviations"], actions=",".join(acts), path_nodes=",".join(nodes),
               pred_sources="".join(preds), n_reads=reads,
               utility=E.utility(bool(done), True, summ["expansions"], steps, c_fail=agent.k.config["c_fail"]), post_hash=agent.k.state_hash())
    return rec


