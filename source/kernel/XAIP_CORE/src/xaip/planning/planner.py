"""PLANNER: budgeted BFS over the world model (most-likely non-self edges). Never reads ground truth.
One expansion = popping one node and generating its model successors."""
from __future__ import annotations

from collections import deque


def plan(wm, start: str, goal: str, budget: int, use_inferred: bool = True) -> dict:
    if start == goal:
        return {"found": True, "path": [], "expansions": 0, "confidence": 1.0, "n_inferred": 0}
    parent = {start: None}
    q = deque([start])
    exp = 0
    while q and exp < budget:
        u = q.popleft()
        exp += 1
        for a, v, p, src in wm.edges_from(u, use_inferred):
            if v in parent:
                continue
            parent[v] = (u, a, p, src)
            if v == goal:
                path, conf, ninf, x = [], 1.0, 0, v
                while parent[x] is not None:
                    pu, pa, pp, ps = parent[x]
                    path.append((pu, pa))
                    conf *= pp
                    ninf += ps == "inferred"
                    x = pu
                return {"found": True, "path": path[::-1], "expansions": exp, "confidence": conf,
                        "n_inferred": ninf}
            q.append(v)
    return {"found": False, "path": [], "expansions": exp, "confidence": 0.0, "n_inferred": 0}


def nearest_frontier(wm, start: str, labels, budget: int, use_inferred: bool = True) -> dict:
    """BFS to the nearest node with an untried label, returning the route for reuse."""
    parent = {start: None}
    q = deque([start])
    exp = 0
    while q and exp < budget:
        u = q.popleft()
        exp += 1
        if u != start and wm.untried(u, labels, use_inferred):
            x, path = u, []
            while parent[x] is not None:
                pu, pa = parent[x]
                path.append((pu, pa))
                x = pu
            path.reverse()
            return {"found": True, "first_action": path[0][1], "path": path, "target": u, "expansions": exp}
        for a, v, p, src in wm.edges_from(u, use_inferred):
            if v not in parent:
                parent[v] = (u, a)
                q.append(v)
    return {"found": False, "expansions": exp}


def epistemic_frontier(wm, start: str, labels, budget: int, use_inferred: bool = False) -> dict:
    """Walk to a rule test, inverse-pair setup, or general untried action.

    Search only observed connectivity, even if use_inferred is supplied.
    Globally rank candidates within the popped-node budget by priority, then
    observed distance, then deterministic BFS/label order. A setup action is
    a possible reverse experiment: its destination is unknown until observed.
    Expansions count popped nodes, including start; budget zero probes nothing.
    """
    wm._refresh()
    labels = sorted(set(labels))
    semantic = wm.k.store.data["semantic"]
    incoming = {target for target in wm.facts.values()}
    parent = {start: None}
    first_action = {start: None}
    q = deque([start])
    best = None
    exp = 0
    while q and exp < budget:
        u = q.popleft()
        exp += 1
        for a in labels:
            if f"T|{u}|{a}" in semantic:
                continue
            predictions = wm.rule_predictions(u, a)
            tests_rule = any(r in predictions and (wm.rules.get(r) or {}).get("n", 0) > 0
                             for r in ("INV", "COMM"))
            priority = 1 if tests_rule else (2 if u in incoming else 3)
            if best is None or priority < best["priority"]:
                best = {"found": True, "first_action": first_action[u] if u != start else a,
                        "target": u, "probe_action": a, "priority": priority}
        # No later candidate can beat the first priority-1 candidate in BFS order.
        if best is not None and best["priority"] == 1:
            break
        for a, v, _, _ in wm.edges_from(u, use_inferred=False):
            if v not in parent:
                parent[v] = (u, a)
                first_action[v] = a if u == start else first_action[u]
                q.append(v)
    return dict(best, expansions=exp) if best is not None else {"found": False, "expansions": exp}
