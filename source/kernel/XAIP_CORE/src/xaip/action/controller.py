"""Episode compute allocation: RETRIEVE / COMPOSE / PLAN / VERIFY / ABSTAIN.

Owns no state. Direct and chains of up to four skills use `_trace_skill` at zero BFS
expansions; missing or invalid traces fall back to budgeted planning. Modes
none and fixed_low|fixed_mid|fixed_high always attempt; rule_abstain rejects
unknown goals; adaptive compares attempt_eu < abstain_eu, charging shared
sunk planning expansions to both alternatives. Configurable c_fail defaults
to 0.5 (legacy optimistic gating); c_fail > 0.5 gates on the success posterior.
Ground-truth oracles belong only to external evaluators.
"""
from __future__ import annotations

from xaip.action import economics as E
from xaip.planning.planner import plan
from xaip.world_model.model import predicate_delta, goal_signature
from xaip.kernel.kernel import canon, sha

MODES = ("none", "fixed_low", "fixed_mid", "fixed_high", "rule_abstain", "adaptive")


def _valid_evidence_record(agent, rec, rtype, namespace, key=None):
    """Validate the retained evidence envelope before following any links."""
    return (isinstance(rec, dict) and rec.get("type") == rtype
            and isinstance(rec.get("id"), str) and bool(rec["id"])
            and isinstance(rec.get("content"), dict) and isinstance(rec.get("relations"), dict)
            and ("superseded_by" not in rec["relations"]
                 or isinstance(rec["relations"]["superseded_by"], str) and bool(rec["relations"]["superseded_by"]))
            and isinstance(rec.get("provenance"), list) and bool(rec["provenance"])
            and all(isinstance(item, str) and item for item in rec["provenance"])
            and (key is None or rec["id"] == key)
            and agent.k.store.get(namespace, rec["id"]) is rec)


def _valid_skill_record(agent, rec, rtype):
    """Only well-formed, reliable procedural evidence can support a route."""
    return (_valid_evidence_record(agent, rec, rtype, "procedural")
            and agent.mem.valid(rec) and not isinstance(rec.get("reliability"), bool)
            and isinstance(rec.get("reliability"), (int, float)) and 0.5 <= rec["reliability"] <= 1.0)


def expected_utility(p: float, expansions: int = 0, steps: int = 0, *, c_fail: float = E.C_FAIL) -> float:
    c_fail = E.validate_failure_cost(c_fail)
    return (p * E.R_SUCCESS - (1 - p) * c_fail
            - E.C_EXPANSION * expansions - E.C_STEP * steps)


def optimistic_p(est: dict) -> float:
    """Upper confidence estimate used for ABSTAIN decisions (DEV repair R1: abstention must not be absorbing;
    abstain only when attempting is confidently bad)."""
    p, n = est["p"], est["n"]
    return min(1.0, p + (p * (1 - p) / (n + 3)) ** 0.5)


def _trace_skill(wm, start: str, goal: str, actions: list, use_inf: bool):
    u, seen, path, conf, n_inf = start, {start}, [], 1.0, 0
    if start == goal:
        return {"found": True, "path": [], "expansions": 0, "confidence": 1.0, "n_inferred": 0}
    for a in actions:
        pr = wm.predict(u, a, use_inf)
        v = pr["next"]
        if v is None or v == u or v in seen:
            return None
        path.append((u, a))
        n_inf += pr["source"] == "inferred"
        conf *= pr["p"]
        u = v
        seen.add(u)
        if u == goal:
            return {"found": True, "path": path, "expansions": 0, "confidence": conf, "n_inferred": n_inf}
    return None


def _retrieve_skill(agent, key, log=True):
    """Follow retained route supersession links without reviving invalid history."""
    seen = set()
    while key not in seen:
        seen.add(key)
        rec = agent.mem.retrieve("procedural", key, log=log)
        if rec is not None and not _valid_evidence_record(agent, rec, "route_skill", "procedural", key):
            return None
        if (rec is None or not agent.k.config["realtime_revision_checks"]
                or "superseded_by" not in rec["relations"]):
            return rec
        key = rec["relations"]["superseded_by"]
    return None


def _trace_valid_skill(agent, wm, start, goal, actions, use_inf):
    """Require a full trace and valid observed evidence for every used edge."""
    if not isinstance(actions, list) or any(not isinstance(action, str) or not action for action in actions):
        return None
    trace = _trace_skill(wm, start, goal, actions, use_inf)
    if trace is None or len(trace["path"]) != len(actions):
        return None
    for node, action in trace["path"]:
        record = agent.k.store.get("semantic", f"T|{node}|{action}")
        if record is not None and (not isinstance(record.get("relations"), dict) or not agent.mem.valid(record)):
            return None
    return trace


def _compose_skills(agent, wm, start: str, goal: str, use_inf: bool, log=True):
    """Select a valid 2–4 skill chain by actions, hops, then joined IDs.

    Only selected records are attributed as execution reads. Candidate checks
    are read-only; neither skills nor world-model facts are mutated here.
    """
    max_hops = 4
    index = {}
    for key in agent.k.store.keys("procedural", "S|"):
        rec = _retrieve_skill(agent, key, log=False)
        parts = key.split("|")
        if len(parts) != 3 or not _valid_skill_record(agent, rec, "route_skill"):
            continue
        _, u, v = parts
        actions = rec["content"].get("actions", [])
        if (u == v or not isinstance(actions, list) or not actions
                or any(not isinstance(action, str) or not action for action in actions)):
            continue
        index.setdefault(u, []).append((v, rec["id"], actions))
    best, best_rank = None, None
    traced_records = {}

    def search(u, subgoals, ids, actions):
        nonlocal best, best_rank
        if len(ids) >= max_hops:
            return
        for v, sid, segment in index.get(u, []):
            if v in subgoals:
                continue
            if sid not in traced_records:
                trace = _trace_valid_skill(agent, wm, u, v, segment, use_inf)
                traced_records[sid] = (trace is not None and len(trace["path"]) == len(segment)
                                      and all(node != goal for node, _ in trace["path"]))
            if not traced_records[sid]:
                continue
            next_ids, combined = ids + [sid], actions + segment
            if best_rank is not None and len(combined) > best_rank[0]:
                continue
            if v == goal:
                if len(next_ids) < 2:
                    continue
                traced = _trace_valid_skill(agent, wm, start, goal, combined, use_inf)
                joined = "+".join(next_ids)
                rank = (len(combined), len(next_ids), joined)
                if (traced is not None and len(traced["path"]) == len(combined)
                        and (best_rank is None or rank < best_rank)):
                    best, best_rank = dict(traced, retrieved=joined), rank
            else:
                search(v, subgoals | {v}, next_ids, combined)

    search(start, {start}, [], [])
    if best is not None and log:
        agent.mem.reads.extend(best["retrieved"].split("+"))
    return best


def _decision_p(est: dict, c_fail: float) -> float:
    return est["p"] if c_fail > E.C_FAIL else optimistic_p(est)


def _relational_schema(agent, start, goal):
    """Select a deterministic compatible schema for physical calibration."""
    schemas = _relational_schemas(agent, start, goal)
    if not schemas:
        schemas = _relational_chains(agent, start, goal)
    return schemas[0] if schemas else None


def _relational_schemas(agent, start, goal):
    """Validate all matching schemas, including domains omitting unchanged predicates."""
    from xaip.language.interface import _valid_schema
    wm = agent.wm
    before, after = wm.state_predicates(start), wm.state_predicates(goal)
    signature = goal_signature(before, after)
    if signature is None:
        return []
    desired = [[name, new] for name, _, new in predicate_delta(before, after)]
    found = {}
    for key in agent.k.store.keys("procedural", "R_SKILL|"):
        seen = set()
        rec = agent.mem.retrieve("procedural", key, log=False)
        while rec is not None:
            if (key in seen
                    or not _valid_evidence_record(agent, rec, "relational_skill", "procedural", key)):
                rec = None
                break
            seen.add(key)
            if "superseded_by" not in rec["relations"]:
                break
            key = rec["relations"]["superseded_by"]
            rec = agent.mem.retrieve("procedural", key, log=False)
        if not _valid_skill_record(agent, rec, "relational_skill") or not _valid_schema(rec):
            continue
        c = rec["content"]
        if not set(c["domain"]) <= set(before) or c["desired"] != desired:
            continue
        names = sorted(before)

        def vector(predicates):
            return tuple(predicates[name] for name in names)

        simulated, visited = dict(before), {vector(before)}
        for index, delta in enumerate(c["delta_chain"]):
            if any(simulated[name] != old for name, old, _ in delta):
                break
            for name, _, new in delta:
                simulated[name] = new
            state = vector(simulated)
            if state in visited or simulated == after and index != len(c["delta_chain"]) - 1:
                break
            visited.add(state)
        else:
            if simulated == after:
                found[key] = {"key": key, "chain": c["delta_chain"], "before": before, "after": after,
                              "reliability": rec["reliability"]}
    return sorted(found.values(), key=lambda schema: (
        len(schema["chain"]), -round(schema["reliability"], 12), schema["key"]))


def _relational_chains(agent, start, goal):
    """Compose complete logical deltas without inventing local transitions."""
    from xaip.language.interface import _valid_schema
    before, after = agent.wm.state_predicates(start), agent.wm.state_predicates(goal)
    if goal_signature(before, after) is None:
        return []
    records = {}
    for key in agent.k.store.keys("procedural", "R_SKILL|"):
        seen = set()
        while key not in seen:
            seen.add(key)
            rec = agent.mem.retrieve("procedural", key, log=False)
            if not _valid_evidence_record(agent, rec, "relational_skill", "procedural", key):
                break
            successor = rec["relations"].get("superseded_by")
            if successor is not None:
                key = successor
                continue
            if (_valid_skill_record(agent, rec, "relational_skill") and _valid_schema(rec)
                    and set(rec["content"]["domain"]) <= set(before)):
                records[key] = rec
            break
    names, found = sorted(before), []
    def vector(predicates):
        return tuple(predicates[name] for name in names)

    def search(current, keys, chain, visited, reliability):
        if len(keys) == 3:
            return
        for key, rec in sorted(records.items()):
            if key in keys:
                continue
            simulated, seen = dict(current), set(visited)
            segment = rec["content"]["delta_chain"]
            valid = True
            for index, delta in enumerate(segment):
                if any(simulated[name] != old for name, old, _ in delta):
                    valid = False
                    break
                for name, _, new in delta:
                    simulated[name] = new
                state = vector(simulated)
                if state in seen or simulated == after and index != len(segment) - 1:
                    valid = False
                    break
                seen.add(state)
            if not valid:
                continue
            next_keys, combined = keys + [key], chain + segment
            confidence = min(reliability, rec["reliability"])
            if simulated == after:
                if len(next_keys) >= 2:
                    found.append({"key": "+".join(next_keys), "keys": next_keys,
                                  "chain": combined, "before": before, "after": after,
                                  "reliability": confidence})
            else:
                search(simulated, next_keys, combined, seen, confidence)
    search(before, [], [], {vector(before)}, 1.0)
    return sorted(found, key=lambda schema: (
        len(schema["chain"]), len(schema["keys"]), -round(schema["reliability"], 12), schema["key"]))


def _translate_relational(agent, start, goal, use_inf):
    translated = []
    for schema in _relational_schemas(agent, start, goal):
        route = _translate_relational_skill(agent, start, goal, use_inf, schema)
        if route is not None:
            translated.append((len(route["path"]), -round(schema["reliability"], 12),
                               schema["key"], route))
    if translated:
        return min(translated, key=lambda row: row[:3])[3]
    composed = []
    for schema in _relational_chains(agent, start, goal):
        route = _translate_relational_skill(agent, start, goal, use_inf, schema)
        if route is not None:
            composed.append((len(route["path"]), len(schema["keys"]),
                             -round(schema["reliability"], 12), schema["key"], route))
    return min(composed, key=lambda row: row[:4])[4] if composed else None


def _translate_relational_skill(agent, start, goal, use_inf, schema=None, expected_path=None):
    if schema is None:
        return _translate_relational(agent, start, goal, use_inf)
    from xaip.language.interface import _valid_schema
    from xaip.language.interface import _valid_schema
    keys = schema.get("keys", [schema["key"]])
    if len(set(keys)) != len(keys) or "+".join(keys) != schema["key"]:
        return None
    combined = []
    for key in keys:
        record = agent.k.store.get("procedural", key)
        if not _valid_skill_record(agent, record, "relational_skill") or not _valid_schema(record):
            return None
        combined.extend(record["content"]["delta_chain"])
    if combined != schema["chain"]:
        return None
    wm = agent.wm
    key, chain, before = schema["key"], schema["chain"], schema["before"]
    if expected_path is not None and len(expected_path) != len(chain):
        return None

    def state(node):
        record = agent.k.store.get("semantic", f"STATE_PRED|{node}")
        if (not _valid_evidence_record(agent, record, "state_predicates", "semantic", f"STATE_PRED|{node}")
                or not agent.mem.valid(record)):
            return None
        predicates = record["content"].get("predicates")
        if (not isinstance(predicates, dict) or not predicates
                or any(not isinstance(name, str) or not name or type(value) is not bool
                       for name, value in predicates.items())):
            return None
        return dict(predicates)
    if state(start) != before or state(goal) != schema["after"]:
        return None

    def translate(index, node, seen, actions, evidence):
        if index == len(chain):
            if node != goal:
                return None
            trace = _trace_skill(wm, start, goal, actions, use_inf)
            if trace is not None and len(trace["path"]) == len(actions):
                return dict(trace, retrieved=key, relational=True, skill_evidence=sorted(set(evidence)))
            return None
        if node == goal:
            return None
        delta = chain[index]
        effect_key = "F|" + sha(canon(delta))
        effect = agent.mem.retrieve("semantic", effect_key, log=False)
        if (not _valid_evidence_record(agent, effect, "predicate_effect", "semantic", effect_key)
                or not agent.mem.valid(effect) or effect["content"].get("delta") != delta):
            return None
        effects = effect["content"].get("effects")
        if (not isinstance(effects, list) or not effects
                or any(not isinstance(e, dict)
                       or any(not isinstance(e.get(name), str) or not e[name] for name in ("s", "a", "t"))
                       or type(e.get("n")) is not int or e["n"] < 1 for e in effects)):
            return None
        candidates = []
        ps = state(node)
        if not ps or set(ps) != set(before):
            return None
        for e in effects:
            if e["s"] != node or e["t"] in seen:
                continue
            if expected_path is not None and expected_path[index] != (node, e["a"]):
                continue
            transition_key = f"T|{node}|{e['a']}"
            transition = agent.k.store.get("semantic", transition_key)
            if (not _valid_evidence_record(agent, transition, "transition_belief", "semantic", transition_key)
                    or not agent.mem.valid(transition)):
                continue
            counts, n = transition["content"].get("next"), transition["content"].get("n")
            if (not isinstance(counts, dict) or not counts or type(n) is not int or n < 1
                    or any(not isinstance(target, str) or not target or type(count) is not int or count < 1
                           for target, count in counts.items()) or sum(counts.values()) != n):
                continue
            pr = wm.predict(node, e["a"], False)
            pt = state(e["t"])
            if (pr["source"] == "observed" and pr["next"] == e["t"]
                    and predicate_delta(ps, pt) == delta):
                candidates.append((e["a"], e["t"], pr))
        for action, target, pr in sorted(candidates, key=lambda x: (-x[2]["p"], x[0], x[1])):
            found = translate(index + 1, target, seen | {target}, actions + [action],
                              evidence + [effect_key, f"STATE_PRED|{node}", f"STATE_PRED|{target}"] + pr["evidence"])
            if found is not None:
                return found
        return None
    return translate(0, start, {start}, [], [])


def reusable_route(agent, start, goal, mode="adaptive"):
    """Check existing routes without planning, writes, or execution read credit."""
    if mode not in ("adaptive", "none") or goal not in agent.wm.known_nodes():
        return None
    use_inf = agent.k.config["use_rules"] and agent.k.config["use_inferred_in_planning"]
    skill = _retrieve_skill(agent, f"S|{start}|{goal}", log=False)
    if _valid_skill_record(agent, skill, "route_skill"):
        traced = _trace_valid_skill(agent, agent.wm, start, goal,
                                    skill["content"].get("actions", []), use_inf)
        if traced is not None:
            return dict(traced, retrieved=skill["id"])
    composed = _compose_skills(agent, agent.wm, start, goal, use_inf, log=False)
    if composed is not None:
        return composed
    if agent.k.config["relational_skills"]:
        return _translate_relational(agent, start, goal, use_inf)
    return None


def decide_episode(agent, start: str, goal: str, mode: str) -> dict:
    if mode not in MODES:
        raise ValueError(f"unknown controller mode {mode!r}")
    wm, cfg = agent.wm, agent.k.config
    use_inf = cfg["use_rules"] and cfg["use_inferred_in_planning"]
    out = {"mode": mode, "decision": "ATTEMPT", "expansions": 0, "path": [], "verified": False, "retrieved": None,
           "used_skill": False,
           "reason": ""}
    budget = E.BUDGETS.get(mode, cfg["plan_budget"])
    if mode == "adaptive":
        budget = min(budget, max(16, len(wm.known_nodes())))
    out["budget"] = budget
    known = goal in wm.known_nodes() or goal == start           # RETRIEVE: memory lookup (1 op, no expansions)
    feats = {"goal_known": known, "plan_found": False, "plan_len": 0, "n_inferred": 0}
    if mode in ("rule_abstain", "adaptive") and not known:
        est = agent.sm.predict_success(feats)
        out.update(features=feats, estimate=est["p"], estimate_bin=est["bin"])
        if mode == "rule_abstain" or expected_utility(_decision_p(est, cfg["c_fail"]), c_fail=cfg["c_fail"]) < 0:
            out.update(decision="ABSTAIN", reason="goal_unknown" if mode == "rule_abstain" else "EU<0 (unknown goal)")
        else:
            out["reason"] = "EU>=0 (unknown goal): explore"
        return out
    skill = _retrieve_skill(agent, f"S|{start}|{goal}")
    pl = None
    if _valid_skill_record(agent, skill, "route_skill"):
        out["retrieved"] = skill["id"]
        if mode in ("adaptive", "none") and known:
            pl = _trace_valid_skill(agent, wm, start, goal, skill["content"].get("actions", []), use_inf)
            out["used_skill"] = pl is not None
    if pl is None and mode in ("adaptive", "none") and known:
        pl = _compose_skills(agent, wm, start, goal, use_inf)
        if pl is not None:
            out.update(retrieved=pl["retrieved"], used_skill=True)
    if pl is None and mode in ("adaptive", "none") and known and cfg["relational_skills"]:
        pl = _translate_relational(agent, start, goal, use_inf)
        if pl is not None:
            out.update(retrieved=pl["retrieved"], used_skill=True, relational=True,
                       skill_evidence=pl["skill_evidence"])
            agent.mem.reads.extend(pl["retrieved"].split("+") + pl["skill_evidence"])
    if pl is None:
        pl = plan(wm, start, goal, budget, use_inf) if known else {"found": False, "path": [], "expansions": 0,
                                                               "confidence": 0.0, "n_inferred": 0}
    out["expansions"] += pl["expansions"]
    if pl["found"] and pl["n_inferred"] > 0 and mode == "adaptive":
        # Path confidence was accumulated while tracing the selected route.
        out["verified"] = bool(pl["confidence"] >= 0.5)
    feats.update(plan_found=pl["found"], plan_len=len(pl["path"]), n_inferred=pl["n_inferred"])
    out.update(path=pl["path"], features=feats)
    est = agent.sm.predict_success(feats)
    out.update(estimate=est["p"], estimate_bin=est["bin"])
    if mode == "adaptive":
        attempt_eu = expected_utility(_decision_p(est, cfg["c_fail"]), out["expansions"], len(pl["path"]), c_fail=cfg["c_fail"])
        # Initial planning is already spent and is charged to either decision.
        abstain_eu = -E.C_EXPANSION * out["expansions"]
        if attempt_eu < abstain_eu:
            out.update(decision="ABSTAIN", reason="EU(ATTEMPT)<EU(ABSTAIN)")
    return out
