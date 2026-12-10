"""XAIP: the single X-AIP runtime. One kernel, one store; every component reads/writes through it.

Step protocol (enforced): observe(obs) -> step() -> act() -> [world] -> learn(outcome_obs) -> step() ...
Goal episodes: observe(obs with goal) -> begin_episode(mode) -> {step, act, learn}* -> end_episode(success).
Episode context is transient; checkpoint() refuses mid-episode (so persisted state is always consistent).
"""
from __future__ import annotations

from typing import Callable, Optional, Sequence
import copy
import hashlib
import math
import os
import re
import stat
import sys
from inspect import getattr_static
from pathlib import Path

from xaip.action.controller import (MODES, decide_episode, _retrieve_skill, _trace_skill,
                                    _translate_relational_skill, _valid_skill_record, _trace_valid_skill)
from xaip.cognition import inquiry as IQ
from xaip.kernel.kernel import Kernel, IntegrityError, canon, sha
from xaip.language import interface as LANG
from xaip.learning.development import Learner
from xaip.memory.stores import Memory
from xaip.perception.perception import perceive
from xaip.python_tools import normalize_tool_name, validate_tool_examples, verify_python_tool
from xaip.planning.planner import epistemic_frontier, nearest_frontier, plan
from xaip.self_model.self_model import SelfModel
from xaip.world_model.model import WorldModel

COMPONENTS = ("KERNEL", "PERCEPTION", "WORKSPACE", "MEMORY", "WORLD_MODEL", "RULES", "PLANNER", "SELF_MODEL",
              "CONTROLLER", "LEARNING", "INQUIRY", "LANGUAGE", "OBSERVABILITY")


class _NoSelfModel(SelfModel):
    """Ablation: self-model removed (no records, constant prior)."""

    def predict_success(self, features, domain="nav"):
        return {"p": 0.5, "n": 0, "succ": 0, "evidence": [], "key": "ablated", "bin": "ablated"}

    def control_estimate(self, domain="nav"):
        return self.predict_success({}, domain)

    def record_outcome(self, *a, **kw):
        return None


class XAIP:
    def __init__(self, seed: int = 0, config: Optional[dict] = None, audit_mode: str = "chain",
                 kernel: Optional[Kernel] = None):
        self.k = kernel or Kernel(seed, config, audit_mode)
        self.mem = Memory(self.k)
        self.wm = WorldModel(self.k)
        self.sm = SelfModel(self.k, self.mem) if self.k.config["use_self_model"] else _NoSelfModel(self.k, self.mem)
        self.learner = Learner(self.k, self.mem, self.wm)
        self.phase = "default"
        self.trace_sink: Optional[Callable[[dict], None]] = None
        self.active = {c: 0 for c in COMPONENTS}
        self._state = "idle"
        self._percept = None
        self._decision = None
        self._ep = None
        self.last_trace = None
        self._skill_reads = []

    # ------------------------------------------------------------------ lifecycle
    @classmethod
    def open_brain(cls, brain_dir, read_only=False):
        """Authenticate an existing local brain and bind its task journal."""
        from xaip.cognition.brain_workspace import open_projectx_brain
        return open_projectx_brain(brain_dir, read_only=read_only)

    @classmethod
    def migrate_brain_recovery(cls, brain_dir):
        from xaip.cognition.brain_workspace import migrate_projectx_recovery
        return migrate_projectx_recovery(brain_dir)

    def projectx(self, text, *, root_dir=None, mode='execute', conversation_id=None, companion=False, **options):
        if type(companion) is not bool: raise ValueError('companion must be Boolean')
        def operation():
            if companion:
                from xaip.cognition.companion import companion_turn
                return companion_turn(self, text, root_dir=root_dir, mode=mode,
                                      conversation_id=conversation_id, **options)
            from xaip.cognition.projectx_runtime import projectx
            return projectx(self, text, root_dir=root_dir, mode=mode, conversation_id=conversation_id, **options)
        return self._brain_turn(operation, preview=mode == 'plan')

    def _brain_turn(self, operation, *, preview=False):
        context = getattr(self, '_projectx_context', None)
        if not context or context.get('read_only') or preview: return operation()
        from xaip import computer_tools
        with computer_tools.brain_writer_lock(context['brain_root']):
            from xaip.cognition.brain_workspace import validate_brain_writer
            validate_brain_writer(self)
            return operation()

    def companion(self, action='status', **options):
        from xaip.cognition.companion import companion_lifecycle
        return companion_lifecycle(self, action, **options)

    def companion_consolidate(self, work_spec=None):
        from xaip.cognition.companion import companion_consolidate
        return self._brain_turn(lambda: companion_consolidate(self, work_spec))

    def correct_task(self, task_id, correction_text, scope=None):
        """Apply an owner correction through the authenticated task facades."""
        from xaip.cognition.projectx_runtime import correct_task
        return self._brain_turn(lambda: correct_task(self, task_id, correction_text, scope=scope))

    def set_preference(self, scope, rule_text, *, auth_key=None, active=True):
        from xaip.cognition.projectx_runtime import set_preference
        return self._brain_turn(lambda: set_preference(self, scope, rule_text, auth_key=auth_key, active=active))

    def list_preferences(self, scope=None, *, auth_key=None):
        from xaip.cognition.projectx_runtime import list_preferences
        return list_preferences(self, scope, auth_key=auth_key)

    def remove_preference(self, preference_id, *, auth_key=None):
        from xaip.cognition.projectx_runtime import remove_preference
        return self._brain_turn(lambda: remove_preference(self, preference_id, auth_key=auth_key))

    def simulate_plan(self, request_or_plan, root_dir=None, **options):
        from xaip.cognition.projectx_runtime import simulate_plan
        return simulate_plan(self, request_or_plan, root_dir=root_dir, **options)

    def add_standing_goal(self, name, instruction, *, target_subdir, enabled=True):
        from xaip.cognition.autopilot import add_standing_goal
        return self._brain_turn(lambda: add_standing_goal(self, name, instruction, target_subdir=target_subdir, enabled=enabled))

    def list_standing_goals(self):
        from xaip.cognition.autopilot import list_standing_goals
        return list_standing_goals(self)

    def run_watch_cycle(self, brain_dir):
        from xaip.cognition.autopilot import run_watch_cycle
        return self._brain_turn(lambda: run_watch_cycle(self, brain_dir))

    def accelerator_status(self):
        from xaip.python_tools import accelerator_status
        return accelerator_status()

    def perceive_system_health(self, root_dir=None):
        from xaip.directory_perception import perceive_system_health
        return perceive_system_health(root_dir)

    def restructure_directory(self, root_dir, *, repair_python=False, remove_junk=False, deduplicate=False, **options):
        from xaip.cognition.projectx_runtime import restructure_directory
        return self._brain_turn(lambda: restructure_directory(self, root_dir, repair_python=repair_python, remove_junk=remove_junk, deduplicate=deduplicate, **options), preview=options.get('mode') == 'plan')

    def undo_computer_action(self, tx_id, *, correction=False, reason=''):
        from xaip.cognition.projectx_runtime import undo_computer_action
        return self._brain_turn(lambda: undo_computer_action(self, tx_id, correction=correction, reason=reason))

    def undo(self, tx_id, *, correction=False, reason=''):
        """Undo a stored mission or an individual authenticated transaction."""
        if isinstance(tx_id, str):
            pending = self.k.store.get('working', 'PENDING_MISSION') or {}
            if self.k.store.get('working', 'MISSION|' + tx_id) or pending.get('mission_id') == tx_id:
                return self.undo_mission(tx_id)
        return self.undo_computer_action(tx_id, correction=correction, reason=reason)

    def resolve_contradiction(self, subject, winning_value, authority=None, reason=''):
        from xaip.cognition.projectx_runtime import resolve_contradiction
        return self._brain_turn(lambda: resolve_contradiction(self, subject, winning_value, authority, reason))

    @classmethod
    def restore(cls, path, audit_mode: str = "chain", config_override: Optional[dict] = None,
                auth_key=None) -> "XAIP":
        k = Kernel.from_checkpoint(path, audit_mode, config_override, auth_key=auth_key)
        loaded = cls(k.seed, kernel=k)
        from xaip.python_tools import normalize_schema_support
        normalize_schema_support(loaded)
        return loaded

    def checkpoint(self, path, extra=None, auth_key=None) -> str:
        if self._ep is not None:
            raise RuntimeError("cannot checkpoint mid-episode")
        self.active["KERNEL"] += 1
        return self.k.checkpoint(path, extra, auth_key=auth_key)

    @staticmethod
    def _zone_epoch_key(zone):
        return "zone_epoch|" + sha(canon([zone.zone_id, str(zone.root)]))

    def _import_bound_epoch(self, zone, state, auth_key=None):
        # A caller's per-call key is never retained. If this zone has no
        # configured key, the integrity-checked agent store is the authority
        # for the remembered floor; import its SHA envelope through the same
        # public monotonic validation API.
        if auth_key is None and "hmac_sha256" not in zone.export_epoch_state():
            state = {k: v for k, v in state.items() if k != "hmac_sha256"}
        return zone.import_epoch_state(state, auth_key=auth_key)

    def bind_zone_epoch(self, zone, auth_key: Optional[str | bytes] = None) -> dict:
        """Durably bind a public zone epoch to this organism's audited memory."""
        self.k.store.verify_integrity()
        state = zone.export_epoch_state(auth_key=auth_key)
        key = self._zone_epoch_key(zone)
        previous = self.k.store.get("working", key)
        if previous is not None:
            self._import_bound_epoch(zone, previous, auth_key)
            state = zone.export_epoch_state(auth_key=auth_key)
        if previous != state:
            self.k.store.write("WORKSPACE", "working", key, state, "zone_epoch_bound",
                               [key] if previous is not None else ["zone_epoch:" + state["sha256"]])
        zone.import_epoch_state(state, auth_key=auth_key)
        return dict(state)

    def _enforce_zone_epoch(self, zone, auth_key=None):
        if (zone is None or not callable(getattr(zone, "export_epoch_state", None))
                or not callable(getattr(zone, "import_epoch_state", None))):
            return
        self.k.store.verify_integrity()
        key = self._zone_epoch_key(zone)
        state = self.k.store.get("working", key)
        if state is not None:
            self._import_bound_epoch(zone, state, auth_key)

    def start(self) -> int:
        self._state = "started"
        return self.k.start_session()

    def set_phase(self, name: str):
        self.phase = name

    def _rng(self):
        return self.k.rng(f"{self.phase}|policy")

    def _ws(self, reason: str, evidence):
        p = self._percept or {}
        d = self._decision or {}
        cur = {"node": p.get("node"), "goal": p.get("goal"), "kind": p.get("kind"),
               "decision": {x: d.get(x) for x in ("policy", "action", "reason", "expansions")},
               "plan": [a for _, a in (self._ep or {}).get("path", [])][:32],
               # Skill attribution is added to traces, keeping the legacy hashed
               # workspace projection limited to the original per-step reads.
               "retrieved": [r for r in self.mem.reads if r not in self._skill_reads][-16:]}
        self.active["WORKSPACE"] += 1
        self.k.store.write("WORKSPACE", "working", "current", cur, reason, evidence or ["ws"])

    def _remember_decision(self, decision, evidence):
        """Retain exact abstention context in the existing checkpoint lifecycle.

        Lifecycle metadata is authenticated but excluded from cognitive hashes.
        A single optional entry also tracks subsequent decisions, so legacy
        successful workloads and the caller's checkpoint extra stay unchanged.
        """
        context = {"type": "DECISION_CONTEXT", "tick": self.k.meta["tick"],
                   "history_count": self.k.meta["counters"].get("H", 0),
                   "answer": {"decision": decision.get("decision") or decision.get("policy"),
                              "reason": decision.get("reason"), "expansions": decision.get("expansions")},
                   "evidence": list(evidence)}
        index = next((i for i in range(len(self.k.lifecycle) - 1, -1, -1)
                      if self.k.lifecycle[i].get("type") == "DECISION_CONTEXT"), None)
        if index is None:
            self.k.lifecycle.append(context)
        else:
            self.k.lifecycle[index] = context

    # ------------------------------------------------------------------ perception
    def register_state_predicates(self, node_to_predicates: dict) -> list:
        if self._ep is not None or self._state in ("stepped", "acted"):
            raise RuntimeError("cannot bind predicates during an episode or pending action")
        return self.learner.register_state_predicates(node_to_predicates)

    def observe(self, obs) -> dict:
        self.active["PERCEPTION"] += 1
        self._percept = perceive(obs)
        self._state = "observed"
        return self._percept

    # ------------------------------------------------------------------ episodes
    def begin_episode(self, mode: Optional[str] = None, *, outcome_domain: str = "nav") -> dict:
        p = self._percept
        if self._state not in ("observed", "learned") or p is None or p.get("goal") is None:
            raise RuntimeError("begin_episode needs an observed goal")
        if self._ep is not None:
            raise RuntimeError("episode already active")
        if outcome_domain not in ("nav", "empirical_nav"):
            raise ValueError("outcome_domain must be nav or empirical_nav")
        self.active["CONTROLLER"] += 1
        self.active["SELF_MODEL"] += 1
        self.active["PLANNER"] += 1
        mode = mode or self.k.config["controller"]
        eid = self.k.publish("episode_begin", {"start": p["node"], "goal": p["goal"], "mode": mode})
        dec = decide_episode(self, p["node"], p["goal"], mode)
        ctrl = self.sm.control_estimate(outcome_domain)
        self._ep = {"start": p["node"], "goal": p["goal"], "mode": mode, "decision": dec, "path": dec["path"],
                    "idx": 0, "budget": dec["budget"], "expansions": dec["expansions"], "steps": 0, "actions": [],
                    "evidence": [eid], "control": ctrl["p"], "last_fail_ver": None, "deviations": 0,
                    "skill": dec.get("retrieved"), "used_skill": bool(dec.get("used_skill", False)),
                    "outcome_domain": outcome_domain}
        if dec.get("relational") and dec.get("used_skill"):
            keys = dec["retrieved"].split("+")
            self._ep["relational_schema"] = {
                "key": dec["retrieved"], "keys": keys,
                "chain": copy.deepcopy([delta for key in keys
                    for delta in self.k.store.get("procedural", key)["content"]["delta_chain"]]),
                "before": self.wm.state_predicates(p["node"]), "after": self.wm.state_predicates(p["goal"]),
            }
        if mode == "adaptive" and dec.get("features", {}).get("goal_known") and not dec["features"].get("plan_found"):
            self._ep["last_fail_ver"] = self._topo_sig()
        if dec["decision"] == "ABSTAIN":
            hid = self.sm.record_outcome(dec["features"], dec.get("estimate", 0.5), ctrl["p"], False, False, [eid],
                                   domain=outcome_domain, extra={"abstained": True},
                                   source="empirical_episode" if outcome_domain == "empirical_nav" else "own_episode")
            if hid is not None:
                self._remember_decision(dec, [hid])
            self._ep = None
        return dec

    def end_episode(self, success: bool) -> dict:
        ep = self._ep
        if ep is None:
            raise RuntimeError("no active episode")
        self._revalidate_relational_skill()
        dec = ep["decision"]
        domain = ep.get("outcome_domain", "nav")
        source = "empirical_episode" if domain == "empirical_nav" else "own_episode"
        self.sm.record_outcome(dec["features"], dec.get("estimate", 0.5), ep["control"], bool(success), True,
                               ep["evidence"][-16:], domain=domain, source=source,
                               extra={"steps": ep["steps"], "expansions": ep["expansions"]})
        self.active["LEARNING"] += 1
        self.learner.nav_episode(ep["start"], ep["goal"], bool(success), ep["actions"],
                                 # Only executing the exact full-route record
                                 # earns its reliability credit. Composition
                                 # learns/replaces that route on success instead.
                                 bool(ep.get("used_skill", False)) and "+" not in (ep.get("skill") or "")
                                 and not ep["decision"].get("relational", False),
                                 ep["evidence"][-8:],
                                 transitions=ep.get("transitions"), source=source,
                                 retrieved=dec.get("retrieved") if dec.get("relational") else None,
                                 route_deviated=bool(ep["deviations"]) or not ep.get("used_skill"),
                                 route_complete=ep["steps"] > 0 and ep["idx"] == len(ep["path"])
                                 and ep["actions"] == [action for _, action in dec["path"]])
        self._ep = None
        return {"success": bool(success), "steps": ep["steps"], "expansions": ep["expansions"],
                "deviations": ep["deviations"], "decision": dec["decision"],
                "used_skill": bool(ep.get("used_skill", False))}

    # ------------------------------------------------------------------ policies
    def _revalidate_relational_skill(self):
        """Keep cached route credit only while its exact supporting route is valid."""
        ep = self._ep
        if not ep or not ep.get("used_skill") or not ep["decision"].get("relational"):
            return True
        use_inf = self.k.config["use_rules"] and self.k.config["use_inferred_in_planning"]
        schema = ep.get("relational_schema")
        route = (_translate_relational_skill(self, ep["start"], ep["goal"], use_inf,
                    schema, expected_path=ep["decision"]["path"]) if schema is not None else None)
        if route is not None and route["skill_evidence"] == ep["decision"].get("skill_evidence"):
            return True
        stale = set((ep.get("skill") or "").split("+")) | set(ep["decision"].get("skill_evidence", []))
        ep["used_skill"], ep["skill"] = False, None
        ep["path"], ep["idx"], ep["last_fail_ver"] = [], 0, None
        self._skill_reads = []
        self.mem.reads = [key for key in self.mem.reads if key not in stale]
        return False

    def _topo_sig(self) -> str:
        """Bug 3 fix: structural digest of observed edges (collision-free), not an edge-count tuple."""
        self.wm._refresh()
        use_inf = self.k.config["use_rules"] and self.k.config["use_inferred_in_planning"]
        base = self.wm.topology_version
        return base if use_inf else base + "|noinf"

    def _local_novelty(self, node, labels):
        d = self.k.store.data["semantic"]
        unt = [a for a in sorted(labels) if f"T|{node}|{a}" not in d]
        return self._rng().choice(unt if unt else sorted(labels))

    def _explore(self, node, labels):
        if self.k.config["epistemic_explore"]:
            self.active["PLANNER"] += 1
            fr = epistemic_frontier(self.wm, node, labels, self.k.config["plan_budget"])
            if fr["found"]:
                return fr["first_action"], f"explore:epistemic:{fr['priority']}", fr["expansions"]
            return self._rng().choice(sorted(labels)), "explore:random", fr["expansions"]
        use_inf = self.k.config["use_rules"] and self.k.config["use_inferred_in_planning"]
        unt = self.wm.untried(node, labels, use_inf)
        if unt:
            return self._rng().choice(unt), "explore:untried", 0
        self.active["PLANNER"] += 1
        fr = nearest_frontier(self.wm, node, labels, self.k.config["plan_budget"], use_inf)
        if fr["found"]:
            return fr["first_action"], "explore:frontier", fr["expansions"]
        return self._rng().choice(sorted(labels)), "explore:random", fr["expansions"]

    def _goal_action(self, node, goal, labels):
        pol = self.k.config["nav_policy"]
        ep = self._ep
        if pol == "reactive":
            return self._local_novelty(node, labels), "reactive:novelty", 0
        if pol == "heuristic":
            for a in sorted(labels):
                if self.wm.predict(node, a)["next"] == goal:
                    return a, "heuristic:one_step", 0
            return self._local_novelty(node, labels), "heuristic:novelty", 0
        if pol != "planner":
            raise ValueError(pol)
        ver = self._topo_sig() if ep["mode"] == "adaptive" else self.k.store.ver["semantic"]
        path = ep["path"]
        if (ep["idx"] < len(path) and path[ep["idx"]][0] == node
                and not (ep.get("frontier") and ep.get("frontier_ver") != ver)):
            return path[ep["idx"]][1], "planner:follow", 0
        exp = 0
        use_inf = self.k.config["use_rules"] and self.k.config["use_inferred_in_planning"]
        if goal in self.wm.known_nodes() and ep["last_fail_ver"] != ver:
            self.active["PLANNER"] += 1
            use_inf = self.k.config["use_rules"] and self.k.config["use_inferred_in_planning"]
            pl = plan(self.wm, node, goal, ep["budget"], use_inf)
            exp = pl["expansions"]
            ep["expansions"] += exp
            if pl["found"]:
                ep["path"], ep["idx"] = pl["path"], 0
                ep["frontier"] = False
                return pl["path"][0][1], "planner:replan", exp
            ep["last_fail_ver"] = ver
        if ep["mode"] == "adaptive":
            unt = self.wm.untried(node, labels, use_inf)
            if unt:
                return self._rng().choice(unt), "planner:untried", exp
            frontier_key = (ver, node)
            if ep.get("frontier_fail_ver") == frontier_key:
                return self._local_novelty(node, labels), "planner:novelty", exp
            self.active["PLANNER"] += 1
            fr = nearest_frontier(self.wm, node, labels, min(8, ep["budget"]), use_inf)
            ep["expansions"] += fr["expansions"]
            exp += fr["expansions"]
            if fr["found"]:
                ep["path"], ep["idx"], ep["frontier"] = fr["path"], 0, True
                ep["frontier_ver"] = ver
                return fr["first_action"], "planner:frontier", exp
            ep["frontier_fail_ver"] = frontier_key
        return self._local_novelty(node, labels), "planner:novelty", exp

    # ------------------------------------------------------------------ step / act / learn
    def step(self) -> dict:
        if self._state not in ("observed", "learned"):
            raise RuntimeError(f"step() not allowed in state {self._state}")
        p = self._percept
        if p["kind"] != "nav":
            raise RuntimeError("step() handles nav; use mech_solve for mech")
        self.active["KERNEL"] += 1
        self._revalidate_relational_skill()
        self._skill_reads = ((self._ep["skill"] or "").split("+")
                             if self._ep and self._ep["used_skill"] else [])
        if self._ep and self._ep["used_skill"] and self._ep["decision"].get("relational"):
            self._skill_reads += self._ep["decision"].get("skill_evidence", [])
        self.mem.reads = list(self._skill_reads)
        node, labels, goal = p["node"], p["actions"], p["goal"]
        if goal is None or self._ep is None:
            action, reason, exp = self._explore(node, labels)
            policy = "explore"
        else:
            action, reason, exp = self._goal_action(node, goal, labels)
            policy = self.k.config["nav_policy"]
        if action not in labels:
            # Dynamic workflow/replay observations can constrain availability.
            # Never execute a historical route label absent from the observation.
            action = self._local_novelty(node, labels)
            reason = "planner:available_action"
            if self._ep is not None:
                self._ep["path"], self._ep["idx"] = [], 0
                self._ep["used_skill"], self._ep["skill"] = False, None
            self._skill_reads, self.mem.reads = [], []
        self.active["WORLD_MODEL"] += 1
        pred = self.wm.predict(node, action)
        self.mem.reads.extend(pred["evidence"])
        self.active["MEMORY"] += 1
        self._decision = {"policy": policy, "action": action, "reason": reason, "expansions": exp,
                          "prediction": pred, "pre_hash": self.k.state_hash(), "tick": self.k.tick()}
        self._ws("decision", pred["evidence"])
        if any(entry.get("type") == "DECISION_CONTEXT" for entry in self.k.lifecycle):
            self._remember_decision(self._decision, ["working/current"])
        self._state = "stepped"
        return self._decision

    def act(self) -> str:
        if self._state != "stepped":
            raise RuntimeError("act() must follow step()")
        if not self._revalidate_relational_skill():
            p = self._percept
            action, reason, expansions = self._goal_action(p["node"], p["goal"], p["actions"])
            if action not in p["actions"]:
                action, reason = self._local_novelty(p["node"], p["actions"]), "planner:available_action"
            self.active["WORLD_MODEL"] += 1
            prediction = self.wm.predict(p["node"], action)
            self.mem.reads.extend(prediction["evidence"])
            self._decision.update(action=action, reason=reason, prediction=prediction,
                                  expansions=self._decision["expansions"] + expansions,
                                  pre_hash=self.k.state_hash())
            self._ws("decision_revision", prediction["evidence"])
        self._state = "acted"
        return self._decision["action"]

    def learn(self, outcome_obs) -> dict:
        if self._state != "acted":
            raise RuntimeError("learn() must follow act()")
        self._revalidate_relational_skill()
        s, d = self._percept["node"], self._decision
        p2 = perceive(outcome_obs)
        self.active["PERCEPTION"] += 1
        t, a, pred = p2["node"], d["action"], d["prediction"]
        eid = self.k.publish("transition", {"s": s, "a": a, "t": t})
        self.active["LEARNING"] += 1
        self.active["RULES"] += int(self.k.store.get("semantic", f"T|{s}|{a}") is None)
        events = self.learner.nav_transition(s, a, t, pred, event=eid)
        if self._ep is not None:
            ep = self._ep
            ep["steps"] += 1
            ep["actions"].append(a)
            ep.setdefault("transitions", []).append([s, a, t])  # Bug 1: observed transitions for skill sanitizing
            ep["evidence"].append(events[0] if events else eid)
            if ep["idx"] < len(ep["path"]) and ep["path"][ep["idx"]] == (s, a) and pred["next"] == t:
                ep["idx"] += 1
            elif ep["idx"] < len(ep["path"]) and ep["path"][ep["idx"]] == (s, a):
                ep["deviations"] += 1
                if not (ep["mode"] == "adaptive" and t == s and pred["next"] != s):
                    ep["path"], ep["idx"] = [], 0
                    if self.k.config["realtime_revision_checks"] or ep.get("outcome_domain") == "empirical_nav":
                        ep["used_skill"], ep["skill"] = False, None
            if (self.k.config["realtime_revision_checks"] and ep.get("used_skill")
                    and any(not self.mem.valid(self.k.store.get("procedural", sid))
                            for sid in (ep.get("skill") or "").split("+"))):
                ep["path"], ep["idx"] = [], 0
                ep["used_skill"], ep["skill"] = False, None
            self._revalidate_relational_skill()
        self._percept = p2
        self._ws("outcome", events[:1] or [eid])
        tr = {"tick": d["tick"], "obs": s, "goal": p2.get("goal"), "pre_hash": d["pre_hash"],
              "retrieved": list(self.mem.reads), "prediction": {k: pred[k] for k in ("next", "p", "source", "uncertainty")},
              "decision": {k: d[k] for k in ("policy", "reason", "expansions")}, "action": a, "outcome": t,
              "pred_error": int(pred["next"] != t), "learning_events": events, "post_hash": self.k.state_hash()}
        self.last_trace = tr
        if self.trace_sink:
            self.trace_sink(tr)
        self._state = "learned"
        return tr

    # ------------------------------------------------------------------ autonomous physical practice
    def observe_code(self, source_or_path: str | Path, label: str = "observed_code") -> dict:
        """Atomically publish canonical expressions and hierarchical sub-concepts."""
        from xaip.instructions import capture_agent, restore_agent
        state = capture_agent(self)
        try:
            return self._observe_code(source_or_path, label)
        except BaseException:
            restore_agent(self, state)
            raise

    def _observe_code(self, source_or_path: str | Path, label: str = "observed_code") -> dict:
        """Mine pure canonical expressions from checked local Python source."""
        if self._ep is not None or self._state in ("stepped", "acted"):
            raise RuntimeError("code observation cannot run during an episode or pending action")
        self.k.store.verify_integrity()
        if not isinstance(label, str) or not label.strip() or len(label) > 256:
            raise ValueError("observation label must be a nonempty string of at most 256 characters")
        if not isinstance(source_or_path, (str, Path)):
            raise TypeError("code observation requires source text or a Python path")
        is_path = isinstance(source_or_path, Path) or (
            "\n" not in source_or_path and "\r" not in source_or_path
            and not source_or_path.lstrip().startswith(("def ", "async def ", "@", "import ", "from ")))
        if is_path:
            raw = Path(source_or_path).absolute()
            if raw.suffix.lower() != ".py":
                raise ValueError("code observation requires a regular .py file")
            # Check every component before resolving/opening, including Windows junctions.
            for path in reversed((raw, *raw.parents)):
                if path.name.casefold().rstrip(" .") in {"project_x", "archive"}:
                    raise PermissionError("code observation cannot read protected trees")
                info = path.lstat()
                if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0):
                    raise PermissionError("code observation refuses links and reparse points")
                if path == raw and (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1):
                    raise PermissionError("code observation requires an unlinked regular file")
            flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
            fd = os.open(raw, flags)
            with os.fdopen(fd, "rb") as stream:
                opened = os.fstat(stream.fileno())
                current = raw.lstat()
                if (not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1
                        or (opened.st_dev, opened.st_ino) != (current.st_dev, current.st_ino)):
                    raise PermissionError("code source changed while opening")
                data = stream.read(1_000_001)
            if len(data) > 1_000_000:
                raise ValueError("observed source exceeds size limit")
            source = data.decode("utf-8-sig")
        else:
            source = source_or_path
            if len(source) > 1_000_000:
                raise ValueError("observed source exceeds size limit")
        from xaip.python_tools import extract_ast_concepts, valid_concept_record, concept_core
        concepts = extract_ast_concepts(source, hierarchical=True)
        source_hash = hashlib.sha256(source.encode("utf-8")).hexdigest()
        learned = []
        if self.k.config["learning_enabled"]:
            entries = [("CONCEPT|" + sha(canon(concept_core(concept)))[:16], concept) for concept in concepts]
            from xaip.python_tools import concept_postconditions, merge_postconditions, concept_preconditions
            contracts, updates = {}, {}
            for key, concept in entries:
                previous = self.k.store.get("semantic", key)
                if previous is not None and not valid_concept_record(previous):
                    raise ValueError("invalid existing concept record")
                contracts[key] = merge_postconditions(concept['arity'], concept_postconditions(concept),
                    concept_postconditions(previous['content']) if previous is not None else [])
                if previous is not None and contracts[key] != concept_postconditions(previous['content']):
                    updates[key] = dict(previous['content'], postconditions=contracts[key],
                                        preconditions=concept_preconditions(concept))
            eid = self.mem.store("LEARNING", "episodic", "code_observation",
                {"label": label, "source_sha256": source_hash, "concepts": [key for key, _ in entries]},
                source="code_observation", provenance=["source_sha256:" + source_hash], reason="code_observed")
            for key, concept in entries:
                if self.k.store.get("semantic", key) is not None:
                    if key in updates:
                        self.mem.update('LEARNING', 'semantic', key, updates[key],
                            reason='concept_contracts_observed', evidence=[eid])
                    continue
                content = dict(concept, origin=label, source_sha256=source_hash, uses=0)
                from xaip.python_tools import infer_concept_type_sig
                content['type_sig'] = infer_concept_type_sig(concept)
                from xaip.python_tools import concept_preconditions
                from xaip.python_tools import concept_postconditions
                content.update(epistemic_status='source_claim', preconditions=concept_preconditions(concept),
                               postconditions=contracts[key],
                               verification_scope='syntax_checked')
                self.mem.store("LEARNING", "semantic", "code_concept", content,
                    source="code_observation", provenance=[eid], reason="concept_learned", key=key)
                record = dict(self.k.store.get("semantic", key), kind="code_concept")
                self.k.store.write("LEARNING", "semantic", key, record, "concept_kind_bound", [eid])
                learned.append(key)
        from xaip.python_tools import induce_schemas
        schemas = induce_schemas(self, learned)
        from xaip.cognition.workflow_learning import observe_verified_source
        observe_verified_source(self, source, label)
        return {"concepts_learned": learned, "count": len(learned), "schemas_learned": schemas, "state_hash": self.k.state_hash()}

    def learned_schemas(self):
        from xaip.python_tools import known_schemas
        self.k.store.verify_integrity()
        return copy.deepcopy(known_schemas(self))

    def execute_concept(self, concept_id, args, *, postconditions=None):
        """Flag known necessary domain violations before executing a concept."""
        from xaip.python_tools import known_concepts, concept_function_source, py_call_function
        from xaip.python_tools import concept_preconditions, check_preconditions
        self.k.store.verify_integrity()
        record = next((r for r in known_concepts(self) if r['id'] == concept_id), None)
        if record is None or not isinstance(args, list) or len(args) != record['content']['arity']:
            raise ValueError('unknown concept or invalid argument count')
        content = record['content']
        params = ['p' + str(i) for i in range(content['arity'])]
        from xaip.python_tools import concept_postconditions, validate_postconditions, check_postconditions
        contracts = concept_postconditions(content) if postconditions is None else validate_postconditions(postconditions, content['arity'])
        bindings = dict(zip(params, args))
        domain = check_preconditions(concept_preconditions(content), bindings)
        if domain['status'] != 'in_domain':
            return dict(domain, executed=False)
        source = concept_function_source('concept', params, content)
        value = py_call_function(source.encode(), 'concept', args)
        contract = check_postconditions(contracts, bindings, value)
        return {'executed': True, 'result': value, **contract,
                'epistemic_status': 'verified_execution', 'verification_scope': 'this_input'}

    def compose_document(self, doc_type: str, title: str, zone: Optional[ContainmentZone] = None,
                         output_path: Optional[str] = None, include_sections: Optional[list[str]] = None) -> dict:
        """Compose Markdown from current audited evidence and checked workspace bytes."""
        if self._ep is not None or self._state in ("stepped", "acted"):
            raise RuntimeError("document composition cannot run during an episode or pending action")
        self.k.store.verify_integrity()
        from xaip.language.writer import compose_grounded_document, document_slug, validate_document_options
        validate_document_options(doc_type, title, include_sections)
        if output_path is not None:
            if zone is None:
                raise ValueError("output_path requires a containment zone")
            if not isinstance(output_path, str) or Path(output_path).suffix.lower() != ".md":
                raise ValueError("document output must be a Markdown path")
            output_path = zone._path(output_path).relative_to(zone.root).as_posix()
        if zone is not None:
            self._enforce_zone_epoch(zone)
        result = compose_grounded_document(self, doc_type, title, zone, include_sections)
        if output_path is not None:
            zone._write(output_path, result["content"].encode("utf-8"))
        receipt = {"title": title, "doc_type": doc_type, "sha256": result["sha256"],
                   "evidence": list(result["evidence"]), "output_path": output_path}
        self.k.store.write("WORKSPACE", "working", "DOC|" + document_slug(title),
                           receipt, "document_composed", receipt["evidence"])
        return copy.deepcopy(dict(result, title=title, doc_type=doc_type, state_hash=self.k.state_hash()))

    def self_train(self, max_exercises: int = 4) -> dict:
        """Practice deterministic guarded and composite concepts in the sandbox."""
        if self._ep is not None or self._state in ("stepped", "acted"):
            raise RuntimeError("self training cannot run during an episode or pending action")
        self.k.store.verify_integrity()
        if not isinstance(max_exercises, int) or isinstance(max_exercises, bool):
            raise TypeError("max_exercises must be int")
        if not 1 <= max_exercises <= 16:
            raise ValueError("max_exercises must be between 1 and 16")
        from xaip.curriculum import run_curriculum
        from xaip.instructions import capture_agent, restore_agent
        snapshot = capture_agent(self)
        try:
            receipt = run_curriculum(self, max_exercises)
            if self.k.config["learning_enabled"]:
                self.k.store.write("WORKSPACE", "working", "CURRICULUM|latest", receipt,
                                   "curriculum_completed", receipt["evidence"] or ["curriculum:empty"])
            return copy.deepcopy(dict(receipt, state_hash=self.k.state_hash()))
        except Exception:
            restore_agent(self, snapshot)
            raise

    def ingest_knowledge(self, sources: Path | str | Sequence[Path | str],
                         campaign_name: str = 'knowledge_ingest') -> dict:
        """Verify local corpus blocks and atomically retain grounded knowledge."""
        from xaip.cognition.knowledge import ingest_knowledge
        return ingest_knowledge(self, sources, campaign_name)

    def query_knowledge(self, query: str, limit: int = 5, *, sources=None, query_or_examples=None, **analysis_options) -> dict:
        """Read validated facts and reusable code with explicit evidence IDs."""
        from xaip.cognition.knowledge import query_knowledge
        if sources is not None:
            if query_or_examples is None:
                raise ValueError('explicit table questions require a SELECT or structured query')
            if not isinstance(query, str) or not query.strip() or len(query) > 4096 or type(limit) is not int or not 1 <= limit <= 50:
                raise ValueError('invalid knowledge query or result limit')
            from xaip.instructions import capture_agent, restore_agent
            snapshot = capture_agent(self)
            try:
                self.analyze_tables(sources, query_or_examples, question=query, **analysis_options)
                return query_knowledge(self, query, limit)
            except BaseException:
                restore_agent(self, snapshot)
                raise
        if query_or_examples is not None or analysis_options:
            raise ValueError('table query options require explicit sources')
        return query_knowledge(self, query, limit)

    def analyze_tables(self, sources, query_or_examples, **options) -> dict:
        """Execute or synthesize bounded SELECT queries on hashed workspace tables."""
        proposer = options.pop('proposer', None)
        proposals = options.pop('candidate_proposals', None)
        use_local_proposer = options.pop('use_local_proposer', False)
        if type(use_local_proposer) is not bool: raise ValueError('use_local_proposer must be Boolean')
        if proposer is not None or proposals is not None or (use_local_proposer and not isinstance(query_or_examples,str)):
            from xaip.cognition.system1_bridge import collect
            candidates = collect(proposer, proposals, request={'kind':'relational_sql','query':query_or_examples,
                'sources':sources,'root':options.get('root')},use_local_proposer=use_local_proposer,
                local_limit=min(24,options.get('max_candidates',24)))
            expected = (query_or_examples.get('expected') if isinstance(query_or_examples, dict) else query_or_examples)
            batch = self.propose_batch(candidates, sources=sources, expected_rows=expected, allowed_kind='relational_sql', **options)
            winners = [r for r in batch['results'] if r['status']=='accepted' and r['kind']=='relational_sql']
            if winners:
                return dict(winners[0]['result'], system1_batch=batch)
            raise ValueError('no System-1 relational proposal verified')
        from xaip.cognition.relational_analysis import analyze_tables
        return analyze_tables(self, sources, query_or_examples, **options)

    def verify_proposal(self, proposal, **context) -> dict:
        from xaip.cognition.system1_bridge import verify_proposal
        return verify_proposal(self, proposal, **context)

    def propose_batch(self, proposals, **context) -> dict:
        from xaip.cognition.system1_bridge import propose_batch
        return propose_batch(self, proposals, **context)

    def init_brain_workspace(self, path, **options) -> dict:
        from xaip.cognition.brain_workspace import init_brain_workspace
        return init_brain_workspace(self, path, **options)

    def run_brain_cycle(self, path, **options) -> dict:
        from xaip.cognition.brain_workspace import run_brain_cycle
        return run_brain_cycle(self, path, **options)

    def derive_mission(self, outcome_request, root_dir=None, conversation_id=None) -> dict:
        """Derive a bounded outcome plan without persisting or executing it."""
        from xaip.planning.mission_planner import derive_mission
        return derive_mission(self, outcome_request, root_dir=root_dir, conversation_id=conversation_id)

    def _require_mission_writer(self, auth_key=None):
        context = getattr(self, '_projectx_context', None)
        if context is not None:
            from xaip.cognition.projectx_runtime import _context
            from xaip.kernel.kernel import normalize_auth_key
            _context(self, writable=True)
            if auth_key is not None and normalize_auth_key(auth_key) != context['_auth_key']:
                raise PermissionError('mission authentication does not match the bound brain')

    def pursue_mission(self, mission, *, root_dir=None, local_proposer=True, auth_key=None,
                       progress_callback=None, mode='execute', conversation_id=None, adaptive=True) -> dict:
        if mode == 'derive':
            return self.derive_mission(mission, root_dir=root_dir, conversation_id=conversation_id)
        if mode == 'execute': self._require_mission_writer(auth_key)
        from xaip.planning.mission_planner import pursue_mission
        return self._brain_turn(lambda: pursue_mission(self, mission, root_dir=root_dir, local_proposer=local_proposer,
                              auth_key=auth_key, progress_callback=progress_callback, mode=mode,
                              conversation_id=conversation_id, adaptive=adaptive), preview=mode != 'execute')

    def simulate_mission(self, mission, *, root_dir=None, auth_key=None) -> dict:
        from xaip.planning.mission_planner import simulate_mission
        return simulate_mission(self, mission, root_dir=root_dir, auth_key=auth_key)

    def resume_mission(self, answer=None, *, mission_id=None, root_dir=None, auth_key=None, progress_callback=None) -> dict:
        if mission_id is None and isinstance(answer, str) and self.k.store.get('working', 'MISSION|' + answer) is not None:
            mission_id, answer = answer, None
        self._require_mission_writer(auth_key)
        from xaip.planning.mission_planner import resume_mission
        return self._brain_turn(lambda: resume_mission(self, answer, mission_id=mission_id, root_dir=root_dir,
                              auth_key=auth_key, progress_callback=progress_callback))

    def correct_mission(self, mission_id, correction_text, scope=None) -> dict:
        self._require_mission_writer()
        from xaip.planning.mission_planner import correct_mission
        return self._brain_turn(lambda: correct_mission(self, mission_id, correction_text, scope=scope))

    def undo_mission(self, mission_id) -> dict:
        self._require_mission_writer()
        from xaip.planning.mission_planner import undo_mission
        return self._brain_turn(lambda: undo_mission(self, mission_id))

    def _unbound_knowledge_request(self, text, root_dir):
        """Retain ordinary local questions on the legacy non-durable interface."""
        if getattr(self, '_projectx_context', None) is not None or root_dir is not None:
            return None
        from xaip.language.native_cortex import compile_task
        from xaip.planning.task_types import TaskIntent
        intent = compile_task(text, agent=self)
        actions = intent['actions']
        if (intent.get('clarification') or intent.get('unsupported') or intent.get('conditions')
                or len(actions) != 1 or actions[0]['kind'] != 'query'
                or not actions[0]['enabled'] or intent['constraints'] != TaskIntent(text).constraints):
            return None
        grounded = self.query_knowledge(actions[0]['query'])
        return dict(grounded, intent='knowledge_query') if grounded['status'] == 'ok' else None

    def instruct(self, text: str, zone: Optional[ContainmentZone] = None, *, root_dir=None) -> dict:
        """Execute checked single commands or a transaction of two to eight clauses."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("instruction must be a nonempty string")
        from xaip.language.phrases import match as match_phrase
        taught = match_phrase(self, text)
        if taught:
            native = taught.get('canonical', '').lower().startswith('projectx ')
            if taught.get('status') == 'ambiguous_phrase':
                native = any(item.get('canonical', '').lower().startswith('projectx ')
                             for item in taught['matches'])
                if not native: return taught
            if native:
                return self.projectx(text, root_dir=root_dir or (zone.root if zone else None))
        from xaip.planning.mission_planner import is_mission_text
        if is_mission_text(text): return self.pursue_mission(text,root_dir=root_dir or (zone.root if zone else None))
        from xaip.language.native_cortex import eligible_task
        from xaip.instructions import compile_clause, prepare_clauses, execute_chain
        if eligible_task(text) and LANG.parse(text)[0] is None and compile_clause(text, zone, False) is None:
            # A fully recognized legacy chain retains its atomic rollback contract.
            # Probe without imposing legacy chain grammar on native task requests.
            try:
                clauses, prepared = prepare_clauses(self, text.strip(), zone, strict_chain=False)
            except (ValueError, TypeError):
                pass
            else:
                if (len(clauses) > 1 and not isinstance(prepared, dict)
                        and all(item is not None for item in prepared)):
                    clauses, prepared = prepare_clauses(self, text.strip(), zone)
                    return execute_chain(self, clauses, prepared, zone)
            task_root = root_dir or (zone.root if zone else None)
            grounded = self._unbound_knowledge_request(text, task_root)
            if grounded is not None: return grounded
            if getattr(self, '_projectx_context', None) is not None or task_root is not None:
                return self.projectx(text, root_dir=task_root)
        clauses, prepared = prepare_clauses(self, text.strip(), zone)
        if isinstance(prepared, dict):
            return prepared
        chained = len(clauses) > 1
        if chained:
            return execute_chain(self, clauses, prepared, zone)
        if prepared[0] is None:
            return self.say(text)
        operation, args = prepared[0]
        return getattr(self, operation)(*args)

    def _record_proposal_claim(self, kind, content):
        return self.mem.store("LANGUAGE", "claims", kind, content, source="untrusted_proposal",
                              provenance=["proposal:" + content["proposal"]], reason="proposal_unverified")

    def _update_proposal_claim(self, qid, status, failure=None, promoted=None):
        record = self.k.store.get("claims", qid)
        content = copy.deepcopy(record["content"])
        content["status"] = status
        if failure is not None:
            content["failure_reason"] = str(failure)
        if promoted is not None:
            content["promoted_id"] = promoted
        self.mem.update("LANGUAGE", "claims", qid, content, reason="proposal_" + status, evidence=[qid])

    def propose_and_verify(self, proposal_name: str, candidates: list[dict],
                           examples: Optional[list[dict]] = None, zone: Optional[ContainmentZone] = None,
                           param_names: Optional[list[str]] = None) -> dict:
        """Evaluate untrusted tool or workspace proposals behind an audited airlock."""
        if self._ep is not None or self._state in ("stepped", "acted"):
            raise RuntimeError("proposal verification cannot take over an episode or pending action")
        self.k.store.verify_integrity()
        proposal_name = normalize_tool_name(proposal_name)
        if not isinstance(candidates, list) or not candidates or len(candidates) > 32:
            raise ValueError("candidates must be a nonempty list of at most 32 proposals")
        tool_mode = zone is None
        if tool_mode and examples is None or not tool_mode and examples is not None:
            raise ValueError("provide examples for a tool proposal or a zone for an action proposal")
        if not tool_mode and param_names is not None:
            raise ValueError("param_names is only valid for tool proposals")
        for candidate in candidates:
            required = {"source"} if tool_mode else {"actions"}
            if not isinstance(candidate, dict) or not required <= candidate.keys() \
                    or candidate.keys() - required - {"label"}:
                raise ValueError("invalid proposal candidate")
            if not isinstance(candidate.get("label"), (str, type(None))):
                raise TypeError("candidate label must be str or None")
            if tool_mode and not isinstance(candidate["source"], str):
                raise TypeError("tool candidate source must be str")
            if not tool_mode and (not isinstance(candidate["actions"], list) or not candidate["actions"]
                                  or any(not isinstance(action, str) or not action
                                         for action in candidate["actions"])):
                raise ValueError("action candidates require a nonempty string action list")
        if tool_mode:
            params = validate_tool_examples(examples, param_names)
            rejected, tested = [], 0
            mistake_ids = []
            for candidate in candidates:
                tested += 1
                source = candidate["source"]
                qid = self._record_proposal_claim("tool_proposal", {
                    "proposal": proposal_name, "label": candidate.get("label"),
                    "source_sha256": hashlib.sha256(source.encode("utf-8", "surrogatepass")).hexdigest(),
                    "status": "unverified"})
                try:
                    source.encode("utf-8")  # Execution source is always strict UTF-8.
                    verified = verify_python_tool(proposal_name, source, examples, params)
                except Exception as exc:
                    self._update_proposal_claim(qid, "rejected", failure=exc)
                    lessons = getattr(exc, "mistakes", []) or [{
                        "failure_kind": type(exc).__name__, "counterexample_args": [],
                        "guard_applied": None, "resolved": False}]
                    mistake_ids.extend(self.learner.record_mistakes(proposal_name, lessons, [qid]))
                    rejected.append(qid)
                    continue
                self._update_proposal_claim(qid, "verified")
                from xaip.python_tools import extract_ast_concepts, known_concepts
                try:
                    observed = extract_ast_concepts(verified["source"])
                except ValueError:
                    observed = []
                matches = [record["id"] for record in known_concepts(self, len(params))
                           if {"arity": record["content"]["arity"], "template": record["content"]["template"]} in observed]
                verified["concept_ids"] = matches
                promoted = self.learner.promote_verified_tool(proposal_name, verified, examples, qid,
                                                             mistake_ids + matches)
                if promoted is not None:
                    self._update_proposal_claim(qid, "verified", promoted=promoted)
                return {"proposal": proposal_name, "accepted": True, "winning_claim_id": qid,
                        "promoted_id": promoted, "candidates_tested": tested, "rejected_claim_ids": rejected,
                        "state_hash": self.k.state_hash()}
            return {"proposal": proposal_name, "accepted": False, "winning_claim_id": None,
                    "promoted_id": None, "candidates_tested": tested, "rejected_claim_ids": rejected,
                    "state_hash": self.k.state_hash()}
        from xaip.cognition.workspace import propose_workspace_actions
        return propose_workspace_actions(self, proposal_name, candidates, zone)

    def consolidate(self) -> dict:
        """Run a wake/sleep memory consolidation pass and return its audit summary."""
        if self._ep is not None or self._state in ("stepped", "acted"):
            raise RuntimeError("consolidation cannot run during an episode or pending action")
        self.k.store.verify_integrity()
        result = self.learner.consolidate()
        from xaip.cognition.experience import consolidate_experience
        consolidate_experience(self)
        return copy.deepcopy(dict(result, state_hash=self.k.state_hash()))

    def audit_module(self, module_path: Path | str, root_dir: Optional[Path | str] = None) -> dict:
        """Observe deterministic sandbox boundary probes without changing files."""
        from xaip.module_audit import audit_module
        return audit_module(self, module_path, root_dir)

    def autopilot_batch(self, project_dirs: list[Path | str], campaign_name: str = "batch_campaign",
                        max_exercises: int = 2, rollback_all_on_failure: bool = True,
                        auth_key: Optional[str | bytes] = None,
                        max_candidates: Optional[int] = None) -> dict:
        """Engineer checked projects sequentially with shared learned experience."""
        from xaip.cognition.autopilot import run_autopilot_batch
        return run_autopilot_batch(self, project_dirs, campaign_name, max_exercises,
                                   rollback_all_on_failure, auth_key, max_candidates)

    def compact_memory(self, min_reliability: float = 0.5) -> dict:
        """Invalidate failed reusable assets and prune their active references."""
        from xaip.cognition.compaction import compact_memory
        return compact_memory(self, min_reliability)

    def run_sovereign_cycle(self, project_dirs: Path | str | Sequence[Path | str],
                            campaign_name: str = "sovereign_cycle", max_exercises: int = 2,
                            min_reliability: float = 0.5,
                            report_path: Optional[Path | str] = "SOVEREIGN_REPORT.md",
                            rollback_on_failure: bool = True,
                            auth_key: Optional[str | bytes] = None,
                            max_candidates: Optional[int] = None,
                            active_inquiry: Optional[bool] = None, oracle_fn=None, table_analysis=None,
                            *, use_local_proposer=False) -> dict:
        """Run the complete checked local engineering and memory lifecycle."""
        from xaip.cognition.sovereign import run_sovereign_cycle
        self._validate_workflow_inquiry(active_inquiry, oracle_fn)
        if type(use_local_proposer) is not bool: raise ValueError('use_local_proposer must be Boolean')
        if use_local_proposer:
            return self.doctor(project_dirs,campaign_name,max_exercises=max_exercises,
                min_reliability=min_reliability,report_path=report_path,rollback_on_failure=rollback_on_failure,
                auth_key=auth_key,max_candidates=max_candidates,active_inquiry=active_inquiry,oracle_fn=oracle_fn,
                table_analysis=table_analysis,use_local_proposer=True)
        previous = self.enable_workflow_learning(active_inquiry)
        try:
            result = run_sovereign_cycle(self, project_dirs, campaign_name, max_exercises,
                                        min_reliability, report_path, rollback_on_failure, auth_key, max_candidates,
                                        **({} if table_analysis is None else {'table_analysis': table_analysis}),
                                        **({} if oracle_fn is None else {'oracle_fn': oracle_fn}))
            return dict(result, workflow_evidence=self.workflow_evidence())
        finally:
            self.restore_workflow_learning(previous)

    def doctor(self, project_dirs, campaign_name="sovereign_cycle", *, use_local_proposer=False, **options) -> dict:
        """Diagnose, repair and verify a bounded project campaign."""
        proposer=options.pop('proposer',None)
        proposals=options.pop('candidate_proposals',None)
        if type(use_local_proposer) is not bool: raise ValueError('use_local_proposer must be Boolean')
        if proposer is not None or proposals is not None or use_local_proposer:
            from xaip.cognition.system1_bridge import campaign
            return campaign(self,'doctor',project_dirs,campaign_name,proposer,proposals,
                            use_local_proposer=use_local_proposer,**options)
        return self.run_sovereign_cycle(project_dirs, campaign_name, **options)

    def explain_failure(self, root_dir: Path | str, auth_key: Optional[str | bytes] = None) -> dict:
        """Measure failing contracts and counterfactual repairs without changing files."""
        from xaip.cognition.diagnosis import explain_failure
        return explain_failure(self, root_dir, auth_key)

    def apply_repair_plan(self, root_dir: Path | str, task_name: str = "diagnosed_repair",
                          auth_key: Optional[str | bytes] = None) -> dict:
        """Apply a fresh, verified diagnosis transaction and retain its evidence."""
        from xaip.cognition.diagnosis import apply_repair_plan
        return apply_repair_plan(self, root_dir, task_name, auth_key)

    def search_memory(self, query: str, kind: Optional[str] = None, limit: int = 10) -> dict:
        """Find validated concepts, tools, lessons, skills and workspace playbooks."""
        from xaip.cognition.memory_search import search_memory
        return search_memory(self, query, kind, limit)

    def distill_experience(self, root_dir: Path | str, task_name: str = "default",
                           auth_key: Optional[str | bytes] = None) -> dict:
        """Learn verified repaired patterns from a recorded successful workspace task."""
        from xaip.cognition.experience import distill_experience
        return distill_experience(self, root_dir, task_name, auth_key)

    def export_skill_bundle(self, auth_key: Optional[str | bytes] = None,
                            min_reliability: float = 0.5) -> dict:
        """Export reliable tool and relational records as an authenticated proof bundle."""
        self.k.store.verify_integrity()
        from xaip import __version__
        return self.learner.export_skill_bundle(__version__, auth_key, min_reliability)

    def import_skill_bundle(self, bundle: dict, auth_key: Optional[str | bytes] = None) -> dict:
        """Zero-trust re-verify and atomically import a proof-carrying bundle."""
        if self._ep is not None or self._state in ("stepped", "acted"):
            raise RuntimeError("skill bundle import cannot take over an episode or pending action")
        self.k.store.verify_integrity()
        from xaip import __version__
        result = self.learner.import_skill_bundle(__version__, bundle, auth_key)
        return copy.deepcopy(dict(result, state_hash=self.k.state_hash()))

    def invent_tool(self, tool_name: str, examples: list[dict], param_names: Optional[list[str]] = None,
                    max_candidates: int = 128, candidate_source: Optional[str] = None,
                    intent_hint: Optional[str] = None, *, max_steps: int = 100000,
                    input_domain=None, oracle=None, active_inquiry: Optional[bool] = None,
                    proposer=None, candidate_proposals=None, use_local_proposer=False,
                    composition_enabled=None, ranking=None, timeout_seconds=5.0, promote=True) -> dict:
        """Invent a finite-JSON function and retain its audited tool record."""
        if self._ep is not None or self._state in ("stepped", "acted"):
            raise RuntimeError("tool invention cannot take over an episode or pending action")
        if type(use_local_proposer) is not bool: raise ValueError('use_local_proposer must be Boolean')
        composition = self.k.config.get('composition_enabled', False) if composition_enabled is None else composition_enabled
        if type(composition) is not bool: raise ValueError('composition_enabled must be Boolean')
        if composition:
            from xaip.cognition.projectx_runtime import compose_with_learning
            return compose_with_learning(self, tool_name, examples, param_names,
                max_candidates=64 if max_candidates == 128 else max_candidates,
                max_steps=max_steps, timeout_seconds=timeout_seconds, ranking=ranking, promote=promote)
        if proposer is not None or candidate_proposals is not None or use_local_proposer:
            from xaip.cognition.system1_bridge import invent
            return invent(self,tool_name,examples,param_names,max_candidates,proposer,candidate_proposals,
                max_steps=max_steps,intent_hint=intent_hint,input_domain=input_domain,oracle=oracle,
                active_inquiry=active_inquiry,use_local_proposer=use_local_proposer)
        from xaip.instructions import capture_agent, restore_agent
        from xaip.python_tools import SynthesisError
        system1_features = (self.enable_workflow_learning() if self.k.store.get('working','SYSTEM1|distilled') else None)
        controlled = active_inquiry is not None or any(self.k.config[k] for k in
                     ('controlled_synthesis', 'structural_learning', 'search_priors', 'active_inquiry'))
        snapshot = capture_agent(self) if controlled else None
        try:
            return self.learner.invent_tool(tool_name, examples, param_names, max_candidates, candidate_source,
                                           intent_hint=intent_hint, max_steps=max_steps, input_domain=input_domain,
                                           oracle=oracle, active_inquiry=active_inquiry)
        except SynthesisError:
            raise  # Counterexample lessons are authorized learning on failed searches.
        except BaseException:
            if snapshot is not None:
                restore_agent(self, snapshot)
            raise
        finally:
            if system1_features is not None:
                self.restore_workflow_learning(system1_features)

    def inquire_programs(self, programs, name, examples, input_domain, oracle=None, max_steps=100000):
        from xaip.python_tools import inquire_programs, HardBudget
        return inquire_programs(programs, name, examples, input_domain, oracle, budget=HardBudget(max_steps))

    def execute_tool(self, tool_name, args, *, postconditions=None):
        from xaip.python_tools import resolve_tool, extract_ast_concepts, execute_stored_tool
        from xaip.python_tools import concept_preconditions, check_preconditions
        self.k.store.verify_integrity()
        record = resolve_tool(self, tool_name)
        if record is None or not isinstance(args, list) or len(args) != len(record['content']['params']):
            raise ValueError('unknown tool or invalid argument count')
        content = record['content']
        from xaip.python_tools import validate_postconditions, check_postconditions, tool_postconditions, merge_postconditions
        contracts = (merge_postconditions(len(args), content.get('postconditions', []),
                     [] if content.get('dependencies') else tool_postconditions(content['source'], content['name'])) if postconditions is None
                     else validate_postconditions(postconditions, len(args)))
        patterns = [] if content.get('dependencies') else extract_ast_concepts(content['source'])
        conditions = concept_preconditions(patterns[0]) if len(patterns) == 1 else []
        domain = check_preconditions(conditions, {'p' + str(i): v for i, v in enumerate(args)})
        if domain['status'] != 'in_domain':
            return dict(domain, executed=False)
        value = execute_stored_tool(self, content['name'], args)
        contract = check_postconditions(contracts, {'p' + str(i): v for i, v in enumerate(args)}, value)
        return {'executed': True, 'result': value, **contract,
                'epistemic_status': 'verified_execution', 'verification_scope': 'this_input'}

    def record_tool_outcome(self, tool_name: str, success: bool, evidence: Optional[list[str]] = None) -> dict:
        """Record one observed outcome for an invented tool."""
        return self.learner.record_tool_outcome(self, tool_name, success, evidence)

    def bind_zone_tools(self, zone) -> list[str]:
        """Bind reliable procedural tools and remove stale agent bindings."""
        from xaip.cognition.workspace import bind_zone_tools
        tools = bind_zone_tools(self, zone)
        from xaip.python_tools import known_concepts
        bind = getattr(zone, "bind_concepts", None)
        if callable(bind):
            bind(known_concepts(self))
        if self.k.config['structural_learning'] or self.k.config['active_inquiry']:
            from xaip.python_tools import known_schemas
            from xaip.learning.search_prior import load_prior
            zone._workflow_learning = {
                'schemas': copy.deepcopy(known_schemas(self)) if self.k.config['structural_learning'] else [],
                'prior': copy.deepcopy(load_prior(self).counts) if self.k.config['search_priors'] else None,
                'active_inquiry': self.k.config['active_inquiry'],
                'oracle': getattr(zone, '_workflow_oracle_fn', None)}
        return tools

    def solve_workspace(self, zone, mode: str = "adaptive", step_limit: int = 15,
                        calibrate: bool = True, phase: str = "workspace", calibration_retries: int = 0) -> dict:
        """Calibrate and repair a caller-owned sandbox within one action budget."""
        from xaip.cognition.workspace import solve_workspace
        self._enforce_zone_epoch(zone)
        return solve_workspace(self, zone, mode, step_limit, calibrate, phase, calibration_retries)

    def _validate_task_invocation(self, task_name, mode, step_limit, calibrate,
                                  calibration_retries, seal_on_success, rollback_on_failure):
        if not isinstance(task_name, str) or re.fullmatch(r"[a-zA-Z0-9_-]+", task_name) is None:
            raise ValueError("task_name must contain only ASCII letters, digits, underscores or hyphens")
        if self._ep is not None or self._state in ("stepped", "acted"):
            raise RuntimeError("task execution cannot take over an episode or pending action")
        for name, option in (("calibrate", calibrate), ("seal_on_success", seal_on_success),
                             ("rollback_on_failure", rollback_on_failure)):
            if type(option) is not bool:
                raise TypeError(f"{name} must be bool")
        if type(step_limit) is not int or type(calibration_retries) is not int:
            raise TypeError("step_limit and calibration_retries must be int")
        if step_limit < 1 or calibration_retries < 0:
            raise ValueError("step_limit must be positive and calibration_retries nonnegative")
        if not isinstance(mode, str) or mode not in MODES:
            raise ValueError("unknown controller mode")

    def auto_repair_directory(self, root_dir: Path | str, task_name: str, goals: Optional[dict] = None,
                              step_limit: int = 20, mode: str = "adaptive", calibrate: bool = True,
                              rollback_on_failure: bool = False,
                              auth_key: Optional[str | bytes] = None,
                              max_candidates: Optional[int] = None,
                              active_inquiry: Optional[bool] = None, oracle_fn=None,
                              proposer=None, candidate_proposals=None, use_local_proposer=False) -> dict:
        """Autonomously perceive and repair a caller-owned standard directory."""
        self._validate_workflow_inquiry(active_inquiry, oracle_fn)
        if type(use_local_proposer) is not bool: raise ValueError('use_local_proposer must be Boolean')
        if proposer is not None or candidate_proposals is not None or use_local_proposer:
            from xaip.cognition.system1_bridge import repair
            return repair(self,root_dir,task_name,goals,proposer,candidate_proposals,
                max_candidates=max_candidates or 24,step_limit=step_limit,mode=mode,calibrate=calibrate,
                rollback_on_failure=rollback_on_failure,auth_key=auth_key,active_inquiry=active_inquiry,
                oracle_fn=oracle_fn,use_local_proposer=use_local_proposer)
        previous_workflow = self.enable_workflow_learning(active_inquiry)
        from xaip.cognition.workspace import auto_repair_directory
        try:
            self._validate_task_invocation(task_name, mode, step_limit, calibrate, 1, True, rollback_on_failure)
            self.k.store.verify_integrity()
            result = auto_repair_directory(self, root_dir, task_name, goals, step_limit, mode,
                                            calibrate, rollback_on_failure, auth_key, max_candidates,
                                            **({} if oracle_fn is None else {'oracle_fn': oracle_fn}))
            return result
        finally:
            self.restore_workflow_learning(previous_workflow)

    def autopilot(self, root_dir: Path | str, project_name: str, goals: Optional[dict] = None,
                  max_exercises: int = 4, step_limit: int = 25,
                  report_path: Optional[str] = 'AUTOPILOT_REPORT.md',
                  auth_key: Optional[str | bytes] = None, rollback_on_failure: bool = True,
                  max_candidates: Optional[int] = None,
                  active_inquiry: Optional[bool] = None, oracle_fn=None, table_analysis=None,
                  proposer=None, candidate_proposals=None, use_local_proposer=False) -> dict:
        """Run the complete local engineering loop with transactional rollback."""
        self._validate_workflow_inquiry(active_inquiry, oracle_fn)
        if type(use_local_proposer) is not bool: raise ValueError('use_local_proposer must be Boolean')
        if proposer is not None or candidate_proposals is not None or use_local_proposer:
            from xaip.cognition.system1_bridge import campaign
            return campaign(self,'autopilot',root_dir,project_name,proposer,candidate_proposals,
                goals=goals,max_exercises=max_exercises,step_limit=step_limit,report_path=report_path,
                auth_key=auth_key,rollback_on_failure=rollback_on_failure,max_candidates=max_candidates,
                active_inquiry=active_inquiry,oracle_fn=oracle_fn,table_analysis=table_analysis,
                use_local_proposer=use_local_proposer)
        previous_workflow = self.enable_workflow_learning(active_inquiry)
        from xaip.cognition.autopilot import run_autopilot
        try:
            result = run_autopilot(self, root_dir, project_name, goals, max_exercises, step_limit,
                                   report_path, auth_key, rollback_on_failure, max_candidates,
                                   **({} if table_analysis is None else {'table_analysis': table_analysis}),
                                   **({} if oracle_fn is None else {'oracle_fn': oracle_fn}))
            return dict(result, workflow_evidence=self.workflow_evidence())
        finally:
            self.restore_workflow_learning(previous_workflow)

    @staticmethod
    def _validate_workflow_inquiry(active_inquiry, oracle_fn=None):
        if active_inquiry is not None and type(active_inquiry) is not bool:
            raise TypeError('active_inquiry must be bool or None')
        if oracle_fn is not None and not callable(oracle_fn):
            raise TypeError('oracle_fn must be callable or None')

    def enable_workflow_learning(self, active_inquiry=None):
        """Enable the bounded learning features used by high-level workflows."""
        self._validate_workflow_inquiry(active_inquiry)
        previous = {key: self.k.config[key] for key in
                    ("structural_learning", "search_priors", "controlled_synthesis", "active_inquiry")}
        for key in ("structural_learning", "search_priors", "controlled_synthesis"):
            self.k.config[key] = True
        if active_inquiry is not None:
            self.k.config['active_inquiry'] = active_inquiry
        return previous

    def restore_workflow_learning(self, previous):
        if not isinstance(previous, dict):
            raise TypeError("workflow learning snapshot must be a mapping")
        for key in ("structural_learning", "search_priors", "controlled_synthesis", "active_inquiry"):
            if key in previous:
                self.k.config[key] = previous[key]
        return {key: self.k.config[key] for key in
                ("structural_learning", "search_priors", "controlled_synthesis", "active_inquiry")}

    def workflow_evidence(self, query: str = "") -> dict:
        """Return grounded workflow evidence, including contradictions and domains."""
        from xaip.cognition.workflow_learning import evidence
        return evidence(self)

    def teach_phrase(self, example_utterance: str, canonical_utterance: str, *, mode: str = 'execute') -> dict:
        """Teach a bounded parameterized surface form for a canonical command."""
        from xaip.language.phrases import teach_phrase
        context = getattr(self, '_projectx_context', None)
        if mode != 'plan' and context and context['read_only']:
            raise PermissionError('a read-only brain cannot learn phrases')
        def operation():
            before = self.k.state_hash()
            result = teach_phrase(self, example_utterance, canonical_utterance, mode=mode)
            if mode != 'plan' and context and self.k.state_hash() != before:
                from xaip.cognition.brain_workspace import persist_projectx
                persist_projectx(self)
            return result
        return self._brain_turn(operation, preview=mode == 'plan')

    def resolve_inquiry(self, expected_value) -> dict:
        """Resolve the persisted bounded synthesis disagreement with one answer."""
        from xaip.cognition.pending_inquiry import resolve
        return resolve(self, expected_value)

    def wake_sleep_cycle(self, work_spec=None) -> dict:
        """Run a bounded transactional workspace pass, then consolidate memory."""
        from xaip.cognition.wake_sleep import wake_sleep_cycle
        return wake_sleep_cycle(self, work_spec)

    def execute_task(self, zone, task_name: str = "default", mode: str = "adaptive",
                     step_limit: int = 20, calibrate: bool = True, calibration_retries: int = 1,
                     seal_on_success: bool = True, auth_key: Optional[str | bytes] = None,
                     rollback_on_failure: bool = False) -> dict:
        """Execute real repairs, optionally restore failure, and audit the outcome."""
        self._validate_task_invocation(task_name, mode, step_limit, calibrate,
                                       calibration_retries, seal_on_success, rollback_on_failure)
        self.k.store.verify_integrity()
        self._enforce_zone_epoch(zone, auth_key)
        self.bind_zone_tools(zone)
        lesson_start = len(zone.repair_lessons()) if callable(getattr(zone, "repair_lessons", None)) else 0
        snap_before = zone.snapshot_zone(auth_key=auth_key)
        result = self.solve_workspace(zone, mode=mode, step_limit=step_limit, calibrate=calibrate,
                                      calibration_retries=calibration_retries, phase=f"task:{task_name}")
        if not result["success"] and rollback_on_failure:
            zone.restore_zone(snap_before, auth_key=auth_key)
            self.observe(zone.reset())
            result["rollbacks"] += 1
        snap_after = zone.snapshot_zone(auth_key=auth_key)
        diff = zone.diff_snapshots(snap_before, snap_after)
        if result["success"] and seal_on_success:
            zone.seal_epoch()
            self.bind_zone_epoch(zone, auth_key=auth_key)
        floor = zone.export_epoch_state(auth_key=auth_key)["min_valid_seq"]
        receipt = {name: result[name] for name in (
            "success", "used_skill", "retrieved", "steps", "calibration_probes", "expansions", "rollbacks")}
        receipt.update(task=task_name.lower(), diff=diff, before_sha256=snap_before["zone_sha256"],
                       after_sha256=snap_after["zone_sha256"], epoch_floor=floor)
        evidence = ["zone_snapshot:" + snap_before["zone_sha256"], "zone_snapshot:" + snap_after["zone_sha256"]]
        if result["retrieved"]:
            evidence.extend(result["retrieved"].split("+"))
        if callable(getattr(zone, "repair_lessons", None)):
            mistake_ids = []
            for lesson in zone.repair_lessons(lesson_start):
                mistake_ids.extend(self.learner.record_mistakes(
                    lesson.get("tool_or_func", lesson.get("function", task_name)), [lesson], evidence))
            if mistake_ids:
                receipt["mistake_ids"] = sorted(set(mistake_ids))
                evidence.extend(mistake_ids)
                receipt["provenance"] = sorted(set(evidence))
        self.active["WORKSPACE"] += 1
        self.k.store.write("WORKSPACE", "working", "TASK|" + task_name.lower(),
                           copy.deepcopy(receipt), "task_executed", sorted(set(evidence)))
        return copy.deepcopy(dict(result, **receipt, state_hash=self.k.state_hash()))

    def execute_workflow(self, stages: list[dict], workflow_name: str = "default",
                         rollback_all_on_failure: bool = True, seal_on_success: bool = True,
                         auth_key: Optional[str | bytes] = None) -> dict:
        """Execute task stages under one filesystem transaction and audit receipt."""
        from xaip.cognition.workspace import execute_workflow
        return execute_workflow(self, stages, workflow_name, rollback_all_on_failure, seal_on_success, auth_key)

    def practice(self, world, steps: int, phase: str = "practice") -> dict:
        """Practice reachable uncompiled routes, otherwise explore physically.

        The caller owns the live world. Every reset preserves its current node;
        every learned transition comes from step/act/world.step/learn. The step
        budget counts physical actions, including exploration after abstention.
        """
        if self._ep is not None:
            raise RuntimeError("cannot practice mid-episode")
        if not isinstance(steps, int) or isinstance(steps, bool):
            raise TypeError("steps must be int")
        if steps < 0:
            raise ValueError("steps must be nonnegative")
        if self._state in ("stepped", "acted"):
            raise RuntimeError("cannot practice with a pending action")
        report = {"steps_used": 0, "episodes_run": 0, "skills_compiled": 0, "rules_tested": 0}
        if steps == 0:
            return dict(report, state_hash=self.k.state_hash())
        if not isinstance(phase, str) or not phase:
            raise ValueError("phase must be a nonempty string")
        before_skills = {r["id"] for r in self.k.store.data["procedural"].values() if self.mem.valid(r)}

        def rule_tests():
            return sum(r["content"]["n"] for k, r in self.k.store.data["semantic"].items() if k.startswith("R|"))

        before_rules = rule_tests()
        previous_phase = self.phase
        self.set_phase(phase)
        try:
            # Read current state publicly. A world lacking observe requires a
            # prior synchronized percept: reset defaults need not preserve it.
            if callable(getattr(world, "observe", None)):
                obs = world.observe()
            elif self._percept is not None and self._percept["kind"] == "nav":
                obs = world.reset(start=self._percept["node"], goal=None)
            else:
                raise RuntimeError("practice needs a current observation")
            self.observe(obs)
            if self._percept["kind"] != "nav":
                raise ValueError("practice requires navigation observations")
            while report["steps_used"] < steps:
                current = self._percept["node"]
                use_inf = self.k.config["use_rules"] and self.k.config["use_inferred_in_planning"]
                candidates = []
                for goal in sorted(self.wm.known_nodes() - {current}):
                    rec = _retrieve_skill(self, f"S|{current}|{goal}", log=False)
                    if _valid_skill_record(self, rec, "route_skill"):
                        traced = _trace_valid_skill(self, self.wm, current, goal,
                                                    rec["content"].get("actions", []), use_inf)
                        if traced is not None and len(traced["path"]) == len(rec["content"].get("actions", [])):
                            continue
                    route = plan(self.wm, current, goal, self.k.config["plan_budget"], use_inf)
                    if route["found"] and len(route["path"]) >= 2:
                        candidates.append((len(route["path"]), goal))
                if candidates:
                    _, goal = min(candidates)
                    self.observe(world.reset(start=current, goal=goal))
                    if self._percept["node"] != current:
                        raise RuntimeError("world reset moved the practice start")
                    self.begin_episode("adaptive")
                    report["episodes_run"] += 1
                if self._ep is not None:
                    limit = min(steps - report["steps_used"], max(1, self.k.config["step_limit"]))
                    done = False
                    for _ in range(limit):
                        self.step()
                        outcome = world.step(self.act())
                        self.learn(outcome)
                        report["steps_used"] += 1
                        done = outcome.done and outcome.node == goal and outcome.reward >= 0
                        if done:
                            break
                    self.end_episode(done)
                else:
                    # No multi-step target or an adaptive abstention. Ordinary
                    # exploration still uses the same public physical protocol.
                    self.observe(world.reset(start=current, goal=None))
                    if self._percept["node"] != current:
                        raise RuntimeError("world reset moved the practice start")
                    if not self._percept["actions"]:
                        break
                    self.step()
                    self.learn(world.step(self.act()))
                    report["steps_used"] += 1
        finally:
            try:
                if self._ep is not None:
                    self.end_episode(False)
            finally:
                self.set_phase(previous_phase)
        report["skills_compiled"] = sum(self.mem.valid(r) and r["id"] not in before_skills
                                        for r in self.k.store.data["procedural"].values())
        report["rules_tested"] = rule_tests() - before_rules
        return dict(report, state_hash=self.k.state_hash())

    # ------------------------------------------------------------------ MECH (same kernel/memory/learning)
    def diagnose_and_repair(self, incident, problem: str, max_probes: int = 4,
                            step_limit: int = 10, mode: Optional[str] = None, resume_prior: bool = False,
                            confidence_threshold: float = 0.90) -> dict:
        if self._ep is not None or self._state in ("stepped", "acted"):
            raise RuntimeError("diagnosis cannot take over an episode or pending action")
        if getattr_static(incident, "zone", None) is not None:
            self._enforce_zone_epoch(incident.zone)
        if not isinstance(problem, str) or not problem.strip() or any(c in problem for c in "|\r\n"):
            raise ValueError("problem must be a nonempty name")
        if type(resume_prior) is not bool:
            raise TypeError("resume_prior must be bool")
        if isinstance(confidence_threshold, bool) or not isinstance(confidence_threshold, (int, float)):
            raise TypeError("confidence_threshold must be a finite float")
        if not 0.0 < confidence_threshold <= 1.0 or not math.isfinite(confidence_threshold):
            raise ValueError("confidence_threshold must be in (0.0, 1.0]")
        confidence_threshold = float(confidence_threshold)
        for name, value in (("max_probes", max_probes), ("step_limit", step_limit)):
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be int")
            if value < 0:
                raise ValueError(f"{name} must be nonnegative")
        mode = "eig" if mode is None else mode
        if mode not in ("eig", "random", "heuristic"):
            raise ValueError("unknown inquiry mode")
        eps = incident.noise
        if (not isinstance(eps, (int, float)) or isinstance(eps, bool)
                or not math.isfinite(eps) or not 0 <= eps <= 0.5):
            raise ValueError("incident noise must be between 0 and 0.5")
        observation = incident.observe()
        percept = perceive(observation)
        labels = percept.get("switches")
        if (percept["kind"] != "mech" or not labels or len(labels) < 2
                or any(not isinstance(s, str) or not s for s in labels) or len(set(labels)) != len(labels)):
            raise ValueError("incident must expose distinct diagnostic switches")
        hyps = IQ.hypotheses(labels, include_singles=getattr(incident, "include_singles", False))
        post = [1 / len(hyps)] * len(hyps)
        resumed_from_prior = False
        if resume_prior:
            rec = self.k.store.get("semantic", f"M|{problem}")
            if isinstance(rec, dict) and isinstance(rec.get("relations"), dict) and self.mem.valid(rec):
                content = rec.get("content")
                prior = content.get("posterior") if isinstance(content, dict) else None
                if (isinstance(prior, list) and len(prior) == len(hyps)
                        and content.get("hypotheses") == [list(h) for h in hyps]
                        and all(not isinstance(p, bool) and isinstance(p, (int, float))
                                and 0 <= p <= 1 and math.isfinite(p) for p in prior)
                        and math.isclose(sum(prior), 1.0, rel_tol=0, abs_tol=1e-9)):
                    total = sum(prior)
                    post = [float(p) / total for p in prior]
                    resumed_from_prior = True
        records, actions = [], []
        previous_phase = self.phase
        rollback_before = incident.rollback_count
        self.set_phase(f"incident:{problem}")
        try:
            self.observe(observation)
            self.active["INQUIRY"] += 1
            if not resumed_from_prior and (resume_prior or max_probes == 0 or max(post) >= confidence_threshold):
                eid = self.k.publish("diagnostic_observation", {"problem": problem, "switches": labels})
                self.learner.mech_prior(problem, post, [list(h) for h in hyps], eid)
            for t in range(max_probes):
                if max(post) >= confidence_threshold:
                    break
                on = IQ.select(mode, post, hyps, labels, eps, t, self.k.rng(f"{self.phase}|inquiry"))
                gain = IQ.eig(post, hyps, on, eps)
                result = self.observe(incident.experiment(on))
                if result["kind"] != "mech" or result["light"] is None or sorted(result["switches"]) != sorted(labels):
                    raise ValueError("invalid diagnostic experiment observation")
                # Normalize every update, avoiding long noisy-run underflow
                # while preserving the legacy mech_solve numerical path.
                post = IQ.posterior_step(post, hyps, on, result["light"], eps)
                eid = self.k.publish("experiment", {"problem": problem, "on": list(on)})
                self.active["LEARNING"] += 1
                self.learner.mech_experiment(problem, list(on), result["light"], post, [list(h) for h in hyps], eid)
                records.append({"on": list(on), "light": result["light"], "eig_pred": gain, "H_post": IQ.entropy(post)})
            answer = IQ.map_answer(post, hyps)
            world = incident.repair_world(answer)
            current = perceive(world.observe())
            if current["kind"] != "nav" or current.get("goal") is None:
                raise ValueError("repair adapter must expose a real navigation goal")
            initial_node, repair_goal = current["node"], current["goal"]
            reset_observation = world.reset(start=initial_node, goal=repair_goal)
            current = perceive(reset_observation)
            if (current["kind"] != "nav" or current["node"] != initial_node
                    or current["goal"] != repair_goal):
                raise ValueError("repair adapter reset changed physical node or goal")
            self.observe(reset_observation)
            success = bool(current["done"] and current["node"] == repair_goal and current["reward"] >= 0)
            repair = {"success": success, "steps": 0, "actions": actions, "decision": "COMPLETE" if success else "ATTEMPT"}
            if not success and not (resume_prior and step_limit == 0):
                decision = self.begin_episode("adaptive")
                repair["decision"] = decision["decision"]
                if self._ep is not None:
                    rolled_back = False
                    for _ in range(step_limit):
                        self.step()
                        action = self.act()
                        outcome = world.step(action)
                        checked = perceive(outcome)
                        if checked["kind"] != "nav" or checked["goal"] != repair_goal:
                            raise ValueError("repair adapter outcome changed kind or goal")
                        self.learn(outcome)
                        actions.append(action)
                        rolled_back |= outcome.reward < 0
                        success = bool(outcome.done and outcome.node == repair_goal and outcome.reward >= 0 and not rolled_back)
                        if outcome.done:
                            break
                    try:
                        repair.update(self.end_episode(success), actions=actions)
                    finally:
                        self._ep = None
            return {"diagnosed_pair": list(answer), "probes_used": len(records), "map_p": max(post),
                    "resumed_prior": resumed_from_prior,
                    "repair": repair, "rollbacks": incident.rollback_count - rollback_before,
                    "experiments": records, "state_hash": self.k.state_hash()}
        finally:
            failure_in_flight = sys.exc_info()[0] is not None
            try:
                if self._ep is not None:
                    try:
                        self.end_episode(False)
                    except BaseException:
                        if not failure_in_flight:
                            raise
            finally:
                self._ep = None
                if self._state in ("stepped", "acted"):
                    self._state = "observed"
                self.set_phase(previous_phase)

    def mech_solve(self, world, problem: str, n_exp: int, mode: Optional[str] = None, chooser=None) -> dict:
        self.active["INQUIRY"] += 1
        p = self.observe(world.observe())
        labels = p["switches"]
        hyps = IQ.hypotheses(labels)
        eps = self.k.config["mech_eps"]
        post = [1.0 / len(hyps)] * len(hyps)
        outcomes, rec = [], []
        mode = mode or self.k.config["inquiry_mode"]
        rng = self.k.rng(f"{self.phase}|inquiry")
        evid = []
        for t in range(n_exp):
            on = tuple(chooser(post, hyps, labels, t)) if chooser else IQ.select(mode, post, hyps, labels, eps, t, rng)
            g = IQ.eig(post, hyps, on, eps)
            o = self.observe(world.experiment(on))
            eid = self.k.publish("experiment", {"problem": problem, "on": list(on)})
            outcomes.append((on, o["light"]))
            post = IQ.posterior(hyps, outcomes, eps)
            self.active["LEARNING"] += 1
            ev = self.learner.mech_experiment(problem, list(on), o["light"], post, [list(h) for h in hyps], eid)
            evid += ev[:1] or [eid]
            rec.append({"on": list(on), "light": o["light"], "eig_pred": g, "H_post": IQ.entropy(post)})
        ans = IQ.map_answer(post, hyps)
        res = world.attempt(ans)
        est = self.sm.predict_success({}, "mech")
        eid = self.k.publish("mech_attempt", {"problem": problem, "answer": list(ans)})
        self.sm.record_outcome({"n_exp": n_exp}, est["p"], est["p"], res.reward > 0, True, evid[-8:] + [eid],
                               domain="mech")
        return {"answer": list(ans), "success": res.reward > 0, "experiments": rec, "posterior": post,
                "hypotheses": [list(h) for h in hyps], "map_p": max(post)}

    # ------------------------------------------------------------------ language
    def say(self, text: str, *, root_dir=None) -> dict:
        if isinstance(text, str):
            from xaip.language.phrases import match as match_phrase
            learned = match_phrase(self, text)
            if learned is not None:
                if learned.get('status') == 'ambiguous_phrase':
                    if any(item.get('canonical', '').lower().startswith('projectx ') for item in learned['matches']):
                        return self.projectx(text, root_dir=root_dir)
                    return learned
                canonical = learned["canonical"]
                if canonical.lower().startswith('projectx '):
                    return self.projectx(text, root_dir=root_dir)
                from xaip.planning.mission_planner import is_mission_text
                if is_mission_text(canonical):
                    return dict(self.pursue_mission(canonical,root_dir=root_dir),phrase_id=learned['id'],canonical=canonical)
                parsed = LANG.parse(canonical)[0]
                if parsed is not None:
                    result = LANG.respond(self, canonical)
                    return dict(result, phrase_id=learned["id"], canonical=canonical)
                from xaip.instructions import compile_clause
                operation = compile_clause(canonical, None, False)
                if operation is not None:
                    result = getattr(self, operation[0])(*operation[1])
                    return dict(result, phrase_id=learned['id'], canonical=canonical)
            from xaip.planning.mission_planner import is_mission_text
            if is_mission_text(text): return self.pursue_mission(text,root_dir=root_dir)
            from xaip.language.native_cortex import eligible_task
            from xaip.instructions import compile_clause
            if eligible_task(text) and LANG.parse(text)[0] is None and compile_clause(text, None, False) is None:
                grounded = self._unbound_knowledge_request(text, root_dir)
                if grounded is not None: return grounded
                if getattr(self, '_projectx_context', None) is not None or root_dir is not None:
                    return self.projectx(text, root_dir=root_dir)
            intent = LANG.parse(text)[0]
            if intent in (None, 'world_fact_query') and text.strip() and len(text) <= 4096:
                grounded = self.query_knowledge(text)
                if grounded['status'] == 'ok':
                    return dict(grounded, intent='knowledge_query')
            if intent == 'world_fact_query':
                return LANG.respond(self, text)
        self.active["LANGUAGE"] += 1
        return LANG.respond(self, text)

    # ------------------------------------------------------------------ observability
    def snapshot(self) -> dict:
        self.active["OBSERVABILITY"] += 1
        sem = self.k.store.data["semantic"]
        rules = {k[2:]: v["content"] for k, v in sem.items() if k.startswith("R|")}
        return {"active_components": dict(self.active), "workspace": self.k.store.get("working", "current"),
                "goal": (self._percept or {}).get("goal"), "rule_beliefs": rules,
                "usable_rules": [r for r in rules if self.wm.usable(r)],
                "n_transition_beliefs": sum(1 for k in sem if k.startswith("T|")),
                "n_inferred": len(self.wm.inferred()), "last_trace": self.last_trace,
                "skills": len(self.k.store.data["procedural"]),
                "self_claims": {k: v["content"] for k, v in self.k.store.data["self_model"].items()},
                "state_changes": self.k.audit.n, "state_hash": self.k.state_hash(), "tick": self.k.meta["tick"]}
