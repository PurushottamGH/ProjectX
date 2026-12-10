"""Bounded workspace repair using real observations and verified probe restore.

    Calibration uses the ordinary action lifecycle and public sandbox methods;
    only LEARNING records its effects. Transactions audit WORKSPACE receipts.
"""
import math
import sys
import copy
import re
import hashlib
from inspect import getattr_static

from xaip.action.controller import MODES, _relational_schema, reusable_route
from xaip.environment import Observation
from xaip.perception.perception import perceive
from xaip.world_model.model import predicate_delta, goal_signature
from xaip.kernel.kernel import normalize_auth_key
from xaip.python_tools import known_tools, resolve_tool
from xaip.directory_perception import containment_from_directory


def auto_repair_directory(agent, root_dir, task_name, goals=None, step_limit=20, mode="adaptive",
                          calibrate=True, rollback_on_failure=False, auth_key=None, max_candidates=None,
                          oracle_fn=None):
    """Perceive, bind and execute a raw directory through the audited task path."""
    from xaip.directory_perception import validate_directory_max_candidates
    validate_directory_max_candidates(max_candidates)
    if agent._ep is not None or agent._state in ("stepped", "acted"):
        raise RuntimeError("directory repair cannot take over an episode or pending action")
    zone = containment_from_directory(root_dir, goals=goals, auth_key=auth_key, agent=agent,
                                      max_candidates=max_candidates)
    zone._accept_recovered_repairs = True
    zone._workflow_oracle_fn = oracle_fn
    from xaip.instructions import capture_agent, restore_agent
    state = capture_agent(agent)
    metadata = copy.deepcopy(zone.__dict__)
    initial = zone.snapshot_zone(auth_key=auth_key)
    try:
        result = _repair_directory(agent, zone, task_name, goals, step_limit, mode, calibrate,
                                   rollback_on_failure, auth_key, max_candidates)
        return dict(result, workflow_evidence=agent.workflow_evidence())
    except BaseException:
        zone.__dict__.clear()
        zone.__dict__.update(metadata)
        try:
            zone.restore_zone(initial, auth_key=auth_key)
        finally:
            restore_agent(agent, state)
        raise


def _repair_directory(agent, zone, task_name, goals, step_limit, mode, calibrate,
                      rollback_on_failure, auth_key, max_candidates):
    from xaip.cognition.workflow_learning import observe_workspace
    observe_workspace(agent, zone, task_name)
    agent._enforce_zone_epoch(zone, auth_key)
    agent.bind_zone_epoch(zone, auth_key=auth_key)
    agent.bind_zone_tools(zone)
    before = zone.snapshot_zone(auth_key=auth_key)
    result = agent.execute_task(zone, task_name=task_name, mode=mode, step_limit=step_limit,
                                calibrate=calibrate, rollback_on_failure=rollback_on_failure,
                                auth_key=auth_key)
    pending = getattr(zone, '_pending_inquiry', None)
    if pending is not None:
        from xaip.cognition.pending_inquiry import context_hash
        pending = copy.deepcopy(pending)
        pending['workspace'].update(task_name=task_name, goals=copy.deepcopy(goals),
                                    max_candidates=max_candidates, step_limit=step_limit,
                                    active_inquiry=True, context_sha256=context_hash(zone))
        agent.k.store.write('WORKSPACE', 'working', 'PENDING_INQUIRY', pending,
                            'inquiry_pending', ['synthesis:' + pending['tool_name']])
        return copy.deepcopy(dict(result, success=False, status='ambiguous', pending_inquiry=pending,
                                  state_hash=agent.k.state_hash()))
    if result['success']:
        from xaip.cognition.experience import distill_verified_workspace
        from xaip.instructions import capture_agent, restore_agent
        prior = capture_agent(agent)
        try:
            distilled = distill_verified_workspace(agent, zone, task_name, result, before)
        except Exception:
            restore_agent(agent, prior)
            raise
        if distilled is not None:
            result['distillation'] = distilled
    return copy.deepcopy(dict(result, state_hash=agent.k.state_hash(),
        discovered_predicates=sorted(zone._spec["predicates"]),
        discovered_actions=sorted(zone._spec["actions"])))


def bind_zone_tools(agent, zone):
    """Synchronize validated, reliable memory tools through the public API."""
    agent.k.store.verify_integrity()
    records = [record for record in known_tools(agent) if record["reliability"] >= 0.5]
    tools = {record["content"]["name"]: record["content"]["source"] for record in records}
    sync = getattr(zone, "sync_python_tools", None)
    sync_records = getattr(zone, 'sync_python_tool_records', None)
    if any('dependencies' in record['content'] for record in records):
        if not callable(sync_records):
            raise TypeError('composed tools require dependency-aware synchronization')
        from xaip.python_tools import tool_execution_bundle
        bundles = {record['content']['name']: tool_execution_bundle(agent, record)
                   for record in records if 'dependencies' in record['content']}
        sync_records(tools, bundles, agent)
    elif callable(sync):
        sync(tools)
    elif tools:
        raise TypeError("zone must provide atomic Python tool synchronization")
    from xaip.python_tools import compaction_register_zone
    compaction_register_zone(agent, zone)
    return sorted("TOOL|" + name for name in tools)


def propose_workspace_actions(agent, proposal_name, candidates, zone):
    """Execute exact untrusted action sequences with complete disk rollback."""
    methods = ("snapshot_zone", "restore_zone", "reset", "observe", "step", "seal_epoch",
               "export_epoch_state", "import_epoch_state", "state_predicates")
    if any(not callable(getattr_static(zone, method, None)) for method in methods):
        raise TypeError("zone must provide the ContainmentZone proposal protocol")
    agent._enforce_zone_epoch(zone)
    agent.bind_zone_tools(zone)
    initial = perceive(zone.observe())
    if initial["kind"] != "nav" or initial.get("goal") is None:
        raise ValueError("proposal zone must expose a navigation task goal")
    start, goal = initial["node"], zone.task_goal
    if goal != initial["goal"]:
        raise ValueError("proposal zone must expose its configured task goal")
    snapshot = zone.snapshot_zone()
    if agent.k.config["relational_skills"]:
        agent.register_state_predicates(zone.state_predicates())
    rejected, tested = [], 0
    previous_phase = agent.phase
    committed = False
    agent.set_phase(f"proposal:{proposal_name}")

    def restricted(observation, action):
        current = perceive(observation)
        if current["kind"] != "nav" or current["goal"] != goal:
            raise ValueError("proposal zone changed observation kind or goal")
        return Observation("nav", current["node"], (action,), goal, current["reward"], current["done"])

    def restore_start():
        zone.restore_zone(snapshot)
        actual = zone.snapshot_zone()
        if actual["zone_sha256"] != snapshot["zone_sha256"]:
            raise RuntimeError("proposal rollback digest mismatch")
        observation = zone.reset(start=start, goal=goal)
        agent.observe(observation)
        if perceive(observation)["node"] != start:
            raise RuntimeError("proposal rollback changed the physical start")

    try:
        for candidate in candidates:
            tested += 1
            actions = list(candidate["actions"])
            qid = agent._record_proposal_claim("action_proposal", {
                "proposal": proposal_name, "label": candidate.get("label"),
                "actions": actions, "status": "unverified"})
            restore_start()
            rollbacks = zone.rollback_count
            failure = None
            try:
                if initial["done"]:
                    raise ValueError("workspace is already complete")
                agent.observe(restricted(zone.observe(), actions[0]))
                agent.begin_episode("none")
                outcome = None
                for index, action in enumerate(actions):
                    if index:
                        agent.observe(restricted(zone.observe(), action))
                    agent.step()
                    selected = agent.act()
                    if selected != action:
                        raise RuntimeError("proposal policy did not select the isolated action")
                    outcome = zone.step(selected)
                    result = perceive(outcome)
                    agent.learn(outcome)
                    if result["reward"] < 0 or zone.rollback_count != rollbacks:
                        raise ValueError("proposal triggered a hazard or rollback")
                    if result["done"] and index != len(actions) - 1:
                        raise ValueError("proposal reached the goal before its route ended")
                result = perceive(outcome)
                if not result["done"] or result["node"] != goal or result["reward"] < 0:
                    raise ValueError("proposal did not reach the task goal")
            except Exception as exc:
                failure = exc
            if failure is not None:
                if agent._ep is not None:
                    agent.end_episode(False)
                restore_start()
                agent._update_proposal_claim(qid, "rejected", failure=failure)
                rejected.append(qid)
                continue
            agent._update_proposal_claim(qid, "verified")
            agent._ep["evidence"].append(qid)
            episode = agent._ep
            route_actions = list(episode["actions"])
            route_transitions = copy.deepcopy(episode.get("transitions"))
            route_evidence = [qid] + [item for item in episode["evidence"] if item != qid][-7:]
            agent.end_episode(True)
            promoted = None
            signature = goal_signature(agent.wm.state_predicates(start), agent.wm.state_predicates(goal))
            relational_key = "R_SKILL|" + signature if signature is not None else None
            if relational_key is not None:
                record = agent.k.store.get("procedural", relational_key)
                if record is not None and agent.mem.valid(record) and qid in record["provenance"]:
                    promoted = relational_key
            route_key = f"S|{start}|{goal}"
            if promoted is None:
                record = agent.k.store.get("procedural", route_key)
                if record is not None and agent.mem.valid(record) and qid in record["provenance"]:
                    promoted = route_key
            if promoted is None and agent.learner.enabled:
                # A fresh physical proof must recover invalidated or superseded
                # canonical history instead of sealing without reusable knowledge.
                clean_actions = agent.learner._sanitize_route(start, route_actions, route_transitions)
                if not clean_actions:
                    raise RuntimeError("verified proposal produced no reusable route")
                content = {"actions": clean_actions, "succ": 1, "n": 1, "start": start, "goal": goal}
                record = agent.k.store.get("procedural", route_key)
                if record is None:
                    promoted = agent.mem.store("LEARNING", "procedural", "route_skill", content,
                        source="proposal_airlock", provenance=route_evidence,
                        reason="proposal_route_promoted", key=route_key, reliability=2 / 3)
                else:
                    # Default route lookup is deliberately canonical. Fresh
                    # physical proof recovers that key rather than hiding new
                    # knowledge behind revision-only supersession traversal.
                    relations = {name: value for name, value in record["relations"].items()
                                 if name not in ("invalidated", "superseded_by")}
                    agent.mem.update("LEARNING", "procedural", route_key, content,
                        reason="proposal_route_promoted", evidence=route_evidence,
                        reliability=2 / 3, confidence=1.0, relations=relations)
                    promoted = route_key
            if promoted is not None:
                record = agent.k.store.get("procedural", promoted)
                if record is None or not agent.mem.valid(record) or qid not in record["provenance"]:
                    raise RuntimeError("verified proposal promotion is not usable")
                agent._update_proposal_claim(qid, "verified", promoted=promoted)
            zone.seal_epoch()
            committed = True
            agent.bind_zone_epoch(zone)
            return {"proposal": proposal_name, "accepted": True, "winning_claim_id": qid,
                    "promoted_id": promoted, "candidates_tested": tested,
                    "rejected_claim_ids": rejected, "state_hash": agent.k.state_hash()}
        return {"proposal": proposal_name, "accepted": False, "winning_claim_id": None,
                "promoted_id": None, "candidates_tested": tested,
                "rejected_claim_ids": rejected, "state_hash": agent.k.state_hash()}
    finally:
        try:
            if agent._ep is not None:
                agent.end_episode(False)
            if agent._state in ("stepped", "acted"):
                agent._state = "observed"
            if not committed and sys.exc_info()[0] is not None:
                restore_start()
        finally:
            agent.set_phase(previous_phase)


def _credit_tools(agent, zone, offset, success):
    """Credit each matching stored source once, excluding calibration probes."""
    if offset is None:
        return
    used = {}
    for execution in zone.tool_execution_log(offset):
        name = execution["name"]
        record = resolve_tool(agent, name)
        if record is None:
            continue
        fingerprint = hashlib.sha256(record["content"]["source"].encode("utf-8")).hexdigest()
        if fingerprint == execution["source_sha256"]:
            used[name] = used.get(name, True) and execution["success"]
    for name in sorted(used):
        agent.record_tool_outcome(name, bool(success and used[name]))
    if used:
        bind_zone_tools(agent, zone)


def _workflow_stages(stages):
    """Validate the entire list without snapshots, task execution, or writes."""
    if not isinstance(stages, list):
        raise TypeError("stages must be a nonempty list of stage dictionaries")
    if not stages:
        raise ValueError("stages must be nonempty")
    prepared, names = [], set()
    fields = {"name", "zone", "mode", "step_limit", "calibrate", "calibration_retries"}
    methods = ("snapshot_zone", "restore_zone", "diff_snapshots", "reset", "observe", "step",
               "seal_epoch", "export_epoch_state", "import_epoch_state", "state_predicates")
    for stage in stages:
        if not isinstance(stage, dict) or not {"name", "zone"} <= stage.keys() or stage.keys() - fields:
            raise ValueError("invalid workflow stage fields")
        name, zone = stage["name"], stage["zone"]
        if not isinstance(name, str) or re.fullmatch(r"[a-zA-Z0-9_-]+", name) is None:
            raise ValueError("stage names must contain only ASCII letters, digits, underscores or hyphens")
        if name.lower() in names:
            raise ValueError("workflow stage names must be unique after case normalization")
        names.add(name.lower())
        # Validate the public containment protocol without importing environment
        # classes into cognitive components or reading private world data.
        if (any(not callable(getattr_static(zone, method, None)) for method in methods)
                or getattr_static(zone, "root", None) is None
                or not isinstance(getattr_static(zone, "zone_id", None), str)):
            raise TypeError("stage zone must provide the ContainmentZone transaction protocol")
        options = {"mode": stage.get("mode", "adaptive"), "step_limit": stage.get("step_limit", 20),
                   "calibrate": stage.get("calibrate", True),
                   "calibration_retries": stage.get("calibration_retries", 1)}
        if not isinstance(options["mode"], str) or options["mode"] not in MODES:
            raise ValueError("unknown controller mode")
        if type(options["calibrate"]) is not bool:
            raise TypeError("calibrate must be bool")
        if type(options["step_limit"]) is not int or type(options["calibration_retries"]) is not int:
            raise TypeError("step_limit and calibration_retries must be int")
        if options["step_limit"] < 1 or options["calibration_retries"] < 0:
            raise ValueError("step_limit must be positive and calibration_retries nonnegative")
        prepared.append(dict(options, name=name, zone=zone))
    return prepared


def _restore_workflow(agent, touched, snapshots, auth_key):
    failures = []
    for zone in reversed(touched):
        try:
            zone.restore_zone(snapshots[id(zone)], auth_key=auth_key)
            agent.observe(zone.reset())
        except BaseException as exc:
            failures.append(exc)
    if failures:
        raise RuntimeError("workflow rollback could not restore every touched zone") from failures[0]


def execute_workflow(agent, stages, workflow_name="default", rollback_all_on_failure=True,
                     seal_on_success=True, auth_key=None):
    """Coordinate tasks atomically across all touched, exclusively owned zones."""
    if not isinstance(workflow_name, str) or re.fullmatch(r"[a-zA-Z0-9_-]+", workflow_name) is None:
        raise ValueError("workflow_name must contain only ASCII letters, digits, underscores or hyphens")
    if agent._ep is not None or agent._state in ("stepped", "acted"):
        raise RuntimeError("workflow execution cannot take over an episode or pending action")
    if type(rollback_all_on_failure) is not bool or type(seal_on_success) is not bool:
        raise TypeError("workflow transaction options must be bool")
    normalize_auth_key(auth_key)
    prepared = _workflow_stages(stages)
    agent.k.store.verify_integrity()
    zones, identities = [], set()
    for stage in prepared:
        zone = stage["zone"]
        if id(zone) not in identities:
            identities.add(id(zone))
            zones.append(zone)
    # No stage can run before every remembered floor and key has been checked.
    epoch_peers = {}
    for zone in zones:
        agent._enforce_zone_epoch(zone, auth_key)
        state = zone.export_epoch_state(auth_key=auth_key)
        identity = agent._zone_epoch_key(zone)
        peer = epoch_peers.get(identity)
        if peer is not None:
            # Instances sharing an epoch identity must authenticate each
            # other's envelopes before any stage can write or seal a floor.
            zone.import_epoch_state(peer.export_epoch_state(auth_key=auth_key), auth_key=auth_key)
            peer.import_epoch_state(state, auth_key=auth_key)
        else:
            epoch_peers[identity] = zone
    for zone in zones:
        agent.bind_zone_tools(zone)
    snapshots = {id(zone): zone.snapshot_zone(auth_key=auth_key) for zone in zones}
    touched, touched_ids, reports = [], set(), []
    halted_at = None
    try:
        for stage in prepared:
            zone, name = stage["zone"], stage["name"]
            if id(zone) not in touched_ids:
                touched_ids.add(id(zone))
                touched.append(zone)
            result = agent.execute_task(zone, task_name=f"{workflow_name}_{name}", mode=stage["mode"],
                step_limit=stage["step_limit"], calibrate=stage["calibrate"],
                calibration_retries=stage["calibration_retries"], seal_on_success=False,
                rollback_on_failure=rollback_all_on_failure, auth_key=auth_key)
            if not isinstance(result, dict) or type(result.get("success")) is not bool:
                raise ValueError("invalid workflow task report")
            reports.append(copy.deepcopy(dict(result, name=name)))
            if not result["success"]:
                halted_at = name
                break
    except BaseException:
        if rollback_all_on_failure:
            _restore_workflow(agent, touched, snapshots, auth_key)
        raise
    success = halted_at is None
    rolled_back = not success and rollback_all_on_failure
    if rolled_back:
        _restore_workflow(agent, touched, snapshots, auth_key)
    try:
        if success and seal_on_success:
            agent.k.store.verify_integrity()
            for zone in zones:
                zone.seal_epoch()
                agent.bind_zone_epoch(zone, auth_key=auth_key)
        receipt = {"workflow": workflow_name.lower(), "success": success,
                   "stages_completed": sum(report["success"] for report in reports),
                   "stages_total": len(prepared), "halted_at": halted_at,
                   "rolled_back": rolled_back, "stages": reports, "state_hash": agent.k.state_hash()}
        evidence = ["working/TASK|" + report["task"] for report in reports]
        evidence.extend("zone_snapshot:" + snapshots[id(zone)]["zone_sha256"] for zone in touched)
        agent.active["WORKSPACE"] += 1
        agent.k.store.write("WORKSPACE", "working", "WORKFLOW|" + workflow_name.lower(),
                            receipt, "workflow_executed", sorted(set(evidence)))
        return copy.deepcopy(dict(receipt, state_hash=agent.k.state_hash()))
    except BaseException as exc:
        restored = rolled_back
        rollback_error = None
        if rollback_all_on_failure and not restored:
            try:
                _restore_workflow(agent, touched, snapshots, auth_key)
                restored = True
            except BaseException as failure:
                rollback_error = str(failure)
        # Sealed anti-replay floors are monotonic. A failure after sealing
        # cannot promise rollback; expose the partial commit to the caller.
        error = RuntimeError("workflow finalization failed; " +
                             ("disk changes rolled back" if restored else "partial commit may remain"))
        error.workflow_report = copy.deepcopy({"workflow": workflow_name.lower(), "success": False,
            "finalization_failed": True, "stages_completed": sum(report["success"] for report in reports),
            "stages_total": len(prepared), "halted_at": halted_at, "rolled_back": restored,
            "partial_commit": not restored, "rollback_error": rollback_error, "stages": reports})
        raise error from exc


def solve_workspace(agent, zone, mode="adaptive", step_limit=15, calibrate=True, phase="workspace",
                    calibration_retries=0):
    if agent._ep is not None or agent._state in ("stepped", "acted"):
        raise RuntimeError("workspace repair cannot take over an episode or pending action")
    if type(step_limit) is not int:
        raise TypeError("step_limit must be int")
    if step_limit < 1:
        raise ValueError("step_limit must be positive")
    if type(calibrate) is not bool:
        raise TypeError("calibrate must be bool")
    if type(calibration_retries) is not int:
        raise TypeError("calibration_retries must be int")
    if calibration_retries < 0:
        raise ValueError("calibration_retries must be nonnegative")
    if not isinstance(mode, str) or mode not in MODES:
        raise ValueError("unknown controller mode")
    if not isinstance(phase, str) or not phase:
        raise ValueError("phase must be a nonempty string")

    agent.bind_zone_tools(zone)

    goal = zone.task_goal

    def checked(observation, node=None):
        p = perceive(observation)
        if (p["kind"] != "nav" or p["goal"] != goal or zone.task_goal != goal
                or node is not None and p["node"] != node):
            raise ValueError("workspace observation changed kind, physical node, or task goal")
        if (not p["node"] or not p["actions"] or len(set(p["actions"])) != len(p["actions"])
                or any(not a for a in p["actions"]) or type(p["done"]) is not bool
                or isinstance(p["reward"], bool) or not isinstance(p["reward"], (int, float))
                or not math.isfinite(p["reward"])):
            raise ValueError("invalid workspace observation")
        return p

    # Reset can choose the configured task goal, but cannot move physical files.
    current = perceive(zone.observe())
    if current["kind"] != "nav":
        raise ValueError("workspace requires navigation observations")
    initial_observation = zone.reset()
    initial = checked(initial_observation, current["node"])
    start = initial["node"]
    if agent.k.config["relational_skills"]:
        agent.register_state_predicates(zone.state_predicates())

    report = {"calibration_probes": 0, "steps": 0, "total_actions": 0,
              "decision": "ATTEMPT", "used_skill": False, "retrieved": None,
              "expansions": 0, "success": False, "calibration_reason": "disabled"}
    rollback_before = zone.rollback_count
    previous_phase = agent.phase
    tool_offset = None
    repair_offset = None

    def restore(snapshot, node):
        zone.restore_zone(snapshot)
        actual = zone.snapshot_zone()
        if any(actual.get(key) != snapshot.get(key)
               for key in ("root", "files", "directories", "manifest", "zone_sha256")):
            raise RuntimeError("calibration restore verification failed")
        observation = zone.reset(start=node, goal=goal)
        checked(observation, node)
        agent.observe(observation)

    def ready():
        return reusable_route(agent, start, goal) is not None

    def probe_chain(schema, index, observation, seen):
        """Physically follow matching deltas; each branch restores its parent."""
        if ready() or index == len(schema["chain"]) or report["calibration_probes"] >= step_limit - 1:
            return
        p = checked(observation)
        node, delta = p["node"], schema["chain"][index]
        before = agent.wm.state_predicates(node)
        known_prefix, unknown = [], []
        for action in sorted(p["actions"]):
            record = agent.k.store.get("semantic", f"T|{node}|{action}")
            if not agent.mem.valid(record):
                unknown.append(action)
                continue
            predicted = agent.wm.predict(node, action, False)
            target = predicted["next"]
            if calibration_retries > 0 and target == node:
                unknown.append(action)
                continue
            if (target not in seen and predicate_delta(before, agent.wm.state_predicates(target)) == delta):
                known_prefix.append(action)
        for action in known_prefix + unknown:
            if ready() or report["calibration_probes"] >= step_limit - 1:
                break
            snapshot = zone.snapshot_zone()
            for attempt in range(calibration_retries + 1):
                if ready() or report["calibration_probes"] >= step_limit - 1:
                    break
                retry = False
                try:
                    actual = checked(zone.observe(), node)
                    if action not in actual["actions"]:
                        raise ValueError("calibration action is no longer available")
                    agent.observe(Observation("nav", node, (action,), None))
                    agent.step()
                    selected = agent.act()
                    if selected != action:
                        raise RuntimeError("calibration policy did not select the available action")
                    report["calibration_probes"] += 1
                    outcome = zone.step(selected)
                    result = checked(outcome)
                    # No calibration episode, goal credit, or synthetic transition.
                    agent.learn(Observation("nav", result["node"], tuple(result["actions"]), None,
                                           result["reward"], False))
                    target = result["node"]
                    observed_delta = predicate_delta(before, agent.wm.state_predicates(target))
                    retry = result["reward"] >= 0 and target == node and observed_delta != delta
                    if result["reward"] >= 0 and target not in seen and observed_delta == delta:
                        # The opt-in model retains this first moving outcome
                        # even when stationary retry counts are larger. Follow
                        # its observed delta immediately, without extra probes.
                        probe_chain(schema, index + 1, outcome, seen | {target})
                finally:
                    restore(snapshot, node)
                if not retry:
                    break

    try:
        agent.set_phase(phase)
        agent.observe(initial_observation)
        if start == goal and initial["done"] and initial["reward"] >= 0:
            report.update(decision="COMPLETE", success=True, calibration_reason="complete")
        else:
            schema = None
            if not calibrate:
                report["calibration_reason"] = "disabled"
            elif not agent.k.config["relational_skills"]:
                report["calibration_reason"] = "relational_disabled"
            elif not agent.learner.enabled:
                report["calibration_reason"] = "learning_disabled"
            elif ready():
                report["calibration_reason"] = "route_ready"
            else:
                # The shared selector preserves a complete single schema first,
                # then supplies the full delta chain of two or three schemas.
                schema = _relational_schema(agent, start, goal)
                report["calibration_reason"] = "no_matching_schema" if schema is None else "probing"
            if schema is not None:
                original = zone.snapshot_zone()
                try:
                    probe_chain(schema, 0, initial_observation, {start})
                finally:
                    # Even failed nested/hazard restores must attempt the outer
                    # restoration. An unverified restore never starts repair.
                    restore(original, start)
                report["calibration_reason"] = ("route_ready" if ready() else "budget_exhausted"
                    if report["calibration_probes"] >= step_limit - 1 else "effects_incomplete")
            observation = zone.reset(start=start, goal=goal)
            checked(observation, start)
            agent.observe(observation)
            log = getattr(zone, "tool_execution_log", None)
            if callable(log):
                tool_offset = len(log())
            repair_log = getattr(zone, 'repair_execution_log', None)
            if callable(repair_log):
                repair_offset = len(repair_log())
            decision = agent.begin_episode(mode)
            report.update({key: decision.get(key, report[key])
                           for key in ("decision", "used_skill", "retrieved", "expansions")})
            if agent._ep is not None:
                rolled_back = False
                for _ in range(step_limit - report["calibration_probes"]):
                    agent.step()
                    action = agent.act()
                    report["steps"] += 1
                    outcome = zone.step(action)
                    result = checked(outcome)
                    agent.learn(outcome)
                    rolled_back |= result["reward"] < 0
                    report["success"] = bool(result["done"] and result["node"] == goal
                                             and result["reward"] >= 0 and (not rolled_back
                                             or getattr(zone, '_accept_recovered_repairs', False)))
                    if result["done"] or getattr(zone, '_pending_inquiry', None) is not None:
                        break
                report["retrieved"] = agent._ep.get("skill")
                try:
                    report.update(agent.end_episode(report["success"]))
                finally:
                    agent._ep = None
        report["total_actions"] = report["calibration_probes"] + report["steps"]
    finally:
        failure_in_flight = sys.exc_info()[0] is not None
        try:
            if agent._ep is not None:
                try:
                    agent.end_episode(False)
                except BaseException:
                    if not failure_in_flight:
                        raise
        finally:
            agent._ep = None
            if agent._state in ("stepped", "acted"):
                agent._state = "observed"
            agent.set_phase(previous_phase)
            _credit_tools(agent, zone, tool_offset, report["success"] and not failure_in_flight)
            if repair_offset is not None:
                from xaip.cognition.experience import credit_repair_concepts
                executions = credit_repair_concepts(agent, zone, repair_offset, report['success'] and not failure_in_flight)
                if executions:
                    report['repair_executions'] = executions
    return dict(report, rollbacks=zone.rollback_count - rollback_before, state_hash=agent.k.state_hash())
