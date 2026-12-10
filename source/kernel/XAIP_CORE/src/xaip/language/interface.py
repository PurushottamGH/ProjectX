"""LANGUAGE: closed-grammar interface over internal state (no LLM). text -> intent -> internal query/goal ->
grounded answer with provenance ids. Owns `claims` only: user assertions are stored as unverified/consistent/
contradicted claims and are never written into semantic memory (WORLD_MODEL never reads `claims`).
DetachedResponder is the control: same grammar, no state access."""
from __future__ import annotations

import re
import math
import copy

OWNER = "LANGUAGE"
N = r"(n\d{5})"
L = r"([a-z]{2})"
# Upgrade 6: expanded constrained grammar. Each intent maps to a set of natural-English surface forms.
# The grammar stays CLOSED (regex only, no open-ended parse), so every matched intent is answered by an
# evidence-locked handler below -- zero hallucination is preserved by construction. Anything outside the
# grammar returns status "unparsed" rather than a guess.
GRAMMAR = [
    ("where", [re.compile(r"^where am i\??$"),
               re.compile(r"^where are you(?: right now| currently)?\??$"),
               re.compile(r"^what is your (?:current )?(?:position|location)\??$"),
               re.compile(r"^tell me your (?:current )?(?:position|location)\??$"),
               re.compile(r"^what node are you (?:at|on)\??$")]),
    ("goal", [re.compile(r"^what is your current goal\??$"),
              re.compile(r"^what is my goal\??$"),
              re.compile(r"^what(?:'s| is) your goal\??$"),
              re.compile(r"^what are you trying to (?:do|reach)\??$"),
              re.compile(r"^what is your objective\??$")]),
    ("visited", [re.compile(rf"^have you visited {N}\??$"),
                 re.compile(rf"^have you (?:ever )?been to {N}\??$"),
                 re.compile(rf"^did you visit {N}\??$"),
                 re.compile(rf"^do you (?:know|have a record of) {N}\??$")]),
    ("predict", [re.compile(rf"^what happens if i do {L} at {N}\??$"),
                 re.compile(rf"^what happens if i take {L} from {N}\??$"),
                 re.compile(rf"^what will happen if i (?:take|do) {L} (?:from|at) {N}\??$"),
                 re.compile(rf"^what does {L} do at {N}\??$"),
                 re.compile(rf"^if i (?:take|do) {L} at {N} where do i (?:go|end up)\??$")]),
    ("goto", [re.compile(rf"^go to {N}$"),
              re.compile(rf"^navigate to {N}$"),
              re.compile(rf"^take me to {N}$"),
              re.compile(rf"^head to {N}$")]),
    ("assert", [re.compile(rf"^{L} at {N} leads to {N}$"),
                re.compile(rf"^{L} (?:from|at) {N} (?:goes to|reaches|ends at) {N}$"),
                re.compile(rf"^does {L} at {N} lead to {N}\??$")]),
    ("rule", [re.compile(r"^does rule (inv|comm|idem|fix) hold\??$"),
              re.compile(r"^does the (inv|comm|idem|fix) (?:rule|law) hold\??$"),
              re.compile(r"^is the (inv|comm|idem|fix) rule (?:true|valid|holding)\??$")]),
    ("selfnav", [re.compile(r"^how (?:good|reliable) are you at navigation\??$"),
                 re.compile(r"^how confident are you (?:at|in) navigat(?:ion|ing)\??$"),
                 re.compile(r"^what is your navigation success (?:rate|estimate)\??$"),
                 re.compile(r"^how well do you navigate\??$")]),
    ("diagnosis", [re.compile(r"^(?:what caused|diagnose|status of) incident ([a-z0-9_-]+)\??$")]),
    ("diagnosis_status", [re.compile(r"^(?:what is wrong with (?:the )?workspace|explain failure|report diagnosis)\??$")]),
    ("applied_diagnosis_status", [re.compile(r"^(?:what did apply diagnosis do|report applied diagnosis|apply diagnosis status)\??$")]),
    ("memory_search", [re.compile(r"^search memory for (.+)$")]),
    ("module_audit_status", [re.compile(r"^report module audit\??$")]),
    ("batch_autopilot_status", [re.compile(r"^report batch autopilot ([a-z0-9_-]+)\??$")]),
    ("sovereign_cycle_status", [re.compile(r"^report sovereign cycle(?: ([a-z0-9_-]+))?\??$"),
                                re.compile(r"^what did sovereign cycle ([a-z0-9_-]+) do\??$")]),
    ("compaction_status", [re.compile(r"^(?:what did memory compaction do|report memory compaction)\??$")]),
    ("relskills", [re.compile(r"^(?:what|how many) relational skills do you (?:have|know)\??$")]),
    ("why_decision", [re.compile(r"^(?:why did you abstain|what was your last decision|explain last decision)\??$")]),
    ("route_skill", [re.compile(r"^(?:what skill reaches|how do i reach|do you have a skill from (n\d{5}) to) (n\d{5})\??$")]),
    ("audit_status", [re.compile(r"^(?:verify audit integrity|what is (?:your|my) state hash|audit status)\??$")]),
    ("relskill_detail", [re.compile(r"^how reliable is relational skill (r_skill\|[a-f0-9]+)\??$")]),
    ("task_status", [re.compile(r"^(?:what is the status of task|report task|task status) ([a-z0-9_-]+)\??$")]),
    ("workflow_status", [re.compile(r"^(?:what is the status of workflow|report workflow|workflow status) ([a-z0-9_-]+)\??$")]),
    ("tools_known", [re.compile(r"^(?:what|how many) (?:python )?tools (?:have you invented|do you (?:have|know))\??$")]),
    ("tool_detail", [re.compile(r"^(?:how reliable is|describe|inspect) tool (?:tool\|)?([a-z][a-z0-9_]*)\??$")]),
    ("proposal_status", [re.compile(r"^(?:status of|report|inspect) proposal ([a-z][a-z0-9_]*)\??$")]),
    ("consolidation_status", [re.compile(r"^(?:status of|report|what did) consolidation(?: do)?\??$")]),
    ("curriculum_status", [re.compile(r"^(?:status of|report|what did) (?:self training|curriculum)(?: do)?\??$")]),
    ("concepts_known", [re.compile(r"^(?:what|how many) (?:code )?concepts (?:have you learned|do you know)\??$")]),
    ("mistakes_learned", [re.compile(r"^(?:what )?mistakes have you learned from\??$")]),
    ("document_status", [re.compile(r"^(?:status of|inspect|report) document ([a-z0-9_-]+)\??$")]),
    ("autopilot_status", [re.compile(r"^(?:status of|report) autopilot ([a-z0-9_-]+)\??$")]),
]

# Flatten to (intent, compiled_regex) pairs preserving declaration order.
_GRAMMAR_FLAT = [(intent, rx) for intent, rxs in GRAMMAR for rx in rxs]
_WORLD_FACT_QUERY = re.compile(
    r"^(?:what|where|who|when)\s+is\s+(?:the\s+)?capital\s+of\s+[a-z][a-z0-9_ -]*\??$")


def parse(text: str):
    from xaip.instructions import normalize_conversational_clause
    t = " ".join(normalize_conversational_clause(text).lower().split())
    for intent, rx in _GRAMMAR_FLAT:
        m = rx.match(t)
        if m:
            return intent, m.groups()
    if _WORLD_FACT_QUERY.match(t):
        return "world_fact_query", ()
    return None, ()


def respond(agent, text: str) -> dict:
    intent, g = parse(text)
    if intent == "world_fact_query":
        return _r(intent, None, [], "Unknown: no grounded evidence in memory.", "unknown")
    k, wm = agent.k, agent.wm
    if intent is None:
        return {"intent": None, "status": "unparsed", "answer": None, "evidence": [], "text": "I cannot parse that."}
    if intent == "memory_search":
        result = agent.search_memory(g[0])
        return _r(intent, result, result["evidence"],
                  f"Memory search found {result['count']} matching records.", "ok")
    if intent == "module_audit_status":
        from xaip.module_audit import valid_audit_receipt
        k.store.verify_integrity()
        receipt = k.store.get("working", "AUDIT|latest")
        if not valid_audit_receipt(receipt):
            return _r(intent, None, [], "I have no valid recorded module audit.", "unknown")
        return _r(intent, copy.deepcopy(receipt), ["working/AUDIT|latest"] + receipt["evidence"],
                  f"The module audit checked {receipt['targets_audited']} targets and recorded "
                  f"{len(receipt['hazards'])} boundary hazards on its probes.", "ok")
    if intent == "compaction_status":
        from xaip.cognition.compaction import compaction_valid_receipt
        k.store.verify_integrity()
        receipt = k.store.get("working", "COMPACTION|latest")
        if not compaction_valid_receipt(agent, receipt):
            return _r(intent, None, [], "I have no valid recorded memory compaction.", "unknown")
        return _r(intent, copy.deepcopy(receipt), ["working/COMPACTION|latest"] + receipt["evidence"],
                  f"Memory compaction invalidated {len(receipt['invalidated_tools'])} tools and "
                  f"{len(receipt['invalidated_rskills'])} relational skills.", "ok")
    if intent == "batch_autopilot_status":
        from xaip.cognition.autopilot import batch_valid_receipt, batch_valid_references
        k.store.verify_integrity()
        name = g[0]
        keys = [key for key in k.store.keys("working", "BATCH_AUTOPILOT|")
                if key[len("BATCH_AUTOPILOT|"):].casefold() == name]
        key = keys[0] if len(keys) == 1 else None
        receipt = None if key is None else k.store.get("working", key)
        try:
            valid = (batch_valid_receipt(receipt) and receipt['campaign'].casefold() == name
                     and batch_valid_references(agent, receipt))
        except (ValueError, TypeError, KeyError, RuntimeError, OverflowError, RecursionError):
            valid = False
        if not valid:
            return _r(intent, None, [], f"I have no valid recorded batch campaign named {name}.", "unknown")
        return _r(intent, copy.deepcopy(receipt), ["working/" + key] + receipt["evidence"],
                  f"Batch campaign {receipt['campaign']} completed {receipt['projects_completed']} projects.", "ok")
    if intent == "sovereign_cycle_status":
        from xaip.cognition.sovereign import valid_sovereign_receipt, valid_sovereign_references
        k.store.verify_integrity()
        name = g[0] or "latest"
        keys = [key for key in k.store.keys("working", "SOVEREIGN_CYCLE|")
                if key[len("SOVEREIGN_CYCLE|"):].casefold() == name]
        key = keys[0] if len(keys) == 1 else None
        receipt = None if key is None else k.store.get("working", key)
        try:
            valid = (valid_sovereign_receipt(receipt)
                     and (name == "latest" or receipt["campaign"].casefold() == name)
                     and valid_sovereign_references(agent, receipt))
        except (ValueError, TypeError, KeyError, RuntimeError, OverflowError, RecursionError):
            valid = False
        if not valid:
            return _r(intent, None, [], f"I have no valid recorded sovereign cycle named {name}.", "unknown")
        return _r(intent, copy.deepcopy(receipt), ["working/" + key] + receipt["evidence"],
                  f"Sovereign cycle {receipt['campaign']} completed {receipt['projects_completed']} projects; "
                  f"its boundary audits recorded {receipt['hazards_before']} hazards before repair and "
                  f"{receipt['hazards_after']} afterward.", "ok")
    if intent == "applied_diagnosis_status":
        from xaip.cognition.diagnosis import (valid_applied_diagnosis_receipt,
                                             valid_applied_diagnosis_references)
        k.store.verify_integrity()
        receipt = k.store.get("working", "APPLIED_DIAGNOSIS|latest")
        try:
            valid = (valid_applied_diagnosis_receipt(receipt)
                     and valid_applied_diagnosis_references(agent, receipt))
        except (ValueError, TypeError, KeyError, RuntimeError, OverflowError, RecursionError):
            valid = False
        if not valid:
            return _r(intent, None, [], "I have no valid recorded diagnosis application.", "unknown")
        return _r(intent, copy.deepcopy(receipt), ["working/APPLIED_DIAGNOSIS|latest"] + receipt["evidence"],
                  f"Applied diagnosis task {receipt['task']} satisfied every workspace predicate.", "ok")
    if intent == "diagnosis_status":
        from xaip.cognition.diagnosis import valid_diagnosis_receipt
        k.store.verify_integrity()
        receipt = k.store.get("working", "DIAGNOSIS|latest")
        try:
            valid = valid_diagnosis_receipt(receipt)
        except (ValueError, TypeError, KeyError, RuntimeError, OverflowError, RecursionError):
            valid = False
        if not valid:
            return _r(intent, None, [], "I have no valid recorded workspace diagnosis.", "unknown")
        answer = copy.deepcopy({key: value for key, value in receipt.items() if key != "evidence"})
        return _r(intent, answer, ["working/DIAGNOSIS|latest"] + list(receipt["evidence"]),
                  f"The recorded workspace diagnosis found {len(receipt['unsatisfied_predicates'])} "
                  f"failing predicates and {len(receipt['python_faults'])} Python function faults.", "ok")
    if intent == "autopilot_status":
        from xaip.cognition.autopilot import valid_autopilot_receipt, valid_autopilot_references
        k.store.verify_integrity()
        name = g[0]
        keys = [key for key in k.store.keys("working", "AUTOPILOT|")
                if key[len("AUTOPILOT|"):].casefold() == name]
        key = keys[0] if len(keys) == 1 else None
        receipt = None if key is None else k.store.get("working", key)
        try:
            valid = (valid_autopilot_receipt(receipt) and receipt["project"].lower() == name
                     and valid_autopilot_references(agent, receipt))
        except (ValueError, TypeError, KeyError, RuntimeError, OverflowError, RecursionError):
            valid = False
        if not valid:
            return _r(intent, None, [], f"I have no valid recorded autopilot project named {name}.", "unknown")
        answer = copy.deepcopy({field: value for field, value in receipt.items() if field != "evidence"})
        return _r(intent, answer, ["working/" + key] + list(receipt["evidence"]),
                  f"Autopilot project {receipt['project']} {'succeeded' if receipt['success'] else 'failed'}; "
                  f"mined {len(receipt['concepts_mined'])} concepts and invented {len(receipt['tools_invented'])} tools.", "ok")
    if intent in ("concepts_known", "mistakes_learned"):
        from xaip.python_tools import known_concepts, valid_mistake_record
        k.store.verify_integrity()
        if intent == "concepts_known":
            records = known_concepts(agent)
            if not records:
                return _r(intent, None, [], "I have no valid learned code concepts recorded.", "unknown")
            ids = [record["id"] for record in records]
            return _r(intent, {"count": len(ids), "concepts": list(ids)}, ids,
                      f"I have {len(ids)} learned code concepts recorded.", "ok")
        records = []
        for key in k.store.keys("semantic", "MISTAKE|"):
            record = k.store.get("semantic", key)
            try:
                valid = valid_mistake_record(record) and record["id"] == key
            except (ValueError, TypeError, OverflowError, RecursionError):
                valid = False
            if valid:
                records.append(record)
        if not records:
            return _r(intent, None, [], "I have no valid mistake lessons recorded.", "unknown")
        lessons = [dict(copy.deepcopy(record["content"]), id=record["id"]) for record in records]
        return _r(intent, {"count": len(records), "mistakes": lessons}, [record["id"] for record in records],
                  f"I have {len(records)} recorded lessons from mistakes.", "ok")
    if intent == "document_status":
        from xaip.language.writer import valid_document_receipt, document_evidence_valid
        k.store.verify_integrity()
        name = g[0]
        receipt = k.store.get("working", "DOC|" + name)
        try:
            valid = valid_document_receipt(receipt, name) and document_evidence_valid(agent, receipt)
        except (ValueError, TypeError, OverflowError, RecursionError):
            valid = False
        if not valid:
            return _r(intent, None, [], f"I have no valid recorded document named {name}.", "unknown")
        return _r(intent, copy.deepcopy(receipt), ["working/DOC|" + name] + list(receipt["evidence"]),
                  f"Document {receipt['title']} is recorded as {receipt['doc_type']} with SHA-256 "
                  f"{receipt['sha256']}.", "ok")
    if intent in ("tools_known", "tool_detail"):
        from xaip.python_tools import known_tools, resolve_tool
        k.store.verify_integrity()
        if intent == "tools_known":
            records = known_tools(agent)
            if not records:
                return _r(intent, None, [], "I have no valid invented Python tools recorded.", "unknown")
            ids = [record["id"] for record in records]
            return _r(intent, {"count": len(ids), "tools": ids}, ids[:8],
                      f"I have {len(ids)} invented Python tools recorded.", "ok")
        record = resolve_tool(agent, g[0])
        if record is None:
            return _r(intent, None, [], f"I have no valid tool {g[0]} recorded.", "unknown")
        content = record["content"]
        answer = {"tool_id": record["id"], "name": content["name"], "params": list(content["params"]),
                  "reliability": round(record["reliability"], 3), "succ": content["succ"], "n": content["n"],
                  "examples_verified": content["examples_verified"]}
        return _r(intent, answer, [record["id"]] + record["provenance"][-4:],
                  f"Tool {content['name']} has reliability {answer['reliability']:.3f} from "
                  f"{content['succ']} successful outcomes in {content['n']} observations.", "ok")
    if intent == "proposal_status":
        k.store.verify_integrity()
        name, records = g[0], []
        for record in agent.mem.replay("claims"):
            if not isinstance(record, dict) or record.get("type") not in ("tool_proposal", "action_proposal"):
                continue
            content = record.get("content")
            if not isinstance(content, dict) or content.get("proposal") != name:
                continue
            if not _valid_proposal_claim(record, name):
                return _r(intent, None, [], f"I have no valid recorded proposal named {name}.", "unknown")
            records.append(record)
        if not records:
            return _r(intent, None, [], f"I have no recorded proposal named {name}.", "unknown")
        verified_records = [record for record in records if record["content"]["status"] == "verified"]
        rejected = [record for record in records if record["content"]["status"] == "rejected"]
        verified = verified_records[-1] if verified_records else None
        promoted = verified["content"].get("promoted_id") if verified is not None else None
        if promoted is not None and not _valid_promoted_record(agent, promoted, verified["id"], name):
            return _r(intent, None, [], f"I have no valid promoted record for proposal {name}.", "unknown")
        answer = {"proposal": name, "verified": verified["id"] if verified is not None else None,
                  "rejected_count": len(rejected), "promoted_id": promoted}
        evidence = ([verified["id"]] if verified is not None else []) + [
            record["id"] for record in records if record is not verified]
        if promoted is not None:
            evidence.append(promoted)
        return _r(intent, answer, evidence,
                  f"Proposal {name} has {len(rejected)} rejected candidates and "
                  + (f"verified claim {verified['id']}." if verified is not None else "no verified candidate."), "ok")
    if intent == "curriculum_status":
        from xaip.curriculum import valid_curriculum_receipt, valid_curriculum_references
        k.store.verify_integrity()
        receipt = k.store.get("working", "CURRICULUM|latest")
        try:
            valid = valid_curriculum_receipt(receipt) and valid_curriculum_references(agent, receipt)
        except (ValueError, TypeError, RuntimeError, OverflowError, RecursionError):
            valid = False
        if not valid:
            return _r(intent, None, [], "I have no valid self training summary recorded.", "unknown")
        answer = copy.deepcopy({field: receipt[field] for field in (
            "exercises_attempted", "exercises_solved", "tools_invented", "concepts_composed", "tick")})
        return _r(intent, answer, ["working/CURRICULUM|latest"] + list(receipt["evidence"]),
                  f"Self training solved {answer['exercises_solved']} of {answer['exercises_attempted']} "
                  f"exercises and invented {len(answer['tools_invented'])} tools.", "ok")
    if intent == "consolidation_status":
        k.store.verify_integrity()
        receipt = k.store.get("working", "CONSOLIDATION|latest")
        if not _valid_consolidation_receipt(receipt) or not _valid_consolidation_references(agent, receipt):
            return _r(intent, None, [], "I have no valid consolidation summary recorded.", "unknown")
        answer = copy.deepcopy({field: receipt[field] for field in (
            "invalidated_skills", "compiled_macro_schemas", "active_tools", "active_rskills")})
        evidence = ["working/CONSOLIDATION|latest"] + list(dict.fromkeys(
            answer["invalidated_skills"] + answer["compiled_macro_schemas"]
            + answer["active_tools"] + answer["active_rskills"]))
        return _r(intent, answer, evidence,
                  f"Consolidation invalidated {len(answer['invalidated_skills'])} skills and compiled "
                  f"{len(answer['compiled_macro_schemas'])} macro-schemas.", "ok")
    if intent == "workflow_status":
        k.store.verify_integrity()
        name = g[0]
        receipt = k.store.get("working", "WORKFLOW|" + name)
        if not _valid_workflow_receipt(receipt, name) or not _valid_workflow_references(agent, receipt):
            return _r(intent, None, [], f"I have no valid recorded status for workflow {name}.", "unknown")
        answer = copy.deepcopy({field: receipt[field] for field in (
            "workflow", "success", "stages_completed", "stages_total", "halted_at", "rolled_back")})
        outcome = "succeeded" if answer["success"] else "failed"
        halted = f"; halted at {answer['halted_at']}" if answer["halted_at"] is not None else ""
        rollback = "applied" if answer["rolled_back"] else "not applied"
        mistakes = sorted({key for stage in receipt["stages"] for key in stage.get("mistake_ids", [])})
        return _r(intent, answer, ["working/WORKFLOW|" + name] + mistakes,
                  f"Workflow {name} {outcome} after {answer['stages_completed']} of "
                  f"{answer['stages_total']} stages{halted}; rollback {rollback}.", "ok")
    if intent == "task_status":
        k.store.verify_integrity()
        name = g[0]
        receipt = k.store.get("working", "TASK|" + name)
        if not _valid_task_receipt(receipt, name) or not _valid_task_references(agent, receipt):
            return _r(intent, None, [], f"I have no valid recorded status for task {name}.", "unknown")
        answer = copy.deepcopy({field: receipt[field] for field in (
            "task", "success", "used_skill", "retrieved", "steps", "expansions")})
        answer["modified"] = list(receipt["diff"]["modified"])
        if "mistake_ids" in receipt:
            answer["mistake_ids"] = list(receipt["mistake_ids"])
        outcome = "succeeded" if answer["success"] else "failed"
        files = ", ".join(answer["modified"]) or "none"
        skill = f"; used skill {answer['retrieved']}" if answer["used_skill"] else ""
        return _r(intent, answer, ["working/TASK|" + name] + receipt.get("mistake_ids", []),
                  f"Task {name} {outcome} in {answer['steps']} repair steps with "
                  f"{answer['expansions']} planning expansions{skill}; modified files: {files}.", "ok")
    cur = k.store.get("working", "current") or {}
    if intent == "audit_status":
        k.store.verify_integrity()
        k._audit_status_requested = True
        evidence = ["working/current"] if "current" in k.store.data["working"] else []
        if not evidence:
            candidates = []
            for namespace, records in k.store.data.items():
                for key, rec in records.items():
                    if (namespace in ("working", "kernel")
                            or isinstance(rec, dict) and _valid_record(rec, rec.get("type"))
                            and rec["id"] == key and type(rec.get("timestamp")) is int
                            and rec["timestamp"] >= 0 and type(rec.get("version")) is int
                            and rec["version"] >= 1):
                        candidates.append((k.store._write_order.get((namespace, key), 0), namespace, key))
            if candidates:
                evidence = [max(candidates)[-1]]
        answer = {"state_hash": k.state_hash(), "tick": k.meta["tick"],
                  "audit_records": k.audit.n, "integrity_ok": True}
        return _r(intent, answer, evidence,
                  f"My stored state passes integrity verification. State hash: {answer['state_hash']}; "
                  f"tick {answer['tick']}; audited records {answer['audit_records']}.", "ok")
    if intent == "relskill_detail":
        key = "R_SKILL|" + g[0].split("|", 1)[1]
        rec = k.store.get("procedural", key)
        if (not _valid_schema(rec) or rec["id"] != key
                or isinstance(rec.get("reliability"), bool)
                or not isinstance(rec.get("reliability"), (int, float))
                or not 0 <= rec["reliability"] <= 1):
            return _r(intent, None, [], f"I have no valid recorded relational skill {key}.", "unknown")
        c = rec["content"]
        answer = {"schema": rec["id"], "reliability": round(rec["reliability"], 3),
                  "succ": c["succ"], "n": c["n"], "steps": len(c["delta_chain"])}
        return _r(intent, answer, [rec["id"]] + rec["provenance"][-4:],
                  f"Relational skill {rec['id']} has reliability {answer['reliability']:.3f}, "
                  f"with {c['succ']} successes in {c['n']} episodes and {answer['steps']} steps.", "ok")
    if intent == "why_decision":
        history = [r for r in agent.mem.replay("self_history")
                   if isinstance(r, dict) and isinstance(r.get("relations"), dict)
                   and isinstance(r.get("content"), dict) and agent.mem.valid(r)]
        latest = history[-1] if history else None
        context = next((entry for entry in reversed(k.lifecycle) if entry.get("type") == "DECISION_CONTEXT"), None)
        if (context is not None and type(context.get("history_count")) is int
                and context["history_count"] >= k.meta["counters"].get("H", 0)
                and isinstance(context.get("answer"), dict) and isinstance(context.get("evidence"), list)
                and all(e == "working/current" and bool(cur.get("decision"))
                        or e in {r["id"] for r in history} for e in context["evidence"])):
            detail = context["answer"]
            answer = {key: detail.get(key) for key in ("decision", "reason", "expansions")}
            return _r(intent, answer, context["evidence"],
                      f"My last decision was {answer['decision']}: {answer['reason']}; "
                      f"recorded planning expansions: {answer['expansions']}.", "ok")
        decision = cur.get("decision")
        if isinstance(decision, dict) and not any(v is not None for v in decision.values()):
            decision = None
        if not decision and latest is None:
            return _r(intent, None, [], "I have no recorded decision yet.", "unknown")
        evidence = [latest["id"]] if latest is not None else []
        content = latest["content"] if latest is not None else {}
        # Only step() advances the kernel clock, so its persisted tick also
        # dates working/current in legacy checkpoints without decision context.
        action_tick = (agent._decision or {}).get("tick", k.meta["tick"])
        current_is_latest = (decision and (latest is None or not content.get("abstained")
                                          or latest.get("timestamp", 0) < action_tick))
        if content.get("abstained") and not current_is_latest:
            answer = {"decision": "ABSTAIN", "reason": content.get("reason"),
                      "expansions": content.get("expansions")}
        elif current_is_latest:
            detail = decision if isinstance(decision, dict) else {"decision": decision}
            answer = {"decision": detail.get("decision") or detail.get("policy") or detail.get("action"),
                      "reason": detail.get("reason"), "expansions": detail.get("expansions")}
            evidence += ["working/current"] + list(cur.get("retrieved", []))[-4:]
        else:
            answer = {"decision": content.get("decision") or ("ATTEMPT" if content.get("attempted") else "ABSTAIN"),
                      "reason": content.get("reason"), "expansions": content.get("expansions")}
        reason_text = answer["reason"] if answer["reason"] is not None else "exact reason was not recorded"
        expansion_text = (f"recorded planning expansions: {answer['expansions']}"
                          if answer["expansions"] is not None else "planning expansions were not recorded")
        return _r(intent, answer, evidence,
                  f"My last decision was {answer['decision']}: {reason_text}; {expansion_text}.", "ok")
    if intent == "route_skill":
        start, goal = g[0] or cur.get("node"), g[1]
        from xaip.action.controller import _retrieve_skill, _compose_skills, _translate_relational
        rec = _retrieve_skill(agent, f"S|{start}|{goal}", log=False) if start else None
        use_inf = k.config["use_rules"] and k.config["use_inferred_in_planning"]
        if (_valid_record(rec, "route_skill") and agent.mem.valid(rec)
                and not isinstance(rec.get("reliability"), bool)
                and isinstance(rec.get("reliability"), (int, float)) and 0.5 <= rec["reliability"] <= 1
                and isinstance(rec["content"].get("actions"), list) and rec["content"]["actions"]
                and all(isinstance(a, str) and a for a in rec["content"]["actions"])
                and _direct_route_valid(agent, start, goal, rec["content"]["actions"], use_inf)):
            answer = {"skill_id": rec["id"], "actions": list(rec["content"]["actions"]),
                      "reliability": round(rec["reliability"], 3)}
            return _r(intent, answer, [rec["id"]] + rec["provenance"][-4:],
                      f"Skill {rec['id']} reaches {goal} from {start} with actions "
                      f"{', '.join(answer['actions'])} (reliability {answer['reliability']:.3f}).", "ok")
        route = _compose_skills(agent, wm, start, goal, use_inf, log=False) if start else None
        if route is None and start and k.config["relational_skills"]:
            route = _translate_relational(agent, start, goal, use_inf)
        if route is not None:
            kind = "relational" if route.get("relational") else "composed"
            ids = route["retrieved"].split("+")
            reliability = math.prod(k.store.get("procedural", key)["reliability"] for key in ids)
            answer = {"skill_id": route["retrieved"], "actions": [a for _, a in route["path"]],
                      "kind": kind, "reliability": round(reliability, 3)}
            evidence = sorted(set(ids + route.get("skill_evidence", [])))
            return _r(intent, answer, evidence,
                      f"{kind.capitalize()} skill {route['retrieved']} reaches {goal} from {start} with actions "
                      f"{', '.join(answer['actions'])} (reliability {answer['reliability']:.3f}).", "ok")
        return _r(intent, None, [], f"I have no valid recorded skill from {start} to {goal}.", "unknown")
    if intent == "where":
        node = cur.get("node")
        return _r(intent, node, [], f"I am at {node}." if node else "I have no current position.",
                  "ok" if node else "unknown")
    if intent == "goal":
        goal = cur.get("goal")
        return _r(intent, goal, [], f"My goal is {goal}." if goal else "I have no goal.", "ok")
    if intent == "visited":
        node = g[0]
        ev = [r for r in k.store.keys("semantic", f"T|{node}|")]
        if not ev:
            ev = [key for key, rec in k.store.data["semantic"].items()
                  if key.startswith("T|") and node in rec["content"]["next"]][:8]
        ans = bool(ev)
        return _r(intent, ans, ev[:8], f"Yes, I have observed {node}." if ans else f"I have no record of {node}.", "ok")
    if intent == "predict":
        a, node = g
        pr = wm.predict(node, a)
        if pr["next"] is None:
            return _r(intent, None, [], f"I do not know what {a} does at {node}.", "unknown")
        return _r(intent, {"next": pr["next"], "p": round(pr["p"], 3), "source": pr["source"]}, pr["evidence"],
                  f"{a} at {node} leads to {pr['next']} (p={pr['p']:.2f}, {pr['source']}).", "ok")
    if intent == "goto":
        goal = g[0]
        return {"intent": intent, "status": "goal", "answer": goal, "evidence": [], "goal": goal,
                "text": f"Setting goal {goal}."}
    if intent == "assert":
        a, node, tgt = g
        rec = k.store.get("semantic", f"T|{node}|{a}")
        if rec is None:
            status, ev = "unverified", []
        else:
            from xaip.world_model.model import argmax_next
            status = "consistent" if argmax_next(rec["content"], node, k.config["slip_resilient_model"]) == tgt else "contradicted"
            ev = [rec["id"]]
        qid = agent.mem.store(OWNER, "claims", "user_claim", {"s": node, "a": a, "t": tgt, "status": status},
                              source="user", provenance=ev or ["utterance"], reason=f"user_claim:{status}")
        msg = {"unverified": "I have no evidence about that; stored as an unverified claim.",
               "consistent": "That matches my observations.",
               "contradicted": "That conflicts with my observations; I keep my observed belief."}[status]
        return _r(intent, status, ev + [qid], msg, status)
    if intent == "rule":
        r = g[0].upper()
        rec = k.store.get("semantic", f"R|{r}")
        if rec is None:
            return _r(intent, None, [], f"I have no evidence about rule {r}.", "unknown")
        c = rec["content"]
        mean = (1 + c["conf"]) / (2 + c["conf"] + c["disc"])
        return _r(intent, {"mean": round(mean, 3), "n": c["n"], "usable": wm.usable(r)}, [rec["id"]] + rec["provenance"][-4:],
                  f"Rule {r}: belief {mean:.2f} from {c['n']} tests.", "ok")
    if intent == "selfnav":
        e = agent.sm.control_estimate("nav")
        if e["n"] == 0:
            return _r(intent, None, [], "I have no navigation outcomes yet.", "unknown")
        return _r(intent, {"p": round(e["p"], 3), "n": e["n"]}, e["evidence"],
                  f"My navigation success estimate is {e['p']:.2f} over {e['n']} episodes.", "ok")
    if intent == "diagnosis":
        key = "M|" + g[0]
        if k.store.get("semantic", key) is None:
            key = next((candidate for candidate in k.store.keys("semantic", "M|")
                        if candidate.casefold() == key.casefold()), key)
        rec = k.store.get("semantic", key)
        c = _diagnostic_content(rec)
        if c is None:
            return _r(intent, None, [], f"I have no valid diagnosis for incident {g[0]}.", "unknown")
        index = max(range(len(c["posterior"])), key=lambda i: (c["posterior"][i], -i))
        hypothesis, probability = c["hypotheses"][index], c["posterior"][index]
        answer = {"problem": key[2:], "hypothesis": list(hypothesis), "p": round(probability, 3), "n": c["n"]}
        return _r(intent, answer, [rec["id"]] + rec["provenance"][-4:],
                  f"Incident {key[2:]}: my posterior estimate is {', '.join(hypothesis)} "
                  f"with probability {probability:.2f}; stored probe count is {c['n']}.", "ok")
    if intent == "relskills":
        records = _relational_records(agent)
        if not records:
            return _r(intent, None, [], "I have no valid relational skills recorded.", "unknown")
        ids = [rec["id"] for rec in records]
        return _r(intent, {"count": len(records), "schemas": ids}, ids[:8],
                  f"I have {len(records)} valid relational skill schemas recorded.", "ok")
    raise AssertionError(intent)


def _valid_record(rec, kind):
    return (isinstance(rec, dict) and rec.get("type") == kind and isinstance(rec.get("id"), str)
            and isinstance(rec.get("relations"), dict)
            and not {"invalidated", "superseded_by"} & rec["relations"].keys()
            and isinstance(rec.get("content"), dict) and isinstance(rec.get("provenance"), list)
            and bool(rec["provenance"]) and all(isinstance(e, str) and e for e in rec["provenance"]))


_MAX_EVIDENCE_COUNTER = (1 << 63) - 1


def _valid_envelope(rec, kind):
    if not _valid_record(rec, kind) or not isinstance(rec.get("source"), str) or not rec["source"]:
        return False
    for field, minimum in (("version", 1), ("timestamp", 0), ("n_evidence", 1)):
        value = rec.get(field)
        if type(value) is not int or not minimum <= value <= _MAX_EVIDENCE_COUNTER:
            return False
    if rec["n_evidence"] < len(rec["provenance"]):
        return False
    for field in ("confidence", "reliability"):
        value = rec.get(field)
        if type(value) not in (int, float) or not 0 <= value <= 1 or not math.isfinite(value):
            return False
    return True


def _valid_proposal_claim(rec, name):
    kind = rec.get("type") if isinstance(rec, dict) else None
    if kind not in ("tool_proposal", "action_proposal") or not _valid_envelope(rec, kind):
        return False
    content = rec["content"]
    required = {"proposal", "label", "status"}
    required.add("source_sha256" if kind == "tool_proposal" else "actions")
    if (not required <= set(content) or set(content) - required - {"failure_reason", "promoted_id"}
            or content["proposal"] != name or not isinstance(content["label"], (str, type(None)))
            or content["status"] not in ("unverified", "rejected", "verified")):
        return False
    if kind == "tool_proposal" and (not isinstance(content["source_sha256"], str)
                                    or re.fullmatch(r"[a-f0-9]{64}", content["source_sha256"]) is None):
        return False
    if kind == "action_proposal" and (not isinstance(content["actions"], list) or not content["actions"]
                                      or any(not isinstance(action, str) or not action
                                             for action in content["actions"])):
        return False
    if content["status"] == "rejected":
        return isinstance(content.get("failure_reason"), str) and bool(content["failure_reason"])
    if "failure_reason" in content:
        return False
    return "promoted_id" not in content or isinstance(content["promoted_id"], (str, type(None)))


def _valid_tool_proof(rec):
    from xaip.python_tools import valid_tool_record, verify_python_tool
    if not isinstance(rec.get("content"), dict) or not valid_tool_record(rec, rec["content"].get("name")):
        return False
    content = rec["content"]
    try:
        verified = verify_python_tool(content["name"], content["source"], content["examples"], content["params"])
    except (ValueError, TypeError, RuntimeError, RecursionError):
        return False
    return verified["source"] == content["source"]


def _valid_promoted_record(agent, key, claim_id, proposal_name):
    if not isinstance(key, str) or not key:
        return False
    rec = agent.k.store.get("procedural", key)
    if (not isinstance(rec, dict) or rec.get("id") != key or not agent.mem.valid(rec)
            or not isinstance(rec.get("content"), dict)
            or not isinstance(rec.get("provenance"), list) or not rec["provenance"]
            or any(not isinstance(item, str) or not item for item in rec["provenance"])
            or claim_id not in rec["provenance"]):
        return False
    if rec.get("type") == "python_tool":
        return rec["content"].get("name") == proposal_name and _valid_tool_proof(rec)
    if rec.get("type") == "relational_skill":
        return (_valid_schema(rec) and type(rec.get("reliability")) in (int, float)
                and 0.5 <= rec["reliability"] <= 1 and math.isfinite(rec["reliability"]))
    if rec.get("type") == "route_skill":
        actions = rec.get("content", {}).get("actions")
        return (_valid_envelope(rec, "route_skill") and isinstance(actions, list) and bool(actions)
                and all(isinstance(action, str) and action for action in actions))
    return False


def _valid_consolidation_references(agent, receipt):
    for key in receipt["invalidated_skills"]:
        rec = agent.k.store.get("procedural", key)
        if (not isinstance(rec, dict) or rec.get("id") != key or rec.get("type") != "route_skill"
                or not isinstance(rec.get("relations"), dict) or "invalidated" not in rec["relations"]):
            return False
    for key in receipt["compiled_macro_schemas"] + receipt["active_rskills"]:
        rec = agent.k.store.get("procedural", key)
        if not isinstance(rec, dict) or rec.get("id") != key or not _valid_schema(rec):
            return False
        if type(rec.get("reliability")) not in (int, float) or not 0.5 <= rec["reliability"] <= 1 \
                or not math.isfinite(rec["reliability"]):
            return False
    for key in receipt["active_tools"]:
        rec = agent.k.store.get("procedural", key)
        if not isinstance(rec, dict) or rec.get("id") != key or rec.get("type") != "python_tool":
            return False
        if not _valid_tool_proof(rec):
            return False
        if type(rec.get("reliability")) not in (int, float) or not 0.5 <= rec["reliability"] <= 1 \
                or not math.isfinite(rec["reliability"]):
            return False
    return True


def _valid_consolidation_receipt(receipt):
    fields = {"invalidated_skills", "compiled_macro_schemas", "active_tools", "active_rskills", "tick"}
    if not isinstance(receipt, dict) or set(receipt) != fields or type(receipt["tick"]) is not int \
            or not 0 <= receipt["tick"] <= _MAX_EVIDENCE_COUNTER:
        return False
    for field in fields - {"tick"}:
        values = receipt[field]
        if (not isinstance(values, list) or any(not isinstance(value, str) or not value for value in values)
                or values != sorted(set(values))):
            return False
    return True


_TASK_RECEIPT_FIELDS = {"task", "success", "used_skill", "retrieved", "steps", "calibration_probes", "expansions",
                        "rollbacks", "diff", "before_sha256", "after_sha256", "epoch_floor"}


def _valid_workflow_receipt(receipt, name):
    """Reject malformed or inconsistent stage evidence before answering."""
    fields = {"workflow", "success", "stages_completed", "stages_total", "halted_at", "rolled_back", "stages", "state_hash"}
    if (not isinstance(receipt, dict) or set(receipt) != fields or receipt["workflow"] != name
            or re.fullmatch(r"[a-z0-9_-]+", name) is None
            or any(type(receipt[field]) is not bool for field in ("success", "rolled_back"))
            or any(type(receipt[field]) is not int for field in ("stages_completed", "stages_total"))
            or not 0 <= receipt["stages_completed"] <= receipt["stages_total"]
            or receipt["stages_total"] < 1
            or not isinstance(receipt["state_hash"], str)
            or re.fullmatch(r"[a-f0-9]{64}", receipt["state_hash"]) is None):
        return False
    stages, names = receipt["stages"], set()
    if not isinstance(stages, list) or not stages or len(stages) > receipt["stages_total"]:
        return False
    for stage in stages:
        if not isinstance(stage, dict) or not _TASK_RECEIPT_FIELDS <= stage.keys():
            return False
        stage_name = stage.get("name")
        if (not isinstance(stage_name, str) or re.fullmatch(r"[a-zA-Z0-9_-]+", stage_name) is None
                or stage_name.lower() in names
                or not isinstance(stage.get("state_hash"), str)
                or re.fullmatch(r"[a-f0-9]{64}", stage["state_hash"]) is None
                or not _valid_task_receipt({field: stage[field] for field in stage
                                           if field in _TASK_RECEIPT_FIELDS | {"mistake_ids", "provenance"}},
                                           name + "_" + stage_name.lower())):
            return False
        names.add(stage_name.lower())
    completed = sum(stage["success"] for stage in stages)
    if receipt["stages_completed"] != completed:
        return False
    if receipt["success"]:
        return (completed == receipt["stages_total"] == len(stages)
                and receipt["halted_at"] is None and not receipt["rolled_back"])
    return (len(stages) == completed + 1 and not stages[-1]["success"]
            and all(stage["success"] for stage in stages[:-1]) and receipt["halted_at"] == stages[-1]["name"])


def _valid_task_receipt(receipt, name):
    """Validate raw WORKSPACE task evidence before exposing any summary."""
    fields = _TASK_RECEIPT_FIELDS
    if (not isinstance(receipt, dict) or set(receipt) not in (fields, fields | {"mistake_ids", "provenance"})
            or receipt["task"] != name):
        return False
    if any(type(receipt[field]) is not bool for field in ("success", "used_skill")):
        return False
    if any(type(receipt[field]) is not int or receipt[field] < 0 for field in (
            "steps", "calibration_probes", "expansions", "rollbacks", "epoch_floor")):
        return False
    retrieved = receipt["retrieved"]
    if retrieved is not None and (not isinstance(retrieved, str) or not retrieved):
        return False
    if receipt["used_skill"] and not retrieved:
        return False
    if any(not isinstance(receipt[field], str) or re.fullmatch(r"[a-f0-9]{64}", receipt[field]) is None
           for field in ("before_sha256", "after_sha256")):
        return False
    if "mistake_ids" in receipt:
        mistakes, provenance = receipt["mistake_ids"], receipt["provenance"]
        if (not isinstance(mistakes, list) or not mistakes
                or any(not isinstance(key, str) or re.fullmatch(r"MISTAKE\|[a-f0-9]{16}", key) is None
                       for key in mistakes)
                or mistakes != sorted(set(mistakes))
                or not isinstance(provenance, list) or not provenance
                or any(not isinstance(key, str) or not key for key in provenance)):
            return False
        expected = {"zone_snapshot:" + receipt["before_sha256"], "zone_snapshot:" + receipt["after_sha256"]}
        expected.update(mistakes)
        if retrieved:
            expected.update(retrieved.split("+"))
        if provenance != sorted(expected):
            return False
    diff = receipt["diff"]
    if not isinstance(diff, dict) or set(diff) != {"added", "removed", "modified", "unchanged", "changed"}:
        return False
    seen = set()
    for field in ("added", "removed", "modified", "unchanged"):
        paths = diff[field]
        if (not isinstance(paths, list) or any(not isinstance(path, str) or not path for path in paths)
                or paths != sorted(set(paths)) or seen & set(paths)):
            return False
        seen.update(paths)
    return type(diff["changed"]) is bool and diff["changed"] == bool(diff["added"] or diff["removed"] or diff["modified"])


def _valid_task_references(agent, receipt):
    """Only expose counterexamples that still resolve to valid live lessons."""
    from xaip.python_tools import valid_mistake_record
    for key in receipt.get("mistake_ids", []):
        record = agent.k.store.get("semantic", key)
        try:
            if not valid_mistake_record(record) or record["id"] != key:
                return False
        except (ValueError, TypeError, OverflowError, RecursionError):
            return False
    return True


def _valid_workflow_references(agent, receipt):
    return all(_valid_task_references(agent, stage) for stage in receipt["stages"])


def _direct_route_valid(agent, start, goal, actions, use_inf):
    """Reject contradicted routes while retaining legacy evidence-only answers.

    Older direct records can predate transition evidence; their established
    introspection answer remains available. Once a route is grounded, require
    its complete trace rather than a loop or a prefix reaching another goal.
    """
    node, seen = start, {start}
    for index, action in enumerate(actions):
        record = agent.k.store.get("semantic", f"T|{node}|{action}")
        if record is not None and not agent.mem.valid(record):
            return False
        target = agent.wm.predict(node, action, use_inf)["next"]
        if target is None:
            return index == 0 and not agent.k.store.keys("semantic", "T|")
        if target in seen or target == goal and index != len(actions) - 1:
            return False
        seen.add(target)
        node = target
    return node == goal


def _diagnostic_content(rec):
    if not _valid_record(rec, "mech_posterior"):
        return None
    c = rec["content"]
    hypotheses, posterior, n = c.get("hypotheses"), c.get("posterior"), c.get("n")
    if (not isinstance(hypotheses, list) or not hypotheses or not isinstance(posterior, list)
            or len(hypotheses) != len(posterior) or type(n) is not int or n < 0
            or any(isinstance(p, bool) or not isinstance(p, (float, int)) or not 0 <= p <= 1
                   or not math.isfinite(p) for p in posterior)
            or not math.isclose(sum(posterior), 1.0, rel_tol=0, abs_tol=1e-9)):
        return None
    seen = set()
    for hypothesis in hypotheses:
        if (not isinstance(hypothesis, list) or len(hypothesis) not in (1, 2)
                or any(not isinstance(label, str) or not label for label in hypothesis)
                or len(set(hypothesis)) != len(hypothesis)):
            return None
        canonical = tuple(sorted(hypothesis))
        if canonical in seen:
            return None
        seen.add(canonical)
    return c


def _valid_schema(rec):
    if not _valid_record(rec, "relational_skill"):
        return False
    c = rec["content"]
    domain, desired, chain = c.get("domain"), c.get("desired"), c.get("delta_chain")
    if (not isinstance(domain, list) or not domain or any(not isinstance(n, str) or not n for n in domain)
            or domain != sorted(set(domain)) or not isinstance(desired, list) or not desired
            or not isinstance(chain, list) or not chain):
        return False
    for count in (c.get("succ"), c.get("n")):
        if type(count) is not int or count < 1:
            return False
    if c["succ"] > c["n"]:
        return False
    if (any(not isinstance(d, list) or len(d) != 2 or d[0] not in domain or type(d[1]) is not bool for d in desired)
            or [d[0] for d in desired] != sorted(set(d[0] for d in desired))):
        return False
    initial, final = {}, {}
    for delta in chain:
        if (not isinstance(delta, list) or not delta
                or any(not isinstance(d, list) or len(d) != 3 or d[0] not in domain
                       or type(d[1]) is not bool or type(d[2]) is not bool or d[1] == d[2] for d in delta)
                or [d[0] for d in delta] != sorted(set(d[0] for d in delta))):
            return False
        for name, old, new in delta:
            if name in final and final[name] != old:
                return False
            initial.setdefault(name, old)
            final[name] = new
    return [[name, final[name]] for name in sorted(final) if final[name] != initial[name]] == desired


def _relational_records(agent):
    records = {}
    for key in agent.k.store.keys("procedural", "R_SKILL|"):
        seen = set()
        while key not in seen:
            seen.add(key)
            rec = agent.k.store.get("procedural", key)
            if not isinstance(rec, dict) or not isinstance(rec.get("relations"), dict):
                break
            successor = rec["relations"].get("superseded_by")
            if successor is None:
                if _valid_schema(rec):
                    records[rec["id"]] = rec
                break
            if not isinstance(successor, str):
                break
            key = successor
    return [records[key] for key in sorted(records)]


def _r(intent, answer, evidence, text, status):
    return {"intent": intent, "status": status, "answer": answer, "evidence": list(evidence), "text": text}


class DetachedResponder:
    """Control: identical grammar, no access to internal state (plausible template answers)."""

    def __init__(self, rng):
        self.rng = rng

    def respond(self, text: str) -> dict:
        intent, g = parse(text)
        if intent is None:
            return _r(None, None, [], "I cannot parse that.", "unparsed")
        if intent == "world_fact_query":
            return _r(intent, None, [], "Unknown: no grounded evidence in memory.", "unknown")
        if intent == "visited":
            return _r(intent, self.rng.random() < 0.5, [], "Maybe.", "ok")
        if intent == "predict":
            return _r(intent, {"next": g[1], "p": 0.5, "source": "guess"}, [], "Probably nothing changes.", "ok")
        if intent == "rule":
            return _r(intent, {"mean": 0.5, "n": 0, "usable": False}, [], "Unsure.", "ok")
        if intent == "assert":
            return _r(intent, "consistent", [], "OK.", "consistent")
        if intent == "diagnosis":
            return _r(intent, None, [], "I have no incident evidence to diagnose that.", "unknown")
        if intent == "diagnosis_status":
            return _r(intent, None, [], "I have no access to recorded workspace diagnosis evidence.", "unknown")
        if intent in ("memory_search", "applied_diagnosis_status", "module_audit_status",
                      "batch_autopilot_status", "compaction_status", "sovereign_cycle_status"):
            return _r(intent, None, [], "I have no access to audited memory or applied diagnosis evidence.", "unknown")
        if intent == "task_status":
            return _r(intent, None, [], "I have no access to recorded task outcomes.", "unknown")
        if intent == "workflow_status":
            return _r(intent, None, [], "I have no access to recorded workflow outcomes.", "unknown")
        if intent == "autopilot_status":
            return _r(intent, None, [], "I have no access to recorded autopilot outcomes.", "unknown")
        if intent == "proposal_status":
            return _r(intent, None, [], "I have no access to proposal claims.", "unknown")
        if intent == "consolidation_status":
            return _r(intent, None, [], "I have no access to consolidation records.", "unknown")
        if intent == "curriculum_status":
            return _r(intent, None, [], "I have no access to self training records.", "unknown")
        if intent in ("concepts_known", "mistakes_learned", "document_status"):
            return _r(intent, None, [], "I have no access to learned concepts, mistake lessons, or documents.", "unknown")
        if intent in ("tools_known", "tool_detail"):
            return _r(intent, None, [], "I have no access to invented tool records.", "unknown")
        if intent == "relskills":
            return _r(intent, None, [], "I have no access to recorded relational skills.", "unknown")
        if intent == "relskill_detail":
            return _r(intent, None, [], "I have no access to relational skill reliability records.", "unknown")
        if intent == "audit_status":
            return _r(intent, None, [], "I have no stored state or audit records to verify.", "unknown")
        if intent == "why_decision":
            return _r(intent, None, [], "I have no access to recorded decisions.", "unknown")
        if intent == "route_skill":
            return _r(intent, None, [], "I have no access to recorded route skills.", "unknown")
        return _r(intent, None, [], "I am not sure.", "unknown")
