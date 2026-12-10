"""Compile verified step evidence into delexicalized rhetorical clauses."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from enum import StrEnum

from xaip_bridge.plan_ir import Op, StepResult
from xaip_bridge.workspace_policy import protected_path


class Relation(StrEnum):
    CONTRAST = "contrast"
    SEQUENCE = "sequence"
    BLOCKED = "blocked"
    CLEAN = "clean"


class Channel(StrEnum):
    VOICE = "voice"
    TEXT = "text"


class Epistemic(StrEnum):
    VERIFIED_EXECUTION = "verified_execution"
    SOURCE_CLAIM = "source_claim"
    CONTESTED = "contested"


@dataclass(frozen=True)
class Slot:
    name: str
    value: str
    node: str
    key: str


@dataclass(frozen=True)
class Clause:
    frame: str
    relation: Relation
    slots: tuple[str, ...] = ()
    epistemic: Epistemic = Epistemic.VERIFIED_EXECUTION


@dataclass(frozen=True)
class ResponsePlan:
    clauses: tuple[Clause, ...]
    slots: tuple[Slot, ...]
    details: tuple[Clause, ...] = ()
    # Accepted facts are independently derived from step evidence on verification.
    _steps: tuple = field(default=(), repr=False, compare=False)


IDENTIFIER = re.compile(r"[A-Za-z0-9_./\\ -]{1,112}")
_PROTECTED_TEXT_TOKEN = re.compile(
    r"(?:^|[\s'\"`(/\\])(?:\.env(?:\.\w+)?|\.brain-key|\.git|\.scratch|__pycache__|id_rsa|id_ed25519|[\w.-]+\.(?:pem|key))(?=$|[\s'\"`),:;!?/\\])",
    re.I,
)
_SECRET_TEXT_PATTERNS = (
    re.compile(r"\bbearer\s+[A-Za-z0-9._\-]{8,}", re.I),
    re.compile(r"\bsk-[A-Za-z0-9_\-]{8,}"),
    re.compile(r"\bghp_[A-Za-z0-9]{10,}"),
    re.compile(r"\bAIza[A-Za-z0-9_\-]{10,}"),
    re.compile(r"\bAKIA[A-Z0-9]{12,}"),
    re.compile(r"\b[0-9a-fA-F]{24,}\b"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"\b[A-Z][A-Z0-9_]{1,}=\S{6,}"),
    re.compile(r"\$\d+"),
    re.compile(r"<[A-Z]+_\d+>"),
)
TYPE_LIST = {
    "repo": "REPO", "branch": "BRANCH", "passed": "INT", "failed": "INT", "skipped": "INT",
    "count": "INT", "duration_s": "NUM", "path": "FILE", "draft": "FILE", "modified": "FILE",
    "reason": "REASON", "action": "ACTION", "cause": "CAUSE",
    "goal": "GOAL", "note": "NOTE", "focus": "FOCUS", "app": "APP", "win": "WIN",
    "evidence": "EVIDENCE", "topic": "TOPIC", "state": "STATE", "age": "AGE",
    "blocker": "BLOCKER", "memory": "MEMORY", "provenance": "PROVENANCE",
}
_AIP_TEXT_KINDS = frozenset({"evidence", "topic", "state", "age", "blocker", "memory", "provenance"})
_AIP_INTENTS = frozenset({
    "PUSHBACK_SOFT", "PUSHBACK_PAUSE", "MEMORY_RECALL", "THREAD_CONTINUITY",
    "SKILL_COMPILED", "SKILL_EXECUTED", "HEARTBEAT_NUDGE", "SLEEP_REPORT",
})
REASONS = (
    "ProjectX is permanently R0-locked and cannot be overridden.",
    "Only the active writable workspace permits file changes.",
    "Protected paths and immutable policy cannot be overridden.",
)
ACTION_LABELS = {
    Op.GIT_STATUS: "checking git status",
    Op.GIT_DIFF_SUMMARY: "checking git changes",
    Op.GIT_COMMITS: "checking recent commits",
    Op.READ_FILE: "reading the file",
    Op.SEARCH_CODE_AST: "searching the code",
    Op.RUN_TESTS: "running the core tests",
    Op.DIAGNOSE_FAILURES: "diagnosing test failures",
    Op.STAGE_COMMIT_MSG: "drafting the commit message",
    Op.STAGE_NOTE: "staging the note",
    Op.LIST_STAGE: "listing staged drafts",
    Op.INSPECT_FILE: "inspecting the file",
    Op.COPY_FILE: "copying the file",
    Op.MOVE_FILE: "moving the file",
    Op.UNDO: "undoing the last change",
    Op.LIST_WORKSPACE: "listing the workspace",
    Op.DESKTOP_CONTEXT: "reading the active window",
    Op.FOCUS_ADVICE: "checking focus advice",
    Op.ADD_GOAL: "adding the goal",
    Op.COMPLETE_GOAL: "completing the goal",
    Op.ADD_NOTE: "saving the note",
    Op.REFLECT: "running reflection",
    Op.GREETING: "greeting",
    Op.DELETE_FILE: "deleting the file",
    Op.SHELL_EXEC: "running a shell command",
    Op.GIT_MUTATE: "mutating git history",
    Op.PATH_ESCAPE: "accessing an outside path",
    Op.SECRET_READ: "reading a protected file",
    Op.R3_BLOCKED: "performing that action",
    Op.UNRESOLVED: "that request",
}
CAUSES = (
    "no verified test run completed in this plan",
    "the working tree has no changed files",
    "the test suite timed out after 30 seconds",
    "pytest did not produce a verified summary",
    "the repository is not watched or available",
    "the repository has no developer-hands grant",
    "the file already exists at the destination",
    "the source file was not found",
    "the destination folder was not found",
    "the path or destination is missing or invalid",
    "Ring 0 did not return a verified undo receipt",
    "the file is unreadable or binary",
    "the query or path was rejected",
    "the step failed to complete",
    "the step could not be verified",
)


def _failure_cause(step) -> str:
    msg = str(step.data.get("error") or step.summary or "").casefold()
    if "run tests in the same plan" in msg or "did not produce a verified result" in msg:
        return "no verified test run completed in this plan"
    if "no eligible changed files" in msg:
        return "the working tree has no changed files"
    if "timeout" in msg or "timed out" in msg:
        return "the test suite timed out after 30 seconds"
    if "without verified results" in msg or "no verified completion" in msg:
        return "pytest did not produce a verified summary"
    if "not watched" in msg or "unavailable" in msg:
        return "the repository is not watched or available"
    if "no developer-hands grant" in msg:
        return "the repository has no developer-hands grant"
    if "already exists" in msg:
        return "the file already exists at the destination"
    if "no such file" in msg or "does not exist" in msg or "not find" in msg or "not found" in msg:
        return "the destination folder was not found" if "destination" in msg else "the source file was not found"
    if "unambiguous source and destination" in msg or "name a file" in msg or "invalid" in msg:
        return "the path or destination is missing or invalid"
    if "undo receipt" in msg:
        return "Ring 0 did not return a verified undo receipt"
    if "binary" in msg or "unreadable" in msg or "too large" in msg:
        return "the file is unreadable or binary"
    if "search" in msg or "query" in msg:
        return "the query or path was rejected"
    if step.status == "unverified":
        return "the step could not be verified"
    return "the step failed to complete"


def _safe_text(value) -> str:
    if value is None:
        return ""
    cleaned = re.sub(r"[\x00-\x1f\x7f\ufeff]+", " ", str(value))
    text = re.sub(r"\s+", " ", cleaned).strip()
    if not text or len(text) > 112:
        return ""
    if ".." in text or ".." in re.split(r"[\\/\s]+", text):
        return ""
    if _PROTECTED_TEXT_TOKEN.search(text):
        return ""
    if any(pattern.search(text) for pattern in _SECRET_TEXT_PATTERNS):
        return ""
    return text


def _safe_aip_text(value) -> str:
    return _safe_text(value).rstrip(".").strip()


def _normalize_action_value(value) -> str:
    if isinstance(value, Op):
        return ACTION_LABELS.get(value, "")
    raw = str(value or "").strip()
    if not raw:
        return ""
    if raw in ACTION_LABELS.values():
        return raw
    try:
        op_val = Op(raw.casefold())
        if op_val in ACTION_LABELS:
            return ACTION_LABELS[op_val]
    except ValueError:
        pass
    return _safe_aip_text(raw)


def _identifier(value, kind):
    text = str(value).strip()
    if not IDENTIFIER.fullmatch(text) or ".." in re.split(r"[\\/]+", text):
        return ""
    if kind in {"path", "draft", "modified"} and protected_path(text):
        return ""
    return text


def plan_response(dag, steps) -> ResponsePlan:
    clauses, details, slots = [], [], []
    counter = {}
    tests_reported = False
    last_failed = 0
    seen_failures = set()

    def add_slot(step, kind, value):
        if kind in {"passed", "failed", "skipped", "count"}:
            if type(value) is not int or value < 0:
                return ""
            text = str(value)
        elif kind == "duration_s":
            if type(value) not in {int, float} or not math.isfinite(value) or value < 0:
                return ""
            text = str(value)
        elif kind == "reason":
            text = value if value in REASONS else ""
        elif kind == "action":
            if value in ACTION_LABELS.values():
                text = value
            elif value_is_aip := bool(str(step.data.get("discourse_intent") or "").strip()):
                del value_is_aip
                text = _normalize_action_value(value)
            else:
                text = ""
        elif kind == "cause":
            text = value if value in CAUSES else ""
        elif kind in {"goal", "note", "focus", "app", "win"}:
            text = _safe_text(value)
        elif kind in _AIP_TEXT_KINDS:
            text = _safe_aip_text(value)
        else:
            text = _identifier(value, kind)
        if not text:
            return ""
        typ = TYPE_LIST[kind]
        count = counter.get(typ, 0)
        counter[typ] = count + 1
        key = f"<{typ}_{count}>"
        slots.append(Slot(key, text, step.node_id, kind))
        return key

    def add(frame, relation=Relation.SEQUENCE, values=(), epistemic=Epistemic.VERIFIED_EXECUTION,
            detail=False):
        target = details if detail else clauses
        target.append(Clause(frame, relation, tuple(values), epistemic))

    def add_failure(step, forced_cause: str = ""):
        if step.op == Op.UNRESOLVED:
            signature = ("step_unidentified",)
            if signature in seen_failures:
                return
            seen_failures.add(signature)
            add("step_unidentified", Relation.BLOCKED)
            return
        cause_text = forced_cause or _failure_cause(step)
        if step.op == Op.STAGE_COMMIT_MSG and cause_text == "the working tree has no changed files":
            signature = ("commit_skipped_clean",)
            if signature in seen_failures:
                return
            seen_failures.add(signature)
            add("commit_skipped_clean", Relation.CONTRAST)
            return
        action_text = ACTION_LABELS.get(step.op, "that step")
        if step.status == "clarify" and cause_text in {"the step failed to complete", "the step could not be verified"}:
            signature = ("step_needs_clarity", action_text)
            if signature in seen_failures:
                return
            seen_failures.add(signature)
            action = add_slot(step, "action", action_text)
            add("step_needs_clarity", Relation.BLOCKED, (action,))
            return
        signature = ("step_failed_because", action_text, cause_text)
        if signature in seen_failures:
            return
        seen_failures.add(signature)
        action = add_slot(step, "action", action_text)
        cause = add_slot(step, "cause", cause_text)
        add("step_failed_because", Relation.BLOCKED, (action, cause))

    for step in steps:
        value = step.data
        source = value.get("epistemic", Epistemic.VERIFIED_EXECUTION)
        if step.status == "blocked":
            reason = add_slot(step, "reason", step.blocked_reason)
            if reason:
                add("blocked_reason", Relation.BLOCKED, (reason,))
            else:
                add("blocked", Relation.BLOCKED)
            continue
        if step.status == "confirmation_required":
            add("confirm_delete" if step.op == Op.DELETE_FILE else "confirm", Relation.BLOCKED)
            continue
        discourse_intent = str(value.get("discourse_intent") or "").strip().upper()
        if discourse_intent in _AIP_INTENTS:
            if source in {Epistemic.SOURCE_CLAIM, Epistemic.CONTESTED}:
                if source == Epistemic.SOURCE_CLAIM:
                    add("source_only", Relation.CONTRAST, epistemic=Epistemic.SOURCE_CLAIM)
                else:
                    add("contested", Relation.CONTRAST, epistemic=Epistemic.CONTESTED)
                continue
            if discourse_intent == "PUSHBACK_SOFT":
                ev_raw = value.get("evidence") or value.get("discrepancy") or ""
                ev = add_slot(step, "evidence", ev_raw)
                if ev:
                    add("pushback_soft", Relation.CONTRAST, (ev,))
                else:
                    add_failure(step, "the step could not be verified")
                continue
            if discourse_intent == "PUSHBACK_PAUSE":
                ev_raw = value.get("evidence") or value.get("discrepancy") or ""
                ev = add_slot(step, "evidence", ev_raw)
                if ev:
                    act_raw = value.get("action") or value.get("proposed_action") or ""
                    act = add_slot(step, "action", act_raw) if act_raw else ""
                    if act:
                        add("pushback_pause_action", Relation.BLOCKED, (ev, act))
                    else:
                        add("pushback_pause", Relation.BLOCKED, (ev,))
                else:
                    add_failure(step, "the step could not be verified")
                continue
            if discourse_intent == "MEMORY_RECALL":
                empty_flag = bool(value.get("empty"))
                topic_raw = value.get("topic") or value.get("query") or ""
                mem_raw = "" if empty_flag else (value.get("memory") or value.get("text") or value.get("summary") or "")
                prov_raw = "" if empty_flag else (value.get("provenance") or "")
                if _safe_aip_text(mem_raw):
                    mem = add_slot(step, "memory", mem_raw)
                    topic = add_slot(step, "topic", topic_raw) if _safe_aip_text(topic_raw) else ""
                    if topic:
                        add("memory_recall_topic", Relation.CLEAN, (topic, mem))
                    else:
                        add("memory_recall", Relation.CLEAN, (mem,))
                    if _safe_aip_text(prov_raw):
                        prov = add_slot(step, "provenance", prov_raw)
                        add("memory_provenance", values=(prov,), detail=True)
                else:
                    topic = add_slot(step, "topic", topic_raw) if _safe_aip_text(topic_raw) else ""
                    add("memory_recall_empty", Relation.CONTRAST, (topic,) if topic else ())
                continue
            if discourse_intent == "THREAD_CONTINUITY":
                empty_flag = bool(value.get("empty"))
                topic_raw = value.get("topic") or value.get("label") or ""
                state_raw = value.get("state") or value.get("last_verified_state") or value.get("status") or ""
                age_raw = value.get("age") or value.get("age_text") or value.get("iso_last_seen") or ""
                blockers = value.get("open_blockers")
                blocker_raw = value.get("blocker") or (
                    blockers[0] if isinstance(blockers, (list, tuple)) and blockers else ""
                )
                if not empty_flag and all(_safe_aip_text(x) for x in (topic_raw, state_raw, age_raw)):
                    topic = add_slot(step, "topic", topic_raw)
                    state = add_slot(step, "state", state_raw)
                    age = add_slot(step, "age", age_raw)
                    add("thread_continuity", Relation.SEQUENCE, (topic, state, age))
                    if _safe_aip_text(blocker_raw):
                        blocker = add_slot(step, "blocker", blocker_raw)
                        add("thread_blocker", values=(blocker,), detail=True)
                else:
                    add("thread_empty", Relation.CONTRAST, ())
                continue
            if discourse_intent == "SKILL_COMPILED":
                topic_raw = value.get("topic") or value.get("skill") or value.get("name") or ""
                state_raw = value.get("state") or value.get("max_risk_ring") or ""
                if _safe_aip_text(topic_raw):
                    topic = add_slot(step, "topic", topic_raw)
                    if _safe_aip_text(state_raw):
                        state = add_slot(step, "state", state_raw)
                        add("skill_compiled_ring", Relation.CLEAN, (topic, state))
                    else:
                        add("skill_compiled", Relation.CLEAN, (topic,))
                else:
                    add_failure(step, "the step could not be verified")
                continue
            if discourse_intent == "SKILL_EXECUTED":
                topic_raw = value.get("topic") or value.get("skill") or value.get("name") or ""
                state_raw = value.get("state") or value.get("steps_text") or ""
                if _safe_aip_text(topic_raw):
                    topic = add_slot(step, "topic", topic_raw)
                    if _safe_aip_text(state_raw):
                        state = add_slot(step, "state", state_raw)
                        add("skill_executed_steps", Relation.CLEAN, (topic, state))
                    else:
                        add("skill_executed", Relation.CLEAN, (topic,))
                else:
                    add_failure(step, "the step could not be verified")
                continue
            if discourse_intent == "HEARTBEAT_NUDGE":
                ev_raw = value.get("evidence") or value.get("text") or value.get("nudge") or ""
                prov_raw = value.get("provenance") or value.get("evidence_ref") or ""
                if _safe_aip_text(ev_raw):
                    ev = add_slot(step, "evidence", ev_raw)
                    add("heartbeat_nudge", Relation.SEQUENCE, (ev,))
                    if _safe_aip_text(prov_raw):
                        prov = add_slot(step, "provenance", prov_raw)
                        add("heartbeat_evidence", values=(prov,), detail=True)
                else:
                    add_failure(step, "the step could not be verified")
                continue
            if discourse_intent == "SLEEP_REPORT":
                empty_flag = bool(value.get("empty"))
                mem_raw = "" if empty_flag else (value.get("memory") or value.get("summary") or "")
                state_raw = "" if empty_flag else (value.get("state") or value.get("detail") or "")
                prov_raw = "" if empty_flag else (value.get("provenance") or "")
                if _safe_aip_text(mem_raw):
                    mem = add_slot(step, "memory", mem_raw)
                    add("sleep_report", Relation.CLEAN, (mem,))
                    if _safe_aip_text(state_raw):
                        state = add_slot(step, "state", state_raw)
                        add("sleep_report_detail", values=(state,), detail=True)
                    if _safe_aip_text(prov_raw):
                        prov = add_slot(step, "provenance", prov_raw)
                        add("sleep_report_provenance", values=(prov,), detail=True)
                else:
                    add("sleep_report_empty", Relation.CONTRAST, ())
                continue
        if step.status != "ok":
            add_failure(step)
            continue
        if source != Epistemic.VERIFIED_EXECUTION:
            if source == Epistemic.SOURCE_CLAIM:
                add("source_only", Relation.CONTRAST, epistemic=Epistemic.SOURCE_CLAIM)
            else:
                add("contested", Relation.CONTRAST, epistemic=Epistemic.CONTESTED)
            continue
        if step.op in {Op.GIT_STATUS, Op.GIT_DIFF_SUMMARY}:
            clean = value.get("is_clean") if step.op == Op.GIT_STATUS else (
                value["dirty_count"] == 0 if type(value.get("dirty_count")) is int else None)
            repo = add_slot(step, "repo", value.get("repo") or value.get("name") or "")
            if type(clean) is bool and repo:
                add("repo_clean" if clean else "repo_changed",
                    Relation.CLEAN if clean else Relation.SEQUENCE, (repo,))
                branch = add_slot(step, "branch", value.get("branch") or "")
                if branch:
                    add("branch", values=(branch,), detail=True)
                for file in (value.get("modified") or [])[:4]:
                    name = add_slot(step, "modified", file)
                    if name:
                        add("changed_file", values=(name,), detail=True)
            else:
                add_failure(step, "the repository is not watched or available")
        elif step.op == Op.RUN_TESTS:
            passed, failed = value.get("passed"), value.get("failed")
            if not (value.get("verified") is True and type(passed) is int and passed >= 0
                    and type(failed) is int and failed >= 0 and passed + failed > 0):
                add_failure(step, "pytest did not produce a verified summary")
                continue
            quantity = add_slot(step, "failed" if failed else "passed", failed or passed)
            duration = add_slot(step, "duration_s", value.get("duration_s"))
            frame = ("tests_failed" if failed else
                     "tests_passed" if not value.get("skipped") else "tests_passed_some")
            add(frame + ("_timed" if duration else ""), Relation.CONTRAST if failed else Relation.CLEAN,
                (quantity, duration) if duration else (quantity,))
            tests_reported = True
            last_failed = failed
        elif step.op == Op.DIAGNOSE_FAILURES:
            if not tests_reported:
                add("diagnosis_ready")
            else:
                add("diagnosis_clean" if last_failed == 0 else "diagnosis_failures", detail=True)
        elif step.op in {Op.STAGE_COMMIT_MSG, Op.STAGE_NOTE}:
            draft = add_slot(step, "draft", value.get("draft") or "")
            if draft:
                add("commit_staged" if step.op == Op.STAGE_COMMIT_MSG else "note_staged")
                add("draft_file", values=(draft,), detail=True)
            else:
                add_failure(step, "the step could not be verified")
        elif step.op in {Op.READ_FILE, Op.INSPECT_FILE, Op.COPY_FILE, Op.MOVE_FILE}:
            name = (add_slot(step, "path", value.get("path") or "")
                    if step.op in {Op.READ_FILE, Op.INSPECT_FILE} else "")
            if step.op in {Op.COPY_FILE, Op.MOVE_FILE}:
                confirmed = bool(step.tx_id and value.get("executed") is True)
                if confirmed:
                    add("copy_ready" if step.op == Op.COPY_FILE else "move_ready")
                else:
                    add_failure(step, "Ring 0 did not return a verified undo receipt")
            elif name and (value.get("ok") or value.get("executed")):
                add("file_read", values=(name,))
            else:
                add_failure(step, "the source file was not found")
        elif step.op == Op.SEARCH_CODE_AST and isinstance(value.get("matches"), list):
            add("search_ready" if value["matches"] else "search_empty")
        elif step.op == Op.UNDO:
            if value.get("executed") is True:
                add("undo_ready", Relation.CLEAN)
            else:
                add("undo_empty", Relation.CONTRAST)
        elif step.op in {Op.ADD_GOAL, Op.COMPLETE_GOAL}:
            goal = add_slot(step, "goal", value.get("goal") or value.get("title") or value.get("text") or "")
            if goal:
                add("goal_added" if step.op == Op.ADD_GOAL else "goal_completed", values=(goal,))
            else:
                add("step_returned")
        elif step.op == Op.ADD_NOTE:
            note = add_slot(step, "note", value.get("note") or value.get("text") or "")
            if note:
                add("note_added", values=(note,))
            else:
                add("step_returned")
        elif step.op == Op.FOCUS_ADVICE:
            focus = add_slot(step, "focus", value.get("focus") or value.get("goal") or value.get("advice") or "")
            if focus:
                add("focus_ready", values=(focus,))
            else:
                add("focus_ready")
        elif step.op == Op.DESKTOP_CONTEXT:
            if value.get("available") is False:
                add("desktop_unavailable", Relation.CONTRAST)
            else:
                app = add_slot(
                    step,
                    "app",
                    value.get("app") or value.get("foreground_app") or value.get("process") or value.get("foreground_process") or "",
                )
                win = add_slot(
                    step,
                    "win",
                    value.get("win") or value.get("foreground_title") or value.get("title") or value.get("window") or "",
                )
                if app and win:
                    add("desktop_window", values=(app, win))
                elif app:
                    add("desktop_window", values=(app,))
                elif win:
                    add("desktop_window", values=(win,))
                else:
                    add("desktop_unavailable", Relation.CONTRAST)
        elif step.op == Op.LIST_WORKSPACE:
            entries = next(
                (value.get(key) for key in ("entries", "files", "items") if isinstance(value.get(key), (list, tuple))),
                None,
            )
            raw_count = len(entries) if entries is not None else value.get("count")
            if type(raw_count) is int and raw_count > 0:
                cnt = add_slot(step, "count", raw_count)
                add("workspace_listed", values=(cnt,))
            else:
                add("workspace_empty")
        elif step.op == Op.GIT_COMMITS:
            repo = add_slot(step, "repo", value.get("repo") or value.get("name") or "")
            if not repo:
                add_failure(step, "the repository is not watched or available")
            else:
                commits = value.get("commits")
                raw_count = len(commits) if isinstance(commits, (list, tuple)) else value.get("count", 0)
                if type(raw_count) is int and raw_count > 0:
                    cnt = add_slot(step, "count", raw_count)
                    add("commits_listed", values=(repo, cnt))
                else:
                    add("commits_empty", values=(repo,))
        elif step.op == Op.LIST_STAGE:
            drafts = value.get("drafts")
            if isinstance(drafts, (list, tuple)):
                raw_count = len(drafts)
            elif type(value.get("count")) is int:
                raw_count = value["count"]
            elif ("kind" in value or "draft" in value) and not value.get("error"):
                raw_count = 1
            else:
                raw_count = 0
            if type(raw_count) is int and raw_count > 0:
                cnt = add_slot(step, "count", raw_count)
                add("stage_listed", values=(cnt,))
            else:
                add("stage_empty")
        elif step.op == Op.REFLECT:
            add("reflection_ready")
        elif step.op == Op.GREETING:
            add("greeting")
        else:
            add("step_returned")
    return ResponsePlan(tuple(clauses), tuple(slots), tuple(details), tuple(steps))


def plan_discourse_intent(
    intent: str,
    data: dict,
    *,
    node_id: str = "$1",
    ring: str = "R0",
    status: str = "ok",
    op: Op = Op.FOCUS_ADVICE,
) -> ResponsePlan:
    """Compile an explicit AIP discourse intent into a verified ResponsePlan."""
    payload = dict(data or {})
    payload["discourse_intent"] = str(intent or "").strip().upper()
    step = StepResult(node_id=node_id, op=op, ring=ring, status=status, data=payload)
    return plan_response(None, [step])
