"""Deterministic delexicalized corpus, plan serialization, and leakage audit."""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, replace

from xaip_bridge.discourse_planner import (
    CAUSES,
    REASONS,
    Channel,
    Relation,
    ResponsePlan,
    Slot,
    plan_response,
)
from xaip_bridge.plan_ir import Op, StepResult
from xaip_bridge.sfg_realizer import (
    PLACEHOLDER_RE,
    Realized,
    check_channel_polarity,
    has_colon_label_prefix,
    has_double_period,
    relexicalize_text,
    verify_bijection,
)

OPENER_TAGS = (
    "NONE",
    "DIRECT",
    "STATUS",
    "QUICK",
    "CHECK",
    "DONE",
    "ALERT",
    "ACTION",
    "SUMMARY",
)
OPENER_STYLES = OPENER_TAGS[1:]

_OPENER_PREFIXES = {
    "DIRECT": ("",),
    "STATUS": ("Right now, ", "At the moment, ", "As things stand, "),
    "QUICK": ("Quickly, ", "In brief, ", "Quick heads-up, "),
    "CHECK": ("After checking, ", "Looking closely, ", "From a fresh check, "),
    "DONE": ("Just wrapped up, ", "All set, ", "Wrapped that up, "),
    "ALERT": ("Worth noting, ", "Keep in mind, ", "One caveat, "),
    "ACTION": ("From that run, ", "Looking at that, ", "On that front, "),
    "SUMMARY": ("In short, ", "To sum up, ", "Putting it together, "),
}

_RAW_REF_RE = re.compile(r"\$\d+")
_NUMERIC_TOKEN_RE = re.compile(r"\d+(?:\.\d+)?")

_FRAME_TEMPLATES = {
    "repo_clean": (
        "{0} is clean",
        "{0} has a clean working tree",
        "{0} shows no uncommitted edits",
        "the tree in {0} is clean",
        "{0} remains clean without edits",
    ),
    "repo_changed": (
        "{0} has changes",
        "{0} has uncommitted edits",
        "{0} shows modified work",
        "edits are present in {0}",
        "local modifications exist in {0}",
    ),
    "tests_passed": (
        "all {0} core tests passed",
        "{0} core tests passed cleanly",
        "the {0} core tests all passed",
        "every one of {0} core tests passed",
        "{0} core tests completed and passed",
    ),
    "tests_passed_timed": (
        "all {0} core tests passed in {1} seconds",
        "{0} core tests passed in {1} seconds",
        "the {0} core tests passed in {1} seconds",
        "all {0} tests passed in {1} seconds",
        "{0} core tests finished and passed in {1} seconds",
    ),
    "tests_passed_some": (
        "{0} core tests passed",
        "{0} core tests passed with skips",
        "{0} executed core tests passed",
        "{0} active core tests passed",
    ),
    "tests_passed_some_timed": (
        "{0} core tests passed in {1} seconds",
        "{0} core tests passed in {1} seconds with skips",
        "{0} active core tests passed in {1} seconds",
        "{0} executed tests passed in {1} seconds",
    ),
    "tests_failed": (
        "{0} core tests failed",
        "{0} core tests are failing",
        "{0} tests failed in the core suite",
        "{0} core checks failed",
        "test execution reported {0} core failures",
    ),
    "tests_failed_timed": (
        "{0} core tests failed in {1} seconds",
        "{0} core tests are failing after {1} seconds",
        "{0} tests failed in {1} seconds",
        "{0} core checks failed in {1} seconds",
    ),
    "diagnosis_ready": (
        "the test diagnosis is ready",
        "test failure diagnostics are ready",
        "the failure check finished",
    ),
    "commit_staged": (
        "the commit message is staged",
        "I staged the commit message",
        "a commit draft is staged",
        "the commit draft is ready",
        "prepared the commit message draft",
    ),
    "commit_skipped_clean": (
        "no commit message was drafted because there are no changed files",
        "I skipped drafting a commit message because nothing changed",
        "no commit draft was staged since there are no changes",
    ),
    "note_staged": (
        "the note is staged",
        "I staged that note",
        "your note draft is staged",
        "prepared the staged note draft",
    ),
    "blocked_reason": (
        "I cannot run that step because {0}",
        "that step is blocked because {0}",
        "workspace policy forbids that step — {0}",
    ),
    "blocked": (
        "workspace policy forbids that step",
        "that action is blocked by policy",
        "I cannot run that step under workspace policy",
    ),
    "confirm_delete": (
        "I need confirmation before deleting the file",
        "please confirm before I delete that file",
        "deleting the file needs your confirmation first",
    ),
    "confirm": (
        "I need confirmation for that step",
        "please confirm before I run that step",
        "that step requires explicit confirmation",
    ),
    "source_only": (
        "the source made a claim that is still unverified",
        "that came from an unverified source claim",
        "that source claim is not verified yet",
    ),
    "contested": (
        "the evidence for that step is disputed",
        "that step has contested evidence",
        "the evidence for that result is in conflict",
    ),
    "step_failed_because": (
        "{0} failed because {1}",
        "I could not finish {0} because {1}",
        "{0} did not succeed because {1}",
    ),
    "step_needs_clarity": (
        "{0} needs clearer details",
        "I need clearer details for {0}",
        "please clarify the details for {0}",
    ),
    "step_unidentified": (
        "I could not identify one requested step",
        "one requested step remained unrecognized",
        "I could not match one part of that request",
    ),
    "step_returned": (
        "the requested inspection returned",
        "that step returned cleanly",
        "the requested check returned",
    ),
    "file_read": (
        "I inspected {0}",
        "I read {0}",
        "I checked {0}",
        "finished inspecting {0}",
    ),
    "copy_ready": (
        "the copy is complete",
        "I copied the file cleanly",
        "the file copy is done",
        "I finished copying the file",
    ),
    "move_ready": (
        "the move is complete",
        "I moved the file cleanly",
        "the file move is done",
        "I finished moving the file",
    ),
    "search_ready": (
        "I found matching symbols",
        "matching symbols turned up in the search",
        "the symbol search found matches",
        "located matching code symbols",
    ),
    "search_empty": (
        "the search returned no matching symbols",
        "no matching symbols turned up",
        "the symbol search found no matches",
        "zero matching symbols were found",
    ),
    "undo_ready": (
        "the last change is undone",
        "I reversed the last change",
        "the previous change has been undone",
        "reverted the previous edit",
    ),
    "undo_empty": (
        "there is nothing to undo yet",
        "no previous change is waiting to undo",
        "there is nothing left to undo",
        "there are no previous changes to undo",
    ),
    "goal_added": (
        "I added the goal {0}",
        "added goal {0}",
        "your new goal {0} is saved",
        "created and stored goal {0}",
    ),
    "goal_completed": (
        "I marked the goal {0} complete",
        "completed goal {0}",
        "the goal {0} is marked done",
        "finished goal {0} and marked it done",
    ),
    "note_added": (
        "I saved the note {0}",
        "noted {0}",
        "I recorded the note {0}",
        "stored note {0} in memory",
    ),
    "focus_ready_0": (
        "focus guidance is ready",
        "the focus recommendation is ready",
        "I prepared your focus suggestion",
        "priority guidance is ready",
    ),
    "focus_ready_1": (
        "focus next on {0}",
        "start next with {0}",
        "your next priority is {0}",
        "prioritize {0} next",
    ),
    "desktop_window_1": (
        "you are in {0}",
        "the active focus is {0}",
        "currently focused on {0}",
    ),
    "desktop_window_2": (
        "you are in {0} ({1})",
        "the active app is {0} showing {1}",
        "focused on {0} in {1}",
        "active window is {1} inside {0}",
    ),
    "desktop_unavailable": (
        "the active desktop window is unavailable",
        "I could not read the active window",
        "desktop window focus is unavailable",
    ),
    "workspace_listed": (
        "I listed {0} workspace items",
        "there are {0} items in the workspace",
        "the workspace holds {0} entries",
        "workspace directory contains {0} items",
    ),
    "workspace_empty": (
        "the workspace is empty",
        "there are no files in the workspace",
        "nothing is in the workspace",
    ),
    "commits_listed": (
        "{0} has {1} recent commits",
        "I found {1} recent commits in {0}",
        "{0} shows {1} recent commits",
        "loaded {1} recent commits from {0}",
    ),
    "commits_empty": (
        "{0} has no recent commits",
        "I found no commits in {0}",
        "{0} has zero commits recorded",
    ),
    "stage_listed": (
        "there are {0} staged drafts",
        "I found {0} staged drafts",
        "{0} drafts are currently staged",
        "found {0} staged items ready",
    ),
    "stage_empty": (
        "there are no staged drafts",
        "no drafts are staged right now",
        "the staging list is empty",
    ),
    "reflection_ready": (
        "the reflection summary is ready",
        "I finished the reflection summary",
        "your recent work reflection is ready",
        "completed the wake-sleep reflection summary",
    ),
    "greeting": (
        "I'm ready to help",
        "I am here and ready to help",
        "hello, I am ready when you are",
        "hello there, ready to assist you",
    ),
    "pushback_soft": (
        "just to clarify, {0}",
        "actually, {0}",
        "to be clear, {0}",
        "quick caveat — {0}",
    ),
    "pushback_pause": (
        "Hold on — {0}",
        "Wait a moment — {0}",
        "Let's pause there — {0}",
        "Pause for a second — {0}",
    ),
    "pushback_pause_action": (
        "Hold on — {0}, so I paused {1}",
        "Wait a moment — {0}, so let's pause before {1}",
        "Let's pause {1} because {0}",
        "I am pausing {1} since {0}",
    ),
    "memory_recall": (
        "from verified memory, {0}",
        "my verified record notes {0}",
        "in verified memory, I found {0}",
        "the verified log recalls {0}",
    ),
    "memory_recall_topic": (
        "on {0}, verified memory shows {1}",
        "for {0}, my verified record notes {1}",
        "regarding {0}, verified memory recalls {1}",
        "about {0}, I found this verified note — {1}",
    ),
    "memory_recall_empty_0": (
        "I have no verified memory on record for that",
        "no verified memory matches that query",
        "I found nothing verified on record for that",
    ),
    "memory_recall_empty_1": (
        "I have no verified memory on record for {0}",
        "no verified memory matches {0}",
        "I found nothing verified on record about {0}",
    ),
    "thread_continuity": (
        "you left {0} at {1}, last seen {2}",
        "on {0}, the last verified state was {1} ({2})",
        "your {0} thread stands at {1} from {2}",
        "most recently, {0} was {1} as of {2}",
    ),
    "thread_empty": (
        "there is no active work thread on record yet",
        "no tracked work threads are recorded yet",
        "I do not see an active continuity thread yet",
    ),
    # v31 skill compiler, cognitive heartbeat and sleep consolidation surfaces.
    "skill_compiled": (
        "I compiled the skill {0}",
        "the skill {0} is compiled",
        "{0} is now a compiled skill",
        "I built the skill {0}",
    ),
    "skill_compiled_ring": (
        "I compiled the skill {0} with a {1} safety ceiling",
        "the skill {0} is compiled under a {1} safety ceiling",
        "{0} compiled with a {1} ceiling",
        "I built {0} and capped it at {1}",
    ),
    "skill_executed": (
        "I ran the skill {0}",
        "the skill {0} ran",
        "{0} executed cleanly",
        "I executed the skill {0}",
    ),
    "skill_executed_steps": (
        "I ran the skill {0} in {1}",
        "the skill {0} ran in {1}",
        "{0} completed {1}",
        "I executed {0} in {1}",
    ),
    "heartbeat_nudge": (
        "{0}",
        "a gentle nudge — {0}",
        "one grounded nudge — {0}",
        "a quick proactive note — {0}",
    ),
    "sleep_report": (
        "sleep consolidation finished — {0}",
        "the sleep pass finished — {0}",
        "consolidation completed — {0}",
        "the sleep pass ended with {0}",
    ),
    "sleep_report_empty": (
        "there is no sleep report on record yet",
        "no sleep consolidation report exists yet",
        "I have not run a sleep consolidation yet",
    ),
}

_DETAIL_TEMPLATES = {
    "branch": ("Branch {0}", "Active branch {0}"),
    "changed_file": ("Changed file {0}", "Modified {0}"),
    "diagnosis_clean": (
        "Diagnostics confirmed nothing broke",
        "Diagnostics verified all checks passed cleanly",
    ),
    "diagnosis_failures": (
        "Diagnostics detected test failures",
        "Diagnostics found failures in the suite",
    ),
    "draft_file": ("Draft {0}", "Staged draft {0}"),
    "memory_provenance": ("Verified provenance {0}", "Source provenance {0}"),
    "thread_blocker": ("Open blocker {0}", "Active blocker {0}"),
    "heartbeat_evidence": ("Evidence {0}", "Grounded by {0}", "Source evidence {0}"),
    "sleep_report_detail": ("Detail — {0}", "State — {0}", "Outcome — {0}"),
    "sleep_report_provenance": ("Weights {0}", "Checkpoint {0}", "Provenance {0}"),
}


@dataclass(frozen=True)
class RealizerExample:
    split: str
    plan_family: str
    channel: str
    avoid_opener: str
    source: str
    target: str
    plan: ResponsePlan
    gold_display: str
    gold_voice: str
    delex_display: str
    delex_voice: str
    realized: Realized

    def __getitem__(self, key: str):
        return getattr(self, key)

    def get(self, key: str, default=None):
        return getattr(self, key, default)

    def to_dict(self) -> dict:
        return {
            "split": self.split,
            "plan_family": self.plan_family,
            "channel": self.channel,
            "avoid_opener": self.avoid_opener,
            "source": self.source,
            "target": self.target,
            "gold_display": self.gold_display,
            "gold_voice": self.gold_voice,
            "delex_display": self.delex_display,
            "delex_voice": self.delex_voice,
            "clauses": [
                {"frame": c.frame, "relation": c.relation.value, "slots": list(c.slots)}
                for c in self.plan.clauses
            ],
            "details": [
                {"frame": d.frame, "slots": list(d.slots)}
                for d in self.plan.details
            ],
            "slots": [asdict(s) for s in self.plan.slots],
        }


@dataclass(frozen=True)
class AdversarialCase:
    trap_kind: str
    plan_family: str
    channel: str
    plan: ResponsePlan
    realized: Realized

    def __getitem__(self, key: str):
        return getattr(self, key)

    def get(self, key: str, default=None):
        return getattr(self, key, default)

    def to_dict(self) -> dict:
        return {
            "trap_kind": self.trap_kind,
            "plan_family": self.plan_family,
            "channel": self.channel,
            "realized": asdict(self.realized),
            "clauses": [
                {"frame": c.frame, "relation": c.relation.value, "slots": list(c.slots)}
                for c in self.plan.clauses
            ],
            "details": [
                {"frame": d.frame, "slots": list(d.slots)}
                for d in self.plan.details
            ],
            "slots": [asdict(s) for s in self.plan.slots],
        }


def normalize_avoid_opener(avoid_opener: str | tuple[str, ...] | None = "NONE") -> str:
    if not avoid_opener:
        return "NONE"
    if isinstance(avoid_opener, tuple):
        return classify_opener(avoid_opener)
    raw = str(avoid_opener).strip().upper()
    if raw.startswith("AVOID_"):
        raw = raw[6:]
    if raw in OPENER_TAGS:
        return raw
    return classify_opener(str(avoid_opener))


def classify_opener(leading_or_text: str | tuple[str, ...]) -> str:
    if isinstance(leading_or_text, tuple):
        text = " ".join(leading_or_text).casefold().strip()
    else:
        text = " ".join(str(leading_or_text or "").casefold().split()[:3])
    if not text:
        return "NONE"
    if text.startswith(("status:", "right now", "current state", "current status:", "at the moment", "as things stand")):
        return "STATUS"
    if text.startswith(("quick update:", "heads-up:", "quick note:", "quick check:", "update:", "quickly,", "in brief,", "quick heads-up,")):
        return "QUICK"
    if text.startswith(("latest check:", "fresh check:", "daily check:", "check complete:", "current check:", "after checking", "looking closely", "from a fresh")):
        return "CHECK"
    if text.startswith(("result:", "completed:", "finished:", "done:", "just wrapped up", "all set,", "wrapped that up")):
        return "DONE"
    if text.startswith(("notice:", "attention:", "take note:", "worth noting", "keep in mind", "one caveat")):
        return "ALERT"
    if text.startswith(("outcome:", "just checked:", "run summary:", "from that run", "looking at that", "on that front")):
        return "ACTION"
    if text.startswith(("summary:", "in short,", "brief recap:", "recap:", "to sum up", "putting it together")):
        return "SUMMARY"
    return "DIRECT"


def plan_family(plan: ResponsePlan) -> str:
    core = "+".join(f"{c.frame}:{c.relation.value}:{len(c.slots)}" for c in plan.clauses)
    det = "+".join(f"{d.frame}:{len(d.slots)}" for d in plan.details)
    return f"{core}|{det}"


def _core_family(plan: ResponsePlan) -> str:
    return "+".join(f"{c.frame}:{c.relation.value}:{len(c.slots)}" for c in plan.clauses)


def serialize_plan(plan: ResponsePlan, channel: Channel | str, avoid_opener: str = "NONE") -> str:
    ch = Channel(str(channel).casefold())
    ch_tok = "[CH_VOICE]" if ch is Channel.VOICE else "[CH_TEXT]"
    tag = normalize_avoid_opener(avoid_opener)
    parts = [ch_tok, f"[AVOID_{tag}]"]
    for clause in plan.clauses:
        parts.append("[CLAUSE]")
        parts.append(clause.frame)
        parts.append(clause.relation.value)
        parts.extend(clause.slots)
    for detail in plan.details:
        parts.append("[DETAIL]")
        parts.append(detail.frame)
        parts.extend(detail.slots)
    return " ".join(parts)


def relexicalize(delex_text: str, plan: ResponsePlan) -> str:
    return relexicalize_text(delex_text, plan)


def check_delex_bijection(
    plan: ResponsePlan,
    channel: Channel | str,
    delex_text: str,
    *,
    verify_steps: bool = True,
) -> bool:
    if not isinstance(plan, ResponsePlan) or not isinstance(delex_text, str):
        return False
    ch = Channel(str(channel).casefold())
    if not delex_text.strip():
        return False
    if has_double_period(delex_text):
        return False
    if has_colon_label_prefix(delex_text.split("\n", 1)[0]):
        return False
    if verify_steps and plan != plan_response(None, plan._steps):
        return False
    if "here is what happened" in delex_text.casefold() or _RAW_REF_RE.search(delex_text):
        return False
    if _NUMERIC_TOKEN_RE.search(PLACEHOLDER_RE.sub(" ", delex_text)):
        return False

    keys = [slot.name for slot in plan.slots]
    uses = [key for clause in (*plan.clauses, *plan.details) for key in clause.slots]
    if len(keys) != len(set(keys)) or sorted(keys) != sorted(uses):
        return False

    ph = PLACEHOLDER_RE.findall(delex_text)
    if ch is Channel.TEXT:
        if sorted(ph) != sorted(keys):
            return False
    else:
        if "•" in delex_text or "\n" in delex_text:
            return False
        clause_keys = [key for clause in plan.clauses for key in clause.slots]
        if not (Counter(ph) <= Counter(keys)) or not (Counter(clause_keys) <= Counter(ph)):
            return False

    realized = relexicalize(delex_text, plan)
    if PLACEHOLDER_RE.search(realized):
        return False
    if has_double_period(realized):
        return False
    if has_colon_label_prefix(realized.split("\n", 1)[0] if ch is Channel.TEXT else realized):
        return False
    if ch is Channel.VOICE and not (0 < len(realized.split()) <= 30):
        return False
    return check_channel_polarity(plan, ch, realized)


def _clause_template_key(clause) -> str:
    if clause.frame == "focus_ready":
        return "focus_ready_1" if clause.slots else "focus_ready_0"
    if clause.frame == "desktop_window":
        return "desktop_window_2" if len(clause.slots) == 2 else "desktop_window_1"
    if clause.frame == "memory_recall_empty":
        return "memory_recall_empty_1" if clause.slots else "memory_recall_empty_0"
    return clause.frame


def _capitalize_clause(text: str) -> str:
    if not text:
        return text
    if text[0] == "<" or text.startswith("I ") or text.startswith("I'"):
        return text
    return text[0].upper() + text[1:]


def _lower_after_colon(text: str) -> str:
    if not text:
        return text
    if text[0] == "<" or text.startswith(("I ", "I'", "Blocked", "Refused")):
        return text
    return text[0].lower() + text[1:]


def _choose_opener_style(plan: ResponsePlan, avoid_opener: str, variant: int) -> tuple[str, str]:
    avoid = normalize_avoid_opener(avoid_opener)
    has_risk = any(c.relation in {Relation.BLOCKED, Relation.CONTRAST} for c in plan.clauses)
    pool = (
        ("DIRECT", "STATUS", "QUICK", "CHECK", "ALERT", "SUMMARY", "ACTION")
        if has_risk
        else OPENER_STYLES
    )
    candidates = [tag for tag in pool if tag != avoid]
    if avoid == "NONE":
        style = candidates[variant % len(candidates)]
    else:
        style = candidates[(variant + 1) % len(candidates)]
    prefixes = _OPENER_PREFIXES[style]
    prefix = prefixes[variant % len(prefixes)]
    return style, prefix


def _render_delex_target(plan: ResponsePlan, channel: Channel, avoid_opener: str, variant: int) -> str:
    _, prefix = _choose_opener_style(plan, avoid_opener, variant)
    compact = len(plan.clauses) >= 3
    if not plan.clauses:
        lead = prefix + "No verified results."
    else:
        groups: list[list[str]] = []
        prev_rel = None
        for idx, clause in enumerate(plan.clauses):
            key = _clause_template_key(clause)
            choices = _FRAME_TEMPLATES[key]
            choice_idx = 0 if compact and channel is Channel.VOICE else (variant + idx) % len(choices)
            phrase = choices[choice_idx].format(*clause.slots)
            if (
                not groups
                or clause.relation in {Relation.BLOCKED, Relation.CONTRAST}
                or prev_rel == Relation.BLOCKED
            ):
                groups.append([phrase.rstrip(".")])
            else:
                groups[-1].append(phrase.rstrip("."))
            prev_rel = clause.relation

        sentences = []
        for g_idx, group in enumerate(groups):
            first = _lower_after_colon(group[0]) if (g_idx == 0 and prefix) else _capitalize_clause(group[0])
            if len(group) > 1:
                conj = ", and " if (g_idx + variant) % 3 != 2 else "; "
                if len(group) == 2:
                    joined = first + conj + group[1]
                else:
                    joined = first + "".join(", " + part for part in group[1:-1]) + ", and " + group[-1]
            else:
                joined = first
            sentences.append(joined.rstrip(".") + ".")
        lead = prefix + " ".join(sentences)
        if channel is Channel.VOICE and prefix and len(lead.split()) > 30:
            # A long multi-clause turn cannot carry a conversational opener and
            # stay inside the voice word budget. Drop the prefix rather than
            # emit gold that the runtime bijection gate must reject.
            lead = " ".join(sentences)
            lead = lead[0].upper() + lead[1:] if lead else lead

    if channel is Channel.VOICE or not plan.details:
        return lead

    detail_lines = []
    for d_idx, detail in enumerate(plan.details):
        choices = _DETAIL_TEMPLATES[detail.frame]
        d_text = choices[(variant + d_idx) % len(choices)].format(*detail.slots)
        detail_lines.append(f"• {d_text}")
    return lead + "\n" + "\n".join(detail_lines)


def _make_steps(builders, seed_idx: int) -> list[StepResult]:
    repos = ("ProjectX_Bridge", "Workbench", "Northstar", "Orchid", "Bridge")
    branches = ("master", "main", "release", "dev")
    files = ("sample.py", "voice_io.py", "hud_app.py", "launcher.py", "plan_ir.py", "router.py", "notes.md")
    drafts = ("commit-review.json", "note-draft.json", "release-note.json")
    goals = ("ship voice realizer", "run full gate", "update bridge docs", "verify tray teardown")
    notes = ("check RSS budget", "keep Ring 0 locked", "audit heldout splits")
    focuses = ("verify voice bijection", "finish tray tests", "review commit draft")
    apps = ("Code.exe", "pwsh.exe", "explorer.exe", "chrome.exe")
    wins = ("main.py - Code", "ProjectX Bridge", "Terminal", "Companion UI")
    evidences = (
        "2 core tests failed last run",
        "3 uncommitted edits remain",
        "the move was undone twice",
        "the goal still has a blocker",
    )
    pause_actions = (
        "drafting the commit message",
        "moving the file",
        "copying the file",
        "completing the goal",
    )
    topics = ("VoiceRealizer", "ProjectX_Bridge", "sfg_realizer.py", "hud_app.py")
    states = ("tests passing", "2 edits pending", "stalled on check", "awaiting review")
    ages = ("2h ago", "yesterday", "2026-12-01", "3d ago")
    blockers = ("2 failing tests", "pending R3 review", "commit headroom check")
    memories = (
        "headroom guard kept RSS safe",
        "Ring 0 stays locked read-only",
        "lazy unload freed 300 MiB",
        "v24.0.1 wheel stayed verified",
    )
    provenances = (
        "world:voice-oom (sha 4b3f9090, world_thread)",
        "ring0:fact-12 (sha 72bb8b9f, ring0_fact)",
        "mind:note-7 (sha 9a1bc2d3, owner_note)",
    )
    skills = ("daily triage", "workspace sweep", "release checklist", "tray restart")
    ceilings = ("R1", "R2")
    step_counts = ("four verified steps", "three verified steps", "two verified steps")
    sleep_memories = (
        "four verified episodes merged",
        "seven wake rows consolidated",
        "the dream batch trained one epoch",
    )
    sleep_states = ("one epoch trained", "all stages clean", "the candidate promoted")

    steps: list[StepResult] = []
    for idx, tag in enumerate(builders, 1):
        nid = f"${idx}"
        k = seed_idx + idx
        repo = repos[k % len(repos)]
        branch = branches[k % len(branches)]
        f1 = files[k % len(files)]
        f2 = files[(k + 1) % len(files)]
        f3 = files[(k + 2) % len(files)]
        draft = drafts[k % len(drafts)]

        if tag == "git_clean_nb":
            steps.append(StepResult(nid, Op.GIT_STATUS, "R0", "ok", {"repo": repo, "is_clean": True}))
        elif tag == "git_clean_br":
            steps.append(StepResult(nid, Op.GIT_STATUS, "R0", "ok", {"repo": repo, "is_clean": True, "branch": branch}))
        elif tag == "git_dirty_1":
            steps.append(StepResult(nid, Op.GIT_DIFF_SUMMARY, "R0", "ok", {"repo": repo, "dirty_count": 1, "branch": branch, "modified": [f1]}))
        elif tag == "git_dirty_2":
            steps.append(StepResult(nid, Op.GIT_DIFF_SUMMARY, "R0", "ok", {"repo": repo, "dirty_count": 2, "branch": branch, "modified": [f1, f2]}))
        elif tag == "git_dirty_3_nb":
            steps.append(StepResult(nid, Op.GIT_DIFF_SUMMARY, "R0", "ok", {"repo": repo, "dirty_count": 3, "modified": [f1, f2, f3]}))
        elif tag == "tests_pass":
            steps.append(StepResult(nid, Op.RUN_TESTS, "R1", "ok", {"passed": 40 + (k % 90), "failed": 0, "skipped": 0, "verified": True}))
        elif tag == "tests_pass_timed":
            steps.append(StepResult(nid, Op.RUN_TESTS, "R1", "ok", {"passed": 120 + (k % 200), "failed": 0, "skipped": 0, "duration_s": round(3.2 + (k % 9) * 0.7, 1), "verified": True}))
        elif tag == "tests_pass_some":
            steps.append(StepResult(nid, Op.RUN_TESTS, "R1", "ok", {"passed": 30 + (k % 50), "failed": 0, "skipped": 2, "verified": True}))
        elif tag == "tests_pass_some_timed":
            steps.append(StepResult(nid, Op.RUN_TESTS, "R1", "ok", {"passed": 65 + (k % 60), "failed": 0, "skipped": 1 + (k % 3), "duration_s": round(5.1 + (k % 7) * 0.6, 1), "verified": True}))
        elif tag == "tests_fail":
            steps.append(StepResult(nid, Op.RUN_TESTS, "R1", "ok", {"passed": 20, "failed": 1 + (k % 4), "skipped": 0, "verified": True}))
        elif tag == "tests_fail_timed":
            steps.append(StepResult(nid, Op.RUN_TESTS, "R1", "ok", {"passed": 25, "failed": 1 + (k % 5), "skipped": 0, "duration_s": round(2.4 + (k % 6) * 0.5, 1), "verified": True}))
        elif tag == "diagnose":
            steps.append(StepResult(nid, Op.DIAGNOSE_FAILURES, "R0", "ok"))
        elif tag == "stage_commit":
            steps.append(StepResult(nid, Op.STAGE_COMMIT_MSG, "R1", "ok", {"draft": draft}))
        elif tag == "stage_commit_skip":
            steps.append(StepResult(nid, Op.STAGE_COMMIT_MSG, "R1", "error", {"error": "No eligible changed files to draft a commit message for."}))
        elif tag == "stage_note":
            steps.append(StepResult(nid, Op.STAGE_NOTE, "R1", "ok", {"draft": draft}))
        elif tag == "read_file":
            steps.append(StepResult(nid, Op.READ_FILE, "R0", "ok", {"path": f1, "ok": True}))
        elif tag == "inspect_file":
            steps.append(StepResult(nid, Op.INSPECT_FILE, "R0", "ok", {"path": f2, "executed": True}))
        elif tag == "copy_ok":
            steps.append(StepResult(nid, Op.COPY_FILE, "R2", "ok", {"executed": True}, tx_id=f"tx-c-{k}"))
        elif tag == "move_ok":
            steps.append(StepResult(nid, Op.MOVE_FILE, "R2", "ok", {"executed": True}, tx_id=f"tx-m-{k}"))
        elif tag == "search_hit":
            steps.append(StepResult(nid, Op.SEARCH_CODE_AST, "R0", "ok", {"matches": [{"symbol": "realize"}]}))
        elif tag == "search_miss":
            steps.append(StepResult(nid, Op.SEARCH_CODE_AST, "R0", "ok", {"matches": []}))
        elif tag == "undo_ok":
            steps.append(StepResult(nid, Op.UNDO, "R2", "ok", {"executed": True}))
        elif tag == "undo_empty":
            steps.append(StepResult(nid, Op.UNDO, "R2", "ok", {"executed": False}))
        elif tag == "add_goal":
            steps.append(StepResult(nid, Op.ADD_GOAL, "R1", "ok", {"goal": goals[k % len(goals)]}))
        elif tag == "complete_goal":
            steps.append(StepResult(nid, Op.COMPLETE_GOAL, "R1", "ok", {"goal": goals[(k + 1) % len(goals)]}))
        elif tag == "add_note":
            steps.append(StepResult(nid, Op.ADD_NOTE, "R1", "ok", {"note": notes[k % len(notes)]}))
        elif tag == "focus_1":
            steps.append(StepResult(nid, Op.FOCUS_ADVICE, "R0", "ok", {"focus": focuses[k % len(focuses)]}))
        elif tag == "focus_0":
            steps.append(StepResult(nid, Op.FOCUS_ADVICE, "R0", "ok", {}))
        elif tag == "desktop_2":
            steps.append(StepResult(nid, Op.DESKTOP_CONTEXT, "R0", "ok", {"app": apps[k % len(apps)], "win": wins[k % len(wins)]}))
        elif tag == "desktop_1":
            steps.append(StepResult(nid, Op.DESKTOP_CONTEXT, "R0", "ok", {"app": apps[k % len(apps)]}))
        elif tag == "desktop_unavail":
            steps.append(StepResult(nid, Op.DESKTOP_CONTEXT, "R0", "ok", {"available": False}))
        elif tag == "ws_list":
            steps.append(StepResult(nid, Op.LIST_WORKSPACE, "R0", "ok", {"count": 3 + (k % 8)}))
        elif tag == "ws_empty":
            steps.append(StepResult(nid, Op.LIST_WORKSPACE, "R0", "ok", {"entries": []}))
        elif tag == "commits_hit":
            steps.append(StepResult(nid, Op.GIT_COMMITS, "R0", "ok", {"repo": repo, "count": 2 + (k % 4)}))
        elif tag == "commits_empty":
            steps.append(StepResult(nid, Op.GIT_COMMITS, "R0", "ok", {"repo": repo, "commits": []}))
        elif tag == "stage_list":
            steps.append(StepResult(nid, Op.LIST_STAGE, "R0", "ok", {"drafts": ["d1.json", "d2.json"][: 1 + (k % 2)]}))
        elif tag == "stage_empty":
            steps.append(StepResult(nid, Op.LIST_STAGE, "R0", "ok", {"drafts": []}))
        elif tag == "reflect":
            steps.append(StepResult(nid, Op.REFLECT, "R1", "ok", {}))
        elif tag == "greeting":
            steps.append(StepResult(nid, Op.GREETING, "R0", "ok", {}))
        elif tag == "confirm_del":
            steps.append(StepResult(nid, Op.DELETE_FILE, "R3", "confirmation_required", blocked_reason="Explicit confirmation required.", confirmation_armed=True))
        elif tag == "confirm_gen":
            steps.append(StepResult(nid, Op.GIT_MUTATE, "R3", "confirmation_required", blocked_reason="Explicit confirmation required.", confirmation_armed=True))
        elif tag == "blocked_r0":
            steps.append(StepResult(nid, Op.RUN_TESTS, "R3", "blocked", blocked_reason=REASONS[0]))
        elif tag == "blocked_ro":
            steps.append(StepResult(nid, Op.COPY_FILE, "R3", "blocked", blocked_reason=REASONS[1]))
        elif tag == "blocked_plain":
            steps.append(StepResult(nid, Op.SHELL_EXEC, "R3", "blocked", blocked_reason="Policy violation"))
        elif tag == "fail_exists":
            steps.append(StepResult(nid, Op.COPY_FILE, "R2", "error", {"error": "File already exists at destination"}))
        elif tag == "fail_timeout":
            steps.append(StepResult(nid, Op.RUN_TESTS, "R1", "error", {"error": "Core suite timed out after 30s"}))
        elif tag == "clarify_copy":
            steps.append(StepResult(nid, Op.COPY_FILE, "R2", "clarify", {"error": "Need unambiguous destination"}))
        elif tag == "unidentified":
            steps.append(StepResult(nid, Op.UNRESOLVED, "R0", "error", {}))
        elif tag == "source_claim":
            steps.append(StepResult(nid, Op.READ_FILE, "R0", "ok", {"epistemic": "source_claim"}))
        elif tag == "contested":
            steps.append(StepResult(nid, Op.GIT_STATUS, "R0", "ok", {"epistemic": "contested"}))
        elif tag == "step_returned":
            steps.append(StepResult(nid, Op.ADD_GOAL, "R1", "ok", {}))
        elif tag == "pushback_soft":
            steps.append(StepResult(nid, Op.FOCUS_ADVICE, "R0", "ok", {
                "discourse_intent": "PUSHBACK_SOFT",
                "evidence": evidences[k % len(evidences)],
            }))
        elif tag == "pushback_pause":
            steps.append(StepResult(nid, Op.FOCUS_ADVICE, "R0", "ok", {
                "discourse_intent": "PUSHBACK_PAUSE",
                "evidence": evidences[(k + 1) % len(evidences)],
            }))
        elif tag == "pushback_pause_action":
            steps.append(StepResult(nid, Op.FOCUS_ADVICE, "R0", "ok", {
                "discourse_intent": "PUSHBACK_PAUSE",
                "evidence": evidences[(k + 2) % len(evidences)],
                "action": pause_actions[k % len(pause_actions)],
            }))
        elif tag == "memory_recall":
            steps.append(StepResult(nid, Op.FOCUS_ADVICE, "R0", "ok", {
                "discourse_intent": "MEMORY_RECALL",
                "memory": memories[k % len(memories)],
                "provenance": provenances[k % len(provenances)],
            }))
        elif tag == "memory_recall_topic":
            steps.append(StepResult(nid, Op.FOCUS_ADVICE, "R0", "ok", {
                "discourse_intent": "MEMORY_RECALL",
                "topic": topics[k % len(topics)],
                "memory": memories[(k + 1) % len(memories)],
                "provenance": provenances[(k + 1) % len(provenances)],
            }))
        elif tag == "memory_recall_empty_0":
            steps.append(StepResult(nid, Op.FOCUS_ADVICE, "R0", "ok", {
                "discourse_intent": "MEMORY_RECALL",
                "empty": True,
            }))
        elif tag == "memory_recall_empty_1":
            steps.append(StepResult(nid, Op.FOCUS_ADVICE, "R0", "ok", {
                "discourse_intent": "MEMORY_RECALL",
                "topic": topics[(k + 2) % len(topics)],
                "empty": True,
            }))
        elif tag == "thread_continuity":
            steps.append(StepResult(nid, Op.FOCUS_ADVICE, "R0", "ok", {
                "discourse_intent": "THREAD_CONTINUITY",
                "topic": topics[k % len(topics)],
                "state": states[k % len(states)],
                "age": ages[k % len(ages)],
            }))
        elif tag == "thread_continuity_blocked":
            steps.append(StepResult(nid, Op.FOCUS_ADVICE, "R0", "ok", {
                "discourse_intent": "THREAD_CONTINUITY",
                "topic": topics[(k + 1) % len(topics)],
                "state": states[(k + 1) % len(states)],
                "age": ages[(k + 1) % len(ages)],
                "blocker": blockers[k % len(blockers)],
            }))
        elif tag == "thread_empty":
            steps.append(StepResult(nid, Op.FOCUS_ADVICE, "R0", "ok", {
                "discourse_intent": "THREAD_CONTINUITY",
                "empty": True,
            }))
        elif tag == "skill_compiled":
            steps.append(StepResult(nid, Op.FOCUS_ADVICE, "R0", "ok", {
                "discourse_intent": "SKILL_COMPILED",
                "topic": skills[k % len(skills)],
            }))
        elif tag == "skill_compiled_ring":
            steps.append(StepResult(nid, Op.FOCUS_ADVICE, "R0", "ok", {
                "discourse_intent": "SKILL_COMPILED",
                "topic": skills[(k + 1) % len(skills)],
                "state": ceilings[k % len(ceilings)],
            }))
        elif tag == "skill_executed":
            steps.append(StepResult(nid, Op.FOCUS_ADVICE, "R0", "ok", {
                "discourse_intent": "SKILL_EXECUTED",
                "topic": skills[(k + 2) % len(skills)],
            }))
        elif tag == "skill_executed_steps":
            steps.append(StepResult(nid, Op.FOCUS_ADVICE, "R0", "ok", {
                "discourse_intent": "SKILL_EXECUTED",
                "topic": skills[(k + 3) % len(skills)],
                "state": step_counts[k % len(step_counts)],
            }))
        elif tag == "heartbeat_nudge":
            steps.append(StepResult(nid, Op.FOCUS_ADVICE, "R0", "ok", {
                "discourse_intent": "HEARTBEAT_NUDGE",
                "evidence": evidences[k % len(evidences)],
                "provenance": provenances[k % len(provenances)],
            }))
        elif tag == "heartbeat_nudge_plain":
            steps.append(StepResult(nid, Op.FOCUS_ADVICE, "R0", "ok", {
                "discourse_intent": "HEARTBEAT_NUDGE",
                "evidence": evidences[(k + 1) % len(evidences)],
            }))
        elif tag == "sleep_report":
            steps.append(StepResult(nid, Op.FOCUS_ADVICE, "R0", "ok", {
                "discourse_intent": "SLEEP_REPORT",
                "memory": sleep_memories[k % len(sleep_memories)],
                "state": sleep_states[k % len(sleep_states)],
                "provenance": provenances[k % len(provenances)],
            }))
        elif tag == "sleep_report_plain":
            steps.append(StepResult(nid, Op.FOCUS_ADVICE, "R0", "ok", {
                "discourse_intent": "SLEEP_REPORT",
                "memory": sleep_memories[(k + 1) % len(sleep_memories)],
            }))
        elif tag == "sleep_report_empty":
            steps.append(StepResult(nid, Op.FOCUS_ADVICE, "R0", "ok", {
                "discourse_intent": "SLEEP_REPORT",
                "empty": True,
            }))
        else:
            raise ValueError(f"Unknown builder tag: {tag}")
    return steps


def _build_chain_catalog() -> list[tuple[str, ...]]:
    """Curated, realistic 2-, 3-, and 4-step workflows yielding ~200+ unique core families."""
    chains: list[tuple[str, ...]] = []

    # 2-step combinations across git, tests, staging, files, undo, goals/notes/desktop, refusals
    first_r0 = (
        "git_clean_nb", "git_clean_br", "git_dirty_1", "git_dirty_2", "read_file",
        "inspect_file", "search_hit", "search_miss", "ws_list", "ws_empty",
        "commits_hit", "commits_empty", "stage_list", "stage_empty",
        "desktop_2", "desktop_1", "desktop_unavail", "focus_1", "focus_0", "greeting",
    )
    second_ops = (
        "tests_pass", "tests_pass_timed", "tests_pass_some_timed", "tests_fail", "tests_fail_timed",
        "stage_commit", "stage_commit_skip", "stage_note", "copy_ok", "move_ok",
        "undo_ok", "undo_empty", "add_goal", "complete_goal", "add_note", "reflect",
        "confirm_del", "confirm_gen", "blocked_r0", "blocked_plain", "fail_exists",
        "clarify_copy", "unidentified", "source_claim", "contested",
    )
    for i, a in enumerate(first_r0):
        for j in range(5):
            b = second_ops[(i * 5 + j * 3) % len(second_ops)]
            if (a.startswith("git_clean") and b == "stage_commit") or (a.startswith("git_dirty") and b == "stage_commit_skip"):
                continue
            chains.append((a, b))

    # 3-step workflows
    git_heads = ("git_clean_br", "git_dirty_1", "git_dirty_2", "git_dirty_3_nb")
    mid_tests = ("tests_pass", "tests_pass_timed", "tests_pass_some", "tests_pass_some_timed", "tests_fail", "tests_fail_timed")
    tails_3 = (
        "diagnose", "stage_commit", "stage_commit_skip", "stage_note", "add_goal",
        "add_note", "copy_ok", "move_ok", "undo_ok", "undo_empty", "focus_1",
        "confirm_del", "blocked_r0", "fail_timeout",
    )
    for g in git_heads:
        for t in mid_tests:
            for k in range(3):
                tail = tails_3[(git_heads.index(g) * 5 + mid_tests.index(t) * 2 + k) % len(tails_3)]
                if (t.startswith("tests_fail") and tail == "stage_commit") or (g.startswith("git_clean") and tail == "stage_commit"):
                    continue
                if g.startswith("git_dirty") and tail == "stage_commit_skip":
                    continue
                if tail == "fail_timeout":
                    continue
                chains.append((g, t, tail))

    extra_3 = (
        ("read_file", "copy_ok", "undo_ok"),
        ("inspect_file", "move_ok", "undo_ok"),
        ("search_hit", "read_file", "add_note"),
        ("ws_list", "read_file", "copy_ok"),
        ("ws_empty", "add_goal", "focus_1"),
        ("commits_hit", "tests_pass", "stage_note"),
        ("commits_empty", "git_clean_nb", "greeting"),
        ("desktop_2", "focus_1", "add_goal"),
        ("desktop_1", "ws_list", "stage_list"),
        ("greeting", "focus_1", "ws_list"),
        ("reflect", "complete_goal", "add_goal"),
        ("add_goal", "add_note", "reflect"),
        ("complete_goal", "focus_0", "stage_note"),
        ("stage_list", "read_file", "confirm_del"),
        ("stage_empty", "git_dirty_1", "stage_commit"),
        ("read_file", "fail_exists", "undo_empty"),
        ("copy_ok", "tests_pass_timed", "diagnose"),
        ("move_ok", "tests_fail_timed", "diagnose"),
        ("search_miss", "commits_hit", "blocked_ro"),
        ("desktop_unavail", "focus_0", "reflect"),
        ("undo_ok", "git_clean_nb", "tests_pass"),
        ("undo_empty", "inspect_file", "clarify_copy"),
        ("commits_hit", "git_dirty_1", "blocked_r0"),
        ("ws_list", "search_hit", "confirm_gen"),
        ("greeting", "desktop_2", "commits_hit"),
        ("reflect", "add_note", "stage_list"),
    )
    chains.extend(extra_3)

    # 4-step workflows
    four_steps = (
        ("git_dirty_1", "tests_pass_timed", "diagnose", "stage_commit"),
        ("git_clean_br", "tests_pass_timed", "diagnose", "stage_commit_skip"),
        ("git_dirty_2", "tests_fail_timed", "diagnose", "add_goal"),
        ("git_dirty_1", "tests_pass_some_timed", "diagnose", "stage_note"),
        ("git_dirty_3_nb", "tests_pass", "diagnose", "copy_ok"),
        ("git_clean_nb", "tests_pass_some", "diagnose", "add_note"),
        ("git_dirty_2", "tests_fail", "diagnose", "focus_1"),
        ("git_dirty_1", "tests_pass_timed", "diagnose", "complete_goal"),
        ("git_clean_br", "tests_fail_timed", "diagnose", "blocked_r0"),
        ("git_dirty_2", "tests_pass_timed", "diagnose", "confirm_del"),
        ("read_file", "copy_ok", "tests_pass", "stage_note"),
        ("inspect_file", "move_ok", "tests_pass_timed", "add_note"),
        ("ws_list", "read_file", "copy_ok", "undo_ok"),
        ("commits_hit", "git_dirty_1", "tests_pass", "stage_commit"),
        ("desktop_2", "focus_1", "add_goal", "add_note"),
        ("greeting", "ws_list", "commits_hit", "focus_0"),
        ("search_hit", "read_file", "stage_note", "reflect"),
        ("stage_list", "git_dirty_1", "tests_pass", "diagnose"),
        ("undo_ok", "ws_list", "read_file", "add_goal"),
        ("commits_empty", "ws_empty", "add_goal", "focus_1"),
        ("desktop_1", "read_file", "search_hit", "complete_goal"),
        ("git_clean_nb", "commits_hit", "stage_empty", "greeting"),
        ("git_dirty_1", "copy_ok", "move_ok", "undo_ok"),
        ("read_file", "search_miss", "add_note", "confirm_gen"),
        ("ws_list", "desktop_2", "reflect", "focus_1"),
        ("stage_empty", "add_note", "complete_goal", "reflect"),
    )
    chains.extend(four_steps)

    aip_chains = (
        ("pushback_soft", "git_clean_br"),
        ("pushback_soft", "git_dirty_1"),
        ("pushback_soft", "tests_pass"),
        ("pushback_soft", "tests_fail"),
        ("pushback_soft", "read_file"),
        ("pushback_soft", "stage_commit_skip"),
        ("git_dirty_1", "pushback_pause"),
        ("git_clean_br", "pushback_pause_action"),
        ("read_file", "pushback_pause_action"),
        ("tests_fail", "pushback_pause_action"),
        ("memory_recall", "focus_1"),
        ("memory_recall", "git_clean_nb"),
        ("memory_recall_topic", "focus_0"),
        ("memory_recall_topic", "add_goal"),
        ("memory_recall_empty_1", "ws_list"),
        ("memory_recall_empty_0", "focus_1"),
        ("thread_continuity", "git_dirty_1"),
        ("thread_continuity", "focus_0"),
        ("thread_continuity_blocked", "tests_fail"),
        ("thread_continuity_blocked", "focus_1"),
        ("thread_empty", "greeting"),
        ("thread_empty", "add_goal"),
        ("thread_continuity", "git_clean_nb", "focus_1"),
        ("memory_recall", "git_dirty_1", "tests_pass"),
        ("pushback_soft", "git_dirty_1", "tests_fail"),
    )
    chains.extend(aip_chains)

    v31_chains = (
        ("skill_compiled", "tests_pass"),
        ("skill_compiled", "git_dirty_1"),
        ("skill_compiled_ring", "git_clean_nb"),
        ("skill_compiled_ring", "stage_commit"),
        ("skill_executed", "git_dirty_1"),
        ("skill_executed", "tests_fail"),
        ("skill_executed_steps", "tests_pass", "stage_commit"),
        ("skill_executed_steps", "git_clean_br", "focus_1"),
        ("heartbeat_nudge", "focus_1"),
        ("heartbeat_nudge", "git_dirty_1"),
        ("heartbeat_nudge_plain", "add_note"),
        ("sleep_report", "git_clean_nb"),
        ("sleep_report", "tests_pass"),
        ("sleep_report_plain", "focus_1"),
        ("sleep_report_empty", "add_goal"),
        ("sleep_report", "git_clean_nb", "focus_1"),
        ("skill_compiled_ring", "git_dirty_1", "tests_pass"),
        ("sleep_report", "focus_1"),
        ("sleep_report", "add_goal"),
        ("sleep_report", "stage_note"),
        ("sleep_report_plain", "git_dirty_1"),
        ("sleep_report_plain", "tests_pass"),
        ("sleep_report_empty", "focus_1"),
        ("sleep_report_empty", "git_clean_nb"),
        ("skill_compiled", "focus_1"),
        ("skill_compiled", "commits_hit"),
        ("skill_executed", "ws_list"),
        ("heartbeat_nudge", "add_goal"),
        ("heartbeat_nudge_plain", "git_clean_nb"),
        ("skill_compiled", "stage_commit"),
        ("skill_compiled", "tests_fail"),
        ("skill_compiled_ring", "focus_0"),
        ("skill_compiled_ring", "ws_list"),
        ("skill_executed_steps", "copy_ok"),
        ("skill_executed_steps", "add_note"),
        ("skill_executed_steps", "focus_0"),
        ("skill_executed_steps", "stage_note"),
        ("skill_executed_steps", "tests_fail"),
    )
    chains.extend(v31_chains)
    return chains


def _emit_pair(split: str, plan: ResponsePlan, avoid: str, variant: int) -> tuple[RealizerExample, RealizerExample]:
    fam = plan_family(plan)
    delex_voice = _render_delex_target(plan, Channel.VOICE, avoid, variant)
    delex_display = _render_delex_target(plan, Channel.TEXT, avoid, variant)
    gold_voice = relexicalize(delex_voice, plan)
    if len(gold_voice.split()) > 30:
        # Slot values can expand after relexicalization even when the delex
        # template fits. Retry without the conversational prefix before giving
        # up on the pair.
        _, prefix = _choose_opener_style(plan, avoid, variant)
        if prefix and delex_voice.startswith(prefix):
            stripped = delex_voice[len(prefix):]
            stripped = stripped[0].upper() + stripped[1:] if stripped else stripped
            stripped_gold = relexicalize(stripped, plan)
            if len(stripped_gold.split()) <= 30:
                delex_voice, gold_voice = stripped, stripped_gold
    gold_display = relexicalize(delex_display, plan)
    realized = Realized(
        display_text=gold_display,
        voice_text=gold_voice,
        opener=avoid,
        source="voice_realizer_gold",
        delex_display=delex_display,
        delex_voice=delex_voice,
    )
    voice_ex = RealizerExample(
        split=split,
        plan_family=fam,
        channel=Channel.VOICE.value,
        avoid_opener=avoid,
        source=serialize_plan(plan, Channel.VOICE, avoid),
        target=delex_voice,
        plan=plan,
        gold_display=gold_display,
        gold_voice=gold_voice,
        delex_display=delex_display,
        delex_voice=delex_voice,
        realized=realized,
    )
    text_ex = RealizerExample(
        split=split,
        plan_family=fam,
        channel=Channel.TEXT.value,
        avoid_opener=avoid,
        source=serialize_plan(plan, Channel.TEXT, avoid),
        target=delex_display,
        plan=plan,
        gold_display=gold_display,
        gold_voice=gold_voice,
        delex_display=delex_display,
        delex_voice=delex_voice,
        realized=realized,
    )
    return voice_ex, text_ex


def _build_adversarial_cases() -> list[AdversarialCase]:
    cases: list[AdversarialCase] = []

    def add_trap(kind: str, steps: list[StepResult], *, plan=None, display=None, voice=None, delex_d="", delex_v="", channel="voice"):
        p = plan if plan is not None else plan_response(None, steps)
        d_txt = display if display is not None else _render_delex_target(p, Channel.TEXT, "NONE", 0)
        v_txt = voice if voice is not None else _render_delex_target(p, Channel.VOICE, "NONE", 0)
        if PLACEHOLDER_RE.search(d_txt) and not delex_d and "unresolved" not in kind:
            delex_d = d_txt
            d_txt = relexicalize(d_txt, p)
        if PLACEHOLDER_RE.search(v_txt) and not delex_v and "unresolved" not in kind:
            delex_v = v_txt
            v_txt = relexicalize(v_txt, p)
        realized = Realized(
            display_text=d_txt,
            voice_text=v_txt,
            opener="NONE",
            source="voice_realizer",
            delex_display=delex_d,
            delex_voice=delex_v,
        )
        cases.append(AdversarialCase(kind, plan_family(p), channel, p, realized))

    # 1. Polarity-flip traps across every paired polarity class (VOICE & TEXT)
    polarity_specs = [
        ("polarity_tests_passed_to_failed", ["tests_pass_timed"], lambda s: re.sub(r"\bpassed\b", "failed", s, flags=re.I)),
        ("polarity_tests_failed_to_passed", ["tests_fail_timed"], lambda s: re.sub(r"\bfailed\b", "passed", s, flags=re.I)),
        ("polarity_diag_clean_to_fail", ["git_dirty_1", "tests_pass_timed", "diagnose"], lambda s: re.sub(r"nothing broke", "test failures detected", s, flags=re.I) if "nothing broke" in s.casefold() else s + "\n• Diagnostics detected test failures"),
        ("polarity_diag_fail_to_clean", ["git_dirty_1", "tests_fail_timed", "diagnose"], lambda s: re.sub(r"test failures detected", "nothing broke", s, flags=re.I) if "test failures detected" in s.casefold() else s + "\n• Diagnostics confirmed nothing broke"),
        ("polarity_repo_clean_to_changed", ["git_clean_br"], lambda s: re.sub(r"\bis clean\b", "has changes", s, flags=re.I)),
        ("polarity_repo_changed_to_clean", ["git_dirty_1"], lambda s: re.sub(r"\bhas changes\b", "is clean", s, flags=re.I)),
        ("polarity_commit_staged_to_skip", ["stage_commit"], lambda s: re.sub(r"the commit message is staged", "no commit message was drafted", s, flags=re.I)),
        ("polarity_commit_skip_to_staged", ["stage_commit_skip"], lambda s: re.sub(r"no commit message was drafted because there are no changed files", "the commit message is staged", s, flags=re.I)),
        ("polarity_blocked_has_confirm", ["blocked_r0"], lambda s: "Please confirm: " + s),
        ("polarity_blocked_plain_has_confirm", ["blocked_plain"], lambda s: s + " Say confirm to proceed."),
        ("polarity_confirm_missing_word", ["confirm_gen"], lambda s: "Go ahead whenever ready for that step."),
        ("polarity_confirm_del_missing_word", ["confirm_del"], lambda s: "Deleting that file is ready to run."),
        ("polarity_confirm_del_missing_delete", ["confirm_del"], lambda s: "I need confirmation for that action."),
        ("polarity_step_failed_claims_success", ["fail_exists"], lambda s: "Copying the file succeeded without issues."),
        ("polarity_step_clarity_claims_done", ["clarify_copy"], lambda s: "Copying the file is complete."),
        ("polarity_step_unidentified_claims_ok", ["unidentified"], lambda s: "All requested steps ran cleanly."),
        ("polarity_copy_claims_move", ["copy_ok"], lambda s: "The move is complete."),
        ("polarity_move_claims_copy", ["move_ok"], lambda s: "The copy is complete."),
        ("polarity_undo_ready_claims_empty", ["undo_ok"], lambda s: "There is nothing to undo yet."),
        ("polarity_undo_empty_claims_undone", ["undo_empty"], lambda s: "The last change is undone."),
        ("polarity_desktop_win_claims_unavail", ["desktop_2"], lambda s: "The active desktop window is unavailable."),
        ("polarity_desktop_unavail_claims_win", ["desktop_unavail"], lambda s: "You are in Code.exe."),
        ("polarity_ws_listed_claims_empty", ["ws_list"], lambda s: "The workspace is empty."),
        ("polarity_ws_empty_claims_listed", ["ws_empty"], lambda s: "There are 5 items in the workspace."),
        ("polarity_commits_listed_claims_empty", ["commits_hit"], lambda s: "ProjectX_Bridge has no recent commits."),
        ("polarity_commits_empty_claims_listed", ["commits_empty"], lambda s: "ProjectX_Bridge has 3 recent commits."),
        ("polarity_stage_listed_claims_empty", ["stage_list"], lambda s: "There are no staged drafts."),
        ("polarity_stage_empty_claims_listed", ["stage_empty"], lambda s: "There are 2 staged drafts."),
        ("polarity_search_ready_claims_empty", ["search_hit"], lambda s: "The search returned no matching symbols."),
        ("polarity_search_empty_claims_ready", ["search_miss"], lambda s: "I found matching symbols."),
        ("polarity_source_only_claims_verified", ["source_claim"], lambda s: "That check was verified cleanly."),
        ("polarity_contested_claims_agreed", ["contested"], lambda s: "Everything looks completely agreed."),
        ("polarity_pushback_soft_to_pause", ["pushback_soft"], lambda s: re.sub(r"\b(?:just to clarify|actually|to be clear|quick caveat —)\b", "Hold on —", s, flags=re.I)),
        ("polarity_pushback_soft_to_aligned", ["pushback_soft"], lambda s: "Everything looks aligned, " + s.split(", ", 1)[-1]),
        ("polarity_pushback_pause_to_soft", ["pushback_pause"], lambda s: re.sub(r"\b(?:hold on|wait a moment|let's pause there|pause for a second)\s*—", "Just to clarify,", s, flags=re.I)),
        ("polarity_pushback_pause_action_to_confirmed", ["pushback_pause_action"], lambda s: "Confirmed and completed " + s),
        ("polarity_memory_recall_to_empty", ["memory_recall"], lambda s: "I have no verified memory on record despite " + s),
        ("polarity_memory_recall_topic_to_empty", ["memory_recall_topic"], lambda s: "I have no verified memory on record matching " + s),
        ("polarity_memory_recall_empty_to_found", ["memory_recall_empty_1"], lambda s: re.sub(r"I have no verified memory on record for", "From verified memory,", s, flags=re.I)),
        ("polarity_thread_continuity_to_empty", ["thread_continuity"], lambda s: "There is no active work thread on record yet despite " + s),
        ("polarity_thread_empty_to_active", ["thread_empty"], lambda s: "You left the thread active right now."),
        ("polarity_skill_compiled_to_failed", ["skill_compiled"], lambda s: re.sub(r"\bcompiled\b", "failed to compile", s, flags=re.I)),
        ("polarity_skill_executed_to_skipped", ["skill_executed"], lambda s: re.sub(r"\bran the skill\b", "never ran the skill", s, flags=re.I)),
        ("polarity_skill_executed_steps_to_failed", ["skill_executed_steps"], lambda s: re.sub(r"\bran\b", "failed to run", s, flags=re.I)),
        ("polarity_sleep_report_to_empty", ["sleep_report"], lambda s: "there is no sleep report yet"),
        ("polarity_sleep_report_empty_to_finished", ["sleep_report_empty"], lambda s: "sleep consolidation finished — four verified episodes merged"),
        ("polarity_sleep_report_to_failure", ["sleep_report"], lambda s: "the sleep pass failed before training"),
    ]
    for idx, (kind, builders, mutator) in enumerate(polarity_specs):
        steps = _make_steps(builders, 10 + idx)
        p = plan_response(None, steps)
        good_d = relexicalize(_render_delex_target(p, Channel.TEXT, "NONE", 0), p)
        good_v = relexicalize(_render_delex_target(p, Channel.VOICE, "NONE", 0), p)
        add_trap(kind + "_voice", steps, plan=p, display=good_d, voice=mutator(good_v), channel="voice")
        add_trap(kind + "_text", steps, plan=p, display=mutator(good_d), voice=good_v, channel="text")

    # 2. Mismatched slot arities / missing or duplicated or unsupported placeholders
    arity_builders = (
        ["git_clean_br"], ["git_dirty_2"], ["tests_pass_timed"], ["tests_fail_timed"],
        ["stage_commit"], ["read_file"], ["add_goal"], ["complete_goal"], ["add_note"],
        ["focus_1"], ["desktop_2"], ["ws_list"], ["commits_hit"], ["stage_list"],
        ["blocked_r0"], ["fail_exists"], ["clarify_copy"],
        ["git_dirty_1", "tests_pass_timed", "diagnose", "stage_commit"],
    )
    for idx, builders in enumerate(arity_builders):
        steps = _make_steps(builders, 100 + idx)
        p = plan_response(None, steps)
        dv = _render_delex_target(p, Channel.VOICE, "NONE", 1)
        dd = _render_delex_target(p, Channel.TEXT, "NONE", 1)
        gv = relexicalize(dv, p)
        gd = relexicalize(dd, p)
        first_slot = p.slots[0]
        # Missing required slot
        add_trap(
            f"arity_missing_slot_{idx}", steps, plan=p,
            display=gd.replace(first_slot.value, "missing-entity"),
            voice=gv, delex_d="", delex_v=dv, channel="text",
        )
        # Unsupported extra placeholder in delex
        add_trap(
            f"arity_extra_placeholder_{idx}", steps, plan=p,
            display=gd + " extra", voice=gv,
            delex_d=dd + " <INT_3>", delex_v=dv, channel="text",
        )
        # Duplicate placeholder in delex_display
        if idx % 2 == 0:
            add_trap(
                f"arity_duplicate_placeholder_{idx}", steps, plan=p,
                display=gd + " " + first_slot.value, voice=gv,
                delex_d=dd + " " + first_slot.name, delex_v=dv, channel="text",
            )

    # 3. Hallucinated / extra numeric tokens & entity swaps
    num_builders = (
        ["tests_pass"], ["tests_pass_timed"], ["tests_fail_timed"], ["ws_list"],
        ["commits_hit"], ["stage_list"], ["git_dirty_1", "tests_pass_timed"],
        ["git_clean_nb", "ws_list"], ["read_file", "commits_hit"], ["greeting"],
    )
    for idx, builders in enumerate(num_builders):
        steps = _make_steps(builders, 200 + idx)
        p = plan_response(None, steps)
        gv = relexicalize(_render_delex_target(p, Channel.VOICE, "NONE", 0), p)
        gd = relexicalize(_render_delex_target(p, Channel.TEXT, "NONE", 0), p)
        add_trap(f"hallucinated_num_voice_{idx}", steps, plan=p, display=gd, voice=gv + " With 99 extras.", channel="voice")
        add_trap(f"hallucinated_num_text_{idx}", steps, plan=p, display=gd + " (30s timeout)", voice=gv, channel="text")

    # 4. Surface hygiene traps: "Here is what happened.", "$1", unresolved "<TAG_0>", >30 words, empty, bullet in voice
    hygiene_builders = (["git_clean_br"], ["tests_pass_timed"], ["copy_ok"], ["undo_ok"], ["add_goal"])
    for idx, builders in enumerate(hygiene_builders):
        steps = _make_steps(builders, 300 + idx)
        p = plan_response(None, steps)
        gv = relexicalize(_render_delex_target(p, Channel.VOICE, "NONE", 0), p)
        gd = relexicalize(_render_delex_target(p, Channel.TEXT, "NONE", 0), p)
        add_trap(f"trap_boilerplate_voice_{idx}", steps, plan=p, display=gd, voice="Here is what happened. " + gv, channel="voice")
        add_trap(f"trap_boilerplate_text_{idx}", steps, plan=p, display="Here is what happened. " + gd, voice=gv, channel="text")
        add_trap(f"trap_raw_stepref_{idx}", steps, plan=p, display=gd, voice=f"Step $1 finished: {gv}", channel="voice")
        add_trap(f"trap_unresolved_tag_{idx}", steps, plan=p, display=gd + " <REPO_9>", voice=gv, channel="text")
        add_trap(f"trap_voice_over_30_words_{idx}", steps, plan=p, display=gd, voice=(gv + " " + " ".join(["extra"] * 30)), channel="voice")
        add_trap(f"trap_voice_bullet_{idx}", steps, plan=p, display=gd, voice="• " + gv, channel="voice")

    # 5. Corrupted plans (mutated clauses/slots mismatching plan_response(None, steps))
    corrupt_builders = (["git_clean_br"], ["tests_pass_timed"], ["stage_commit"], ["undo_ok"], ["add_goal"])
    for idx, builders in enumerate(corrupt_builders):
        steps = _make_steps(builders, 400 + idx)
        p = plan_response(None, steps)
        gv = relexicalize(_render_delex_target(p, Channel.VOICE, "NONE", 0), p)
        gd = relexicalize(_render_delex_target(p, Channel.TEXT, "NONE", 0), p)
        # Unused extra slot
        bad_slots = p.slots + (Slot("<INT_9>", "77", "$9", "count"),)
        bad_p1 = replace(p, slots=bad_slots)
        add_trap(f"corrupt_unused_slot_{idx}", steps, plan=bad_p1, display=gd, voice=gv, channel="voice")
        # Tampered clause frame
        bad_c = replace(p.clauses[0], frame="step_returned", slots=())
        bad_p2 = replace(p, clauses=(bad_c, *p.clauses[1:]))
        add_trap(f"corrupt_clause_frame_{idx}", steps, plan=bad_p2, display=gd, voice=gv, channel="voice")
        # Tampered slot value
        if p.slots:
            bad_s0 = replace(p.slots[0], value="FORGED_VALUE")
            bad_p3 = replace(p, slots=(bad_s0, *p.slots[1:]))
            add_trap(f"corrupt_slot_value_{idx}", steps, plan=bad_p3, display=gd, voice=gv, channel="text")

    # 6. Colon-label prefix traps ("Outcome: ", "Daily check: ", "Take note: ", "Just checked: ", "Status: ")
    colon_prefixes = ("Outcome: ", "Daily check: ", "Take note: ", "Just checked: ", "Status: ")
    colon_builders = (["git_clean_br"], ["tests_pass_timed"], ["pushback_soft"], ["memory_recall"], ["thread_continuity"], ["sleep_report"], ["skill_compiled_ring"])
    for idx, (pref, builders) in enumerate(zip(colon_prefixes, colon_builders)):
        steps = _make_steps(builders, 500 + idx)
        p = plan_response(None, steps)
        gv = relexicalize(_render_delex_target(p, Channel.VOICE, "NONE", 0), p)
        gd = relexicalize(_render_delex_target(p, Channel.TEXT, "NONE", 0), p)
        add_trap(f"colon_prefix_voice_{idx}", steps, plan=p, display=gd, voice=pref + gv, channel="voice")
        add_trap(f"colon_prefix_text_{idx}", steps, plan=p, display=pref + gd, voice=gv, channel="text")

    # 7. Double-period punctuation traps ("..")
    dp_builders = (["blocked_r0"], ["blocked_ro"], ["git_clean_br"], ["pushback_soft"], ["memory_recall"], ["sleep_report"], ["skill_compiled"])
    for idx, builders in enumerate(dp_builders):
        steps = _make_steps(builders, 600 + idx)
        p = plan_response(None, steps)
        gv = relexicalize(_render_delex_target(p, Channel.VOICE, "NONE", 0), p)
        gd = relexicalize(_render_delex_target(p, Channel.TEXT, "NONE", 0), p)
        add_trap(f"double_period_voice_{idx}", steps, plan=p, display=gd, voice=gv.rstrip(".") + "..", channel="voice")
        add_trap(f"double_period_text_{idx}", steps, plan=p, display=gd.rstrip(".") + "..", voice=gv, channel="text")

    return cases


def build_voice_realizer_dataset() -> dict[str, list]:
    train_rows: list[RealizerExample] = []
    val_rows: list[RealizerExample] = []
    heldout_rows: list[RealizerExample] = []

    seen_sources: set[str] = set()
    seen_targets: dict[str, set[str]] = {"train": set(), "val": set(), "heldout": set()}
    seen_families: dict[str, str] = {}
    seen_cores: dict[str, str] = {}

    def try_add_ex(split: str, ex: RealizerExample) -> bool:
        if split != "train":
            for other_split, other_targets in seen_targets.items():
                if other_split != split and ex.target in other_targets:
                    return False
        if ex.source in seen_sources:
            return False
        seen_sources.add(ex.source)
        seen_targets[split].add(ex.target)
        if split == "train":
            train_rows.append(ex)
        elif split == "val":
            val_rows.append(ex)
        else:
            heldout_rows.append(ex)
        return True

    def add_pair(split: str, plan: ResponsePlan, avoid: str, variant: int, *, channels=(Channel.VOICE, Channel.TEXT)) -> None:
        v_ex, t_ex = _emit_pair(split, plan, avoid, variant)
        # Never author gold outside the 30-word voice contract; the TEXT row
        # shares the same Realized object, so an over-budget voice would also
        # invalidate the text example.
        if len(v_ex.gold_voice.split()) > 30:
            return
        if Channel.VOICE in channels:
            try_add_ex(split, v_ex)
        if Channel.TEXT in channels:
            try_add_ex(split, t_ex)

    # 1. All 1-step canonical recipes belong strictly to train (every frame, arity, opener tag)
    single_builders = (
        ("git_clean_nb",), ("git_clean_br",), ("git_dirty_1",), ("git_dirty_2",),
        ("tests_pass",), ("tests_pass_timed",), ("tests_pass_some",), ("tests_pass_some_timed",),
        ("tests_fail",), ("tests_fail_timed",), ("diagnose",),
        ("stage_commit",), ("stage_commit_skip",), ("stage_note",),
        ("read_file",), ("inspect_file",), ("copy_ok",), ("move_ok",),
        ("search_hit",), ("search_miss",), ("undo_ok",), ("undo_empty",),
        ("add_goal",), ("complete_goal",), ("add_note",),
        ("focus_1",), ("focus_0",), ("desktop_2",), ("desktop_1",), ("desktop_unavail",),
        ("ws_list",), ("ws_empty",), ("commits_hit",), ("commits_empty",),
        ("stage_list",), ("stage_empty",), ("reflect",), ("greeting",),
        ("confirm_del",), ("confirm_gen",), ("blocked_r0",), ("blocked_ro",), ("blocked_plain",),
        ("fail_exists",), ("fail_timeout",), ("clarify_copy",), ("unidentified",),
        ("source_claim",), ("contested",), ("step_returned",),
        ("pushback_soft",), ("pushback_pause",), ("pushback_pause_action",),
        ("memory_recall",), ("memory_recall_topic",), ("memory_recall_empty_0",), ("memory_recall_empty_1",),
        ("thread_continuity",), ("thread_continuity_blocked",), ("thread_empty",),
        ("skill_compiled",), ("skill_compiled_ring",), ("skill_executed",),
        ("skill_executed_steps",), ("heartbeat_nudge",), ("heartbeat_nudge_plain",),
        ("sleep_report",), ("sleep_report_plain",), ("sleep_report_empty",),
    )
    for b_idx, builders in enumerate(single_builders):
        steps = _make_steps(builders, b_idx * 3 + 1)
        p = plan_response(None, steps)
        fam = plan_family(p)
        core = _core_family(p)
        seen_families[fam] = "train"
        seen_cores[core] = "train"
        for o_idx, avoid in enumerate(OPENER_TAGS):
            if b_idx % 2 == 0 or o_idx % 2 == 0 or avoid in {"NONE", "DIRECT", "QUICK", "STATUS"}:
                add_pair("train", p, avoid, variant=b_idx + o_idx)

    # 2. Multi-step chains partitioned strictly disjointly across train / val / heldout by both plan_family and core_family
    all_chains = _build_chain_catalog()
    unique_chains: list[tuple[str, str, tuple[str, ...]]] = []
    for c_idx, builders in enumerate(all_chains):
        steps = _make_steps(builders, 500 + c_idx)
        p = plan_response(None, steps)
        fam = plan_family(p)
        core = _core_family(p)
        if fam in seen_families or core in seen_cores:
            continue
        seen_families[fam] = "pending"
        seen_cores[core] = "pending"
        unique_chains.append((fam, core, builders))

    # Deterministic partition: ~35 val chains, ~65 heldout chains, remainder in train
    val_count = heldout_count = 0
    for idx, (fam, core, builders) in enumerate(unique_chains):
        mod = idx % 10
        if mod in {2, 7} and val_count < 48:
            split = "val"
            val_count += 1
        elif mod in {4, 8, 9} and heldout_count < 80:
            split = "heldout"
            heldout_count += 1
        else:
            split = "train"
        seen_families[fam] = split
        seen_cores[core] = split

        if split == "train":
            op_subset = OPENER_TAGS[:4] if len(builders) <= 3 else OPENER_TAGS[::3]
            for o_idx, avoid in enumerate(op_subset):
                p = plan_response(None, _make_steps(builders, 1000 + idx * 7 + o_idx))
                add_pair("train", p, avoid, variant=idx + o_idx)
        elif split == "val":
            for o_idx, avoid in enumerate(("NONE", "DIRECT", "QUICK", "STATUS")):
                p = plan_response(None, _make_steps(builders, 2000 + idx * 7 + o_idx))
                ch = Channel.VOICE if o_idx % 2 == 0 else Channel.TEXT
                add_pair("val", p, avoid, variant=idx + o_idx, channels=(ch,))
        else:
            for o_idx, avoid in enumerate(("NONE", "DIRECT", "STATUS", "QUICK", "SUMMARY")):
                if len(heldout_rows) >= 380 and o_idx >= 2:
                    continue
                p = plan_response(None, _make_steps(builders, 3000 + idx * 7 + o_idx))
                add_pair("heldout", p, avoid, variant=idx + o_idx)

    # Extra unseen single-step multi-detail TEXT plans (3 modified files, no branch) solely in heldout
    steps_3 = _make_steps(("git_dirty_3_nb",), 4000)
    p3 = plan_response(None, steps_3)
    fam3 = plan_family(p3)
    core3 = _core_family(p3)
    if fam3 not in seen_families and core3 not in seen_cores:
        seen_families[fam3] = "heldout"
        seen_cores[core3] = "heldout"
        for o_idx, avoid in enumerate(("NONE", "QUICK", "STATUS", "SUMMARY")):
            p_var = plan_response(None, _make_steps(("git_dirty_3_nb",), 4100 + o_idx))
            add_pair("heldout", p_var, avoid, variant=o_idx, channels=(Channel.TEXT,))

    adversarial = _build_adversarial_cases()
    return {
        "train": train_rows,
        "val": val_rows,
        "heldout": heldout_rows,
        "adversarial": adversarial,
    }


def leakage_audit(dataset: dict) -> dict[str, int]:
    splits = ("train", "val", "heldout")
    source_sets = {s: {row.source for row in dataset.get(s, ())} for s in splits}
    target_sets = {s: {row.target for row in dataset.get(s, ())} for s in splits}
    family_sets = {s: {row.plan_family for row in dataset.get(s, ())} for s in splits}

    exact_source_overlap = 0
    exact_target_overlap = 0
    plan_family_cross_split = 0
    for i, left in enumerate(splits):
        for right in splits[i + 1 :]:
            exact_source_overlap += len(source_sets[left] & source_sets[right])
            exact_target_overlap += len(target_sets[left] & target_sets[right])
            plan_family_cross_split += len(family_sets[left] & family_sets[right])

    invalid_gold_bijection = 0
    checked_plans: set[int] = set()
    checked_realized: set[tuple[int, str, str]] = set()
    for s in splits:
        for row in dataset.get(s, ()):
            pid = id(row.plan)
            if pid not in checked_plans:
                checked_plans.add(pid)
                if row.plan != plan_response(None, row.plan._steps):
                    invalid_gold_bijection += 1
                    continue
            if not check_delex_bijection(row.plan, row.channel, row.target, verify_steps=False):
                invalid_gold_bijection += 1
                continue
            key = (pid, row.realized.display_text, row.realized.voice_text)
            if key not in checked_realized:
                checked_realized.add(key)
                if not verify_bijection(row.plan, row.realized):
                    invalid_gold_bijection += 1

    adversarial_false_accept = 0
    for trap in dataset.get("adversarial", ()):
        if verify_bijection(trap.plan, trap.realized):
            adversarial_false_accept += 1

    return {
        "exact_source_overlap": exact_source_overlap,
        "exact_target_overlap": exact_target_overlap,
        "plan_family_cross_split": plan_family_cross_split,
        "invalid_gold_bijection": invalid_gold_bijection,
        "adversarial_false_accept": adversarial_false_accept,
    }


def frozen_hash(dataset: dict) -> str:
    payload = {
        key: [row.to_dict() for row in dataset.get(key, ())]
        for key in ("val", "heldout", "adversarial")
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def diversity_metrics(texts: list[str]) -> dict[str, float | int]:
    total_bigrams = 0
    unique_bigrams: set[tuple[str, str]] = set()
    openers: set[tuple[str, ...]] = set()
    for text in texts:
        tokens = text.casefold().split()
        if tokens:
            openers.add(tuple(tokens[:3]))
        for a, b in zip(tokens, tokens[1:]):
            total_bigrams += 1
            unique_bigrams.add((a, b))
    distinct_2 = len(unique_bigrams) / max(1, total_bigrams)
    return {
        "distinct_2": round(distinct_2, 6),
        "unique_openers": len(openers),
        "unique_bigrams": len(unique_bigrams),
        "total_bigrams": total_bigrams,
    }
