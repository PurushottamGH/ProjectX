"""The self-built Native Mind.

No cloud, no borrowed model, no pretrained weights: just verified local state,
a hybrid retriever, and careful language. It answers in 1-3 spoken sentences,
cites only what it can see, and routes every proposed mutation through
``blast_gate.py`` before Ring 0 hears about it.

When it genuinely does not understand, it asks one short question and learns.
"""

from __future__ import annotations

import os
import re
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

from xaip_bridge.code_inspector import CodeInspector, format_diff, format_file_view
from xaip_bridge.fuzzy_router import (
    ActionPlan,
    ConversationState,
    FuzzyRouter,
    KILL,
    SHELL,
)
from xaip_bridge.micro_cortex import MicroCortex, UNKNOWN_ABSTAIN
from xaip_bridge.plan_ir import Op
from xaip_bridge.routing_v2 import decide_intent, unsafe_operator
from xaip_bridge.workspace_policy import protected_path
from xaip_bridge.win32_context import foreground_window

CREATE_NO_WINDOW = 0x08000000
WORKSPACE_COMMANDS = re.compile(
    r"^(?:copy|move|rename|inspect|list|undo|delete|remove|erase|rm|kill|run|shell|"
    r"powershell|format|preview)\b",
    re.I,
)
POLITE = re.compile(
    r"^(?:i\s+want\s+(?:it|you)\s+to|i'?d\s+like\s+you\s+to|please|just|can\s+you|could\s+you)\s+",
    re.I,
)


@dataclass
class MindReply:
    reply: str
    intent: str
    ring: str = "R0"
    executed: bool = False
    status: str = "ok"
    plan: ActionPlan | None = None
    tx_id: str | None = None
    needs_teach: bool = False
    source: str = ""


GREETING = re.compile(
    r"^(?:hello|hi|hey|heya|yo|howdy|good\s+(?:morning|afternoon|evening))\b", re.I
)
HOW_ARE_YOU = re.compile(r"\bhow\s+(?:are|r)\s+(?:you|u)\b", re.I)
IDENTITY = re.compile(r"\bwho\s+are\s+you\b|\bwhat\s+are\s+you\b|\byour\s+name\b", re.I)
CAPABILITY = re.compile(
    r"\bwhat\s+can\s+you\s+do\b|\bwhat\s+do\s+you\s+do\b|\bwhat\s+are\s+you\s+able\b", re.I
)

ADD_GOAL = re.compile(
    r"^(?:add|set|create|new)\s+(?:a\s+)?goal\s*[:\-]?\s*(.+)$|^goal\s*[:\-]\s*(.+)$", re.I
)
REMIND = re.compile(r"^remind\s+me\s+to\s+(.+)$", re.I)
NOTE = re.compile(r"^remember\s+(?:that\s+)?(.+)$|^note\s*[:\-]\s*(.+)$", re.I)
QUERY_GOALS = re.compile(
    r"\bwhat\s+(?:are|r)\s+my\s+goals\b|\bmy\s+goals\b|\bwhat'?s\s+on\s+my\s+plate\b|"
    r"\blist\s+(?:my\s+)?goals\b|\bshow\s+(?:my\s+)?goals\b",
    re.I,
)
QUERY_NOTES = re.compile(
    r"\bwhat\s+do\s+you\s+remember\s+about\s+(.+)$|\bsearch\s+(?:my\s+)?notes\s+for\s+(.+)$",
    re.I,
)
TIMELINE = re.compile(
    r"\bwhat\s+did\s+i\s+(?:work\s+on|do)\b|\bwhat\s+have\s+i\s+(?:done|been\s+doing)\b|"
    r"\bmy\s+timeline\b",
    re.I,
)
FOCUS = re.compile(
    r"\bwhat\s+should\s+i\s+(?:focus\s+on|do|work\s+on|start\s+with)\b|\bwhat\s+next\b|"
    r"\bwhere\s+should\s+i\s+start\b|\bwhat'?s\s+next\b",
    re.I,
)
REFLECT = re.compile(
    r"\breflect(?:\s+on\s+my\s+work)?\b|\brun\s+wake[-\s]?sleep\b|"
    r"\bwake[-\s]?sleep\b|\bwhat\s+did\s+i\s+(?:accomplish|achieve|get\s+done)\b|"
    r"\bwhat\s+have\s+i\s+accomplished\b|\bsummari[sz]e\s+my\s+(?:recent\s+)?"
    r"(?:sessions?|work|progress)\b|\bdid\s+i\s+miss\s+anything\b",
    re.I,
)
REPOS_WATCHING = re.compile(
    r"\bwhat\s+(?:repos?|projects?)\s+are\s+you\s+watching\b|"
    r"\bwhat\s+are\s+you\s+watching\b|\bmy\s+watched\s+(?:repos?|projects?)\b|"
    r"\blist\s+(?:my\s+)?watched\s+(?:repos?|projects?)\b",
    re.I,
)
REPOS_STATUS = re.compile(
    r"\bgit\s+status\b|\bare\s+my\s+(?:repos?|projects?)\s+clean\b|"
    r"\bwhat'?s\s+dirty\b|\bdirty\s+right\s+now\b|"
    r"\bstatus\s+across\s+my\s+(?:projects?|repos?)\b|"
    r"\bacross\s+my\s+(?:projects?|repos?)\b",
    re.I,
)
REPOS_COMMITS = re.compile(
    r"\bwhat\s+did\s+i\s+commit\b|\brecent\s+commits?\b|\bcommits?\s+recently\b",
    re.I,
)
REPOS_DIFF = re.compile(
    r"\bwhat\s+(?:has\s+)?changed\s+in\s+(.+)$|"
    r"\bshow\s+(?:me\s+)?(?:the\s+)?diff\s+(?:in|for)\s+(.+)$|"
    r"\bdiff\s+(?:the\s+)?(.+?)(?:\s+(?:repo|project))?$",
    re.I,
)
READ_REPO_FILE = re.compile(
    r"^(?:read|show|view|display|open|inspect)\s+(.+?)\s+(?:in|from)\s+"
    r"([A-Za-z0-9_. -]+?)(?:\s+lines?\s+(\d+)(?:\s*-\s*(\d+))?)?$",
    re.I,
)
REPOS_SEARCH = re.compile(
    r"\s*\bsearch\s+(?:across|in)\s+(?:my\s+)?(?:projects?|repos?)\s+for\s+(.+)$",
    re.I,
)
CHECK_PROJECT = re.compile(
    r"^(?:check|status\s+of|what'?s\s+the\s+status\s+of|how'?s|how\s+is)\s+(.+?)$",
    re.I,
)
WATCH_ADD = re.compile(
    r"^watch\s+(?:the\s+)?(?:repo(?:sitory)?\s+)?(.+?)\s+"
    r"(?:(read[- ]only)\s+)?(?:at|in)\s+(.+)$",
    re.I,
)
APPROVE_ALIAS = re.compile(
    r"^(?:yes[,\s]+)?approve(?:\s+(?:the\s+)?alias)?(?:\s+([A-Za-z0-9 _.-]+))?$",
    re.I,
)
COMPLETE_GOAL_NUMBER = re.compile(
    r"^(?:complete|finish|mark)\s+goal\s+#?(\d+)(?:\s+(?:as\s+)?done)?$",
    re.I,
)
SNOOZE = re.compile(
    r"^(?:snooze|mute)\s*(?:the\s+)?(?:reminders?|nudges?|notifications?|alerts?|check-?ins?)?$",
    re.I,
)
CONFIRM_FOLLOWUP = re.compile(
    r"^\s*(?:yes|yeah|yep|sure|ok(?:ay)?|do\s+it|go\s+ahead|confirm(?:ed)?|"
    r"approve(?:\s+(?:the\s+)?alias)?|mark\s+(?:it|that)\s+(?:as\s+)?done)\b",
    re.I,
)
COMPLETION = re.compile(
    r"^(?:i\s+)?(?:just\s+)?(?:finished|completed|wrapped\s+up|done\s+with)\b\s*(.*)$|"
    r"^mark\s+(.+?)\s+(?:as\s+)?done$",
    re.I,
)
EXPLAIN = re.compile(
    r"^(?:explain|summari[sz]e|describe|read|what'?s\s+in|what\s+is\s+in|tell\s+me\s+about)\s+(.+)$",
    re.I,
)
CLAUSE_SPLIT = re.compile(r"\s*[\u2014\u2013]\s*|\s+-\s+|\s+and\s+then\s+", re.I)

CANCEL_WORDS = re.compile(
    r"^\s*(?:cancel|never\s*mind|nevermind|skip|forget\s+it|stop|no)\b", re.I
)


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip()).strip(" .!?")


class NativeMind:
    def __init__(
        self,
        memory,
        retriever,
        root,
        *,
        gate=None,
        dispatch=None,
        desktop=None,
        router=None,
        registry=None,
        wake=None,
        micro=None,
    ):
        self.memory = memory
        self.retriever = retriever
        self.root = Path(root)
        self.gate = gate
        self.dispatch = dispatch
        self.desktop = desktop
        self.router = router or FuzzyRouter(self.root, memory=memory)
        self.registry = registry
        self.wake = wake
        self.micro = micro
        self.inspector = CodeInspector(registry) if registry is not None else None
        self.last_reflection_digest: dict | None = None
        self.last_micro_prediction = None

    # -- entry -----------------------------------------------------------
    @staticmethod
    def is_exact_query(raw: str) -> bool:
        return any(pattern.fullmatch(_clean(raw)) for pattern in (QUERY_GOALS, QUERY_NOTES, TIMELINE))

    def respond(self, text: str, state: ConversationState, *, neural=True) -> MindReply | None:
        raw = (text or "").strip()
        if not raw:
            return None
        if state.pending_micro_clarification:
            outcome = self.try_micro_followup(raw, state)
            if outcome is not None:
                return outcome
        if state.pending_reflection_action:
            # A reflection/alias confirmation is never sticky: only a genuine
            # yes/no consumes it, and any real request releases the turn.
            outcome = self.try_reflection_followup(raw, state)
            if outcome is not None:
                return outcome
        if state.pending_teach_utterance:
            # Only a genuine teaching answer consumes this turn; otherwise the
            # question is disarmed and the same turn routes normally.
            outcome = self.try_teach(raw, state)
            if outcome is not None:
                return outcome

        learned = self.memory.phrase_for(raw)
        if learned:
            plan = self._resolve_command(learned, state)
            if plan is not None:
                return self._execute(plan, state, "learned phrase")
        safe = unsafe_operator(raw)
        if safe:
            return self._micro_unsafe(raw, state)
        # These intents have no neural label or are exact meta queries.
        if self.is_exact_query(raw):
            return self._clause(_clean(raw), state)
        plan = self.router.exact_command(raw, state)
        if plan is not None:
            return self._execute(plan, state, plan.intent)
        if neural:
            routed = self._micro_route(raw, state)
            if routed is not None:
                return routed

        replies: list[str] = []
        intents: list[str] = []
        rings: list[str] = []
        executed = False
        status = "ok"

        for clause in CLAUSE_SPLIT.split(raw):
            clause = _clean(clause)
            if not clause:
                continue
            outcome = self._clause(clause, state)
            if outcome is None:
                continue
            replies.append(outcome.reply)
            intents.append(outcome.intent)
            rings.append(outcome.ring)
            executed = executed or outcome.executed
            if outcome.status != "ok":
                status = outcome.status

        if not replies:
            return self._unknown(raw, state)

        reply = " ".join(part for part in replies if part)
        intent = "+".join(intents)
        ring = max(rings, key=lambda item: {"R0": 0, "R1": 1, "R2": 2, "R3": 3}.get(item, 0))
        self.memory.log_corpus(raw, intent, ring, reply, verified=executed and status == "ok",
                               outcome=status)
        return MindReply(reply, intent, ring=ring, executed=executed, status=status)

    # -- single intent ---------------------------------------------------
    def _clause(self, clause: str, state: ConversationState) -> MindReply | None:
        if REFLECT.search(clause):
            return self.reflect(state)

        if REPOS_WATCHING.search(clause):
            return self._repos_watching()

        match = WATCH_ADD.match(clause)
        if match:
            name = _clean(match.group(1) or "")
            path = (match.group(3) or "").strip().strip('"').strip("'")
            path_shaped = bool(
                re.match(r"^(?:[A-Za-z]:[\\/]|\\\\|~[\\/]|\.{0,2}[\\/])", path)
                or "\\" in path
                or "/" in path
            )
            if path_shaped:
                return self._watch_add(name, path, True)

        match = REPOS_SEARCH.search(clause)
        if match:
            return self._repos_search(_clean(match.group(1)))

        if REPOS_COMMITS.search(clause):
            return self._repos_commits(clause)

        match = REPOS_DIFF.search(clause)
        if match:
            name = _clean(next((group for group in match.groups() if group), ""))
            name = re.sub(r"\s+(?:repo|project)\s*$", "", name, flags=re.I).strip("`'\" ")
            return self._repos_diff(name)

        match = READ_REPO_FILE.match(clause)
        if match:
            path = _clean(match.group(1) or "").strip("`'\" ")
            name = _clean(match.group(2) or "").strip("`'\" ")
            start = int(match.group(3) or 1)
            end = int(match.group(4) or start)
            outcome = self._repos_read(name, path, start, end)
            if outcome is not None:
                return outcome

        if REPOS_STATUS.search(clause):
            return self._repos_status()

        match = CHECK_PROJECT.match(clause)
        if match:
            outcome = self._check_project(_clean(match.group(1)))
            if outcome is not None:
                return outcome

        match = APPROVE_ALIAS.match(clause)
        if match:
            return self._approve_alias(_clean(match.group(1) or "") or None)

        if SNOOZE.match(clause):
            return self._snooze()

        match = COMPLETE_GOAL_NUMBER.match(clause)
        if match:
            return self._complete_goal_number(int(match.group(1)))

        if QUERY_GOALS.search(clause):
            return self._query_goals()

        if QUERY_NOTES.search(clause):
            match = QUERY_NOTES.search(clause)
            topic = _clean(match.group(1) or match.group(2) or "")
            return self._query_notes(topic)

        if TIMELINE.search(clause):
            return self._timeline()

        if COMPLETION.match(clause):
            return self._completion(clause, state)

        match = ADD_GOAL.match(clause)
        if match:
            return self._add_goal(_clean(match.group(1) or match.group(2) or ""))

        match = REMIND.match(clause)
        if match:
            return self._add_goal(_clean(match.group(1)))

        match = NOTE.match(clause)
        if match:
            return self._remember(_clean(match.group(1) or match.group(2) or ""))

        if FOCUS.search(clause):
            return MindReply(self._focus(state), "focus")

        match = EXPLAIN.match(clause)
        if match:
            return self._explain(_clean(match.group(1)))

        if HOW_ARE_YOU.search(clause):
            return self._how_are_you()

        if IDENTITY.search(clause):
            return self._identity()

        if CAPABILITY.search(clause):
            return self._capability()

        greeting = GREETING.match(clause)
        if greeting:
            remainder = _clean(clause[greeting.end() :])
            if not remainder or len(remainder.split()) <= 3:
                return self._greeting()

        return None

    # -- A. presence ------------------------------------------------------
    def _workspace_name(self) -> str:
        return self.root.name or str(self.root)

    def _goal_phrase(self) -> str:
        active = self.memory.active_goals()
        count = len(active)
        if count == 0:
            return "no active goals yet"
        if count == 1:
            return f"1 active goal, '{active[0].title}'"
        return f"{count} active goals, starting with '{active[0].title}'"

    def _greeting(self) -> MindReply:
        return MindReply(
            f"Hey. I'm here with you in {self._workspace_name()} - {self._goal_phrase()}. "
            "What do you want to move first?",
            "greeting",
        )

    def _how_are_you(self) -> MindReply:
        active = self.memory.active_goals()
        state = (
            f"You have {len(active)} active goal{'s' if len(active) != 1 else ''}."
            if active
            else "Your goal list is clear right now."
        )
        return MindReply(
            f"I'm steady and fully local - nothing leaves this machine. {state} "
            f"The workspace {self._workspace_name()} is open when you are.",
            "wellbeing",
        )

    def _identity(self) -> MindReply:
        return MindReply(
            "I'm ProjectX - your own build, running entirely on this machine. "
            "No cloud, no borrowed model. I keep your goals, notes and history, "
            "and I work the workspace when you tell me to.",
            "identity",
        )

    def _capability(self) -> MindReply:
        return MindReply(
            "I can track goals and notes, remember what we did, and run workspace "
            "actions like inspect, copy, move or undo - each one checked by the "
            "safety gate first. I also see which window you're in and what's in this "
            "folder. Try 'add a goal: ...' or 'what should I focus on?'",
            "capability",
        )

    # -- B. goals and notes ----------------------------------------------
    def _add_goal(self, title: str) -> MindReply:
        if not title:
            return MindReply("What should the goal say?", "add_goal", status="clarify")
        priority = "high" if re.search(r"\b(?:urgent|asap|critical|first)\b", title, re.I) else "normal"
        goal = self.memory.add_goal(title, priority=priority)
        count = len(self.memory.active_goals())
        return MindReply(
            f"Added it: '{goal.title}'. You have {count} active goal"
            f"{'s' if count != 1 else ''} now.",
            "add_goal",
            executed=True,
        )

    def _remember(self, text: str) -> MindReply:
        if not text:
            return MindReply("What should I remember?", "note", status="clarify")
        self.memory.add_note(text)
        count = len(self.memory.notes())
        noun = "note" if count == 1 else "notes"
        return MindReply(f"Noted - I'll remember that. {count} {noun} kept.", "note", executed=True)

    def _query_goals(self) -> MindReply:
        active = self.memory.active_goals()
        if not active:
            return MindReply(
                "You don't have any active goals right now - say 'add a goal: ...' "
                "and I'll start one.",
                "query_goals",
            )
        listed = "; ".join(
            goal.title + (" (blocked)" if goal.blocker else "") for goal in active[:4]
        )
        more = "" if len(active) <= 4 else f" and {len(active) - 4} more"
        return MindReply(
            f"You have {len(active)} active: {listed}{more}.", "query_goals", executed=True
        )

    def _query_notes(self, topic: str) -> MindReply:
        needle = (topic or "").lower().strip()
        if not needle:
            return MindReply("What should I search for?", "query_notes", status="clarify")
        ranked = self.retriever.search(needle, limit=8)
        for item in ranked:
            if item.source_type != "note":
                continue
            for note in self.memory.notes():
                if note.id == item.source_ref:
                    return MindReply(f"You told me: '{note.text}'.", "query_notes", executed=True)
        for note in self.memory.notes():
            if needle in note.text.lower():
                return MindReply(f"You told me: '{note.text}'.", "query_notes", executed=True)
        return MindReply(f"I don't have a note about '{topic}' yet.", "query_notes")

    def _timeline(self) -> MindReply:
        episodes = self.memory.episodes(limit=200)
        if not episodes:
            return MindReply("I haven't logged anything yet today.", "timeline")
        today = time.strftime("%Y-%m-%d")
        today_rows = [
            row for row in episodes if time.strftime("%Y-%m-%d", time.localtime(row.get("ts", 0))) == today
        ]
        rows = today_rows or episodes
        last = rows[-1]
        performed = sum(1 for row in rows if row.get("executed"))
        return MindReply(
            f"I logged {len(rows)} turn{'s' if len(rows) != 1 else ''} "
            f"{'today' if today_rows else 'in total'}, {performed} of them changed something. "
            f"The last thing was '{last.get('utterance', '')}'.",
            "timeline",
            executed=True,
        )

    # -- completion -------------------------------------------------------
    def _completion(self, clause: str, state: ConversationState) -> MindReply:
        match = COMPLETION.match(clause)
        subject = _clean((match.group(1) or match.group(2) or "") if match else "")
        goal = self.memory.find_goal(subject or clause)
        if goal is not None and goal.status == "active":
            self.memory.set_goal_status(goal.id, "done")
            headline = f"Marked '{goal.title}' done."
            if state.pending_reflection_action and (
                state.pending_reflection_action.get("goal_id") == goal.id
            ):
                state.pending_reflection_action = None
        else:
            headline = f"Logged that: {subject or 'finished work'}."

        self.memory.log_episode(
            utterance=clause,
            intent="completion",
            ring="R0",
            outcome="completed",
            executed=True,
            workspace=str(self.root),
        )
        remaining = self.memory.active_goals()
        tail = (
            f" {len(remaining)} active goal{'s' if len(remaining) != 1 else ''} left."
            if remaining
            else " Your goal list is clear."
        )
        return MindReply(headline + tail, "completion", executed=True)

    def _complete_goal_number(self, number: int) -> MindReply:
        if number < 1:
            return MindReply("Which goal number? Goals start at 1.", "completion", status="clarify")
        active = self.memory.active_goals()
        if number > len(active):
            return MindReply(
                f"You have {len(active)} active goal{'s' if len(active) != 1 else ''}, "
                f"so there is no goal {number}.",
                "completion",
                status="clarify",
            )
        goal = active[number - 1]
        self.memory.set_goal_status(goal.id, "done")
        self.memory.log_episode(
            utterance=f"complete goal {number}",
            intent="completion",
            ring="R0",
            outcome="completed",
            executed=True,
            workspace=str(self.root),
        )
        remaining = self.memory.active_goals()
        tail = (
            f" {len(remaining)} active goal{'s' if len(remaining) != 1 else ''} left."
            if remaining
            else " Your goal list is clear."
        )
        return MindReply(f"Marked '{goal.title}' done." + tail, "completion", executed=True)

    def _mark_goal_done(self, goal_id: str, utterance: str) -> MindReply:
        goal = next(
            (item for item in self.memory.active_goals() if item.id == goal_id),
            None,
        )
        if goal is None:
            return MindReply(
                "That goal is no longer active, so there is nothing to close.",
                "completion",
                status="clarify",
            )
        self.memory.set_goal_status(goal.id, "done")
        self.memory.log_episode(
            utterance=utterance,
            intent="completion",
            ring="R0",
            outcome="completed",
            executed=True,
            workspace=str(self.root),
        )
        remaining = self.memory.active_goals()
        tail = (
            f" {len(remaining)} active goal{'s' if len(remaining) != 1 else ''} left."
            if remaining
            else " Your goal list is clear."
        )
        return MindReply(f"Marked '{goal.title}' done." + tail, "completion", executed=True)

    # -- reflection and follow-ups ---------------------------------------
    def try_reflection_followup(
        self, text: str, state: ConversationState
    ) -> MindReply | None:
        """Consume a genuine yes/no, never a stale trap.

        Any unrelated request clears the pending confirmation and routes
        normally on the very same turn. Slash commands clear it in live_chat.
        """
        action = state.pending_reflection_action
        if not action:
            return None
        low = _clean(text)
        if not low:
            state.pending_reflection_action = None
            return None

        if APPROVE_ALIAS.match(low):
            state.pending_reflection_action = None
            alias = None
            match = APPROVE_ALIAS.match(low)
            if match:
                alias = _clean(match.group(1) or "") or None
            return self._approve_alias(alias)

        if CANCEL_WORDS.match(low):
            state.pending_reflection_action = None
            return MindReply("Okay, skipped.", "reflection_cancel", executed=True)

        if CONFIRM_FOLLOWUP.match(low):
            state.pending_reflection_action = None
            kind = action.get("kind")
            if kind == "complete_goal":
                return self._mark_goal_done(
                    str(action.get("goal_id", "")), f"confirmed completion: {low}"
                )
            if kind == "approve_alias":
                return self._approve_alias(action.get("alias"))

        state.pending_reflection_action = None
        return None

    def reflect(self, state: ConversationState | None = None, now=None) -> MindReply:
        if self.wake is None:
            return MindReply(
                "Wake-Sleep reflection needs native memory enabled in this session.",
                "reflect",
                status="clarify",
            )
        digest = self.wake.run_reflection(self.memory, self.registry, now=now)
        self.last_reflection_digest = digest
        parts: list[str] = [str(digest.get("summary", ""))]

        wins = digest.get("wins") or []
        if wins:
            parts.append(f"Latest win: '{wins[-1].get('utterance', '')}'.")
        reversals = digest.get("reversals") or []
        if reversals:
            parts.append(f"You also reversed '{reversals[-1].get('utterance', '')}'.")
        stale = digest.get("stale_goals") or []
        if stale:
            parts.append(stale[0]["text"])

        likely = digest.get("likely_completed") or []
        candidates = digest.get("alias_candidates") or []
        if state is not None:
            if likely:
                state.pending_reflection_action = {
                    "kind": "complete_goal",
                    "goal_id": likely[0]["id"],
                    "title": likely[0]["title"],
                }
                state.pending_teach_utterance = None
                state.pending_micro_clarification = None
                parts.append(likely[0]["text"])
            elif candidates:
                state.pending_reflection_action = {
                    "kind": "approve_alias",
                    "alias": candidates[0]["alias"],
                    "target": candidates[0]["target"],
                }
                state.pending_teach_utterance = None
                state.pending_micro_clarification = None
                parts.append(
                    f"I can generalize '{candidates[0]['alias']}' to "
                    f"'{candidates[0]['target']}' - say approve alias."
                )
        elif likely:
            parts.append(likely[0]["text"])
        elif candidates:
            parts.append(
                f"I can generalize '{candidates[0]['alias']}' to "
                f"'{candidates[0]['target']}' - say approve alias."
            )

        corpus = digest.get("corpus") or {}
        rings = corpus.get("rings") or {}
        parts.append(
            f"Corpus: {corpus.get('total_turns', 0)} clean turns, "
            f"{corpus.get('unique_intents', 0)} intents, "
            f"R0 {rings.get('R0', 0)} / R1 {rings.get('R1', 0)} / "
            f"R2 {rings.get('R2', 0)} / R3 {rings.get('R3', 0)}, "
            f"{corpus.get('hex_secret_leaks', 0)} secret leaks."
        )
        return MindReply(" ".join(part for part in parts if part), "reflect", executed=True)

    def _approve_alias(self, alias: str | None = None) -> MindReply:
        if self.wake is None:
            return MindReply(
                "Alias approval needs Wake-Sleep reflection enabled.", "approve_alias",
                status="clarify",
            )
        candidate = self.wake.approve_alias(alias)
        if candidate is None:
            return MindReply(
                "There's no pending alias candidate to approve right now.",
                "approve_alias",
                status="clarify",
            )
        try:
            self.retriever.refresh()
        except Exception:  # noqa: BLE001 - retrieval is never a reason to fail
            pass
        return MindReply(
            f"Learned '{candidate['alias']}' -> '{candidate['target']}'. "
            "Generalized copy or move phrases now route through the gate.",
            "approve_alias",
            executed=True,
        )

    def _snooze(self) -> MindReply:
        if self.wake is None:
            return MindReply("Reflection nudges are not enabled here.", "snooze")
        count = self.wake.snooze(registry=self.registry)
        if not count:
            return MindReply("Nothing is waiting for your attention right now.", "snooze")
        return MindReply(
            f"Okay - I'll hold {count} reminder{'s' if count != 1 else ''} until tomorrow.",
            "snooze",
            executed=True,
        )

    # -- multi-repo awareness --------------------------------------------
    def _repos_watching(self) -> MindReply:
        if self.registry is None:
            return MindReply(
                "Multi-repo awareness is not enabled in this session. Launch with "
                "--watch name=path:ro.",
                "repos",
            )
        return MindReply(self.registry.describe_watching(), "repos", executed=True)

    def _repos_status(self, name: str | None = None) -> MindReply:
        if self.registry is None:
            return MindReply(
                "Multi-repo awareness is not enabled in this session. Launch with "
                "--watch name=path:ro.",
                "repos",
            )
        return MindReply(self.registry.describe_status(name), "repos", executed=True)

    def _pick_repo(self, clause: str) -> str:
        match = re.search(r"\b(?:in|for)\s+([A-Za-z0-9_. -]+?)\s*\??$", clause, re.I)
        if match:
            return _clean(match.group(1))
        if self.registry is not None:
            names = [item.name for item in self.registry.workspaces()]
            if self.root.name in names:
                return self.root.name
            if len(names) == 1:
                return names[0]
        return self.root.name

    def _repos_commits(self, clause: str) -> MindReply:
        if self.registry is None:
            return self._repos_watching()
        name = self._pick_repo(clause)
        return MindReply(self.registry.describe_commits(name, limit=5), "repos", executed=True)

    def _repos_diff(self, name: str) -> MindReply:
        if self.inspector is None:
            return self._repos_watching()
        summary = self.inspector.diff(name)
        if summary.get("error") == "not a watched project":
            return MindReply(
                f"I'm not watching a project called '{name}'. "
                "Say 'what repos are you watching?' to see the list.",
                "repos",
            )
        return MindReply(format_diff(summary), "repos_diff", executed=not summary.get("error"))

    def _repos_read(
        self, name: str, path: str, start: int, end: int
    ) -> MindReply | None:
        if self.inspector is None:
            return None
        max_lines = max(1, min(200, end - start + 1))
        view = self.inspector.read(name, path, start_line=start, max_lines=max_lines)
        if not view.get("ok") and view.get("reason") == "not a watched project":
            return None
        return MindReply(
            format_file_view(view),
            "read_repo",
            executed=bool(view.get("ok")),
            status="ok" if view.get("ok") else "clarify",
        )

    def _repos_search(self, query: str) -> MindReply:
        if self.registry is None:
            return self._repos_watching()
        if not query:
            return MindReply("What should I search for across your projects?", "repos", status="clarify")
        return MindReply(self.registry.describe_search(query), "repos", executed=True)

    def _watch_add(self, name: str, path: str, read_only: bool) -> MindReply:
        if self.registry is None:
            return self._repos_watching()
        try:
            workspace = self.registry.add(name, path, read_only=read_only)
        except (ValueError, OSError) as error:
            return MindReply(f"I couldn't watch that project: {error}.", "watch", status="clarify")
        exists = Path(workspace.path).is_dir()
        access = "read-only" if workspace.read_only else "as the writable root"
        tail = "" if exists else " It isn't on disk yet, so I'll inspect it when it appears."
        if not read_only and workspace.read_only:
            tail += " I only allow the active --root to be writable."
        return MindReply(
            f"Watching {workspace.name} {access} at {workspace.path}.{tail}",
            "watch",
            executed=True,
        )

    def _check_project(self, text: str) -> MindReply | None:
        if self.registry is None:
            return None
        name = re.sub(r"\s+status\s*$", "", text or "", flags=re.I).strip()
        workspace = self.registry.find(name)
        if workspace is not None:
            return self._repos_status(workspace.name)
        if re.search(r"\b(?:project|repo|status)\b", text or "", re.I):
            return MindReply(
                f"I'm not watching a project called '{name}'. "
                "Say 'what repos are you watching?' to see the list.",
                "repos",
            )
        return None

    # -- C. focus reasoner ------------------------------------------------
    def _git_state(self) -> dict | None:
        if not (self.root / ".git").exists():
            return None
        try:
            status = subprocess.run(
                ["git", "status", "--short"],
                cwd=str(self.root),
                capture_output=True,
                text=True,
                timeout=2,
                creationflags=CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            if status.returncode != 0:
                return None
            log = subprocess.run(
                ["git", "log", "-n", "5", "--oneline"],
                cwd=str(self.root),
                capture_output=True,
                text=True,
                timeout=2,
                creationflags=CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            branch = subprocess.run(
                ["git", "rev-parse", "--abbrev-ref", "HEAD"],
                cwd=str(self.root),
                capture_output=True,
                text=True,
                timeout=2,
                creationflags=CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        dirty = len([line for line in status.stdout.splitlines() if line.strip()])
        lines = [line for line in log.stdout.splitlines() if line.strip()]
        return {
            "dirty": dirty,
            "last_commit": lines[0] if lines else "",
            "branch": branch.stdout.strip() if branch.returncode == 0 else "",
        }

    def _recent_files(self, limit: int = 2) -> list[str]:
        try:
            entries = []
            for path in self.root.iterdir():
                if path.is_file() and not path.name.startswith("."):
                    entries.append((path.stat().st_mtime, path.name))
            entries.sort(reverse=True)
            return [name for _, name in entries[:limit]]
        except OSError:
            return []

    def _reflection_signal(self, state: ConversationState | None = None) -> str:
        if self.wake is None:
            return ""
        try:
            likely = self.wake.likely_completed()
            if likely:
                if state is not None:
                    state.pending_reflection_action = {
                        "kind": "complete_goal",
                        "goal_id": likely[0]["id"],
                        "title": likely[0]["title"],
                    }
                    state.pending_teach_utterance = None
                return (
                    f"I think you finished '{likely[0]['title']}' - "
                    "say mark it done if that's right."
                )
            stale = self.wake.stale_goals()
            if stale:
                return (
                    f"'{stale[0]['title']}' has been quiet for "
                    f"{stale[0]['days']:.0f} days - still real?"
                )
        except Exception:  # noqa: BLE001 - focus must never fail on reflection
            return ""
        return ""

    def _registry_focus_line(self) -> str:
        if self.registry is None:
            return ""
        try:
            snapshots = self.registry.inspect_all()
        except Exception:  # noqa: BLE001
            return ""
        dirty = [
            item
            for item in snapshots
            if item.get("available")
            and item.get("kind") == "git"
            and not item.get("error")
            and item.get("dirty_count", 0) > 0
        ]
        clean = [
            item
            for item in snapshots
            if item.get("available")
            and item.get("kind") == "git"
            and not item.get("error")
            and item.get("dirty_count", 0) == 0
        ]
        if dirty:
            names = " and ".join(item["name"] for item in dirty[:3])
            verb = "has" if len(dirty) == 1 else "have"
            return f"{names} {verb} uncommitted changes right now."
        if clean:
            names = " and ".join(item["name"] for item in clean[:3])
            verb = "is" if len(clean) == 1 else "are"
            return f"{names} {verb} clean in git."
        return ""

    def _desktop_focus_line(self) -> str:
        title, process = foreground_window()
        recent = self._recent_files(1)
        # Prefer the process name: it is stable, useful, and leaks less of the
        # document title than a full window caption.
        where = process or title
        bits = []
        if where:
            bits.append(f"You're in {where}")
        if recent:
            bits.append(
                ("and the most recently touched file here is " if where else
                 "The most recently touched file here is ")
                + recent[0]
            )
        if not bits:
            return ""
        return " ".join(bits).strip() + "."

    def _focus(self, state: ConversationState | None = None) -> str:
        active = self.memory.active_goals()
        unblocked = [goal for goal in active if not goal.blocker]
        high = [goal for goal in unblocked if goal.priority == "high"]
        parts: list[str] = []

        if high:
            parts.append(
                f"Start with '{high[0].title}' - it's your highest priority and nothing is blocking it."
            )
        elif unblocked:
            parts.append(
                f"Start with '{unblocked[0].title}'. It's the most pressing unblocked goal you've logged."
            )
        elif active:
            blocker = active[0].blocker or "something"
            parts.append(
                f"Your active goal '{active[0].title}' is blocked by {blocker}; clear that first."
            )
        else:
            parts.append(
                "You have no active goals yet, so pick one with 'add a goal: ...' and I'll keep it in view."
            )

        signal = self._reflection_signal(state)
        repo = self._registry_focus_line()
        if not repo:
            git = self._git_state()
            if git:
                if git["dirty"]:
                    branch = git["branch"] or "the current branch"
                    repo = (
                        f"Your repo has {git['dirty']} uncommitted change"
                        f"{'s' if git['dirty'] != 1 else ''} on {branch}."
                    )
                elif git["last_commit"]:
                    repo = f"The repo is clean; last commit was {git['last_commit']}."

        desktop = self._desktop_focus_line()
        if signal:
            parts.append(signal)
        if repo and desktop:
            parts.append(repo.rstrip(".") + "; " + desktop[0].lower() + desktop[1:])
        elif repo:
            parts.append(repo)
        elif desktop:
            parts.append(desktop)

        return " ".join(parts[:3])

    # -- D. workspace Q&A -------------------------------------------------
    def _iter_files(self):
        for current, directories, files in os.walk(self.root):
            directories[:] = sorted(
                name for name in directories if not name.startswith(".") and name != "__pycache__"
            )
            for name in sorted(files):
                if name.startswith("."):
                    continue
                yield Path(current) / name

    def _find_file(self, name: str) -> Path | None:
        wanted = Path(name).name.lower()
        stem = Path(wanted).stem
        candidates = list(self._iter_files())
        for path in candidates:
            if path.name.lower() == wanted:
                return path
        if len(stem) >= 3:
            for path in candidates:
                other = path.stem.lower()
                if other == stem or other.startswith(stem) or stem.startswith(other):
                    return path
        return None

    def _folder_listing(self) -> str:
        try:
            entries = sorted(
                entry.name + ("/" if entry.is_dir() else "")
                for entry in self.root.iterdir()
                if not entry.name.startswith(".")
            )
        except OSError:
            return "I couldn't read this folder."
        if not entries:
            return "This folder is empty."
        return "In this folder: " + ", ".join(entries[:12]) + "."

    def _explain(self, target: str) -> MindReply:
        if not target:
            return MindReply("What should I look at?", "explain", status="clarify")
        if re.match(r"^(?:this|the\s+current|my)\s+folder\b", target, re.I):
            return MindReply(self._folder_listing(), "explain", executed=True)

        if protected_path(target):
            return MindReply("That file is protected.", "explain", status="refused")
        path = self._find_file(target)
        if path is None:
            return MindReply(f"I couldn't find '{target}' in this folder.", "explain")

        try:
            raw = path.read_text(encoding="utf-8-sig", errors="replace")
        except OSError:
            return MindReply(f"I found {path.name} but couldn't read it.", "explain")
        cleaned = re.sub(r"[\x00-\x08\x0b-\x1f\x7f\ufeff]", " ", raw)
        compact = re.sub(r"\s+", " ", cleaned).strip()
        lines = raw.count("\n") + (0 if raw.endswith("\n") else 1)
        snippet = compact[:200]
        body = f"It starts: '{snippet}'" if snippet else "It's empty."
        return MindReply(
            f"{path.name} is {len(raw.encode('utf-8'))} bytes over {lines} line"
            f"{'s' if lines != 1 else ''}. {body}",
            "explain",
            executed=True,
        )

    # -- E. self-trained neural fallback ---------------------------------
    def try_micro_followup(self, text: str, state: ConversationState) -> MindReply | None:
        action = state.pending_micro_clarification
        if not action:
            return None
        low = _clean(text)
        if not low:
            state.pending_micro_clarification = None
            return None
        if APPROVE_ALIAS.match(low):
            state.pending_micro_clarification = None
            return None
        if CANCEL_WORDS.match(low):
            state.pending_micro_clarification = None
            return MindReply("Okay, skipped.", "micro_cancel", executed=True)
        if CONFIRM_FOLLOWUP.match(low) or re.match(
            r"^(?:yes|yeah|yep|sure|correct|right)\b", low, re.I
        ):
            state.pending_micro_clarification = None
            outcome = self._micro_execute_label(
                str(action.get("label", "")), str(action.get("text", "")), state, forced=True
            )
            if outcome is None:
                return MindReply(
                    "I couldn't ground that to a real file or folder. Tell me the exact name.",
                    "micro_clarify",
                    status="clarify",
                    source="micro_cortex",
                )
            return outcome
        state.pending_micro_clarification = None
        return None

    def _micro_route(self, raw: str, state: ConversationState) -> MindReply | None:
        if self.micro is None or not getattr(self.micro, "active", False):
            return None
        low = _clean(raw)
        if not low:
            return None
        decision = decide_intent(low, self.micro.predict)
        if decision.source == "safety":
            return self._micro_unsafe(low, state)
        prediction = decision.prediction
        if prediction is None:
            return None
        self.last_micro_prediction = prediction
        if prediction.decision == "high":
            outcome = self._micro_execute_label(prediction.label, low, state)
            if outcome is None:
                return None
            outcome.source = "micro_cortex"
            return outcome
        if prediction.decision == "moderate":
            state.pending_micro_clarification = {
                "label": prediction.label,
                "text": low,
                "confidence": round(prediction.confidence, 4),
                "margin": round(prediction.margin, 4),
            }
            state.pending_teach_utterance = None
            state.pending_reflection_action = None
            human = self.micro.human_intent(prediction.label)
            return MindReply(
                f"Did you mean {human}? Say yes or tell me what you meant.",
                "micro_clarify",
                status="clarify",
                source="micro_cortex",
            )
        return None

    def _micro_unsafe(self, text: str, state: ConversationState) -> MindReply:
        if re.search(
            r"\b(?:delete|remove|erase|wipe|trash|nuke|purge|destroy|drop|rm|del|format|fdisk|mkfs)\b",
            text,
            re.I,
        ):
            intent = "delete"
        elif KILL.match(text):
            intent = "kill"
        elif SHELL.match(text):
            intent = "shell"
        else:
            intent = "outside"
        plan = ActionPlan(
            "R3",
            intent,
            text,
            confidence=0.99,
            reason="micro-cortex hard safety screen",
        )
        outcome = self._execute(plan, state, "micro_cortex")
        outcome.source = "micro_cortex"
        return outcome

    def _mentioned_repo(self, text: str) -> str | None:
        if self.registry is None:
            return None
        for workspace in self.registry.workspaces():
            pattern = (
                r"(?<![A-Za-z0-9_])" + re.escape(workspace.name) + r"(?![A-Za-z0-9_])"
            )
            if re.search(pattern, text, re.I):
                return workspace.name
        return None

    def _micro_repo_name(self, text: str) -> str | None:
        mentioned = self._mentioned_repo(text)
        if mentioned:
            return mentioned
        if self.registry is not None:
            names = [item.name for item in self.registry.workspaces()]
            if len(names) == 1:
                return names[0]
            if self.root.name in names:
                return self.root.name
        return None

    @staticmethod
    def _micro_filename(text: str) -> str:
        match = re.search(r"[A-Za-z0-9_./\\-]+\.[A-Za-z0-9]{1,6}", text)
        return match.group(0).strip("`'\" ") if match else ""

    def _micro_file(self, text: str, state: ConversationState) -> str | None:
        aliased = self.memory.apply_aliases(text)
        left = re.split(r"\b(?:into|to|in|inside)\b", aliased, maxsplit=1, flags=re.I)[0]
        candidates: list[str] = []
        candidates.extend(re.findall(r"[A-Za-z0-9_./\\-]+\.[A-Za-z0-9]{1,6}", left))
        candidates.extend(re.findall(r"[A-Za-z0-9_.-]{3,}", left))
        for candidate in candidates:
            found = self.router.resolve_file(candidate, state)
            if found:
                return found
        return None

    def _micro_dest(self, text: str, state: ConversationState) -> str | None:
        aliased = self.memory.apply_aliases(text)
        match = re.search(r"\b(?:into|to|in|inside)\s+(.+)$", aliased, re.I)
        if not match:
            return None
        phrase = _clean(match.group(1))
        phrase = re.sub(r"\s+(?:please|now|for me)\s*$", "", phrase, flags=re.I).strip()
        if not phrase:
            return None
        found = self.router.resolve_file(phrase, state)
        for candidate in (found, phrase):
            if not candidate:
                continue
            path = self.root / candidate
            try:
                if path.is_dir() and path.resolve().is_relative_to(self.root.resolve()):
                    return candidate
            except (OSError, ValueError):
                continue
        return None

    def _micro_execute_label(
        self,
        label: str,
        text: str,
        state: ConversationState,
        *,
        forced: bool = False,
    ) -> MindReply | None:
        label = str(label or "").upper()
        if unsafe_operator(text):
            return self._micro_unsafe(text, state)
        if label == UNKNOWN_ABSTAIN:
            return None
        if self.gate is not None:
            ring = "R1" if label in {"ADD_GOAL", "ADD_NOTE", "COMPLETE_GOAL", "REFLECT"} else "R0"
            if label not in {"COPY_FILE", "MOVE_FILE", "UNDO"}:
                proposal = self.gate.authorize(ActionPlan(ring, label.casefold(), "", confidence=.95), state)
                if proposal.status != "execute":
                    return MindReply(proposal.message, label.casefold(), ring=proposal.plan.ring,
                                     status=proposal.status)

        if label == "INSPECT_FILE":
            repo = self._mentioned_repo(text)
            path = self._micro_filename(text)
            if repo and path and self.inspector is not None:
                view = self.inspector.read(repo, path)
                return MindReply(
                    format_file_view(view),
                    "read_repo",
                    executed=bool(view.get("ok")),
                    status="ok" if view.get("ok") else "clarify",
                    source="micro_cortex",
                )
            source = self._micro_file(text, state)
            if not source:
                return None
            plan = self._resolve_command(f"inspect {source}", state)
            return self._micro_plan(plan, state)

        if label in {"COPY_FILE", "MOVE_FILE"}:
            source = self._micro_file(text, state)
            destination = self._micro_dest(text, state)
            if not source or not destination:
                return None
            verb = "copy" if label == "COPY_FILE" else "move"
            plan = self._resolve_command(f"{verb} {source} into {destination}", state)
            return self._micro_plan(plan, state)

        if label == "UNDO":
            return self._micro_plan(self._resolve_command("undo", state), state)
        if label == "LIST_WORKSPACE":
            return self._micro_plan(self._resolve_command("list files", state), state)

        if label == "DESKTOP_CONTEXT":
            if self.desktop is not None:
                answer = self.desktop.describe(text)
                if answer:
                    return MindReply(answer, "desktop_context", executed=True, source="micro_cortex")
            return MindReply(
                "Desktop awareness isn't enabled in this session.",
                "desktop_context",
                status="clarify",
                source="micro_cortex",
            )

        if label == "REPO_STATUS":
            outcome = self._repos_status(self._mentioned_repo(text))
            outcome.source = "micro_cortex"
            return outcome
        if label == "REPO_DIFF":
            name = self._micro_repo_name(text)
            if name is None:
                outcome = self._repos_status()
            else:
                outcome = self._repos_diff(name)
            outcome.source = "micro_cortex"
            return outcome

        if label == "FOCUS_ADVICE":
            return MindReply(self._focus(state), "focus", source="micro_cortex")

        if label == "ADD_GOAL":
            body = self._micro_goal_body(text)
            if not body:
                return None
            outcome = self._add_goal(body)
            outcome.source = "micro_cortex"
            return outcome

        if label == "COMPLETE_GOAL":
            body = self._micro_completion_body(text)
            goal = self.memory.find_goal(body)
            if goal is None or goal.status != "active":
                return MindReply(
                    "I couldn't match that to an active goal. Say 'what are my goals?' "
                    "to see the exact titles.",
                    "completion",
                    status="clarify",
                    source="micro_cortex",
                )
            outcome = self._mark_goal_done(goal.id, f"micro-cortex completion: {text}")
            outcome.source = "micro_cortex"
            return outcome

        if label == "ADD_NOTE":
            body = self._micro_note_body(text)
            if not body:
                return None
            outcome = self._remember(body)
            outcome.source = "micro_cortex"
            return outcome

        if label == "REFLECT":
            outcome = self.reflect(state)
            outcome.source = "micro_cortex"
            return outcome

        if label == "GREETING":
            outcome = self._greeting()
            outcome.source = "micro_cortex"
            return outcome

        return None

    def _micro_plan(self, plan: ActionPlan | None, state: ConversationState) -> MindReply | None:
        if plan is None or plan.intent == "chat":
            return None
        outcome = self._execute(plan, state, "micro_cortex")
        outcome.source = "micro_cortex"
        return outcome

    @staticmethod
    def _micro_goal_body(text: str) -> str:
        body = re.sub(
            r"^(?:please\s+)?(?:could\s+(?:you|u)\s+|can\s+you\s+)?"
            r"(?:add|set|create|new)\s+(?:a\s+)?goal\s*[:\-]?\s*",
            "",
            text,
            flags=re.I,
        )
        body = re.sub(r"^goal\s*[:\-]\s*", "", body, flags=re.I)
        body = re.sub(r"^remind\s+me\s+to\s+", "", body, flags=re.I)
        return _clean(body)

    @staticmethod
    def _micro_completion_body(text: str) -> str:
        body = re.sub(
            r"^(?:please\s+)?(?:could\s+(?:you|u)\s+|can\s+you\s+)?"
            r"(?:i\s+(?:just\s+)?|i\s+have\s+)?"
            r"(?:finished|finised|finnished|completed|compleated|mark)\s+",
            "",
            text,
            flags=re.I,
        )
        body = re.sub(r"\s+(?:as\s+)?(?:done|complete)\s*$", "", body, flags=re.I)
        return _clean(body)

    @staticmethod
    def _micro_note_body(text: str) -> str:
        body = re.sub(
            r"^(?:please\s+)?(?:could\s+(?:you|u)\s+|can\s+you\s+)?"
            r"(?:remember|remembr|note|make\s+a\s+note)\s*(?:that\s+|:\s*)?",
            "",
            text,
            flags=re.I,
        )
        body = re.sub(r"^keep\s+(?:this\s+)?in\s+mind\s+(?:that\s+)?", "", body, flags=re.I)
        return _clean(body)

    # -- F. interactive self-teaching -------------------------------------

    def _unknown(self, raw: str, state: ConversationState) -> MindReply:
        state.pending_teach_utterance = raw
        state.pending_reflection_action = None
        state.pending_micro_clarification = None
        self.memory.log_corpus(raw, "unknown", "R0", "", corrected=False)
        return MindReply(
            f"I haven't learned what '{raw}' means yet - tell me what you want it to do "
            "(or say 'note: ...' to save it), and I'll remember it.",
            "unknown",
            needs_teach=True,
        )

    def _is_mind_intent(self, text: str) -> bool:
        """True when the utterance is already one of the mind's own intents."""
        return any(
            pattern.search(text)
            for pattern in (
                QUERY_GOALS,
                QUERY_NOTES,
                TIMELINE,
                COMPLETION,
                ADD_GOAL,
                REMIND,
                NOTE,
                FOCUS,
                REFLECT,
                REPOS_WATCHING,
                REPOS_STATUS,
                REPOS_COMMITS,
                REPOS_DIFF,
                READ_REPO_FILE,
                REPOS_SEARCH,
                WATCH_ADD,
                APPROVE_ALIAS,
                COMPLETE_GOAL_NUMBER,
                SNOOZE,
                EXPLAIN,
                HOW_ARE_YOU,
                IDENTITY,
                CAPABILITY,
                GREETING,
            )
        )

    def try_teach(self, text: str, state: ConversationState) -> MindReply | None:
        """Consume the turn only when it truly answers the teaching question.

        Returns ``None`` after disarming the pending question, so the caller can
        route that same turn normally. This is the anti-deadlock contract: a
        real request is never swallowed by a stale teaching prompt.
        """
        utterance = state.pending_teach_utterance or ""
        low = _clean(text)
        if not low:
            state.pending_teach_utterance = None
            return None

        note = re.match(r"^(?:note|remember)\s*[:\-]\s*(.+)$", low, re.I)
        if note:
            body = _clean(note.group(1))
            self.memory.add_note(body)
            state.pending_teach_utterance = None
            self.memory.log_corpus(utterance, "teach_note", "R0", body)
            return MindReply(f"Noted: {body}", "teach_note", executed=True)

        # Explicit teaching phrasing wins, so "no, it means ..." still teaches.
        match = re.match(r"^(?:no[,:\s]+|actually[,:\s]+)?(.+?)\s+means\s+(.+)$", low, re.I)
        if match:
            subject = _clean(match.group(1))
            meaning = _clean(match.group(2))
            state.pending_teach_utterance = None
            if re.fullmatch(r"(?:it|that|this)", subject, re.I):
                self.memory.add_alias(utterance, meaning, kind="phrase")
                plan = self._resolve_command(meaning, state)
                if plan is not None:
                    return self._execute(plan, state, "teach_phrase", preface="Learned it. ")
                return MindReply(
                    f"Saved: '{utterance}' means {meaning}.", "teach_phrase", executed=True
                )

            self.memory.add_alias(subject, meaning, kind="alias")
            retried = self._resolve_command(self.memory.apply_aliases(utterance), state)
            if retried is not None:
                return self._execute(retried, state, "teach_alias", preface="Got it. ")
            return MindReply(
                f"Got it - '{subject}' now means {meaning}.", "teach_alias", executed=True
            )

        if CANCEL_WORDS.match(low):
            state.pending_teach_utterance = None
            return MindReply("Okay, skipped.", "teach_cancel", executed=True)

        # A literal workspace command is a valid answer, but only when it is not
        # already its own intent (undo, goals, focus, greeting, desktop...).
        if (not self._is_mind_intent(low) and not re.match(r"^undo\b", low, re.I)
                and not re.match(r"^run\s+(?:the\s+)?(?:core\s+)?tests?\b", low, re.I)):
            plan = self._resolve_command(low, state)
            if plan is not None:
                self.memory.add_alias(utterance, low, kind="phrase")
                state.pending_teach_utterance = None
                return self._execute(plan, state, "teach_phrase", preface="Learned it. ")

        # Not a teaching answer: release the turn and let normal routing run.
        state.pending_teach_utterance = None
        return None

    # -- F. execution through the gate ------------------------------------
    def _resolve_command(self, text: str, state: ConversationState) -> ActionPlan | None:
        command = self.memory.apply_aliases(text or "")
        command = POLITE.sub("", command)
        hazard = unsafe_operator(command)
        if hazard:
            intent = {Op.DELETE_FILE: "delete", Op.SHELL_EXEC: "shell"}.get(hazard, "outside")
            return ActionPlan("R3", intent, command, confidence=.99)
        # Let the router decide what the verb means: adverbs like "permanently"
        # are normalised there, and unknown phrasing falls through as chat.
        plan = self.router.plan_from_command(command, state)
        return None if plan.intent == "chat" else plan

    def _execute(
        self, plan: ActionPlan, state: ConversationState, intent: str, preface: str = ""
    ) -> MindReply:
        if self.gate is None or self.dispatch is None:
            return MindReply(
                "I can see what you mean, but this session has no workspace authority.",
                intent,
                status="clarify",
                plan=plan,
            )
        decision = self.gate.authorize(plan, state)
        ring = decision.plan.ring
        if decision.status in {"blocked", "confirmation_required"}:
            return MindReply(
                decision.message, intent, ring="R3", status=decision.status, plan=decision.plan
            )
        if decision.status == "clarify":
            return MindReply(
                decision.message, intent, ring=ring, status="clarify", plan=decision.plan
            )
        spoken, status, did, tx, _hint = self.dispatch(decision.plan)
        reply = (preface + (spoken or "")).strip()
        self.memory.log_corpus(
            f"{intent}:{decision.plan.canonical_command}", decision.plan.intent, ring, reply
        )
        return MindReply(
            reply,
            intent,
            ring=ring,
            executed=did,
            status=status,
            plan=decision.plan,
            tx_id=tx,
        )
