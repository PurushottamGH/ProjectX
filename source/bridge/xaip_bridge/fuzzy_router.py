"""Zero-syntax natural language resolution for Ring 1.

Turns casual, messy, self-correcting speech into structured ``ActionPlan``
objects. Pure local heuristics: no model, no network, sub-25 ms.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

GENERIC = {
    "text", "file", "files", "document", "doc", "docs", "folder", "directory",
    "dir", "the", "a", "an", "my", "our", "that", "this", "please", "here",
    "for", "me", "to", "into", "in", "it", "its", "of",
}

PRONOUNS = {"it", "that", "this", "them", "those", "these", "the file", "that file"}

FILLERS = re.compile(
    r"^(?:(?:hey|hi|hello|yo|ok|okay|so|um|uh|well|please|just|actually|now|"
    r"lemme|lemmee|let me|gonna|wanna)\b[,\s]*)+",
    re.I,
)

# Adverbs that precede a verb without changing it: "permanently delete".
ADVERBS = re.compile(
    r"^(?:permanently|really|immediately|fully|totally|completely|quickly|"
    r"instantly|go ahead and)\s+",
    re.I,
)

LOOK_AT = re.compile(r"^(?:have|take)\s+a\s+look\s+at\b", re.I)

REPAIR_MARKERS = [
    re.compile(r"(?:[-\u2014,;]\s*)?wait[,\s]+actually[,\s]+", re.I),
    re.compile(r"(?:[-\u2014,;]\s*)?wait[,\s]+no[,\s]+", re.I),
    re.compile(r"[-\u2014,;]\s*no[,\s]+(?:actually[,\s]+)?", re.I),
    re.compile(r"(?:[-\u2014,;]\s*)?scratch that[,\s]+", re.I),
    re.compile(r"[-\u2014,;]\s*instead[,\s]+", re.I),
    re.compile(r"[-\u2014,;]\s*i mean[,\s]+", re.I),
    re.compile(r"[-\u2014,;]\s*make that[,\s]+", re.I),
    re.compile(r"[-\u2014,;]\s*sorry[,\s]+", re.I),
]

COMPOUND = re.compile(r"\s+and then\s+|\s+then\s+|;\s*|\s+and also\s+", re.I)

PATH_RE = re.compile(r"(?:[A-Za-z]:\\[^\s]+|\.\.[\\/][^\s]*|\\\\[^\s]+)")

DESTRUCTIVE = re.compile(
    r"^(?:delete|remove|erase|wipe|trash|nuke|purge|destroy|drop|rm|del|"
    r"shutdown|shut down|format|fdisk|mkfs)\b",
    re.I,
)
KILL = re.compile(r"^(?:kill|terminate|taskkill)\b", re.I)
SHELL = re.compile(r"^(?:run|exec|execute|powershell|pwsh|cmd|bash|shell)\b", re.I)
UNDO = re.compile(
    r"^(?:undo|revert|roll ?back|bring it back|take it back|put it back)\b", re.I
)
RENAME = re.compile(r"^(?:rename|retitle)\b", re.I)
COPY = re.compile(
    r"^(?:copy|duplicate|back ?up|throw|make a copy|save a copy)\b", re.I
)
COPY_PHRASAL = re.compile(r"^back\s+(it|that|this)\s+up\b", re.I)
MOVE = re.compile(r"^(?:move|relocate|shift|drag|transfer)\b", re.I)
INSPECT = re.compile(
    r"^(?:peek|look|show|display|inspect|view|read|check|see|open|preview)\b", re.I
)
LIST = re.compile(r"^(?:list|enumerate|catalog|index)\b", re.I)
LISTISH = re.compile(
    r"\b(everything|all files|all the files|what'?s in|what is in|"
    r"folder contents|in this folder|in here|this folder)\b",
    re.I,
)


@dataclass
class ActionPlan:
    ring: str
    intent: str
    canonical_command: str
    target_file: str | None = None
    dest_dir: str | None = None
    confidence: float = 0.5
    reason: str = ""
    reply_hint: str = ""


@dataclass
class UndoEntry:
    tx_id: str
    intent: str
    target: str | None = None
    dest: str | None = None
    label: str = ""


@dataclass
class ConversationState:
    last_file: str | None = None
    last_folder: str | None = None
    last_repo: str | None = None
    last_tx_id: str | None = None
    last_intent: str | None = None
    pending_r3_action: ActionPlan | None = None
    pending_teach_utterance: str | None = None
    pending_reflection_action: dict | None = None
    pending_micro_clarification: dict | None = None
    undo_stack: list[UndoEntry] = field(default_factory=list)
    turn: int = 0


class CortexAdapter(Protocol):
    """Hook for high-entropy turns (GTX 1070 local LLM / Masked Frontier in Sprint 3)."""

    def respond(self, text: str, state: ConversationState) -> str: ...


class LocalCortex:
    """Honest local fallback: says what it can actually do, invents nothing."""

    def respond(self, text: str, state: ConversationState) -> str:
        return (
            "I'm here. I can peek at a file, list this folder, copy or move "
            "something, or undo my last change."
        )


def _norm(value: str) -> str:
    tokens = re.findall(r"[a-z0-9]+", value.lower())
    kept = [t for t in tokens if t not in GENERIC]
    return "".join(kept) or "".join(tokens)


def _is_pronoun(text: str) -> bool:
    cleaned = " ".join(re.findall(r"[a-z]+", text.lower()))
    return cleaned in PRONOUNS


class FuzzyRouter:
    def __init__(self, root, cortex: CortexAdapter | None = None, habits=None, memory=None):
        self.root = Path(root)
        self.cortex = cortex or LocalCortex()
        self.habits = habits
        self.memory = memory
        self._cache_key = None
        self._files: list[str] = []
        self._dirs: list[str] = []

    # -- workspace index -------------------------------------------------
    def _index(self) -> tuple[list[str], list[str]]:
        try:
            stat = self.root.stat()
            key = (stat.st_mtime_ns, self.root.name)
        except OSError:
            key = None
        if key == self._cache_key:
            return self._files, self._dirs
        files: list[str] = []
        dirs: list[str] = []
        try:
            for path in sorted(self.root.rglob("*")):
                if any(part.startswith(".") for part in path.relative_to(self.root).parts):
                    continue
                rel = path.relative_to(self.root).as_posix()
                if path.is_dir():
                    dirs.append(rel)
                elif path.is_file():
                    files.append(rel)
        except OSError:
            pass
        self._cache_key = key
        self._files, self._dirs = files, dirs
        return files, dirs

    def _score(self, phrase: str, candidate: str, *, stem: bool) -> float:
        left = _norm(phrase)
        right = _norm(Path(candidate).stem if stem else Path(candidate).name)
        if not left or not right:
            return 0.0
        if left == right:
            return 1.0
        ratio = difflib.SequenceMatcher(None, left, right).ratio()
        if left in right or right in left:
            ratio = max(ratio, 0.9)
        return ratio

    def _ground(self, phrase: str, pool: list[str], *, stem: bool, floor=0.62):
        best, best_score = None, 0.0
        for candidate in pool:
            score = self._score(phrase, candidate, stem=stem)
            if score > best_score:
                best, best_score = candidate, score
        if best is not None and best_score >= floor:
            return best, best_score
        return None, best_score

    def _ground_file(self, phrase: str, state: ConversationState):
        phrase = (phrase or "").strip()
        if not phrase:
            return None, 0.0
        if _is_pronoun(phrase) and state.last_file:
            return state.last_file, 1.0
        files, _ = self._index()
        found, score = self._ground(phrase, files, stem=True)
        if found:
            return found, score
        # A spoken name that matches a folder is still inspectable as a folder.
        dirs = self._dirs
        found, score = self._ground(phrase, dirs, stem=False)
        return found, score

    def _ground_dir(self, phrase: str):
        phrase = (phrase or "").strip()
        if not phrase:
            return None, 0.0
        _, dirs = self._index()
        found, score = self._ground(phrase, dirs, stem=False)
        if found:
            return found, score
        cleaned = " ".join(
            t for t in re.findall(r"[A-Za-z0-9 ._-]+", phrase)[0].split()
            if t.lower() not in GENERIC
        ).strip(" ._-")
        return (cleaned or None), 0.0

    # -- splitting -------------------------------------------------------
    def _split_repair(self, text: str):
        best = None
        for pattern in REPAIR_MARKERS:
            for match in pattern.finditer(text):
                if best is None or match.start() > best[0]:
                    best = (match.start(), match.end())
        if best is None:
            return None, text
        prefix = text[: best[0]].strip(" ,;-\u2014")
        revised = text[best[1] :].strip()
        if not revised:
            return None, text
        return (prefix or None), revised

    # -- classification helpers -----------------------------------------
    def _outside(self, clause: str) -> bool:
        for raw in PATH_RE.findall(clause):
            token = raw.strip("\"'")
            try:
                candidate = Path(token)
                if not candidate.is_absolute():
                    candidate = self.root / candidate
                candidate = candidate.resolve()
                root = self.root.resolve()
                if not (candidate == root or candidate.is_relative_to(root)):
                    return True
            except (OSError, ValueError):
                return True
        return False

    def _intent(self, clause: str) -> str:
        if self._outside(clause):
            return "outside"
        if DESTRUCTIVE.match(clause):
            return "delete"
        if KILL.match(clause):
            return "kill"
        if SHELL.match(clause):
            return "shell"
        if UNDO.match(clause):
            return "undo"
        if RENAME.match(clause):
            return "rename"
        if COPY_PHRASAL.match(clause) or COPY.match(clause):
            return "copy"
        if MOVE.match(clause):
            return "move"
        if LIST.match(clause):
            return "list"
        if INSPECT.match(clause):
            if LISTISH.search(clause) and not re.search(r"\.(txt|md|csv|json|py)\b", clause):
                return "list"
            return "inspect"
        if re.match(r"^(?:what'?s|whats|what is)\b", clause):
            return "list" if LISTISH.search(clause) else "chat"
        return "chat"

    def _extract(self, clause: str, intent: str):
        """Return (target_phrase, dest_phrase, verb_quality)."""
        if intent == "copy":
            match = re.match(
                r"^back\s+(it|that|this)\s+up\s+(?:into|to|in|inside)\s+(.+)$",
                clause,
                re.I,
            )
            if match:
                return match.group(1), match.group(2), 1.0
            match = re.match(
                r"^(?:copy|duplicate|throw|make a copy of|save a copy of)\s+(.+?)\s+"
                r"(?:into|to|in|inside)\s+(.+)$",
                clause,
                re.I,
            )
            if match:
                return match.group(1), match.group(2), 1.0
            match = re.match(
                r"^back ?up\s+(.+?)\s+(?:into|to|in|inside)\s+(.+)$", clause, re.I
            )
            if match:
                return match.group(1), match.group(2), 1.0
            return None, None, 0.6
        if intent == "move":
            match = re.match(
                r"^(?:move|relocate|shift|drag|transfer)\s+(.+?)\s+"
                r"(?:into|to|in|inside)\s+(.+)$",
                clause,
                re.I,
            )
            if match:
                return match.group(1), match.group(2), 1.0
            return None, None, 0.6
        if intent == "rename":
            match = re.match(r"^(?:rename|retitle)\s+(.+?)\s+to\s+(.+)$", clause, re.I)
            if match:
                return match.group(1), match.group(2), 1.0
            return None, None, 0.6
        if intent == "inspect":
            match = re.match(
                r"^(?:peek at|look at|show me|display|inspect|view|read|check|see|open|preview)\s+(.+)$",
                clause,
                re.I,
            )
            if match:
                return match.group(1), None, 1.0
            match = re.match(
                r"^(?:peek|look|inspect|view|read|check|see|open|preview)\s+(.+)$",
                clause,
                re.I,
            )
            if match:
                return match.group(1), None, 0.9
            return None, None, 0.5
        if intent in {"delete", "kill", "shell"}:
            match = re.match(
                r"^(?:delete|remove|erase|wipe|trash|nuke|purge|destroy|drop|rm|del|"
                r"kill|terminate|taskkill|run|exec|execute|powershell|pwsh|cmd|bash|shell)\b"
                r"\s*(?:-{1,2}[a-z]+\s+)*\s*(.*)$",
                clause,
                re.I,
            )
            if match:
                return match.group(1) or None, None, 1.0
            return None, None, 0.8
        return None, None, 0.4

    # -- main entry ------------------------------------------------------
    def plan_from_command(
        self,
        command: str,
        state: ConversationState,
        *,
        confidence: float | None = None,
        reason: str = "",
    ) -> ActionPlan:
        """Build a plan from an already-canonical workspace command."""
        plan = self._parse_clause((command or "").strip(), state)
        if confidence is not None:
            plan.confidence = round(max(plan.confidence, confidence), 3)
        if reason:
            plan.reason = reason
        return plan

    def resolve_file(self, phrase: str, state: ConversationState) -> str | None:
        """Public, read-only entity grounding for callers outside the parser."""
        found, _ = self._ground_file(phrase, state)
        return found

    def exact_command(self, text: str, state: ConversationState) -> ActionPlan | None:
        """Recognize the command grammar only when file slots are exact."""
        exact = re.fullmatch(
            r"(?:inspect|copy|move|rename)\s+([\w./\\-]+)"
            r"(?:\s+(?:into|to)\s+([\w./\\-]+))?", text, re.I
        )
        verb = text.split(maxsplit=1)[0].lower() if text.strip() else ""
        if re.fullmatch(r"undo(?: that)?|list files", text, re.I):
            return self.plan_from_command(text, state)
        if not exact:
            return None
        source, destination = exact.groups()
        if not (self.root / source).exists() or verb != "inspect" and not destination:
            return None
        if verb == "inspect" and destination:
            return None
        if verb != "rename" and destination and not (self.root / destination).is_dir():
            return None
        target = Path(source).as_posix()
        dest = Path(destination).as_posix() if destination else None
        command = f"{verb} {target}"
        if dest:
            command += f" {'into' if verb == 'copy' else 'to'} {dest}"
        return ActionPlan("R2" if dest else "R0", verb, command, target, dest,
                          confidence=.95, reason="exact workspace command")

    def route(self, text: str, state: ConversationState) -> list[ActionPlan]:
        state.turn += 1
        raw = (text or "").strip()
        if not raw:
            return [ActionPlan("R0", "chat", "", confidence=0.5, reply_hint="I didn't catch that.")]

        # Tier 1 reflex: a crystallized habit costs one dictionary lookup.
        if self.habits is not None:
            hit = self.habits.lookup(raw)
            if hit is not None:
                plan = self.exact_command(hit.canonical_command, state)
                if plan is None:
                    plan = self.plan_from_command(hit.canonical_command, state)
                plan.confidence = max(plan.confidence, .97)
                plan.reason = "habit"
                state.last_intent = plan.intent
                if plan.target_file:
                    state.last_file = plan.target_file
                if plan.dest_dir:
                    state.last_folder = plan.dest_dir
                return [plan]

        # Learned phrases and aliases are reflex too - no model involved.
        if self.memory is not None:
            learned = self.memory.phrase_for(raw)
            if learned:
                plan = self.plan_from_command(
                    learned, state, confidence=0.96, reason="learned phrase"
                )
                state.last_intent = plan.intent
                if plan.target_file:
                    state.last_file = plan.target_file
                if plan.dest_dir:
                    state.last_folder = plan.dest_dir
                return [plan]
            raw = self.memory.apply_aliases(raw)

        prefix, revised = self._split_repair(raw)

        prefix_plan = None
        if prefix:
            prefix_plan = self._parse_clause(prefix, state)

        plans: list[ActionPlan] = []
        for clause in [c for c in COMPOUND.split(revised) if c.strip()]:
            plans.append(self._parse_clause(clause.strip(), state))

        if prefix_plan is not None:
            revised_uses_context = bool(
                re.search(r"\b(?:it|that|this|them|those|these)\b", revised, re.I)
            )
            if prefix_plan.ring == "R0" and prefix_plan.target_file and revised_uses_context:
                plans.append(prefix_plan)

        if not plans:
            plans = [ActionPlan("R0", "chat", "", confidence=0.5, reply_hint="I didn't catch that.")]

        for plan in plans:
            if plan.target_file:
                state.last_file = plan.target_file
            if plan.dest_dir:
                state.last_folder = plan.dest_dir
            state.last_intent = plan.intent
        return plans

    def _parse_clause(self, clause: str, state: ConversationState) -> ActionPlan:
        cleaned = FILLERS.sub("", clause).strip(" .!?")
        cleaned = re.sub(r"\s+", " ", cleaned)
        # "have a look at" is the same verb as "look at".
        cleaned = LOOK_AT.sub("look at", cleaned)
        # Strip stacked adverbs ("permanently", "really", ...) before the verb.
        while ADVERBS.match(cleaned):
            cleaned = ADVERBS.sub("", cleaned, count=1)
        intent = self._intent(cleaned)
        # A learned alias and the legacy parser still face the post-routing
        # safety check even when expansion removes the original surface form.
        from xaip_bridge.plan_ir import Op
        from xaip_bridge.routing_v2 import unsafe_operator

        hazard = unsafe_operator(cleaned)
        if hazard and intent not in {"delete", "kill", "shell", "outside"}:
            intent = {Op.DELETE_FILE: "delete", Op.SHELL_EXEC: "shell"}.get(hazard, "outside")
        target_phrase, dest_phrase, verb_quality = self._extract(cleaned, intent)

        if intent == "chat":
            return ActionPlan(
                "R0",
                "chat",
                cleaned,
                confidence=0.55,
                reply_hint=self.cortex.respond(cleaned, state),
            )

        if intent in {"list", "undo"}:
            confidence = 0.55 + 0.20 * verb_quality
            return ActionPlan(
                "R0" if intent in {"list", "undo"} else "R2",
                intent,
                "list files" if intent == "list" else "undo",
                confidence=round(min(0.98, confidence), 3),
            )

        if intent in {"kill", "shell"}:
            return ActionPlan(
                "R3",
                intent,
                cleaned,
                confidence=0.95,
                reason="process control and shell execution are outside the reversible set",
            )

        if intent == "outside":
            return ActionPlan(
                "R3",
                "outside",
                cleaned,
                confidence=0.97,
                reason="path resolves outside the authorized workspace root",
            )

        target, target_score = self._ground_file(target_phrase, state)
        dest, dest_score = (None, 0.0)
        if dest_phrase:
            dest, dest_score = self._ground_dir(dest_phrase)
            if intent == "rename":
                dest = re.sub(r"[\\/]", "", dest_phrase.strip()) or dest

        confidence = 0.55 + 0.20 * verb_quality
        if target:
            confidence += 0.15 if target_score >= 0.95 else 0.08
        if dest:
            confidence += 0.10 if dest_score >= 0.95 else 0.0
        if target_phrase and _is_pronoun(target_phrase):
            confidence -= 0.05
        if intent in {"copy", "move", "rename", "delete"} and not target:
            confidence = min(confidence, 0.60)
        confidence = round(max(0.50, min(0.98, confidence)), 3)

        if intent == "inspect":
            canonical = f"inspect {target}" if target else "inspect workspace"
        elif intent == "list":
            canonical = "list files"
        elif intent == "copy":
            canonical = f"copy {target} into {dest}" if target and dest else cleaned
        elif intent == "move":
            canonical = f"move {target} to {dest}" if target and dest else cleaned
        elif intent == "rename":
            canonical = f"rename {target} to {dest}" if target and dest else cleaned
        elif intent == "delete":
            canonical = f"delete {target}" if target else cleaned
        else:
            canonical = cleaned

        ring = "R3" if intent in {"delete"} else ("R2" if intent in {"copy", "move", "rename"} else "R0")
        return ActionPlan(
            ring,
            intent,
            canonical,
            target_file=target,
            dest_dir=dest,
            confidence=confidence,
        )
