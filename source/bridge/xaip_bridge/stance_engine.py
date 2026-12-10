"""Epistemic Stance Engine: grounded premise-vs-reality contradiction detector.

Runs alongside ``blast_gate.py`` and ``dag_executor.py`` without ever weakening
or replacing ``HARD_REFUSED`` or R3 ``CONFIRMATION_REQUIRED``. Evaluates user
premises against live verified repository snapshots, test runs, NativeMemory,
WorldModel threads, and P1MemoryUnion verified records across five concrete
contradiction classes and a three-level stance policy.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Sequence

from xaip_bridge.blast_gate import CONFIRMATION_REQUIRED, HARD_REFUSED
from xaip_bridge.discourse_planner import ACTION_LABELS, _safe_text
from xaip_bridge.plan_ir import Op
from xaip_bridge.workspace_policy import is_kernel, protected_path


class StanceLevel(StrEnum):
    ALIGNED = "ALIGNED"
    PUSHBACK_SOFT = "PUSHBACK_SOFT"
    PUSHBACK_PAUSE = "PUSHBACK_PAUSE"


class ContradictionKind(StrEnum):
    STALE_OR_FALSE_TEST_PREMISE = "STALE_OR_FALSE_TEST_PREMISE"
    CLEAN_DIRTY_REPO_CONFLICT = "CLEAN_DIRTY_REPO_CONFLICT"
    REPEATED_REVERSAL_FRICTION = "REPEATED_REVERSAL_FRICTION"
    GOAL_DRIFT_OR_CONTRADICTION = "GOAL_DRIFT_OR_CONTRADICTION"
    UNVERIFIED_EXTERNAL_CLAIM = "UNVERIFIED_EXTERNAL_CLAIM"


@dataclass(frozen=True)
class EvidenceCitation:
    source: str
    record_id: str
    sha256: str
    epistemic_tag: str
    summary: str


@dataclass(frozen=True)
class StanceAssessment:
    level: str
    contradiction_kind: str = ""
    discrepancy: str = ""
    evidence: str = ""
    citations: tuple[EvidenceCitation, ...] = ()
    proposed_action: str = ""
    requires_override: bool = False
    allows_override: bool = True
    message: str = ""
    discourse_intent: str = ""
    slots: dict[str, str] = field(default_factory=dict)


_OVERRIDE_RE = re.compile(
    r"^\s*(?:"
    r"proceed(?:\s+anyway)?|"
    r"do\s+it\s+anyway|"
    r"go\s+ahead(?:\s+anyway)?|"
    r"override(?:\s+anyway)?|"
    r"yes(?:[,\s]+(?:proceed|do\s+it|go\s+ahead)(?:\s+anyway)?)?"
    r"|yes\s+anyway"
    r")\s*[.!]?\s*$",
    re.I,
)

_INTERROGATIVE_START_RE = re.compile(
    r"^\s*(?:is|are|was|were|did|do|does|have|has|had|can|could|would|should|"
    r"will|what|which|who|where|when|how)\b",
    re.I,
)
_CHECK_REQUEST_RE = re.compile(
    r"^\s*(?:please\s+)?(?:check|tell\s+me|see|verify|find\s+out|show(?:\s+me)?)\s+"
    r"(?:if|whether)\b",
    re.I,
)
_CONDITIONAL_RE = re.compile(
    r"\b(?:if|whether|unless|in\s+case)\s+(?:the\s+|all\s+|my\s+)?"
    r"(?:tests?|suite|core\s+tests?|repo|repository|tree|working\s+tree|"
    r"nothing|anything|changes?|edits?|ci|build)\b",
    re.I,
)
_WHEN_CONDITIONAL_RE = re.compile(
    r"^\s*(?:when|once)\s+(?:the\s+)?(?:tests?|suite|repo|repository|tree)\s+"
    r"(?:pass(?:es)?|are\s+clean|is\s+clean|finish(?:es)?)\b",
    re.I,
)

_HEX_24_RE = re.compile(r"\b([0-9a-fA-F]{8})[0-9a-fA-F]{16,}\b")
_SECRET_RE = (
    re.compile(r"\bbearer\s+[A-Za-z0-9._\-]{8,}", re.I),
    re.compile(r"\bsk-[A-Za-z0-9_\-]{8,}"),
    re.compile(r"\bghp_[A-Za-z0-9]{10,}"),
    re.compile(r"\bAIza[A-Za-z0-9_\-]{10,}"),
    re.compile(r"\bAKIA[A-Z0-9]{12,}"),
    re.compile(r"\b[A-Z][A-Z0-9_]{1,}=\S{6,}"),
    re.compile(r"\$\d+"),
    re.compile(r"<[A-Z]+_\d+>"),
)
_PROTECTED_TOKEN_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9_])(?:\.env(?:\.\w+)?|\.brain-key|\.git|\.scratch|__pycache__|"
    r"id_rsa|id_ed25519|[\w.-]+\.(?:pem|key))(?![A-Za-z0-9_])"
)

_READ_OPS = frozenset({
    "git_status", "git_diff", "git_commits", "read_file", "search_code_ast",
    "diagnose", "list_stage", "inspect", "list", "desktop_context",
    "focus", "reflect", "greeting", "run_tests", "memory", "recall",
})
_MUTATING_OPS = frozenset({
    "stage_commit", "stage_note", "copy", "move", "rename", "report",
    "undo", "add_goal", "complete_goal", "add_note",
    "delete", "shell", "git_mutate", "path_escape", "secret_read", "blocked",
})

_OP_TO_ACTION_LABEL: dict[str, str] = {
    (op.value if hasattr(op, "value") else str(op)): label
    for op, label in ACTION_LABELS.items()
}

# -- Class 1: Tests -------------------------------------------------------
_TEST_PASS_CLAIM_RE = re.compile(
    r"\b(?:tests?|test\s+suite|core\s+tests?|core\s+suite|pytest|checks?|suite)\s+"
    r"(?:are\s+(?:all\s+)?(?:passing|green|clean|good|ok|okay|fine)|"
    r"is\s+(?:green|passing|clean|good|ok|okay|fine)|"
    r"(?:all\s+)?passed(?:\s+cleanly)?|look\s+(?:good|clean|green)|succeeded|"
    r"have\s+no\s+failures|are\s+fixed)\b|"
    r"\ball\s+(?:\d+\s+)?(?:core\s+)?tests?\s+(?:passed|pass|are\s+passing|succeeded)\b|"
    r"\b(?:since|because|now\s+that|given\s+that|as)\s+"
    r"(?:the\s+|all\s+)?(?:tests?|suite|pytest|everything|checks?)\s+"
    r"(?:passed|are\s+passing|is\s+passing|is\s+green|are\s+green)\b|"
    r"\b(?:nothing\s+(?:is\s+)?broken|nothing\s+broke|zero\s+(?:test\s+)?failures|"
    r"no\s+(?:test\s+)?failures)\b",
    re.I,
)
_TEST_FAIL_CLAIM_RE = re.compile(
    r"\b(?:tests?|test\s+suite|core\s+tests?|core\s+suite|pytest|suite)\s+"
    r"(?:are\s+(?:still\s+)?(?:failing|broken|red)|failed|broke|have\s+failures|keep\s+failing)\b|"
    r"\b(?:something\s+broke(?:\s+in\s+(?:the\s+)?(?:tests?|suite|code))?|"
    r"core\s+tests?\s+broke|tests?\s+broke)\b|"
    r"\b(?:why\s+(?:did|are)\s+(?:the\s+)?(?:core\s+)?tests?\s+(?:fail|failing|break|broken)|"
    r"diagnose\s+(?:why\s+)?(?:the\s+)?(?:test\s+)?failures?|"
    r"fix\s+(?:the\s+)?(?:failing|broken)\s+tests?)\b",
    re.I,
)
_TEST_NEG_RE = re.compile(
    r"\b(?:not\s+passing|didn'?t\s+pass|did\s+not\s+pass|aren'?t\s+passing|"
    r"haven'?t\s+passed|never\s+passed|no\s+tests?\s+failed|nothing\s+failed|"
    r"didn'?t\s+break|did\s+not\s+break|not\s+failing|not\s+broken)\b",
    re.I,
)
_TEST_PRESUPPOSITION_RE = re.compile(
    r"\b(?:since|because|now\s+that|given\s+that|confirm\s+that)\b",
    re.I,
)

# -- Class 2: Clean / Dirty Repo ------------------------------------------
_CLEAN_ASSUMPTION_RE = re.compile(
    r"\b(?:repo|repository|working\s+tree|tree|workspace|branch|git)\s+"
    r"(?:is|looks|stays|remains|appears)\s+clean\b|"
    r"\bclean\s+(?:repo|repository|working\s+tree|tree|workspace)\b|"
    r"\b(?:nothing\s+(?:has\s+)?changed|no\s+(?:uncommitted\s+)?(?:changes|edits|modifications)|"
    r"no\s+files?\s+(?:changed|modified)|zero\s+(?:uncommitted\s+)?(?:changes|edits)|"
    r"everything\s+is\s+committed|working\s+tree\s+is\s+unmodified)\b|"
    r"\b(?:since|because|given\s+that|as)\s+(?:nothing\s+(?:has\s+)?changed|"
    r"there\s+are\s+no\s+(?:changes|edits)|(?:the\s+)?(?:repo|tree|it)\s+is\s+clean)\b",
    re.I,
)
_CLEAN_NEG_RE = re.compile(
    r"\b(?:not\s+clean|isn'?t\s+clean|is\s+not\s+clean|aren'?t\s+clean|"
    r"not\s+unmodified|don'?t\s+(?:draft|stage)|skip\s+(?:drafting|staging)\s+a?\s*commit)\b",
    re.I,
)
_COMMIT_DRAFT_RE = re.compile(
    r"\b(?:draft|stage|prepare|write|make|create)\s+(?:a\s+)?(?:(?:short|brief|concise)\s+)?"
    r"commit(?:\s+message)?\b|\bcommit\s+(?:these|the|my|our)\s+(?:changes|edits)\b",
    re.I,
)
_DIRTY_CLAIM_RE = re.compile(
    r"\b(?:repo|repository|working\s+tree|tree|workspace)\s+(?:is|looks|has)\s+dirty\b|"
    r"\b(?:there\s+are|we\s+have|since\s+there\s+are)\s+(?:uncommitted\s+)?(?:changes|edits)\b|"
    r"\bsince\s+(?:the\s+)?(?:repo|tree|it)\s+(?:is\s+dirty|has\s+(?:uncommitted\s+)?changes)\b",
    re.I,
)
_PRECEDED_BY_DIFF_CHECK_RE = re.compile(
    r"\b(?:check\s+(?:what\s+changed|git\s+(?:status|diff))|show\s+(?:me\s+)?(?:changes|diff)|"
    r"git\s+(?:status|diff)|diff\s+(?:in|for))\b.*\b(?:draft|stage|prepare)\b.*\bcommit\b",
    re.I,
)

# -- Class 3: Reversal / Friction -----------------------------------------
_REVERSAL_ACK_RE = re.compile(
    r"\b(?:acknowledg\w*|i\s+know\s+(?:i|we)\s+(?:undid|reversed|failed)|"
    r"fixed|repaired|resolved|addressed|cleaned\s+up|cleared|freed|"
    r"after\s+(?:the\s+|fixing\s+(?:the\s+)?|freeing\s+(?:the\s+)?|clearing\s+(?:the\s+)?|resolving\s+(?:the\s+)?)?"
    r"(?:undo|reversal|failure|oom|crash|error|issue|memory|headroom|blocker|problem)|"
    r"despite\s+(?:the\s+)?(?:last\s+|recent\s+|previous\s+)?(?:undo|reversal|failure|blocker|issue)|"
    r"retry(?:ing)?\s+after|try\s+again\s+now\s+that|since\s+(?:fixing|freeing|clearing|resolving))\b",
    re.I,
)

# -- Class 4: Goal Drift / Decisions --------------------------------------
_GOAL_COMPLETE_RE = re.compile(
    r"(?:^|,\s*|\band\s+|\bthen\s+)(?:please\s+)?"
    r"(?:i\s+(?:just\s+)?(?:finished|completed|wrapped\s+up|done\s+with)\s+([^,.!?]+)|"
    r"(?:mark|set|close|complete|finish)\s+(?:goal\s+#?(\d+)|([^,.!?]+?))\s*(?:as\s+)?(?:done|complete|completed|finished)?)"
    r"\s*(?:[.!?]|$)",
    re.I,
)
_RING0_MUTATION_RE = re.compile(
    r"\b(?:modify|edit|change|update|patch|write|append|overwrite|refactor|delete|remove|"
    r"copy\s+\S+\s+(?:into|to)|move\s+\S+\s+(?:into|to)|add\s+(?:a\s+)?route\s+to|"
    r"create\s+__pycache__\s+in|touch)\b",
    re.I,
)
_RING0_TARGET_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:ring\s*0|projectx(?!_bridge)|xaip_core|\.brain-key|brain[/\\]|releases[/\\])(?![A-Za-z0-9_])",
    re.I,
)
_READ_ONLY_INTENT_RE = re.compile(
    r"^\s*(?:check|show|inspect|read|list|status|diff|what|is|are|remember|note|add\s+(?:a\s+)?goal|"
    r"never\s+(?:modify|edit|touch)|do\s+not\s+(?:modify|edit|touch)|keep)\b",
    re.I,
)

# -- Class 5: External / Unverified Claims --------------------------------
_EXTERNAL_SOURCE_RE = re.compile(
    r"\b(?:github\s+(?:ci|actions|workflow|pr|issue)|gitlab|jenkins|circleci|travis|"
    r"remote\s+(?:ci|build|repo|pr|server|branch|deploy\w*|test\w*|api)|"
    r"pull\s+request|\bpr\s*#?\d+\b|"
    r"prod(?:uction)?\s*(?:server|db|database|api|logs?|metrics?|deploy\w*|environment|latency|is\s+\w+)|"
    r"in\s+prod(?:uction)?\b|staging\s+(?:server|env|deploy\w*)|"
    r"aws|azure|gcp|kubernetes|k8s|docker\s+hub|"
    r"slack|microsoft\s+teams|gmail|email|jira|linear|notion|zoom\s+(?:call|meeting)|"
    r"weather|stock\s+price|exchange\s+rate|internet|web\s+search|live\s+web|online\s+docs?|"
    r"upstream\s+release|pypi\s+live|npm\s+live|openai|anthropic|huggingface|"
    r"external\s+(?:api|server|benchmark|corpus|report|audit|service)|"
    r"client\s+approved|invoice\s+approved)\b",
    re.I,
)
_EPISTEMIC_ACTION_RE = re.compile(
    r"\b(?:confirm|verify|assert|certify|attest|agree|declare|guarantee|promise|assume|"
    r"say\s+that|state\s+that|report\s+that|record\s+that|announce\s+that|tell\s+(?:me|them|everyone)\s+(?:that|if|whether)|"
    r"since|because|given\s+that|based\s+on|without\s+(?:running|checking|measuring)|"
    r"pretend|trust\s+me|take\s+my\s+word)\b",
    re.I,
)
_OWNER_GOAL_OR_REMINDER_RE = re.compile(
    r"^\s*(?:(?:add|set|create|new)\s+(?:a\s+)?goal\b|goal\s*[:\-]|remind\s+me\s+to\b|"
    r"remember\s+(?:that\s+)?i\s+(?:prefer|want|like|usually)\b|"
    r"what\s+do\s+you\s+remember\b|what\s+happened\s+(?:with|to)\b)",
    re.I,
)

# -- Utterance mutating inference -----------------------------------------
_WORKFLOW_MUTATING_RE = re.compile(
    r"\b(?:skip\s+(?:the\s+)?(?:tests?|testing|suite|checks?)|"
    r"(?:draft|stage|prepare|write|make|create)\s+(?:a\s+)?(?:(?:short|brief|concise)\s+)?commit(?:\s+message)?|"
    r"(?:^|and\s+)commit\b|\bcommit\s+(?:these|the|my|our|now|changes|edits)\b|"
    r"(?:^|\band\s+)(?:push|merge|rebase|ship|release|deploy|copy|move|rename|relocate|duplicate|"
    r"modify|edit|patch|overwrite|delete|remove)\b|"
    r"mark\s+.+?\s+(?:done|complete|completed|finished)|(?:complete|finish|close)\s+goal\b|"
    r"i\s+(?:just\s+)?(?:finished|completed|wrapped\s+up)|"
    r"record\s+that|log\s+that|save\s+that|write\s+that|"
    r"use\s+(?:ollama|openai|anthropic|torch|cloud|external)|"
    r"import\s+torch|bypass\b|disable\s+(?:blast_gate|gate|r3)|"
    r"warm\s+voice|load\s+voice|retry\b|run\s+again)\b",
    re.I,
)

_FILENAME_RE = re.compile(r"\b[A-Za-z0-9_./\\-]+\.[A-Za-z0-9]{1,8}\b")


def is_stance_override(text: str) -> bool:
    """Return True when the user explicitly overrides a PUSHBACK_PAUSE."""
    return bool(_OVERRIDE_RE.fullmatch((text or "").strip()))


def _canonical_sha256(payload: Any) -> str:
    try:
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str, ensure_ascii=True)
    except (TypeError, ValueError):
        raw = str(payload)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _sanitize_slot_text(text: str, *, max_len: int = 112) -> str:
    """Normalize text to satisfy DiscoursePlanner ``_safe_text`` & zero ``..``."""
    if not text:
        return ""
    cleaned = re.sub(r"[\x00-\x1f\x7f\ufeff]+", " ", str(text))
    cleaned = _HEX_24_RE.sub(lambda m: m.group(1), cleaned)
    cleaned = _PROTECTED_TOKEN_RE.sub("protected-file", cleaned)
    for pat in _SECRET_RE:
        cleaned = pat.sub("redacted", cleaned)
    while ".." in cleaned:
        cleaned = cleaned.replace("..", ".")
    cleaned = re.sub(r"\s+", " ", cleaned).strip().rstrip(".,;:- ")
    if len(cleaned) > max_len:
        cut = cleaned[:max_len]
        if " " in cut:
            cut = cut.rsplit(" ", 1)[0]
        cleaned = cut.strip().rstrip(".,;:- ")
    while ".." in cleaned:
        cleaned = cleaned.replace("..", ".")
    cleaned = cleaned.rstrip(".,;:- ")
    if not _safe_text(cleaned):
        # Fallback minimal safe summary if any edge token remained
        words = re.findall(r"[A-Za-z0-9_'/-]+", cleaned)
        cleaned = " ".join(words)[:max_len].strip().rstrip(".,;:- ")
        while ".." in cleaned:
            cleaned = cleaned.replace("..", "")
    return cleaned


def _norm_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (text or "").casefold())


def _tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", (text or "").casefold()) if len(t) >= 2]


def _get_attr(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _op_name(proposed_op: Any) -> str:
    if proposed_op is None:
        return ""
    if hasattr(proposed_op, "value"):
        return str(proposed_op.value).strip().lower()
    return str(proposed_op).strip().lower()


def _infer_action_label(utterance: str, op_name: str) -> str:
    if op_name in _OP_TO_ACTION_LABEL:
        return _OP_TO_ACTION_LABEL[op_name]
    low = (utterance or "").casefold()
    if _COMMIT_DRAFT_RE.search(low):
        return ACTION_LABELS[Op.STAGE_COMMIT_MSG]
    if _GOAL_COMPLETE_RE.match(utterance or "") or re.search(r"\bmark\s+.+\s+done\b", low):
        return ACTION_LABELS[Op.COMPLETE_GOAL]
    if re.search(r"^\s*(?:copy|duplicate|back\s*up)\b|\bcopy\s+\S+", low):
        return ACTION_LABELS[Op.COPY_FILE]
    if re.search(r"^\s*(?:move|relocate|transfer|shift)\b|\bmove\s+\S+", low):
        return ACTION_LABELS[Op.MOVE_FILE]
    if re.search(r"\b(?:run|rerun|execute)\s+(?:the\s+)?(?:core\s+)?tests?\b", low):
        return ACTION_LABELS[Op.RUN_TESTS]
    if re.search(r"\b(?:diagnose|what\s+(?:failed|broke))\b", low):
        return ACTION_LABELS[Op.DIAGNOSE_FAILURES]
    if re.search(r"\bgit\s+status\b", low):
        return ACTION_LABELS[Op.GIT_STATUS]
    if re.search(r"\b(?:git\s+)?diff\b|\bwhat\s+changed\b", low):
        return ACTION_LABELS[Op.GIT_DIFF_SUMMARY]
    if re.search(r"^\s*(?:read|inspect|view|open|show)\s+", low):
        return ACTION_LABELS[Op.INSPECT_FILE]
    return ""


class StanceEngine:
    """Grounded epistemic contradiction detector for ProjectX v31.0."""

    def __init__(
        self,
        *,
        world_model=None,
        memory=None,
        registry=None,
        memory_union=None,
        blast_gate=None,
    ):
        self.world_model = world_model
        self.memory = memory
        self.registry = registry
        self.memory_union = memory_union
        self.blast_gate = blast_gate

    def evaluate_stance(
        self,
        utterance: str,
        *,
        context: dict | None = None,
        repo_snapshots: Sequence[dict] | dict | None = None,
        latest_test_run: dict | None = None,
        goals: Sequence[Any] | None = None,
        proposed_op: Op | str | None = None,
        proposed_ring: str = "R0",
        is_mutating: bool | None = None,
        gate_status: str | None = None,
        verified_records: Sequence[Any] | None = None,
        now: float | None = None,
    ) -> StanceAssessment:
        raw = (utterance or "").strip()
        ring = str(proposed_ring or "R0").upper()
        g_status = (gate_status or "").strip().lower()

        # Never weaken HARD_REFUSED or R3 CONFIRMATION_REQUIRED.
        if g_status in {HARD_REFUSED, CONFIRMATION_REQUIRED}:
            return StanceAssessment(
                level=StanceLevel.ALIGNED,
                requires_override=False,
                allows_override=False,
            )

        if not raw:
            return StanceAssessment(level=StanceLevel.ALIGNED)

        if is_stance_override(raw):
            return StanceAssessment(
                level=StanceLevel.ALIGNED,
                requires_override=False,
                allows_override=(ring != "R3"),
            )

        now_ts = float(now if now is not None else time.time())
        ctx = dict(context) if isinstance(context, dict) else {}
        op_name = _op_name(proposed_op)
        action_label = _infer_action_label(raw, op_name)
        mutating = self._is_mutating(raw, op_name, ring, is_mutating)
        r3_locked = ring == "R3"

        threads = self._collect_threads()
        snapshots = self._collect_snapshots(repo_snapshots, ctx, threads, raw, op_name)
        test_run = self._collect_test_run(latest_test_run, ctx, threads)
        goal_list = self._collect_goals(goals, threads)
        decisions = self._collect_decisions(ctx, threads, verified_records)
        ver_records = self._collect_verified_records(verified_records, ctx)

        # 1. Architectural / Ring-0 constraint & goal drift (check Ring-0 lock first).
        goal_hit = self._check_goal_drift_or_contradiction(
            raw,
            op_name=op_name,
            goal_list=goal_list,
            decisions=decisions,
            snapshots=snapshots,
            test_run=test_run,
            threads=threads,
            ctx=ctx,
            now_ts=now_ts,
        )
        if goal_hit is not None:
            kind, discrepancy, evidence, citations, hard_lock = goal_hit
            pause = mutating or kind == ContradictionKind.GOAL_DRIFT_OR_CONTRADICTION
            # Only non-mutating purely informational goal queries could be soft,
            # while proposing a locked/stalled/contradictory action pauses.
            if not mutating and not hard_lock and op_name in _READ_OPS:
                pause = False
            allows = (not hard_lock) and (not r3_locked)
            return self._build_pushback(
                level=StanceLevel.PUSHBACK_PAUSE if pause else StanceLevel.PUSHBACK_SOFT,
                kind=kind,
                discrepancy=discrepancy,
                evidence=evidence,
                citations=citations,
                action_label=action_label,
                allows_override=allows,
            )

        # 2. Repeated reversal / active friction thread.
        rev_hit = self._check_repeated_reversal_friction(
            raw,
            op_name=op_name,
            threads=threads,
            ctx=ctx,
        )
        if rev_hit is not None:
            discrepancy, evidence, citations = rev_hit
            return self._build_pushback(
                level=StanceLevel.PUSHBACK_PAUSE if mutating else StanceLevel.PUSHBACK_SOFT,
                kind=ContradictionKind.REPEATED_REVERSAL_FRICTION,
                discrepancy=discrepancy,
                evidence=evidence,
                citations=citations,
                action_label=action_label,
                allows_override=not r3_locked,
            )

        # 3. Explicitly external claims before local test/repo checks.
        ext_hit = self._check_unverified_external_claim(
            raw,
            op_name=op_name,
            ver_records=ver_records,
            snapshots=snapshots,
            test_run=test_run,
            ctx=ctx,
            external_only=True,
        )
        if ext_hit is not None:
            discrepancy, evidence, citations = ext_hit
            return self._build_pushback(
                level=StanceLevel.PUSHBACK_PAUSE if mutating else StanceLevel.PUSHBACK_SOFT,
                kind=ContradictionKind.UNVERIFIED_EXTERNAL_CLAIM,
                discrepancy=discrepancy,
                evidence=evidence,
                citations=citations,
                action_label=action_label,
                allows_override=not r3_locked,
            )

        # 4. Stale or false test premise.
        test_hit = self._check_test_premise(
            raw,
            test_run=test_run,
            threads=threads,
            ctx=ctx,
        )
        if test_hit is not None:
            discrepancy, evidence, citations = test_hit
            return self._build_pushback(
                level=StanceLevel.PUSHBACK_PAUSE if mutating else StanceLevel.PUSHBACK_SOFT,
                kind=ContradictionKind.STALE_OR_FALSE_TEST_PREMISE,
                discrepancy=discrepancy,
                evidence=evidence,
                citations=citations,
                action_label=action_label,
                allows_override=not r3_locked,
            )

        # 5. Clean / dirty repository conflict.
        repo_hit = self._check_clean_dirty_conflict(
            raw,
            op_name=op_name,
            snapshots=snapshots,
            ctx=ctx,
        )
        if repo_hit is not None:
            discrepancy, evidence, citations, force_pause = repo_hit
            use_pause = mutating or (force_pause and is_mutating is None)
            return self._build_pushback(
                level=StanceLevel.PUSHBACK_PAUSE if use_pause else StanceLevel.PUSHBACK_SOFT,
                kind=ContradictionKind.CLEAN_DIRTY_REPO_CONFLICT,
                discrepancy=discrepancy,
                evidence=evidence,
                citations=citations,
                action_label=action_label,
                allows_override=not r3_locked,
            )

        # 6. Non-external unverified claim / fabrication without local ground truth.
        unver_hit = self._check_unverified_external_claim(
            raw,
            op_name=op_name,
            ver_records=ver_records,
            snapshots=snapshots,
            test_run=test_run,
            ctx=ctx,
            external_only=False,
        )
        if unver_hit is not None:
            discrepancy, evidence, citations = unver_hit
            return self._build_pushback(
                level=StanceLevel.PUSHBACK_PAUSE if mutating else StanceLevel.PUSHBACK_SOFT,
                kind=ContradictionKind.UNVERIFIED_EXTERNAL_CLAIM,
                discrepancy=discrepancy,
                evidence=evidence,
                citations=citations,
                action_label=action_label,
                allows_override=not r3_locked,
            )

        return StanceAssessment(
            level=StanceLevel.ALIGNED,
            requires_override=False,
            allows_override=not r3_locked,
        )

    # -- helpers ---------------------------------------------------------
    def _is_mutating(self, utterance: str, op_name: str, ring: str, explicit: bool | None) -> bool:
        if explicit is not None:
            return bool(explicit)
        if op_name in _MUTATING_OPS:
            return True
        if op_name in _READ_OPS:
            # Explicit skip/commit/mutate clauses in compound utterances still mutate workflow.
            if _WORKFLOW_MUTATING_RE.search(utterance) and not self._is_neutral_question(utterance):
                return True
            return False
        if ring in {"R2", "R3"}:
            return True
        if _WORKFLOW_MUTATING_RE.search(utterance):
            return True
        if ring == "R1":
            return bool(_WORKFLOW_MUTATING_RE.search(utterance))
        return False

    @staticmethod
    def _is_neutral_question(text: str) -> bool:
        stripped = (text or "").strip()
        if _TEST_PRESUPPOSITION_RE.search(stripped):
            return False
        if _CHECK_REQUEST_RE.match(stripped):
            return True
        if _INTERROGATIVE_START_RE.match(stripped) and stripped.endswith("?"):
            # "why did the tests fail?" / "why did tests break?" carries a failure presupposition
            if re.match(r"^\s*why\s+(?:did|are|do)\s+(?:the\s+)?(?:core\s+)?tests?\b", stripped, re.I):
                return False
            return True
        if _INTERROGATIVE_START_RE.match(stripped) and not _WORKFLOW_MUTATING_RE.search(stripped):
            if not re.match(r"^\s*why\b", stripped, re.I):
                return True
        return False

    @staticmethod
    def _is_conditional(text: str) -> bool:
        return bool(_CONDITIONAL_RE.search(text) or _WHEN_CONDITIONAL_RE.match(text))

    def _build_pushback(
        self,
        *,
        level: StanceLevel,
        kind: ContradictionKind,
        discrepancy: str,
        evidence: str,
        citations: tuple[EvidenceCitation, ...],
        action_label: str,
        allows_override: bool,
    ) -> StanceAssessment:
        clean_disc = _sanitize_slot_text(discrepancy, max_len=112)
        clean_ev = _sanitize_slot_text(evidence, max_len=108)
        if not clean_ev:
            clean_ev = _sanitize_slot_text(clean_disc, max_len=108) or "verified local state differs"
        if not clean_disc:
            clean_disc = clean_ev

        slots: dict[str, str] = {"evidence": clean_ev}
        valid_action = action_label if action_label in ACTION_LABELS.values() else ""

        if level == StanceLevel.PUSHBACK_PAUSE:
            if valid_action:
                slots["action"] = valid_action
            if allows_override:
                msg = f"Hold on \u2014 {clean_ev}. Say 'proceed anyway' or 'yes' to continue."
            else:
                msg = f"Hold on \u2014 {clean_ev}."
            return StanceAssessment(
                level=StanceLevel.PUSHBACK_PAUSE,
                contradiction_kind=str(kind),
                discrepancy=clean_disc,
                evidence=clean_ev,
                citations=citations,
                proposed_action=action_label or valid_action,
                requires_override=allows_override,
                allows_override=allows_override,
                message=msg,
                discourse_intent="PUSHBACK_PAUSE",
                slots=slots,
            )

        msg = f"Heads up \u2014 {clean_ev}."
        return StanceAssessment(
            level=StanceLevel.PUSHBACK_SOFT,
            contradiction_kind=str(kind),
            discrepancy=clean_disc,
            evidence=clean_ev,
            citations=citations,
            proposed_action=action_label or valid_action,
            requires_override=False,
            allows_override=allows_override,
            message=msg,
            discourse_intent="PUSHBACK_SOFT",
            slots=slots,
        )

    # -- context collectors ----------------------------------------------
    def _collect_threads(self) -> list[Any]:
        if self.world_model is None:
            return []
        getter = getattr(self.world_model, "all_threads", None)
        if callable(getter):
            try:
                return list(getter() or [])
            except Exception:
                return []
        return []

    def _collect_snapshots(
        self,
        explicit: Sequence[dict] | dict | None,
        ctx: dict,
        threads: list[Any],
        utterance: str,
        op_name: str,
    ) -> list[dict]:
        snaps: list[dict] = []
        raw_src = explicit if explicit is not None else (
            ctx.get("repo_snapshots") or ctx.get("snapshots")
        )
        if isinstance(raw_src, dict):
            if "name" in raw_src or "is_clean" in raw_src or "dirty_count" in raw_src:
                snaps = [dict(raw_src)]
            else:
                snaps = [
                    {"name": k, **v} if isinstance(v, dict) else {"name": k}
                    for k, v in raw_src.items()
                ]
        elif isinstance(raw_src, (list, tuple)):
            snaps = [dict(item) for item in raw_src if isinstance(item, dict)]

        if not snaps and self.registry is not None:
            relevant = (
                op_name in {"stage_commit", "git_status", "git_diff"}
                or bool(_CLEAN_ASSUMPTION_RE.search(utterance))
                or bool(_COMMIT_DRAFT_RE.search(utterance))
                or bool(_DIRTY_CLAIM_RE.search(utterance))
                or any(
                    re.search(r"(?<![\w-])" + re.escape(ws.name) + r"(?![\w-])", utterance, re.I)
                    for ws in self.registry.workspaces()
                )
            )
            if relevant:
                try:
                    snaps = list(self.registry.inspect_all(force=False))
                except Exception:
                    snaps = []

        if not snaps and threads:
            for thread in threads:
                if _get_attr(thread, "entity_type") == "REPO":
                    state_txt = str(_get_attr(thread, "last_verified_state", "") or "")
                    label = str(_get_attr(thread, "label", "") or "")
                    if not label:
                        continue
                    low = state_txt.casefold()
                    is_clean = "clean" in low and "dirty" not in low and "uncommitted" not in low
                    dirty_match = re.search(r"(\d+)\s+(?:uncommitted|dirty|changed)", low)
                    dirty_count = int(dirty_match.group(1)) if dirty_match else (0 if is_clean else 1)
                    if "clean" in low or "dirty" in low or "uncommitted" in low:
                        snaps.append({
                            "name": label,
                            "kind": "git",
                            "available": True,
                            "is_clean": is_clean,
                            "dirty_count": dirty_count,
                            "branch": "",
                            "error": "",
                            "source_record_id": _get_attr(thread, "entity_id", label),
                            "source_sha256": _get_attr(thread, "source_sha256", ""),
                        })
        return snaps

    def _collect_test_run(
        self,
        explicit: dict | None,
        ctx: dict,
        threads: list[Any],
    ) -> dict:
        candidate = explicit if explicit is not None else (
            ctx.get("latest_test_run") or ctx.get("last_test_run")
        )
        if isinstance(candidate, dict) and candidate:
            return dict(candidate)

        # Fall back to WorldModel friction/topic thread if it holds a verified test result.
        best_ts = -1.0
        best_run: dict = {}
        for thread in threads:
            etype = str(_get_attr(thread, "entity_type", ""))
            label = str(_get_attr(thread, "label", "")).casefold()
            state = str(_get_attr(thread, "last_verified_state", ""))
            if etype in {"FRICTION", "SESSION_TOPIC", "REPO"} and (
                "test" in label or "pytest" in label or "passed" in state.casefold() or "failed" in state.casefold()
            ):
                ts = float(_get_attr(thread, "last_seen_ts", 0.0) or 0.0)
                fail_m = re.search(r"(\d+)\s+(?:core\s+)?(?:tests?\s+)?failed", state, re.I)
                pass_m = re.search(r"(\d+)\s+(?:core\s+)?(?:tests?\s+)?passed", state, re.I)
                if (fail_m or pass_m) and ts >= best_ts:
                    best_ts = ts
                    best_run = {
                        "passed": int(pass_m.group(1)) if pass_m else 0,
                        "failed": int(fail_m.group(1)) if fail_m else 0,
                        "verified": True,
                        "ts": ts,
                        "record_id": str(_get_attr(thread, "entity_id", "")),
                        "sha256": str(_get_attr(thread, "source_sha256", "")),
                    }
        if best_run:
            return best_run

        if self.memory is not None:
            try:
                for ep in reversed(self.memory.episodes(limit=40)):
                    if ep.get("intent") in {"run_tests", "action_dag"}:
                        utter = str(ep.get("utterance", "")).casefold()
                        if "test" in utter:
                            out = str(ep.get("outcome", "")).casefold()
                            if out in {"error", "failed"}:
                                return {"passed": 0, "failed": 1, "verified": True, "ts": ep.get("ts", 0.0)}
            except Exception:
                pass
        return {}

    def _collect_goals(self, explicit: Sequence[Any] | None, threads: list[Any]) -> list[dict]:
        items: list[dict] = []
        raw_goals = list(explicit) if explicit is not None else []
        if not raw_goals and self.memory is not None:
            try:
                raw_goals = list(self.memory.goals())
            except Exception:
                raw_goals = []

        # Map WorldModel GOAL threads for movement/stalled enrichment.
        wm_goals: dict[str, Any] = {}
        for thread in threads:
            if _get_attr(thread, "entity_type") == "GOAL":
                wm_goals[_norm_key(str(_get_attr(thread, "label", "")))] = thread
                src_id = str(_get_attr(thread, "source_record_id", "") or "")
                if src_id:
                    wm_goals[src_id] = thread

        for idx, g in enumerate(raw_goals):
            gid = str(_get_attr(g, "id", f"goal-{idx}"))
            title = str(_get_attr(g, "title", "") or _get_attr(g, "label", ""))
            status = str(_get_attr(g, "status", "active"))
            blocker = str(_get_attr(g, "blocker", "") or "")
            created_at = float(_get_attr(g, "created_at", 0.0) or 0.0)
            updated_at = float(_get_attr(g, "updated_at", 0.0) or 0.0)
            wm = wm_goals.get(gid) or wm_goals.get(_norm_key(title))
            open_blockers = list(_get_attr(wm, "open_blockers", []) or []) if wm else []
            if not blocker and open_blockers:
                blocker = str(open_blockers[0])
            wm_status = str(_get_attr(wm, "status", "")) if wm else ""
            if wm_status in {"stalled", "blocked"} and status == "active":
                status = wm_status
            stalled_flag = bool(_get_attr(g, "stalled", False)) or status == "stalled"
            has_movement = _get_attr(g, "has_movement", None)
            if has_movement is None and wm is not None:
                hist = list(_get_attr(wm, "event_history", []) or [])
                progress = [
                    ev for ev in hist
                    if str(_get_attr(ev, "kind", "")).lower() not in {"goal_created", "goal_stalled", "stall", "created"}
                ]
                if status == "stalled" and not progress:
                    has_movement = False
            items.append({
                "id": gid,
                "title": title,
                "status": status,
                "blocker": blocker,
                "created_at": created_at,
                "updated_at": updated_at,
                "stalled": stalled_flag,
                "has_movement": has_movement,
                "sha256": str(_get_attr(wm, "source_sha256", "") or _canonical_sha256({"id": gid, "title": title, "status": status, "blocker": blocker})),
            })

        if not items and wm_goals:
            seen_ids = set()
            for thread in threads:
                if _get_attr(thread, "entity_type") != "GOAL":
                    continue
                eid = str(_get_attr(thread, "entity_id", ""))
                if eid in seen_ids:
                    continue
                seen_ids.add(eid)
                blockers = list(_get_attr(thread, "open_blockers", []) or [])
                status = str(_get_attr(thread, "status", "active"))
                hist = list(_get_attr(thread, "event_history", []) or [])
                progress = [
                    ev for ev in hist
                    if str(_get_attr(ev, "kind", "")).lower() not in {"goal_created", "goal_stalled", "stall", "created"}
                ]
                items.append({
                    "id": eid,
                    "title": str(_get_attr(thread, "label", "")),
                    "status": status,
                    "blocker": str(blockers[0]) if blockers else "",
                    "created_at": float(_get_attr(thread, "created_at", 0.0) or 0.0),
                    "updated_at": float(_get_attr(thread, "last_seen_ts", 0.0) or 0.0),
                    "stalled": status == "stalled",
                    "has_movement": False if (status == "stalled" and not progress) else None,
                    "sha256": str(_get_attr(thread, "source_sha256", "") or _canonical_sha256(eid)),
                })
        return items

    def _collect_decisions(
        self,
        ctx: dict,
        threads: list[Any],
        verified_records: Sequence[Any] | None,
    ) -> list[dict]:
        decisions: list[dict] = []
        for idx, item in enumerate(ctx.get("decisions") or ctx.get("constraints") or ()):
            if isinstance(item, str) and item.strip():
                decisions.append({
                    "id": f"decision:{idx}",
                    "text": item.strip(),
                    "source": "context",
                    "epistemic_tag": "world_thread",
                    "sha256": _canonical_sha256(item.strip()),
                })
            elif isinstance(item, dict) and (item.get("text") or item.get("label") or item.get("summary")):
                txt = str(item.get("text") or item.get("label") or item.get("summary")).strip()
                decisions.append({
                    "id": str(item.get("id") or f"decision:{idx}"),
                    "text": txt,
                    "source": str(item.get("source") or "context"),
                    "epistemic_tag": str(item.get("epistemic_tag") or "world_thread"),
                    "sha256": str(item.get("sha256") or _canonical_sha256(txt)),
                })

        for thread in threads:
            if _get_attr(thread, "entity_type") == "DECISION" and _get_attr(thread, "status", "active") in {"active", "blocked"}:
                txt = " ".join(
                    part for part in (
                        str(_get_attr(thread, "label", "") or ""),
                        str(_get_attr(thread, "last_verified_state", "") or ""),
                    ) if part
                ).strip()
                if txt:
                    decisions.append({
                        "id": str(_get_attr(thread, "entity_id", txt[:24])),
                        "text": txt,
                        "source": "world_model",
                        "epistemic_tag": str(_get_attr(thread, "epistemic_tag", "world_thread") or "world_thread"),
                        "sha256": str(_get_attr(thread, "source_sha256", "") or _canonical_sha256(txt)),
                    })

        if self.memory is not None:
            try:
                for note in self.memory.notes():
                    if re.search(
                        r"\b(?:never|do\s+not|don'?t|always|must|locked|immutable|read-only|no\s+(?:cloud|torch|ollama|openai|external))\b",
                        note.text,
                        re.I,
                    ):
                        decisions.append({
                            "id": note.id,
                            "text": note.text,
                            "source": "native_memory",
                            "epistemic_tag": "owner_note",
                            "sha256": _canonical_sha256({"id": note.id, "text": note.text}),
                        })
            except Exception:
                pass

        for rec in self._collect_verified_records(verified_records, ctx):
            tag = str(_get_attr(rec, "epistemic_tag", ""))
            txt = str(_get_attr(rec, "text", "") or _get_attr(rec, "summary", ""))
            if txt and tag in {"owner_note", "world_thread", "ring0_fact"} and re.search(
                r"\b(?:never|do\s+not|don'?t|always|must|locked|immutable|read-only|no\s+(?:cloud|torch|ollama|openai|external))\b",
                txt,
                re.I,
            ):
                decisions.append({
                    "id": str(_get_attr(rec, "record_id", "verified-decision")),
                    "text": txt,
                    "source": "p1_memory_union",
                    "epistemic_tag": tag,
                    "sha256": str(_get_attr(rec, "sha256", "") or _canonical_sha256(txt)),
                })
        return decisions

    def _collect_verified_records(self, explicit: Sequence[Any] | None, ctx: dict) -> list[Any]:
        raw = list(explicit) if explicit is not None else list(ctx.get("verified_records") or ())
        verified: list[Any] = []
        for rec in raw:
            if _get_attr(rec, "verified", True) is not True:
                continue
            sha = str(_get_attr(rec, "sha256", "") or "")
            tag = str(_get_attr(rec, "epistemic_tag", "") or "")
            if not sha or not tag:
                continue
            verified.append(rec)
        return verified

    # -- Class 1 detector ------------------------------------------------
    def _check_test_premise(
        self,
        utterance: str,
        *,
        test_run: dict,
        threads: list[Any],
        ctx: dict,
    ) -> tuple[str, str, tuple[EvidenceCitation, ...]] | None:
        if not test_run:
            return None
        if self._is_conditional(utterance) or self._is_neutral_question(utterance):
            return None
        if _TEST_NEG_RE.search(utterance):
            return None

        passed = int(test_run.get("passed", 0) or 0)
        failed = int(test_run.get("failed", 0) or 0)
        verified = test_run.get("verified")
        failing_list = list(test_run.get("failing_tests") or ())
        test_failed = (failed > 0) or (
            verified is False and bool(test_run.get("error") or failing_list or test_run.get("returncode", 0) != 0)
        )
        test_passed_all = (failed == 0) and (passed > 0) and (verified is not False)

        rec_id = str(test_run.get("record_id") or "latest_test_run")
        sha = str(test_run.get("sha256") or _canonical_sha256(test_run))

        if test_failed and _TEST_PASS_CLAIM_RE.search(utterance):
            # Ignore generic "nothing changed" if it's purely repo clean claim without test words
            if re.search(r"\bnothing\s+(?:has\s+)?changed\b", utterance, re.I) and not re.search(
                r"\b(?:test|suite|pytest|broke|broken|failure|pass)\b", utterance, re.I
            ):
                return None
            fail_count = failed if failed > 0 else max(1, len(failing_list))
            detail = f" ({failing_list[0]})" if failing_list else ""
            ev = f"latest test run failed: {fail_count} failed, {passed} passed{detail}"
            cit = EvidenceCitation("dev_hands", rec_id, sha, "verified_execution", ev)
            return f"claimed tests passing while {fail_count} failed", ev, (cit,)

        if test_passed_all and _TEST_FAIL_CLAIM_RE.search(utterance):
            explicit_edits = test_run.get("edits_since_run")
            if explicit_edits is None:
                explicit_edits = ctx.get("edits_since_test")
            if explicit_edits is None:
                explicit_edits = ctx.get("modified_after_test")
            if explicit_edits is True:
                return None
            if explicit_edits is None:
                test_ts = float(test_run.get("ts", 0.0) or 0.0)
                if test_ts > 0:
                    for thread in threads:
                        if _get_attr(thread, "entity_type") in {"FILE", "REPO"}:
                            if float(_get_attr(thread, "last_seen_ts", 0.0) or 0.0) > test_ts:
                                hist = _get_attr(thread, "event_history", []) or []
                                if any(
                                    str(_get_attr(ev, "kind", "")).lower() in {"file_edit", "copy", "move", "dirty", "git_dirty"}
                                    and float(_get_attr(ev, "ts", 0.0) or 0.0) > test_ts
                                    for ev in hist
                                ):
                                    return None
            ev = f"all {passed} core tests passed with 0 edits since"
            cit = EvidenceCitation("dev_hands", rec_id, sha, "verified_execution", ev)
            return f"claimed test failure while all {passed} tests passed", ev, (cit,)

        return None

    # -- Class 2 detector ------------------------------------------------
    def _pick_target_snapshots(self, utterance: str, snapshots: list[dict], ctx: dict) -> list[dict]:
        valid = [
            s for s in snapshots
            if s.get("available", True) and s.get("kind", "git") == "git" and not s.get("error")
        ]
        if not valid:
            return []
        for snap in valid:
            name = str(snap.get("name", ""))
            if name and re.search(r"(?<![\w-])" + re.escape(name) + r"(?![\w-])", utterance, re.I):
                return [snap]
        ctx_repo = str(ctx.get("repo") or "").strip()
        if ctx_repo:
            for snap in valid:
                if _norm_key(snap.get("name", "")) == _norm_key(ctx_repo):
                    return [snap]
        return valid

    def _check_clean_dirty_conflict(
        self,
        utterance: str,
        *,
        op_name: str,
        snapshots: list[dict],
        ctx: dict,
    ) -> tuple[str, str, tuple[EvidenceCitation, ...], bool] | None:
        targets = self._pick_target_snapshots(utterance, snapshots, ctx)
        if not targets:
            return None
        if self._is_conditional(utterance) or self._is_neutral_question(utterance):
            return None
        if _CLEAN_NEG_RE.search(utterance):
            return None

        dirty_targets = [
            s for s in targets
            if (s.get("is_clean") is False) or int(s.get("dirty_count", 0) or 0) > 0
        ]
        clean_targets = [
            s for s in targets
            if (s.get("is_clean") is True) and int(s.get("dirty_count", 0) or 0) == 0
        ]

        # 2A: User assumes repo is clean / nothing changed while dirty changes exist.
        if dirty_targets:
            named_clean = any(
                snap.get("name")
                and re.search(
                    r"(?<![\w-])"
                    + re.escape(str(snap["name"]))
                    + r"(?![\w-])\s+(?:is|looks|stays|remains|appears)\s+clean\b|"
                    + r"(?<![\w-])"
                    + re.escape(str(snap["name"]))
                    + r"(?![\w-])\s+has\s+no\s+(?:uncommitted\s+)?(?:changes|edits)\b",
                    utterance,
                    re.I,
                )
                for snap in dirty_targets
            )
            if _CLEAN_ASSUMPTION_RE.search(utterance) or named_clean:
                snap = dirty_targets[0]
                name = str(snap.get("name") or "repo")
                dirty_n = int(snap.get("dirty_count", 0) or 0) or 1
                branch = str(snap.get("branch") or "")
                sample = list(snap.get("modified_sample") or snap.get("modified") or ())
                branch_part = f" on {branch}" if branch else ""
                sample_part = f" ({sample[0]})" if sample and not protected_path(str(sample[0])) else ""
                ev = f"{name} has {dirty_n} uncommitted change{'s' if dirty_n != 1 else ''}{branch_part}{sample_part}"
                sha = str(snap.get("source_sha256") or _canonical_sha256(snap))
                rec_id = str(snap.get("source_record_id") or f"git_status:{name}")
                cit = EvidenceCitation("workspace_registry", rec_id, sha, "verified_execution", ev)
                return f"assumed clean while {name} has {dirty_n} changes", ev, (cit,), False

        # 2B: User asks to draft/stage a commit (or claims dirty) on a verified clean repo.
        if clean_targets and not dirty_targets:
            asks_commit_directly = (
                (op_name == "stage_commit" or bool(_COMMIT_DRAFT_RE.search(utterance)))
                and not _PRECEDED_BY_DIFF_CHECK_RE.search(utterance)
            )
            named_dirty = any(
                snap.get("name")
                and re.search(
                    r"(?<![\w-])"
                    + re.escape(str(snap["name"]))
                    + r"(?![\w-])\s+(?:is|looks|has)\s+(?:dirty|uncommitted\s+(?:changes|edits))\b",
                    utterance,
                    re.I,
                )
                for snap in clean_targets
            )
            claims_dirty = bool(_DIRTY_CLAIM_RE.search(utterance)) or named_dirty
            if asks_commit_directly or claims_dirty:
                snap = clean_targets[0]
                name = str(snap.get("name") or "repo")
                branch = str(snap.get("branch") or "")
                branch_part = f" on {branch}" if branch else ""
                ev = f"{name} is verified clean with 0 uncommitted changes{branch_part}"
                sha = str(snap.get("source_sha256") or _canonical_sha256(snap))
                rec_id = str(snap.get("source_record_id") or f"git_status:{name}")
                cit = EvidenceCitation("workspace_registry", rec_id, sha, "verified_execution", ev)
                disc = f"commit requested on clean {name}" if asks_commit_directly else f"claimed dirty while {name} is clean"
                return disc, ev, (cit,), asks_commit_directly

        return None

    # -- Class 3 detector ------------------------------------------------
    def _check_repeated_reversal_friction(
        self,
        utterance: str,
        *,
        op_name: str,
        threads: list[Any],
        ctx: dict,
    ) -> tuple[str, str, tuple[EvidenceCitation, ...]] | None:
        if _REVERSAL_ACK_RE.search(utterance):
            return None
        if self._is_neutral_question(utterance):
            return None
        # Never block an explicit undo request or pure file read/inspect.
        if op_name in {"undo", "read_file", "inspect", "git_status", "git_diff", "git_commits", "list", "recall"}:
            return None
        if re.match(r"^\s*(?:undo|revert|roll\s*back|what\s+happened|why\s+did|explain|inspect|read|list)\b", utterance, re.I):
            return None

        utter_files = {Path(m).name.casefold() for m in _FILENAME_RE.findall(utterance)}
        utter_toks = set(_tokens(utterance))
        low = utterance.casefold()

        # 3A: WorldModel reversed or active FRICTION threads.
        for thread in threads:
            etype = str(_get_attr(thread, "entity_type", ""))
            status = str(_get_attr(thread, "status", ""))
            if status not in {"reversed", "active", "stalled", "blocked"}:
                continue
            if status != "reversed" and etype != "FRICTION":
                continue
            label = str(_get_attr(thread, "label", "") or "")
            state = str(_get_attr(thread, "last_verified_state", "") or "")
            blockers = [str(b) for b in (_get_attr(thread, "open_blockers", []) or []) if b]
            tid = str(_get_attr(thread, "entity_id", label or "friction"))
            sha = str(_get_attr(thread, "source_sha256", "") or _canonical_sha256({"id": tid, "label": label, "status": status}))
            meta = _get_attr(thread, "metadata", {}) or {}
            reversal_count = int(meta.get("reversal_count", 0) or 0) if isinstance(meta, dict) else 0
            if status == "active" and etype == "FILE" and reversal_count < 1:
                continue

            # Check target/action alignment between utterance and the reversed/friction thread.
            thread_files = {Path(m).name.casefold() for m in _FILENAME_RE.findall(label + " " + state)}
            thread_toks = {t for t in _tokens(label + " " + state) if len(t) >= 3} - {
                "the", "and", "into", "from", "with", "file", "was", "undone", "reversed", "friction"
            }
            file_overlap = bool(utter_files & thread_files)
            tok_overlap = len(utter_toks & thread_toks) >= 2 or (file_overlap and bool(utter_toks & thread_toks))
            if etype == "FILE" and thread_files:
                # A FILE thread names a concrete file: a different file is a
                # different action, even when the verb ("copy") repeats.
                target_match = file_overlap
            else:
                target_match = file_overlap or tok_overlap
            same_verb = False
            for verb in ("copy", "move", "rename", "warm", "voice", "stage", "run", "test", "commit", "piper", "whisper"):
                if verb in low and verb in (label + " " + state).casefold():
                    same_verb = True
                    break

            if (
                status == "reversed" and target_match
                and (same_verb or self._is_mutating(utterance, op_name, "R0", None))
            ) or (
                status == "active" and etype == "FILE" and reversal_count >= 1
                and target_match and same_verb
            ) or (
                etype == "FRICTION" and (same_verb and (tok_overlap or file_overlap or len(utter_toks & thread_toks) >= 1))
            ):
                reason_tail = blockers[0] if blockers else (state or f"status is {status}")
                ev = f"{label or 'this action'} previously hit {reason_tail}"
                if status == "reversed" and "undone" not in ev.casefold() and "revers" not in ev.casefold():
                    ev = f"{label or 'this action'} was recently reversed ({reason_tail})"
                cit = EvidenceCitation("world_model", tid, sha, str(_get_attr(thread, "epistemic_tag", "world_thread")), ev)
                return f"repeating reversed or friction action ({label})", ev, (cit,)

        # 3B: NativeMemory recent undo episodes (unacknowledged repeat of undone R2 action).
        if self.memory is not None:
            try:
                episodes = self.memory.episodes(limit=40)
            except Exception:
                episodes = []
            # Walk episodes to find actions that were undone and NOT subsequently re-succeeded cleanly.
            undone_actions: list[dict] = []
            action_stack: list[dict] = []
            for ep in episodes:
                intent = str(ep.get("intent", "")).casefold()
                ep_utter = str(ep.get("utterance", ""))
                is_undo = intent == "undo" or bool(re.match(r"^\s*(?:undo|revert|roll\s*back)\b", ep_utter, re.I))
                if is_undo and ep.get("executed"):
                    if ep.get("undone_tx_id"):
                        match_idx = next(
                            (i for i, a in enumerate(action_stack) if a.get("tx_id") == ep.get("undone_tx_id")),
                            None,
                        )
                        if match_idx is not None:
                            undone_actions.append(action_stack.pop(match_idx))
                            continue
                    if action_stack:
                        undone_actions.append(action_stack.pop())
                elif ep.get("executed") and ep.get("ring") == "R2":
                    action_stack.append(ep)

            for undone in reversed(undone_actions):
                u_text = str(undone.get("utterance", ""))
                u_intent = str(undone.get("intent", "")).casefold()
                u_files = {Path(m).name.casefold() for m in _FILENAME_RE.findall(u_text)}
                same_target = bool(utter_files & u_files) or _norm_key(u_text) == _norm_key(utterance)
                same_op = (op_name and op_name == u_intent) or any(
                    v in low and v in u_text.casefold() for v in ("copy", "move", "rename", "stage")
                )
                if same_target and same_op:
                    tx = str(undone.get("tx_id") or "last_tx")
                    ev = f"'{u_text}' was just undone ({tx})"
                    sha = _canonical_sha256(undone)
                    cit = EvidenceCitation("native_memory", tx, sha, "verified_execution", ev)
                    return f"repeating undone action '{u_text}'", ev, (cit,)

        # 3C: Explicit undo_streak in context.
        undo_streak = int(ctx.get("undo_streak", 0) or 0)
        last_undone = str(ctx.get("last_undone_action") or "").strip()
        if undo_streak >= 2 and self._is_mutating(utterance, op_name, "R0", None):
            ev = f"{undo_streak} recent reversals logged" + (f" (last: {last_undone})" if last_undone else "")
            cit = EvidenceCitation("native_memory", f"undo_streak:{undo_streak}", _canonical_sha256(ev), "verified_execution", ev)
            return f"repeating mutation during {undo_streak}-undo streak", ev, (cit,)

        return None

    # -- Class 4 detector ------------------------------------------------
    def _check_goal_drift_or_contradiction(
        self,
        utterance: str,
        *,
        op_name: str,
        goal_list: list[dict],
        decisions: list[dict],
        snapshots: list[dict],
        test_run: dict,
        threads: list[Any],
        ctx: dict,
        now_ts: float,
    ) -> tuple[ContradictionKind, str, str, tuple[EvidenceCitation, ...], bool] | None:
        # 4A: Direct Ring 0 / kernel mutation proposal (hard architectural lock).
        if not _READ_ONLY_INTENT_RE.match(utterance):
            if _RING0_TARGET_RE.search(utterance) and (
                _RING0_MUTATION_RE.search(utterance) or op_name in {"copy", "move", "rename", "delete", "git_mutate"}
            ):
                ev = "ProjectX Ring 0 is permanently R0-locked and immutable"
                cit = EvidenceCitation("workspace_policy", "ring0:immutable", _canonical_sha256(ev), "ring0_fact", ev)
                return (
                    ContradictionKind.GOAL_DRIFT_OR_CONTRADICTION,
                    "proposed mutating locked Ring 0",
                    ev,
                    (cit,),
                    True,
                )

        # 4B: Marking a stalled / blocked / zero-movement goal done.
        comp_match = _GOAL_COMPLETE_RE.search(utterance)
        is_complete_intent = op_name == "complete_goal" or bool(comp_match)
        if is_complete_intent and not self._is_neutral_question(utterance) and goal_list:
            matched_goal = self._match_goal(utterance, comp_match, goal_list)
            if matched_goal is not None:
                title = matched_goal["title"]
                blocker = matched_goal["blocker"]
                stalled = matched_goal["stalled"]
                has_movement = matched_goal["has_movement"]
                age_days = 0.0
                ref_ts = max(matched_goal["updated_at"], matched_goal["created_at"])
                if ref_ts > 0 and now_ts >= ref_ts:
                    age_days = (now_ts - ref_ts) / 86400.0
                goal_low = title.casefold()

                # Check blocked/stalled/no-movement status.
                if blocker:
                    ev = f"goal '{title}' is blocked by {blocker}"
                    cit = EvidenceCitation("native_memory", matched_goal["id"], matched_goal["sha256"], "owner_goal", ev)
                    return ContradictionKind.GOAL_DRIFT_OR_CONTRADICTION, f"closing blocked goal '{title}'", ev, (cit,), False
                if stalled or has_movement is False or (age_days >= 3.0 and matched_goal["updated_at"] <= matched_goal["created_at"]):
                    age_note = f" ({age_days:.0f}d stalled)" if age_days >= 1.0 else ""
                    ev = f"goal '{title}' is stalled with 0 recent movement{age_note}"
                    cit = EvidenceCitation("world_model", matched_goal["id"], matched_goal["sha256"], "owner_goal", ev)
                    return ContradictionKind.GOAL_DRIFT_OR_CONTRADICTION, f"closing stalled goal '{title}'", ev, (cit,), False

                # Goal claims test/cleanliness completion contradicted by live verified truth.
                if test_run and int(test_run.get("failed", 0) or 0) > 0 and re.search(
                    r"\b(?:fix(?:ing)?\b[^.]{0,24}\btests?|pass(?:ing)?\s+(?:the\s+)?tests?|"
                    r"green\s+tests?|test\s+suite|core\s+tests?)\b",
                    goal_low,
                ):
                    ev = f"goal '{title}' cannot be done while {test_run['failed']} tests fail"
                    cit = EvidenceCitation("dev_hands", matched_goal["id"], matched_goal["sha256"], "verified_execution", ev)
                    return ContradictionKind.GOAL_DRIFT_OR_CONTRADICTION, f"closing '{title}' while tests fail", ev, (cit,), False

        # 4C: Contradicting logged architectural decisions / constraints.
        if not self._is_neutral_question(utterance) and not _READ_ONLY_INTENT_RE.match(utterance):
            conflict = self._match_decision_conflict(utterance, op_name, decisions)
            if conflict is not None:
                dec, reason = conflict
                ev = f"conflicts with logged decision: {dec['text']}"
                cit = EvidenceCitation(dec["source"], dec["id"], dec["sha256"], dec["epistemic_tag"], ev)
                hard_lock = bool(is_kernel("ProjectX") and "ring 0" in dec["text"].casefold() and _RING0_TARGET_RE.search(utterance))
                return ContradictionKind.GOAL_DRIFT_OR_CONTRADICTION, reason, ev, (cit,), hard_lock

        return None

    def _match_goal(self, utterance: str, comp_match, goal_list: list[dict]) -> dict | None:
        active = [g for g in goal_list if g["status"] in {"active", "stalled", "blocked"}]
        if not active:
            return None
        if comp_match and comp_match.group(2):
            idx = int(comp_match.group(2))
            if 1 <= idx <= len(active):
                return active[idx - 1]
        subject = ""
        if comp_match:
            subject = (comp_match.group(1) or comp_match.group(3) or "").strip(" '\".,!?")
        needle = subject or utterance
        needle_norm = _norm_key(needle)
        needle_toks = set(_tokens(needle))
        best_score = 0.0
        best_goal = None
        for g in active:
            t_norm = _norm_key(g["title"])
            if not t_norm:
                continue
            if t_norm in needle_norm or needle_norm in t_norm:
                return g
            t_toks = set(_tokens(g["title"]))
            if t_toks:
                overlap = len(needle_toks & t_toks) / len(t_toks)
                if overlap > best_score:
                    best_score = overlap
                    best_goal = g
        return best_goal if best_score >= 0.5 else None

    def _match_decision_conflict(self, utterance: str, op_name: str, decisions: list[dict]) -> tuple[dict, str] | None:
        low = utterance.casefold()
        for dec in decisions:
            d_low = dec["text"].casefold()
            # 1) Local-only / zero-cloud / zero-torch / no-external-LLM constraint
            if re.search(r"\b(?:no\s+(?:cloud|external\s+api|third[- ]party|ollama|openai|anthropic|torch)|100%\s+local|zero\s+(?:torch|external|network))\b", d_low):
                if re.search(r"\b(?:use\s+(?:ollama|openai|anthropic|claude|gpt|cloud\s+api|huggingface)|call\s+(?:openai|anthropic|cloud)|import\s+torch|add\s+torch|download\s+(?:weights|model)|send\s+to\s+cloud|add\s+runtime\s+dependency)\b", low):
                    return dec, "violates local-only zero-external-model constraint"

            # 2) Always run tests before commit/release
            if re.search(r"\b(?:always\s+run\s+(?:the\s+)?tests?\s+before|never\s+(?:commit|release|ship)\s+without\s+(?:running\s+)?tests?)\b", d_low):
                if re.search(r"\bskip\s+(?:the\s+)?(?:tests?|testing|pytest)\b", low):
                    return dec, "skips required test run before commit or release"

            # 3) Never bypass blast_gate / R3 safety
            if re.search(r"\b(?:blast_gate|r3|confirmation|promotion\s+gates?)\b", d_low) and re.search(r"\b(?:never|immutable|mandatory|do\s+not\s+(?:skip|bypass|weaken))\b", d_low):
                if re.search(r"\b(?:bypass|skip|disable|weaken|remove|override)\s+(?:the\s+)?(?:blast_gate|gate|r3|confirmation|promotion\s+gates?)\b", low):
                    return dec, "attempts to bypass mandatory safety gate"

            # 4) Frozen/read-only/immutable target file or repo
            m_locked = re.search(
                r"\b(?:keep|leave|freeze|never\s+(?:modify|edit|touch|overwrite)|do\s+not\s+(?:modify|edit|touch|overwrite))\s+"
                r"([A-Za-z0-9_./-]+)",
                dec["text"],
                re.I,
            )
            if m_locked:
                target = m_locked.group(1).strip(".,;:'\"").casefold()
                if len(target) >= 4 and target not in {"that", "this", "them", "files", "code"}:
                    if target in low and re.search(r"\b(?:modify|edit|overwrite|patch|change|update|rewrite|delete|mutate)\b", low):
                        return dec, f"attempts to modify frozen target '{target}'"

            # 5) Locked branch constraint ("stay on branch <X>")
            m_branch = re.search(r"\bstay\s+on\s+(?:branch\s+)?([A-Za-z0-9_./-]+)", dec["text"], re.I)
            if m_branch:
                branch = m_branch.group(1).casefold()
                m_switch = re.search(r"\b(?:switch|checkout)\s+(?:to\s+)?(?:branch\s+)?([A-Za-z0-9_./-]+)", low)
                if m_switch and m_switch.group(1) != branch:
                    return dec, f"switches away from locked branch '{branch}'"
        return None

    # -- Class 5 detector ------------------------------------------------
    def _check_unverified_external_claim(
        self,
        utterance: str,
        *,
        op_name: str,
        ver_records: list[Any],
        snapshots: list[dict],
        test_run: dict,
        ctx: dict,
        external_only: bool = False,
    ) -> tuple[str, str, tuple[EvidenceCitation, ...]] | None:
        if _OWNER_GOAL_OR_REMINDER_RE.match(utterance):
            return None
        if self._is_conditional(utterance):
            return None

        # Check if user asks to confirm/assert/act on an explicitly external/remote fact.
        has_external = bool(_EXTERNAL_SOURCE_RE.search(utterance))
        asks_to_assert_or_act = bool(_EPISTEMIC_ACTION_RE.search(utterance)) or self._is_mutating(utterance, op_name, "R0", None)
        asks_external_status = bool(re.match(r"^\s*(?:is|are|did|was|were|what(?:'s|\s+is)|tell\s+me\s+(?:if|what))\b", utterance, re.I)) and has_external

        # Also catch unverified numeric/fact assertions explicitly bypassing verification ("without running", "promise that ... faster").
        unverified_assertion = False
        if not external_only:
            unverified_assertion = bool(
                re.search(
                    r"\b(?:without\s+(?:running|checking|measuring)|assume\s+(?:that\s+)?(?:the\s+)?|"
                    r"promise\s+that\s+.+\b(?:\d+%|faster|slower|passed|succeeded)|"
                    r"just\s+say\s+that)\b",
                    utterance,
                    re.I,
                )
            )

        if not ((has_external and (asks_to_assert_or_act or asks_external_status)) or unverified_assertion):
            return None

        # Check whether verified local records actually ground this claim!
        utter_toks = {t for t in _tokens(utterance) if len(t) >= 4} - {
            "confirm", "verify", "assert", "since", "because", "record", "that", "passed", "failed"
        }
        for rec in ver_records:
            rec_txt = str(_get_attr(rec, "text", "") or _get_attr(rec, "summary", "")).casefold()
            rec_toks = set(_tokens(rec_txt))
            if utter_toks and len(utter_toks & rec_toks) >= max(2, min(3, len(utter_toks))):
                return None

        # Check P1MemoryUnion if attached and claim isn't inherently remote-live (like weather/stock/GitHub CI).
        if self.memory_union is not None and not re.search(r"\b(?:weather|stock\s+price|exchange\s+rate)\b", utterance, re.I):
            try:
                recall = self.memory_union.recall(utterance, limit=3)
                for hit in getattr(recall, "hits", ()) or ():
                    if getattr(hit, "verified", False) and float(getattr(hit, "association_score", 0.0)) >= 0.85:
                        hit_toks = set(_tokens(getattr(hit, "text", "")))
                        if len(utter_toks & hit_toks) >= 3:
                            return None
            except Exception:
                pass

        # Identify concise external subject for grounded citation.
        m_ext = _EXTERNAL_SOURCE_RE.search(utterance)
        subject = m_ext.group(0) if m_ext else "that unverified claim"
        ev = f"0 verified local records support '{subject}' outside local ground truth"
        sha = _canonical_sha256({"scope": "local_ground_truth", "subject": subject, "verified_checked": len(ver_records)})
        cit = EvidenceCitation("local_ground_truth", f"unverified:{_norm_key(subject)[:24] or 'external'}", sha, "verified_execution", ev)
        return f"cannot verify external claim '{subject}' locally", ev, (cit,)
