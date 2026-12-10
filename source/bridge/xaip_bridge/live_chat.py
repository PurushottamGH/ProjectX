"""Interactive terminal and voice companion for ProjectX v32.1.1.

The owner never toggles "preview" or "execute". Blast-Radius Physics decides.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from xaip_bridge.dag_executor import DAGExecutor
from xaip_bridge.dev_hands import DevHands
from xaip_bridge.plan_ir import Op
from xaip_bridge.routing_v2 import compile_dag, mentioned_repo, route_cortex_v2, unsafe_operator
from xaip_bridge.workspace_policy import overlaps_kernel, protected_path, validate_path
from xaip_bridge.blast_gate import HARD_REFUSED, BlastGate
from xaip_bridge.code_inspector import format_diff, format_file_view
from xaip_bridge.cortex import CortexClient
from xaip_bridge.fuzzy_router import ActionPlan, ConversationState, FuzzyRouter
from xaip_bridge.habit_compiler import HabitCompiler
from xaip_bridge.local_retriever import LocalRetriever
from xaip_bridge.micro_cortex import MicroCortex
from xaip_bridge.native_memory import NativeMemory
from xaip_bridge.native_mind import MindReply, NativeMind, WORKSPACE_COMMANDS
from xaip_bridge.p1_memory_union import P1MemoryUnion
from xaip_bridge.sfg_realizer import SFGRealizer
from xaip_bridge.stance_engine import StanceEngine, StanceLevel, is_stance_override
from xaip_bridge.temporal_format import format_continuity_summary, strip_raw_iso_for_voice

# Natural-language brief requests routed to the four-surface brief in both the
# CLI session and the HUD (single source of truth for the phrasing).
_BRIEF_QUERY_RE = re.compile(
    r"^\s*(?:brief\s+me|give\s+me\s+(?:a\s+|the\s+)?brief"
    r"|what\s+should\s+i\s+do\s+next|what'?s\s+next(?:\s+for\s+me)?"
    r"|next\s+step)\s*\??\s*$",
    re.I,
)
_BARE_CANCEL_RE = re.compile(r"^\s*(?:cancel|nevermind|never\s+mind|abort)\s*[.!]?\s*$", re.I)


def is_brief_query(text: str | None) -> bool:
    """True for ``"brief me"`` / ``"what should I do next?"`` style utterances."""
    return bool(text) and bool(_BRIEF_QUERY_RE.match(text))
from xaip_bridge.world_model import WorldModel
from xaip_bridge.symbolic_masker import (
    DEFAULT_TIER,
    T0_METADATA_ONLY,
    T1_APPROVED_SNIPPET,
    T2_LOCAL_ONLY,
    LocalOnlyPolicyError,
    SymbolicMasker,
)
from xaip_bridge.voice_io import VoiceIO, realize_reply, rss_mib
from xaip_bridge.voice_lifecycle import LOW_MEM_MESSAGE, VoiceLifecycleManager, check_memory_headroom
from xaip_bridge.wake_buffer import WakeBuffer, WakeEpisode
from xaip_bridge.wake_sleep import WakeSleep
from xaip_bridge.sleep_consolidator import SleepConsolidator
from xaip_bridge.cognitive_heartbeat import CognitiveHeartbeat
from xaip_bridge.skill_compiler import SkillCompiler
from xaip_bridge.win32_context import DesktopContext, context_kind, foreground_window
from xaip_bridge.workspace_registry import (
    WorkspaceRegistry,
    format_repo_table,
    parse_watch_spec,
)
from xaip_bridge.xaip_client import XAIPClient, XAIPError

CONFIRMISH = re.compile(
    r"^\s*(?:yes|yeah|yep|ok|okay|sure|confirm|confirmed|do it|go ahead|proceed)\b", re.I
)
CANCELISH = re.compile(
    r"^\s*(?:no|nope|cancel|never mind|nevermind|forget it|don't|do not)\b", re.I
)
CONTINUITY_QUERY = re.compile(
    r"\bwhat happened (?:with|to)\b|\bwhere did we leave off\b|\bwhat was I working on\b", re.I
)
RING_ORDER = {"R0": 0, "R1": 1, "R2": 2, "R3": 3}


def _safe_event_summary(data: dict) -> str:
    repo = str(data.get("repo") or "repo")
    if data.get("is_clean"):
        state = "clean"
    else:
        state = f"dirty ({int(data.get('dirty_count', 0) or 0)} changes)"
    branch = str(data.get("branch") or "")
    return f"{repo} is {state}" + (f" on {branch}" if branch else "")

MODE_MAP = {
    "native": "NATIVE_SELF_BUILT",
    "masked": T0_METADATA_ONLY,
    "snippet": T1_APPROVED_SNIPPET,
    "offline": T2_LOCAL_ONLY,
    "t0": T0_METADATA_ONLY,
    "t1": T1_APPROVED_SNIPPET,
    "t2": T2_LOCAL_ONLY,
}

# Native mode makes no network calls at all, so it is air-gapped by definition.
MODE_TIERS = {
    "native": T2_LOCAL_ONLY,
    "masked": T0_METADATA_ONLY,
    "snippet": T1_APPROVED_SNIPPET,
    "offline": T2_LOCAL_ONLY,
    "t0": T0_METADATA_ONLY,
    "t1": T1_APPROVED_SNIPPET,
    "t2": T2_LOCAL_ONLY,
}

NATIVE_SELF_BUILT = "NATIVE_SELF_BUILT"
DEFAULT_MODE = "native"

ACTION_RINGS = {
    "copy": "R2",
    "move": "R2",
    "rename": "R2",
    "inspect": "R0",
    "list": "R0",
    "undo": "R0",
    "chat": "R0",
}


@dataclass
class TurnResult:
    reply: str
    ring: str
    intent: str
    latency_ms: float
    rss_mib: float
    executed: bool = False
    status: str = "ok"
    tx_id: str | None = None
    undo_hint: str = ""
    backend: str = "local"
    steps: tuple = ()
    undone_tx_id: str | None = None
    confirmation_armed: bool = False
    voice_text: str = ""
    voice_rendered: bool = False


class BridgeSession:
    def __init__(
        self,
        client: XAIPClient,
        root,
        *,
        router: FuzzyRouter | None = None,
        gate: BlastGate | None = None,
        state: ConversationState | None = None,
        voice: VoiceIO | None = None,
        speak: bool = False,
        desktop: DesktopContext | None = None,
        masker: SymbolicMasker | None = None,
        cortex: CortexClient | None = None,
        habits: HabitCompiler | None = None,
        memory: NativeMemory | None = None,
        mind: NativeMind | None = None,
        registry: WorkspaceRegistry | None = None,
        wake: WakeSleep | None = None,
        micro: MicroCortex | None = None,
        voice_realizer=None,
        world_model: WorldModel | None = None,
        p1: P1MemoryUnion | None = None,
        stance: StanceEngine | None = None,
        wake_buffer: WakeBuffer | None = None,
        sleep=None,
        heartbeat=None,
        skills=None,
    ):
        self.client = client
        self.root = Path(root).resolve()
        self._kernel_overlap = overlaps_kernel(self.root)
        self.state = state or ConversationState()
        self.masker = masker or SymbolicMasker(self.root, tier=DEFAULT_TIER)
        self.desktop = desktop
        self.cortex = cortex
        self.habits = habits
        self.memory = memory
        self.mind = mind
        self.registry = registry
        self.wake = wake
        self.micro = micro
        self.world_model = world_model
        self.p1 = p1
        self.stance = stance
        self.wake_buffer = wake_buffer
        self.sleep = sleep
        self.heartbeat = heartbeat
        self.skills = skills
        self.pending_stance_text: str | None = None
        self.last_test_run: dict | None = None
        self.router = router or FuzzyRouter(
            self.root, habits=self.habits, memory=self.memory
        )
        self.gate = gate or BlastGate(self.root, registry=self.registry)
        self.hands = DevHands(self.registry, self.memory.mind_dir, self.root) if self.memory else None
        self.last_retrain: dict | None = None
        self.cortex_v2 = None
        self.voice_realizer = voice_realizer
        self._realizer = SFGRealizer(neural_realizer=voice_realizer)
        self.voice = voice
        self.speak = speak

    # -- privacy mode ----------------------------------------------------
    def set_mode(self, name: str) -> str:
        tier = MODE_TIERS.get((name or "").strip().lower())
        if tier is None:
            raise ValueError(f"unknown mode: {name}")
        return self.masker.set_tier(tier)

    # -- public ----------------------------------------------------------
    def handle(self, text: str) -> TurnResult:
        pending_tx = self.state.last_tx_id
        started = time.perf_counter()

        # An explicit stance override re-runs the paused action exactly once.
        if self.pending_stance_text is not None:
            paused = self.pending_stance_text
            self.pending_stance_text = None
            if _BARE_CANCEL_RE.match(text or ""):
                result = self._finish(
                    "Cancelled. Nothing was run.", "R0", "cancel_noop", started
                )
                self._speak(result.reply)
                return result
            if is_stance_override(text):
                result = self._respond(paused)
                result.confirmation_armed = self.state.pending_r3_action is not None
                self._record_turn(paused, result)
                return result

        # Bare cancel/nevermind with nothing pending: crisp no-op, never routed
        # and never recorded (no wake/reflection pollution).
        if _BARE_CANCEL_RE.match(text or "") and self._nothing_pending():
            result = self._finish(
                "Nothing pending to cancel.", "R0", "cancel_noop", started
            )
            self._speak(result.reply)
            return result

        # Deictic Workspace Eyes / brief phrases behave identically here (CLI)
        # and in the HUD controller: one shared routing in the session.
        if text and not text.lstrip().startswith("/"):
            deictic = self._handle_deictic(text, started)
            if deictic is not None:
                return deictic

        assessment = self._assess_stance(text)
        if assessment is not None and assessment.level is StanceLevel.PUSHBACK_PAUSE:
            self.pending_stance_text = text
            result = self._finish(assessment.message, "R0", "pushback", started, status="pushback")
            self._speak(result.reply)
            self._record_turn(text, result)
            return result
        soft_note = ""
        if assessment is not None and assessment.level is StanceLevel.PUSHBACK_SOFT:
            soft_note = assessment.message
            self._speak(soft_note)

        result = self._respond(text)
        if soft_note:
            result.reply = f"{soft_note} {result.reply}".strip()
        if (pending_tx and result.executed and result.status == "ok"
                and pending_tx != self.state.last_tx_id
                and (result.intent == "undo" or any(
                    step.op is Op.UNDO and step.data.get("executed") for step in result.steps))):
            result.undone_tx_id = pending_tx
        result.confirmation_armed = self.state.pending_r3_action is not None
        self._record_turn(text, result)
        return result

    def _nothing_pending(self) -> bool:
        """True when no R3 confirmation, stance pause, or teach prompt is armed."""
        state = self.state
        return (
            self.pending_stance_text is None
            and getattr(state, "pending_r3_action", None) is None
            and not getattr(state, "pending_teach_utterance", None)
            and not getattr(state, "pending_reflection_action", None)
            and not getattr(state, "pending_micro_clarification", None)
        )

    def _handle_deictic(self, text: str, started: float) -> TurnResult | None:
        """Route deictic eyes/brief utterances identically in CLI and HUD."""
        from xaip_bridge.workspace_eyes import WorkspaceEyes, is_eyes_query

        if is_eyes_query(text):
            eyes = getattr(self, "eyes", None)
            if eyes is None:
                eyes = WorkspaceEyes()
                self.eyes = eyes
            title, process = "", ""
            try:
                title, process = foreground_window()
            except Exception:
                title, process = "", ""
            snapshot = eyes.inspect(
                window_title=str(title or ""),
                process_name=str(process or ""),
                clipboard_text="",
                registry=self.registry,
                force=False,
                query=text,
            )
            result = self._finish(
                WorkspaceEyes.format_snapshot(snapshot),
                "R0",
                "eyes",
                started,
                status=HARD_REFUSED if getattr(snapshot, "blocked", False) else "ok",
            )
            self._speak(result.reply)
            self._record_turn(text, result)
            return result
        if is_brief_query(text):
            msg = _brief_surface_text(self)
            result = self._finish(
                msg or "brief: nothing needs your attention right now.",
                "R0",
                "brief",
                started,
            )
            self._speak(result.reply)
            self._record_turn(text, result)
            return result
        return None

    def _assess_stance(self, text: str):
        if self.stance is None or not text or text.startswith("/"):
            return None
        if (
            self.state.pending_r3_action is not None
            or self.state.pending_teach_utterance
            or self.state.pending_reflection_action
            or self.state.pending_micro_clarification
        ):
            return None
        try:
            snapshots = self.registry.inspect_all() if self.registry is not None else None
            return self.stance.evaluate_stance(
                text,
                repo_snapshots=snapshots,
                latest_test_run=self.last_test_run,
                now=time.time(),
            )
        except Exception:  # noqa: BLE001 - stance must never break a turn
            return None

    def _record_turn(self, text: str, result: TurnResult) -> None:
        digests = self._ingest_world_turn(text, result)
        self._capture_wake_turn(text, result, digests)
        if self.memory is None:
            return
        try:
            window = ""
            if self.desktop is not None and result.intent not in {"context", "desktop_context"}:
                window = foreground_window()[1]
            self.memory.log_episode(
                turn=self.state.turn,
                utterance=text,
                intent=result.intent,
                ring=result.ring,
                outcome=result.status,
                executed=result.executed,
                tx_id=result.tx_id,
                undone_tx_id=result.undone_tx_id,
                window=window,
                workspace=str(self.root),
            )
            # Self-predictions and unknown turns are not verified labels.
            if (result.executed and result.status == "ok" and result.backend == "local"
                    and result.intent in {"copy", "move", "inspect", "list"}
                    and result.ring != "R3" and not result.steps):
                self.memory.log_corpus(text, result.intent, result.ring, result.reply,
                                       verified=True, outcome=result.status, tx_id=result.tx_id)
        except Exception:  # noqa: BLE001 - memory must never break a turn
            pass

    def _ingest_world_turn(self, text: str, result: TurnResult) -> list[str]:
        """Record verified execution evidence into the ACT-R world model.

        Returns the 64-hex source digests of the records this turn produced;
        they are the only provenance the wake buffer will verify.
        """
        if self.world_model is None:
            return []
        try:
            repo = self.state.last_repo or self.root.name
            now = time.time()
            events: list[dict] = []
            if not result.steps and result.status == "ok":
                intent = str(result.intent or "")
                if intent in {"copy", "move"}:
                    source = str(self.state.last_file or "")
                    destination = str(self.state.last_folder or "")
                    tx_id = str(result.tx_id or "")
                    label = f"{intent} {source}" + (f" into {destination}" if destination else "")
                    events.append({
                        "kind": intent,
                        "repo": repo,
                        "summary": label[:112],
                        "ts": now,
                        "files": [source] if source else [],
                        "metadata": {"tx_id": tx_id, "destination": destination},
                    })
                elif intent == "undo":
                    undone = str(result.undone_tx_id or "")
                    short = undone[:8] if undone else ""
                    events.append({
                        "kind": "undo",
                        "repo": repo,
                        "summary": f"undo {short or 'last action'}"[:112],
                        "ts": now,
                        "metadata": {"undone_tx_id": undone},
                    })
            for step in result.steps or ():
                data = dict(getattr(step, "data", {}) or {})
                op = getattr(step, "op", None)
                ok = getattr(step, "status", "") == "ok"
                tx_id = str(data.get("tx_id") or "")
                if op is Op.GIT_STATUS and ok:
                    events.append({
                        "kind": "git_status",
                        "repo": str(data.get("repo") or repo),
                        "summary": _safe_event_summary(data),
                        "ts": now,
                        "metadata": {
                            "is_clean": data.get("is_clean"),
                            "dirty_count": data.get("dirty_count"),
                            "branch": data.get("branch"),
                        },
                    })
                elif op is Op.GIT_DIFF_SUMMARY and ok:
                    events.append({
                        "kind": "git_diff",
                        "repo": str(data.get("repo") or repo),
                        "summary": f"{data.get('dirty_count', 0)} changed paths in {repo}",
                        "ts": now,
                        "files": [str(p) for p in (data.get("modified") or ())][:8],
                    })
                elif op is Op.RUN_TESTS and ok:
                    run = {
                        "passed": int(data.get("passed", 0) or 0),
                        "failed": int(data.get("failed", 0) or 0),
                        "skipped": int(data.get("skipped", 0) or 0),
                        "verified": bool(data.get("verified")),
                        "ts": now,
                    }
                    self.last_test_run = run
                    events.append({
                        "kind": "test_run",
                        "repo": str(data.get("repo") or repo),
                        "summary": f"tests: {run['passed']} passed, {run['failed']} failed",
                        "ts": now,
                        "verified": run["verified"],
                        "metadata": run,
                    })
                elif op is Op.DIAGNOSE_FAILURES and ok:
                    run = self.last_test_run or {}
                    if int(run.get("failed", 0) or 0) > 0:
                        events.append({
                            "kind": "test_failure",
                            "repo": repo,
                            "summary": (
                                f"{int(run.get('failed', 0))} "
                                f"test{'s' if int(run.get('failed', 0)) != 1 else ''} failing"
                            ),
                            "blocker": "diagnosed failing core tests",
                            "ts": now,
                        })
                elif op in {Op.COPY_FILE, Op.MOVE_FILE} and ok:
                    path = str(data.get("path") or "")
                    events.append({
                        "kind": "copy" if op is Op.COPY_FILE else "move",
                        "repo": repo,
                        "summary": f"{str(op).replace('_file', '')} {path} (tx {tx_id[:12] or 'n/a'})",
                        "ts": now,
                        "files": [path] if path else [],
                        "metadata": {"tx_id": tx_id},
                    })
                elif op is Op.UNDO and ok:
                    events.append({
                        "kind": "undo",
                        "repo": repo,
                        "summary": f"undo {str(result.undone_tx_id or tx_id or 'last action')}",
                        "ts": now,
                        "metadata": {"undone_tx_id": str(result.undone_tx_id or tx_id or "")},
                    })
                elif op is Op.ADD_GOAL and ok:
                    goal = str(data.get("goal") or "")
                    if goal:
                        events.append({
                            "kind": "goal_created",
                            "goal_id": goal,
                            "topic": goal,
                            "summary": goal,
                            "ts": now,
                        })
                elif op is Op.COMPLETE_GOAL and ok:
                    goal = str(data.get("goal") or "")
                    if goal:
                        events.append({
                            "kind": "goal_completed",
                            "goal_id": goal,
                            "topic": goal,
                            "summary": f"completed {goal}",
                            "ts": now,
                        })
                elif op is Op.ADD_NOTE and ok:
                    note = str(data.get("note") or "")
                    if note:
                        events.append({
                            "kind": "note",
                            "topic": note[:112],
                            "summary": note[:112],
                            "ts": now,
                        })
                elif op is Op.STAGE_COMMIT_MSG and ok:
                    draft = str(data.get("draft") or "")
                    events.append({
                        "kind": "stage_commit",
                        "repo": str(data.get("repo") or repo),
                        "summary": f"staged {draft}" if draft else "staged a commit draft",
                        "ts": now,
                        "metadata": {"draft": draft},
                    })
                elif op in {Op.INSPECT_FILE, Op.READ_FILE} and ok:
                    path = str(data.get("path") or data.get("file") or "")
                    if path:
                        events.append({
                            "kind": "inspect",
                            "repo": repo,
                            "summary": f"inspected {path}",
                            "ts": now,
                            "path": path,
                        })
                if getattr(step, "status", "") not in {"ok", ""}:
                    detail = str(data.get("error") or getattr(step, "status", ""))
                    events.append({
                        "kind": "friction",
                        "repo": repo,
                        "summary": f"{str(op)} {detail}"[:112],
                        "blocker": detail[:112],
                        "ts": now,
                        "verified": True,
                    })
            digests: list[str] = []
            for event in events[:16]:
                for thread in self.world_model.ingest_event(event, now=now):
                    digest = str(getattr(thread, "source_sha256", "") or "")
                    if len(digest) == 64:
                        digests.append(digest)
            # A stance pause is verified evidence, but recording it as FRICTION
            # would make every later unrelated action look like a repeat.
            if result.status == "pushback":
                message = (result.reply or "pushback").split(" Say 'proceed anyway'")[0]
                for thread in self.world_model.ingest_event(
                    {
                        "kind": "stance_override",
                        "repo": repo,
                        "topic": "honest pushback",
                        "summary": message[:112],
                        "ts": now,
                    },
                    now=now,
                ):
                    digest = str(getattr(thread, "source_sha256", "") or "")
                    if len(digest) == 64:
                        digests.append(digest)
        except Exception:  # noqa: BLE001 - world model must never break a turn
            return []
        return digests

    def _capture_wake_turn(self, text: str, result: TurnResult, digests) -> None:
        """Feed the wake buffer the redacted, receipt-anchored record of a turn.

        Only a committed turn whose Mind record carries a 64-hex digest is
        marked verified - that digest is the sole training-target gate. A turn
        Ring 0 refused, or one that produced no record, is stored unverified
        and Sleep will never learn from it.
        """
        if self.wake_buffer is None:
            return
        try:
            committed = bool(result.executed and result.status == "ok")
            provenance = ""
            for digest in reversed(list(digests or ())):
                digest = str(digest)
                if len(digest) == 64 and re.fullmatch(r"[0-9a-f]{64}", digest):
                    provenance = digest
                    break
            steps = tuple(result.steps or ())
            ops = [
                {
                    "op": str(getattr(step, "op", "")),
                    "args": dict(getattr(step, "data", {}) or {}),
                }
                for step in steps
            ]
            dag_signature = ""
            if ops:
                dag_signature = hashlib.sha256(
                    json.dumps(ops, sort_keys=True, default=str).encode("utf-8")
                ).hexdigest()[:8]
            backend = str(result.backend or "")
            episode = WakeEpisode(
                episode_id="",
                ts=time.time(),
                utterance=text or "",
                intent=str(result.intent or ""),
                routing_source=(
                    "neural" if ("cortex" in backend or "neural" in backend)
                    else "habit" if "habit" in backend
                    else "rules"
                ),
                confidence=0.0,
                abstained=str(result.intent or "") == "abstain",
                committed=committed,
                tx_id=result.tx_id,
                ring=str(result.ring or ""),
                corpus_row="",
                dag_signature=dag_signature,
                correction="",
                self_repair="",
                pushback_accepted=None,
                taught_skill="",
                provenance_sha256=provenance,
                verified=bool(committed and provenance),
            )
            self.wake_buffer.admit(episode)
        except Exception:  # noqa: BLE001 - the wake buffer must never break a turn
            pass

    def _respond(self, text: str) -> TurnResult:
        started = time.perf_counter()
        text = (text or "").strip()

        # Slash commands are CLI surface, never workspace input.
        if text.startswith("/"):
            self.state.pending_r3_action = None
            self.state.pending_teach_utterance = None
            self.state.pending_reflection_action = None
            self.state.pending_micro_clarification = None
            name = text.split()[0]
            result = self._finish(
                f"'{name}' is a CLI command - type it at the prompt, not as a turn.",
                "R0",
                "command",
                started,
            )
            self._speak(result.reply)
            return result

        guarded = self._handle_pending(text, started)
        if guarded is not None:
            return guarded

        # An unanswered teaching question gets first refusal, but only for a
        # genuine teaching answer. Otherwise it disarms and this turn routes.
        if self.state.pending_teach_utterance and self.mind is not None:
            taught = self.mind.try_teach(text, self.state)
            if taught is not None:
                return self._mind_finish(taught, started)

        # A verified routine compiled from the owner's own executions runs only
        # after its persisted gate and the live blast gate both agree.
        if self.skills is not None:
            compiled = self.skills.match(text)
            if compiled is not None:
                try:
                    dag = self.skills.hydrate(compiled)
                except ValueError as error:
                    result = self._finish(
                        f"'{compiled.name}' is not runnable: {error}",
                        "R0", "skill_compiled", started, status="refused")
                    self._speak(result.reply)
                    return result
                result = self._execute_dag(dag, started)
                result.intent = "skill_executed"
                return result

        if self.mind is not None:
            if self.state.pending_reflection_action:
                followup = self.mind.try_reflection_followup(text, self.state)
                if followup is not None:
                    return self._mind_finish(followup, started)
            if self.state.pending_micro_clarification:
                followup = self.mind.try_micro_followup(text, self.state)
                if followup is not None:
                    return self._mind_finish(followup, started)

        # ACT-R continuity answers "what happened with X?" from verified threads.
        if self.world_model is not None and CONTINUITY_QUERY.search(text):
            recall = self.world_model.continuity_recall(
                text, context={"query": text}, limit=3
            )
            if recall.summary:
                summary = recall.summary
                top = getattr(recall, "top_thread", None)
                thread = getattr(top, "thread", None) if top is not None else None
                if thread is None:
                    thread = top
                if thread is not None:
                    try:
                        # Rebuild the sentence so no raw ISO timestamp can
                        # reach the display or Piper; speak terse on voice.
                        summary = format_continuity_summary(
                            thread, datetime.now(timezone.utc), concise=bool(self.speak)
                        )
                    except Exception:  # noqa: BLE001 - strip is the safe fallback
                        summary = strip_raw_iso_for_voice(
                            recall.summary, datetime.now(timezone.utc)
                        )
                else:
                    summary = strip_raw_iso_for_voice(
                        recall.summary, datetime.now(timezone.utc)
                    )
                result = self._finish(summary, "R0", "continuity", started, executed=True)
                self._speak(result.reply)
                return result

        learned = self.memory.phrase_for(text) if self.memory else None
        habit = self.habits.lookup(text) if self.habits else None
        exact = None
        if not (learned or habit) and not unsafe_operator(text):
            exact = self.router.exact_command(text, self.state)
        if self.hands and not (learned or habit):
            if self.cortex_v2 and self.cortex_v2.active and not (
                exact or (self.mind and self.mind.is_exact_query(text))
            ):
                names = [item.name for item in self.registry.workspaces()] if self.registry else []
                active = self.state.last_repo or ("ProjectX_Bridge" if "ProjectX_Bridge" in names else "")
                other = next((name for name in names if name != active), "")
                prefix = {"WIN": "terminal", "REPO": active, "OTHER": other,
                          "SALIENT": self.state.last_file or "", "LAST_OP": self.state.last_intent or ""}
                proposal = route_cortex_v2(text, self.cortex_v2, self.registry, prefix, memory=self.memory)
                if proposal:
                    return self._execute_dag(proposal, started, backend="cortex_v2")
            dag = self._compile(text)
            if dag:
                return self._execute_dag(dag, started)

        if self.mind is not None and self.micro is not None and self.micro.active and not (
            learned or habit or exact or self.mind.is_exact_query(text)
        ):
            # NativeMind predicts before its own rules; a fallback is run only
            # when the selected neural intent cannot provide a grounded turn.
            neural = self.mind._micro_route(text, self.state)
            if neural is not None:
                self.state.turn += 1
                if neural.executed:
                    self.state.last_repo = mentioned_repo(text, self.registry) or self.state.last_repo
                return self._mind_finish(neural, started)

        if self.desktop is not None and context_kind(text):
            answer = self.desktop.describe(text)
            if answer:
                result = self._finish(answer, "R0", "context", started, executed=True)
                self._speak(result.reply)
                return result

        plans = self.router.route(text, self.state) if exact is None else [exact]
        if exact is not None:
            self.state.turn += 1
            self.state.last_intent = exact.intent
            self.state.last_file = exact.target_file or self.state.last_file
            self.state.last_folder = exact.dest_dir or self.state.last_folder

        # Tier 3: open-ended conversation belongs to the mind.
        if len(plans) == 1 and plans[0].intent == "chat" and plans[0].reason != "habit":
            return self._think(text, started, plans[0], neural=self.micro is None)

        replies: list[str] = []
        rings: list[str] = []
        executed = False
        status = "ok"
        tx_id = None
        hint = ""

        for plan in plans:
            decision = self.gate.authorize(plan, self.state)
            rings.append(decision.plan.ring)

            if decision.status in {"blocked", "confirmation_required"}:
                result = self._finish(
                    decision.message,
                    "R3",
                    decision.plan.intent,
                    started,
                    status=decision.status,
                )
                self._speak(result.reply)
                return result

            if decision.status == "clarify":
                result = self._finish(
                    decision.message,
                    decision.plan.ring,
                    decision.plan.intent,
                    started,
                    status="clarify",
                )
                self._speak(result.reply)
                return result

            tx = None
            hint = ""
            try:
                reply, status, did, tx, hint = self._dispatch(decision.plan)
            except XAIPError as error:
                reply = f"Ring 0 refused that: {error.status or error.code}."
                status = "error"
                did = False
            replies.append(reply)
            executed = executed or did
            tx_id = tx or tx_id

        ring = max(rings, key=lambda item: RING_ORDER.get(item, 0)) if rings else "R0"
        result = self._finish(
            " ".join(part for part in replies if part),
            ring,
            plans[-1].intent if plans else "chat",
            started,
            executed=executed,
            status=status,
            tx_id=tx_id,
            undo_hint=hint,
        )
        self._speak(result.reply)
        return result

    # -- internals -------------------------------------------------------
    def _handle_pending(self, text: str, started: float) -> TurnResult | None:
        pending = self.state.pending_r3_action
        if pending is None:
            return None

        if CANCELISH.match(text):
            self.state.pending_r3_action = None
            return self._finish("Okay, I won't do that.", "R0", "cancel", started)

        if CONFIRMISH.match(text):
            decision = self.gate.confirm(self.state, text)
            if decision.status == "execute":
                return self._finish(
                    "Confirmed. This build still won't perform irreversible actions - "
                    "please do that one yourself.",
                    "R3",
                    "refused",
                    started,
                    status="refused",
                )
            return self._finish(
                decision.message + " Say confirm if you are sure.",
                "R3",
                pending.intent,
                started,
                status="confirmation_required",
            )
        self.state.pending_r3_action = None
        return None

    def _compile(self, text: str, *, force: bool = False):
        predict = self.micro.predict if self.micro and self.micro.active else None
        return compile_dag(text, self.registry, predict=predict, active_repo=self.state.last_repo,
                           active_file=self.state.last_file, resolve=self._resolve_dag_path,
                           force=force)

    def _resolve_dag_path(self, op, text, context_file):
        state = ConversationState(last_file=context_file, last_folder=self.state.last_folder)
        plan = self.router.exact_command(text, state) or self.router.plan_from_command(text, state)
        if op in {Op.COPY_FILE, Op.MOVE_FILE} and plan.intent != str(op):
            if self.mind is None:
                return {}
            source = self.mind._micro_file(text, state)
            destination = self.mind._micro_dest(text, state)
            return {key: value for key, value in (("path", source), ("destination", destination))
                    if value}
        return {key: value for key, value in (("path", plan.target_file),
                                               ("destination", plan.dest_dir)) if value}

    def _native_step(self, node, args, state):
        if self.mind is None:
            return {"error": "Native cognition is unavailable."}, "Native cognition is unavailable."
        from xaip_bridge.routing_v2 import NEURAL_OPS
        label = next((label for label, op in NEURAL_OPS.items() if op is node.op), "")
        body = args.get("text")
        if isinstance(body, str) and node.op in {Op.ADD_NOTE, Op.ADD_GOAL, Op.COMPLETE_GOAL}:
            prefix = {Op.ADD_NOTE: "remember that ", Op.ADD_GOAL: "add goal: ",
                      Op.COMPLETE_GOAL: "mark "}[node.op]
            text = prefix + body + (" done" if node.op == Op.COMPLETE_GOAL else "")
        else:
            text = node.raw_clause
        outcome = self.mind._micro_execute_label(label, text, state)
        if outcome is None:
            return {"status": "clarify"}, "I couldn't ground that step."
        data = {
            "status": outcome.status,
            "executed": outcome.executed,
            "tx_id": outcome.tx_id,
        }
        if outcome.status == "ok":
            if node.op in {Op.ADD_GOAL, Op.COMPLETE_GOAL}:
                goal_text = body.strip() if isinstance(body, str) and body.strip() else ""
                if not goal_text:
                    match = re.search(r"^(?:Added it:|Marked)\s+'([^']+)'", outcome.reply or "")
                    if match:
                        goal_text = match.group(1)
                    elif node.op is Op.ADD_GOAL:
                        goal_text = self.mind._micro_goal_body(text)
                    else:
                        goal_text = self.mind._micro_completion_body(text)
                if goal_text:
                    data["goal"] = goal_text
            elif node.op is Op.ADD_NOTE:
                note_text = body.strip() if isinstance(body, str) and body.strip() else ""
                if not note_text:
                    note_text = self.mind._micro_note_body(text)
                if note_text:
                    data["note"] = note_text
            elif node.op is Op.FOCUS_ADVICE:
                if outcome.reply:
                    data["focus"] = outcome.reply
            elif node.op is Op.DESKTOP_CONTEXT:
                win, app = foreground_window()
                if app:
                    data["app"] = app
                if win:
                    data["win"] = win
                if not app and not win:
                    data["available"] = False
        elif outcome.status == "error" and outcome.reply:
            data["error"] = outcome.reply
        return data, outcome.reply

    def _execute_dag(self, dag, started, *, backend="local"):
        self.state.turn += 1
        steps = DAGExecutor(self.gate, self.hands, dispatch=self._dispatch,
                            native=self._native_step).execute(dag, self.state)
        for node, step in zip(dag.nodes, steps):
            if step.status == "ok" and node.args.get("repo"):
                self.state.last_repo = node.args["repo"]
            if step.status == "ok" and node.op is Op.READ_FILE:
                self.state.last_file = node.args["path"]
        from xaip_bridge.discourse_planner import plan_response

        if self._realizer is None:
            self._realizer = SFGRealizer(neural_realizer=self.voice_realizer)
        elif (
            self.voice_realizer is not None
            and getattr(self._realizer, "neural_realizer", None) is None
        ):
            self._realizer.neural_realizer = self.voice_realizer
        message = self._realizer.realize(plan_response(dag, steps))
        reply = message.display_text
        status = next((step.status for step in reversed(steps) if step.status != "ok"), "ok")
        result = self._finish(reply, max((s.ring for s in steps), default="R0"), "action_dag",
                              started, status=status, executed=any(s.status == "ok" for s in steps),
                              tx_id=next((s.tx_id for s in reversed(steps) if s.tx_id), None),
                              backend=backend)
        result.steps = tuple(steps)
        result.voice_text = message.voice_text
        result.voice_rendered = self._speak(result.voice_text)
        return result

    # -- native mind path ------------------------------------------------
    def _think(self, text: str, started: float, plan: ActionPlan, *, neural=True) -> TurnResult:
        if self.mind is not None:
            outcome = self.mind.respond(text, self.state, neural=neural)
            if outcome is not None:
                return self._mind_finish(outcome, started)
        return self._converse(text, started, plan)

    def _mind_finish(self, outcome: MindReply, started: float) -> TurnResult:
        backend = "native+micro_cortex" if outcome.source == "micro_cortex" else "native"
        if outcome.executed and outcome.plan and outcome.plan.target_file:
            self.state.last_file = outcome.plan.target_file
        if outcome.executed and outcome.plan and outcome.plan.dest_dir:
            self.state.last_folder = outcome.plan.dest_dir
        result = self._finish(
            outcome.reply,
            outcome.ring or "R0",
            outcome.intent,
            started,
            executed=outcome.executed,
            status=outcome.status,
            tx_id=outcome.tx_id,
            backend=backend,
        )
        self._speak(result.reply)
        return result

    # -- cortex path -----------------------------------------------------
    def _converse(self, text: str, started: float, plan: ActionPlan) -> TurnResult:
        if self.cortex is None:
            hint = plan.reply_hint or self.router.cortex.respond(text, self.state)
            result = self._finish(hint, "R0", "chat", started)
            self._speak(result.reply)
            return result

        if self.desktop is not None:
            self.cortex.context = self.desktop.context_hint()

        try:
            snippet, snippet_path = self._snippet_for(text)
            reply = self.cortex.converse(
                text, self.state, snippet=snippet, snippet_path=snippet_path
            )
        except LocalOnlyPolicyError:
            result = self._finish(
                "I'm air-gapped right now, so I only talk to loopback models. "
                "Every workspace action still runs locally.",
                "R0",
                "chat",
                started,
                status="air_gapped",
                backend="blocked",
            )
            self._speak(result.reply)
            return result

        if reply.proposed_action:
            outcome = self._apply_proposed(text, reply, started)
            if outcome is not None:
                self._speak(outcome.reply)
                return outcome

        result = self._finish(
            reply.reply,
            "R0",
            "chat",
            started,
            status="clarify" if reply.needs_clarification else "ok",
            backend=reply.backend,
        )
        self._speak(result.reply)
        return result

    def _snippet_for(self, text: str) -> tuple[str | None, str | None]:
        """In snippet mode, attach one bounded owner-selected file.

        T0 never takes this path: the Cortex gets structure, never content.
        """
        if self.masker.tier != T1_APPROVED_SNIPPET:
            return None, None
        candidates = [text] + re.findall(r"[\w.\-]+", text or "")
        seen: set[str] = set()
        for candidate in candidates:
            if not candidate or candidate in seen:
                continue
            seen.add(candidate)
            name = self.router.resolve_file(candidate, self.state)
            if not name or name in seen:
                continue
            seen.add(name)
            path = self.root / name
            if not path.is_file():
                continue
            try:
                content = path.read_text(encoding="utf-8-sig", errors="replace")
            except OSError:
                continue
            return content[: self.masker.snippet_limit], name
        return None, None

    def _plan_from_action(
        self, intent: str, command: str, target: str, dest: str
    ) -> ActionPlan:
        """Turn a Cortex proposal into a plan, never trusting it further than the gate."""
        if command:
            plan = self.router.plan_from_command(command, self.state)
        else:
            plan = ActionPlan(
                ring="R0",
                intent=intent or "chat",
                canonical_command=command or intent,
                target_file=target or None,
                dest_dir=dest or None,
                confidence=0.9,
            )

        action_ring = ACTION_RINGS.get(intent)
        if action_ring is None:
            # Unknown tool: hard lock, no matter how confident it sounded.
            return ActionPlan(
                "R3",
                intent or "unknown",
                command or "",
                target_file=target or None,
                dest_dir=dest or None,
                confidence=0.99,
                reason="cortex proposed an unknown tool",
            )
        if RING_ORDER[action_ring] > RING_ORDER.get(plan.ring, 0):
            plan.ring = action_ring
            plan.intent = intent
        return plan

    def _apply_proposed(self, user_text: str, reply, started: float) -> TurnResult | None:
        action = reply.proposed_action or {}
        payload = reply.payload
        intent = (action.get("intent") or "").strip().lower()
        command = action.get("canonical_command") or ""
        target = action.get("target_symbol") or ""
        dest = action.get("dest_symbol") or ""

        if payload is not None:
            command = payload.rehydrate(command)
            target = payload.rehydrate(target)
            dest = payload.rehydrate(dest)

        plan = self._plan_from_action(intent, command, target, dest)
        decision = self.gate.authorize(plan, self.state)

        if decision.status in {"blocked", "confirmation_required"}:
            return self._finish(
                decision.message,
                "R3",
                decision.plan.intent,
                started,
                status=decision.status,
                backend=reply.backend,
            )
        if decision.status == "clarify":
            return self._finish(
                decision.message,
                decision.plan.ring,
                decision.plan.intent,
                started,
                status="clarify",
                backend=reply.backend,
            )

        try:
            spoken, status, did, tx, hint = self._dispatch(decision.plan)
        except XAIPError as error:
            return self._finish(
                f"Ring 0 refused that: {error.status or error.code}.",
                decision.plan.ring,
                decision.plan.intent,
                started,
                status="error",
                backend=reply.backend,
            )

        if did and tx and self.habits is not None:
            habit = self.habits.observe(
                user_text, decision.plan.canonical_command, decision.plan.intent
            )
            if habit.crystallized and not habit.attempted:
                try:
                    self.habits.crystallize_pending(self.client)
                except Exception:  # noqa: BLE001 - a failed lesson is not a failure
                    pass

        return self._finish(
            spoken,
            decision.plan.ring,
            decision.plan.intent,
            started,
            executed=did,
            status=status,
            tx_id=tx,
            undo_hint=hint,
            backend=reply.backend,
        )

    # -- stale manifest diagnostic ---------------------------------------
    def _manifest_hint(self, result: dict) -> str:
        violations = (result.get("counterfactual") or {}).get("violations") or []
        protected = any(
            isinstance(item, dict) and item.get("kind") == "protection_violation"
            for item in violations
        )
        if not protected:
            return ""
        manifest = self.root / "STRUCTURE_MANIFEST.json"
        if not manifest.exists():
            return ""
        return (
            "A stale STRUCTURE_MANIFEST.json from an earlier audit is protecting "
            "files in this folder. I won't delete your evidence - archive or move "
            "that manifest out of the workspace, then ask me again."
        )

    def _dispatch(self, plan):
        intent = plan.intent

        if intent == "inspect":
            return self._inspect(plan)
        if intent == "list":
            return self._list()
        if intent == "undo":
            return self._undo()
        if intent == "chat":
            return plan.reply_hint or "I'm here.", "ok", False, None, ""
        if intent == "preview":
            self.client.projectx_plan(plan.canonical_command, str(self.root))
            return "I checked that. Nothing has changed yet.", "ok", False, None, ""

        if intent in {"copy", "move", "rename", "report"}:
            if self._kernel_overlap:
                return "ProjectX is permanently R0-locked.", "refused", False, None, ""
            if self.registry is not None:
                for value in (plan.target_file, plan.dest_dir):
                    if not value:
                        continue
                    owner = self.registry.read_only_owner(value, base=self.root)
                    if owner is not None:
                        return (
                            f"'{owner.name}' is registered read-only. I can inspect its "
                            "status or history, but I will not change a byte in it.",
                            "refused",
                            False,
                            None,
                            "",
                        )
            result = self.client.projectx_execute(plan.canonical_command, str(self.root))

            # The kernel may answer 200 with a refusal. Never imply work happened.
            status = result.get("status")
            if status in {"blocked", "clarification_required"} or result.get("success") is False:
                question = result.get("clarification") or result.get("message")
                if not question:
                    question = "Ring 0 would not carry that out."
                hint = self._manifest_hint(result)
                if hint:
                    question = f"{question} {hint}"
                return question, "clarify", False, None, ""

            tx_id = result.get("tx_id")
            if not tx_id:
                return (
                    "Ring 0 finished but gave me no undo receipt, so I stopped there.",
                    "unverified",
                    False,
                    None,
                    "",
                )
            self.gate.record_execution(self.state, tx_id, plan)
            return (
                realize_reply(result, intent),
                "ok",
                True,
                tx_id,
                "Done - say 'undo' if you didn't want that.",
            )

        return f"I don't know how to do that yet.", "unsupported", False, None, ""

    def _inspect(self, plan):
        if not plan.target_file:
            return "Which file should I look at?", "clarify", False, None, ""
        try:
            path = validate_path(self.root, plan.target_file)
        except (OSError, ValueError, RuntimeError):
            return "That path is outside the workspace or protected.", "refused", False, None, ""
        if path.is_file():
            try:
                # utf-8-sig drops the Windows BOM; control characters are
                # never worth speaking aloud.
                content = path.read_text(encoding="utf-8-sig", errors="replace")
            except OSError:
                content = ""
            content = re.sub(r"[\x00-\x08\x0b-\x1f\x7f\ufeff]", " ", content)
            snippet = re.sub(r"\s+", " ", content).strip()[:280]
            reply = f"{path.name} says: {snippet}" if snippet else f"{path.name} is empty."
            return reply, "ok", True, None, ""
        if path.is_dir():
            entries = sorted(entry.name for entry in path.iterdir())[:12]
            return f"{path.name} contains: " + ", ".join(entries), "ok", True, None, ""
        return f"I couldn't find {plan.target_file}.", "ok", False, None, ""

    def _list(self):
        entries = sorted(
            entry.name + ("/" if entry.is_dir() else "") for entry in self.root.iterdir()
        )
        if not entries:
            return "This folder is empty.", "ok", True, None, ""
        return "In this folder: " + ", ".join(entries[:20]) + ".", "ok", True, None, ""

    def _undo(self):
        if not self.state.last_tx_id:
            return "There's nothing to undo yet.", "ok", False, None, ""
        if self._kernel_overlap:
            return "ProjectX is permanently R0-locked.", "refused", False, None, ""
        self.client.undo(self.state.last_tx_id, reason="conversational undo")
        self.gate.pop_undo(self.state)
        return "Undone. That change is reversed.", "ok", True, None, ""

    def _finish(
        self,
        reply: str,
        ring: str,
        intent: str,
        started: float,
        *,
        executed: bool = False,
        status: str = "ok",
        tx_id: str | None = None,
        undo_hint: str = "",
        backend: str = "local",
    ) -> TurnResult:
        return TurnResult(
            reply=reply,
            ring=ring,
            intent=intent,
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
            rss_mib=rss_mib(),
            executed=executed,
            status=status,
            tx_id=tx_id,
            undo_hint=undo_hint,
            backend=backend,
        )

    def _speak(self, reply: str) -> bool:
        if not (self.speak and self.voice and reply):
            return False
        try:
            # No raw ISO timestamp may ever reach Piper TTS.
            reply = strip_raw_iso_for_voice(reply)
            wav = self.voice.synthesize(reply)
            self.voice.play_wav_bytes(wav)
            return bool(wav)
        except Exception:
            return False


def _print_habits(habits: HabitCompiler) -> None:
    stats = habits.stats()
    print(
        f"habits: {stats['observed']} observed, {stats['crystallized']} crystallized, "
        f"{stats['taught']} taught (threshold {stats['threshold']})"
    )
    for habit in habits.all():
        mark = "reflex" if habit.crystallized else "learning"
        taught = "taught" if habit.taught else "-"
        print(f"  [{mark}/{taught}] x{habit.count}  {habit.phrase!r} -> {habit.canonical_command}")


def _print_context(desktop: DesktopContext | None, session: BridgeSession) -> None:
    if desktop is None:
        print("context: desktop awareness is not enabled in this session")
        return
    snap = desktop.snapshot(include_clipboard=False)
    print(f"workspace : {snap.workspace_root}")
    print(f"foreground: {snap.foreground_process or '(unavailable)'}")
    print(f"title     : {snap.foreground_title or '(unavailable)'}")
    print(f"scan      : {snap.captured_ms:.2f} ms")
    for root, entries in snap.files.items():
        preview = ", ".join(entries[:8])
        print(f"index[{root}]: {len(entries)} entries - {preview}")
    print(f"mode      : {session.masker.tier}")


def _print_status(
    client: XAIPClient, session: BridgeSession, cortex: CortexClient | None
) -> None:
    try:
        status = client.status()
        print(
            "ring0     : v{} cycle={} deps={}".format(
                status.get("version"),
                status.get("cycle"),
                status.get("runtime_dependencies"),
            )
        )
    except (XAIPError, OSError) as error:
        print(f"ring0     : unreachable ({error})")
    backend = cortex.backend_name if cortex is not None else "native (self-built)"
    print(f"cortex    : {backend}")
    print(f"privacy   : {session.masker.tier}")
    print(f"habits    : {session.habits.stats() if session.habits else 'disabled'}")
    if session.memory is not None:
        print(f"memory    : {session.memory.stats()}")
        print(f"mind-dir  : {session.memory.mind_dir}")
    if session.registry is not None:
        print(f"repos     : {session.registry.stats()}")
    if session.wake is not None:
        print(f"reflection: {session.wake.stats()}")
    if session.micro is not None:
        status = session.micro.status()
        print(
            f"cortex    : {'active' if status['active'] else 'inactive'} "
            f"({status.get('gpu') or status.get('device') or 'not trained'})"
        )
    print(f"process   : {rss_mib():.1f} MiB RSS")


def _print_goals(memory: NativeMemory) -> None:
    stats = memory.stats()
    print(f"goals: {stats['active_goals']} active / {stats['goals']} total")
    for goal in memory.goals():
        flag = "!" if goal.priority == "high" else " "
        blocked = f" (blocked: {goal.blocker})" if goal.blocker else ""
        print(f"  [{goal.status}{flag}] {goal.title}{blocked}")


def _print_timeline(memory: NativeMemory, limit: int = 10) -> None:
    rows = memory.episodes(limit=limit)
    if not rows:
        print("timeline: empty")
        return
    for row in rows:
        stamp = time.strftime("%H:%M:%S", time.localtime(row.get("ts", 0)))
        mark = "did" if row.get("executed") else "   "
        print(f"  {stamp} {mark} [{row.get('ring', 'R0')}] {row.get('utterance', '')}")


def _print_watching(registry: WorkspaceRegistry | None) -> None:
    if registry is None:
        print("repos: multi-repo awareness is disabled in this session")
        return
    workspaces = registry.workspaces()
    if not workspaces:
        print("repos: none watched - use /watch add <name> <path> [ro]")
        return
    print(f"repos: {len(workspaces)} watched")
    for workspace in workspaces:
        access = "read-only" if workspace.read_only else "writable"
        print(f"  {workspace.name:<18} {access:<9} {workspace.kind:<6} {workspace.path}")


def _print_repos(registry: WorkspaceRegistry | None) -> float:
    if registry is None:
        print("repos: multi-repo awareness is disabled in this session")
        return 0.0
    started = time.perf_counter()
    snapshots = registry.inspect_all(force=True)
    elapsed_ms = (time.perf_counter() - started) * 1000
    print(f"repos: {len(snapshots)} watched, inspected in {elapsed_ms:.1f} ms")
    if not snapshots:
        print("  none watched - use /watch add <name> <path> [ro]")
        return elapsed_ms
    for line in format_repo_table(snapshots):
        print(line)
    return elapsed_ms


def _print_reflection(session: BridgeSession) -> float:
    if session.wake is None or session.memory is None:
        print("reflection: not enabled in this mode")
        return 0.0
    started = time.perf_counter()
    if session.mind is not None:
        session.mind.reflect(session.state)
        digest = session.mind.last_reflection_digest or {}
    else:
        digest = session.wake.run_reflection(session.memory, session.registry)
    elapsed_ms = (time.perf_counter() - started) * 1000
    print(f"reflect: consolidated in {elapsed_ms:.1f} ms")
    print(f"  summary : {digest.get('summary', '')}")
    print(
        f"  wins    : {digest.get('win_count', 0)} | "
        f"reversals: {digest.get('reversal_count', 0)} | "
        f"learned: {digest.get('learned_count', 0)}"
    )
    for item in (digest.get("wins") or [])[:3]:
        print(f"    win  {item.get('utterance', '')}")
    for item in (digest.get("reversals") or [])[:3]:
        print(f"    undo {item.get('utterance', '')}")
    stale = digest.get("stale_goals") or []
    for item in stale[:3]:
        print(f"    stale {item['text']}")
    likely = digest.get("likely_completed") or []
    for item in likely[:3]:
        print(f"    likely {item['text']}")
    candidates = digest.get("alias_candidates") or []
    if candidates:
        for item in candidates:
            print(
                f"    alias {item['alias']} -> {item['target']} "
                f"(x{item.get('count', 1)}, verified={item.get('verified')})"
            )
    else:
        print("    alias none pending")
    corpus = digest.get("corpus") or {}
    rings = corpus.get("rings") or {}
    print(
        f"  corpus  : {corpus.get('total_turns', 0)} turns | "
        f"{corpus.get('unique_intents', 0)} intents | "
        f"{corpus.get('taught_rules', 0)} taught rules | "
        f"R0={rings.get('R0', 0)} R1={rings.get('R1', 0)} "
        f"R2={rings.get('R2', 0)} R3={rings.get('R3', 0)} | "
        f"{corpus.get('hex_secret_leaks', 0)} secret leaks"
    )
    return elapsed_ms


def _session_brief_text(session: BridgeSession) -> str:
    """Return the four-surface SessionBrief when the Ring 1 stores are available.

    ``/brief`` predates Sprint 11 and printed only the wake check-in line.  The
    causal graph and epistemic ledger now live beside the memory store, so the
    same command can unite threads, repo/test state, causal friction and the
    calibrated next step.  Any failure falls back to the legacy line.
    """
    try:
        from xaip_bridge.causal_graph import CausalGraph, build_session_brief
        from xaip_bridge.epistemic_ledger import EpistemicLedger
    except Exception:
        return ""
    mind_dir = getattr(session.memory, "mind_dir", None)
    if mind_dir is None:
        return ""
    try:
        brief = build_session_brief(
            world_model=session.world_model,
            registry=session.registry,
            memory=session.memory,
            causal_graph=CausalGraph(mind_dir),
            ledger=EpistemicLedger(mind_dir),
            last_test_run=getattr(session, "last_test_run", None),
            concise=True,
        )
    except Exception:
        return ""
    return brief.text if (brief.text or "").strip() else ""


def _brief_surface_text(session: BridgeSession) -> str:
    """Combine the four-surface brief with the legacy wake check-in.

    Sprint 11 adds the causal/ledger brief but the wake interruption budget is
    still the owner-facing check-in, so both are shown.  When the wake line is
    empty the legacy "nothing needs your attention" fallback is preserved.
    """
    parts: list[str] = []
    text = _session_brief_text(session)
    if text:
        parts.append(strip_raw_iso_for_voice(text))
    if session.wake is not None:
        line = strip_raw_iso_for_voice(session.wake.brief(registry=session.registry))
        if line:
            parts.append(line)
        else:
            parts.append("brief: nothing needs your attention right now.")
    elif not text:
        parts.append("brief: reflection is not enabled in this mode")
    return "\n".join(parts)


def _print_brief(session: BridgeSession) -> None:
    text = _brief_surface_text(session)
    if text:
        print(text)
    if session.world_model is not None:
        cue = session.world_model.continuity_recall("", limit=3)
        if cue.hud_cue:
            print(f"continuity: {strip_raw_iso_for_voice(cue.hud_cue)}")


def _handle_eyes_command(session: BridgeSession, argument: str) -> None:
    """Explicit opt-in WorkspaceEyes entry point; read-only, secret-scrubbed."""
    from xaip_bridge.workspace_eyes import WorkspaceEyes

    eyes = getattr(session, "eyes", None)
    if eyes is None:
        eyes = WorkspaceEyes()
        session.eyes = eyes
    parts = argument.strip().split(maxsplit=1)
    action = parts[0].casefold() if parts else ""
    if action in {"on", "off"}:
        enabled = eyes.set_enabled(action == "on")
        print(f"workspace eyes: {'on' if enabled else 'off'}")
        return
    if action == "status":
        print(f"workspace eyes: {'on' if eyes.enabled else 'off'}")
        return
    text = argument.strip()
    if text.casefold() in {"check", "now", "inspect"}:
        text = ""
    snapshot = eyes.inspect(
        clipboard_text=text,
        registry=session.registry,
        force=True,
        query="/eyes",
    )
    print(strip_raw_iso_for_voice(WorkspaceEyes.format_snapshot(snapshot)))


def _print_threads(session: BridgeSession, query: str) -> None:
    if session.world_model is None:
        print("threads: the ACT-R world model is disabled in this session")
        return
    cue = session.world_model.continuity_recall(query, limit=3)
    if cue.summary:
        print(strip_raw_iso_for_voice(cue.summary))
    if cue.hud_cue:
        print(f"continuity: {strip_raw_iso_for_voice(cue.hud_cue)}")
    print(strip_raw_iso_for_voice(session.world_model.format_threads(
        {"query": query} if query else None)))


def _pct(value) -> str:
    return f"{float(value) * 100:.1f}%" if isinstance(value, (int, float)) else "n/a"


def _quant_line(label: str, model) -> str:
    """One ``/quant`` line from a model's ``quant_info()`` (guarded)."""
    if model is None or not getattr(model, "active", False):
        return f"{label}: inactive"
    info: dict = {}
    quant_info = getattr(model, "quant_info", None)
    if callable(quant_info):
        try:
            info = quant_info() or {}
        except Exception:
            info = {}
    precision = str(info.get("precision") or getattr(model, "precision", "") or "unknown")
    scheme = str(info.get("quant_scheme") or "")
    keys = info.get("quantized_keys") or []
    return (
        f"{label}: {precision} scheme={scheme} "
        f"int8={info.get('int8_bytes', 0)}B fp32={info.get('fp32_bytes', 0)}B "
        f"keys={len(keys)}"
    )


def _print_quant(session: BridgeSession) -> None:
    """Print INT8/FP32 quantization state for both promoted brains."""
    print(_quant_line("Cortex-v2", getattr(session, "cortex_v2", None)))
    realizer = getattr(session, "_realizer", None)
    voice_model = getattr(session, "voice_realizer", None)
    if voice_model is None and realizer is not None:
        voice_model = getattr(realizer, "neural_realizer", None)
    print(_quant_line("VoiceRealizer-v1", voice_model))


def _print_cortex(session: BridgeSession) -> None:
    micro = session.micro
    if micro is None:
        print("cortex   : inactive (no self-trained micro-cortex is attached)")
        print(f"  torch imported: {'torch' in sys.modules}")
        return
    status = micro.status()
    print(f"cortex   : {'active' if status['active'] else 'inactive'}")
    print(f"  torch imported: {'torch' in sys.modules}")
    from xaip_bridge.promotion_gate import REPORT, status_text

    previous = session.last_retrain
    if previous is None and session.memory is not None:
        try:
            import json

            previous = json.loads((session.memory.mind_dir / REPORT).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    if previous:
        if previous.get("ood"):
            calibration = previous["ood"]
            combined = previous["metrics"]["rules_plus_micro"]
            print(f"  last shadow: OOD AUROC={calibration['auroc']:.4f} ECE={calibration['ece']:.4f} "
                  f"combined={_pct(combined['accuracy'])} n={combined['n']}")
        print(status_text(previous))
    if not status["active"]:
        print(f"  reason : {status.get('error', 'model not found')}")
        print(f"  path   : {status.get('path') or '(none)'}")
        return
    print(f"  artifact: {status['path']}")
    print(f"  sha256  : {status['digest']}")
    print(
        f"  trained : {status.get('gpu') or status.get('device')} "
        f"({status.get('device')}) | {status.get('parameters'):,} params | "
        f"{status.get('size_bytes', 0) / (1024 * 1024):.2f} MiB"
    )
    print(
        f"  held-out: micro={_pct(status.get('held_out_accuracy'))} "
        f"macro-F1={_pct(status.get('held_out_macro_f1'))} | "
        f"rules={_pct(status.get('baseline_accuracy'))} | "
        f"combined={_pct(status.get('combined_accuracy'))} | n={status.get('n_test')}"
    )
    print(
        f"  abstain : threshold={status['thresholds']['moderate']:.2f}, "
        f"high={status['thresholds']['high']:.2f}, margin={status['thresholds']['margin']:.2f} | "
        f"OOD abstained={_pct(status.get('ood_abstention_rate'))}"
    )
    live_median = float(status.get("median_latency_ms") or 0.0)
    benchmark = float(status.get("benchmark_inference_ms") or 0.0)
    timing = (
        f"live median={live_median:.3f} ms"
        if live_median > 0
        else f"artifact benchmark={benchmark:.3f} ms"
    )
    print(
        f"  infer   : last={status.get('last_latency_ms', 0):.3f} ms | "
        f"{timing} | process={rss_mib():.1f} MiB RSS"
    )
    _print_living_cycle(session)


def _print_cortex_v2(session: BridgeSession) -> None:
    model = session.cortex_v2
    print(f"Cortex-v2: {'active' if model and model.active else 'inactive'} (ProjectX v32.1.1)")
    sha = (getattr(model, "meta", None) or {}).get("weights_sha256", "") if model else ""
    if session.memory is None:
        if sha:
            print(f"  weights_sha256: {sha}")
        return
    import json
    from xaip_bridge.cortex_v2_promotion import REPORT
    from xaip_bridge.promotion_gate import status_text

    report = None
    try:
        report = json.loads((session.memory.mind_dir / REPORT).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    if not sha and isinstance(report, dict):
        sha = report.get("weights_sha256", "")
    if sha:
        print(f"  weights_sha256: {sha}")
    if not report:
        return
    for name, row in report.get("splits", {}).items():
        print(f"  {name} N={row['n']} exact={row['exact']:.4f} DAG F1={row['dag_f1']:.4f}")
    ood = report.get("ood")
    if ood:
        print(f"  OOD N={ood['n']} AUROC={ood['auroc']:.4f} top-label ECE={ood['top_label_ece']:.4f}")
        for name, row in ood["buckets"].items():
            print(f"  {name} abstained={row['abstained']}/{row['n']}")
    print(status_text(report))


def _print_living_cycle(session: BridgeSession) -> None:
    """v31.0 living-cycle telemetry: wake buffer, sleep, heartbeat, skills."""
    buffer = getattr(session, "wake_buffer", None)
    if buffer is not None:
        stats = buffer.stats()
        print(f"  wake_buffer: stored={stats.get('stored', 0)} verified={stats.get('verified', 0)} "
              f"rejected={stats.get('rejected', 0)}")
    sleep = getattr(session, "sleep", None)
    if sleep is not None:
        status = sleep.status()
        last = status.get("last_report") or {}
        print(f"  sleep: last_status={last.get('status', 'never')}")
    heartbeat = getattr(session, "heartbeat", None)
    if heartbeat is not None:
        state = heartbeat.status()
        print(f"  heartbeat: nudges_today={state.get('nudges_today')} "
              f"pending={len(heartbeat.pending_cues())}")
    skills = getattr(session, "skills", None)
    if skills is not None:
        print(f"  skills: {len(skills.list_skills())} compiled")


def _print_voice_realizer(session: BridgeSession) -> None:
    model = getattr(session, "voice_realizer", None)
    active = bool(model and getattr(model, "active", False))
    realizer = getattr(session, "_realizer", None)
    fallbacks = getattr(realizer, "neural_fallback_count", 0) if realizer is not None else 0
    print(f"VoiceRealizer-v1: {'active' if active else 'inactive'} (ProjectX v32.1.1)")
    print(f"  neural_fallback_count: {fallbacks}")
    if model is not None and not active and getattr(model, "error", ""):
        print(f"  reason : {model.error}")
    report = None
    if session.memory is not None:
        import json
        from xaip_bridge.voice_realizer_promotion import REPORT

        try:
            report = json.loads((session.memory.mind_dir / REPORT).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            report = None
    sha = (getattr(model, "meta", None) or {}).get("weights_sha256", "") if model else ""
    if not sha and isinstance(report, dict):
        sha = report.get("weights_sha256", "")
    if sha:
        print(f"  weights_sha256: {sha}")
    if report:
        from xaip_bridge.promotion_gate import status_text

        held = report.get("heldout") or {}
        if held:
            print(
                f"  heldout N={held.get('n', 0)} bijection={held.get('bijection_rate', 0.0):.4f} "
                f"distinct_2={held.get('distinct_2', 0.0):.4f} "
                f"(sfg={held.get('sfg_distinct_2', 0.0):.4f}) "
                f"p95={report.get('p95_ms', 0.0):.2f}ms"
            )
        print(status_text(report))


def _handle_voice_command(session: BridgeSession, argument: str) -> None:
    sub = (argument or "status").strip().lower()
    voice = session.voice
    if sub in {"", "status"}:
        if hasattr(voice, "format_status"):
            print(voice.format_status(refresh_memory=True))
            return
        headroom = check_memory_headroom()
        loaded = (
            voice.loaded()
            if voice is not None and hasattr(voice, "loaded")
            else {
                "piper": getattr(voice, "_piper", None) is not None,
                "whisper": getattr(voice, "_whisper", None) is not None,
            }
        )
        state = "WARM" if any(loaded.values()) else "COLD"
        piper_lbl = "warm" if loaded.get("piper") else "cold"
        whisper_lbl = "warm" if loaded.get("whisper") else "cold"
        print(
            f"voice     : state={state} | piper={piper_lbl} | whisper={whisper_lbl} | "
            f"rss={rss_mib():.1f} MiB | ram={headroom.avail_phys_mib:.0f}/{headroom.total_phys_mib:.0f} MiB | "
            f"commit_avail={headroom.avail_pagefile_mib:.0f} MiB | load={headroom.memory_load_pct:.0f}%"
        )
        return
    if sub == "warm":
        if voice is None:
            print("voice: unavailable in this session")
            return
        if hasattr(voice, "warm"):
            outcome = voice.warm()
            print(outcome.get("message") or voice.state)
            print(voice.format_status(refresh_memory=True))
            return
        headroom = check_memory_headroom()
        if not headroom.ok:
            print(LOW_MEM_MESSAGE)
            return
        errors = []
        for loader_name in ("_load_piper", "_load_whisper"):
            loader = getattr(voice, loader_name, None)
            if callable(loader):
                try:
                    loader()
                except (OSError, RuntimeError, TypeError, ValueError) as error:
                    errors.append(f"{loader_name}: {error}")
        print("; ".join(errors) if errors else "Voice models warm.")
        return
    if sub == "unload":
        if voice is None:
            print("voice: already cold (unavailable in this session)")
            return
        if hasattr(voice, "unload"):
            params = inspect.signature(voice.unload).parameters
            outcome = voice.unload(reason="manual") if "reason" in params else voice.unload()
            if isinstance(outcome, dict) and "message" in outcome:
                print(outcome["message"])
            else:
                print("Voice models unloaded (manual).")
            if hasattr(voice, "format_status"):
                print(voice.format_status(refresh_memory=True))
            return
        print("voice: already cold")
        return
    print("usage: /voice [status|warm|unload]")


def _print_diff(session: BridgeSession, repo: str) -> None:
    if session.registry is None:
        print("diff: multi-repo awareness is disabled in this session")
        return
    started = time.perf_counter()
    summary = session.registry.repo_diff_summary(repo)
    elapsed_ms = (time.perf_counter() - started) * 1000
    print(f"diff: {repo} inspected in {elapsed_ms:.1f} ms")
    print(format_diff(summary))


def _print_read(session: BridgeSession, argument: str) -> None:
    if session.registry is None:
        print("read: multi-repo awareness is disabled in this session")
        return
    parts = argument.split(maxsplit=1)
    if len(parts) < 2:
        print("usage: /read <repo> <path> [start-end]")
        return
    repo, rest = parts[0], parts[1].strip()
    start, max_lines = 1, 60
    range_match = re.search(r"\s+(\d+)(?:\s*-\s*(\d+))?\s*$", rest)
    if range_match:
        start = int(range_match.group(1))
        end = int(range_match.group(2) or start)
        max_lines = max(1, min(200, end - start + 1))
        rest = rest[: range_match.start()].strip()
    path = rest.strip("`'\" ")
    view = session.registry.read_repo_file(repo, path, start_line=start, max_lines=max_lines)
    print(format_file_view(view))


def _parse_watch_add(argument: str) -> tuple[str, str, bool] | None:
    parts = argument.split(maxsplit=2)
    if len(parts) < 3:
        return None
    name, rest = parts[1], parts[2].strip()
    read_only = True
    lowered = rest.lower()
    if lowered.endswith(":rw"):
        read_only = False
        rest = rest[:-3]
    elif lowered.endswith(":ro"):
        rest = rest[:-3]
    else:
        mode = re.match(r"^(.*?)\s+(ro|rw|read-only|readonly|writable)\s*$", rest, re.I)
        if mode:
            rest = mode.group(1)
            read_only = mode.group(2).lower() in {"ro", "read-only", "readonly"}
    path = rest.strip().strip('"').strip("'")
    if not name or not path:
        return None
    return name, path, read_only


def _handle_command(
    line: str,
    session: BridgeSession,
    client: XAIPClient,
    cortex: CortexClient | None,
    habits: HabitCompiler | None,
    desktop: DesktopContext | None,
) -> bool:
    """Return True when the line was a command (or a quit request)."""
    parts = line.strip().split(maxsplit=1)
    command = parts[0].lower() if parts else ""
    argument = parts[1].strip() if len(parts) > 1 else ""
    memory = session.memory

    if not command.startswith("/"):
        return False

    # Any slash command disarms a pending teaching question or confirmation.
    session.state.pending_r3_action = None
    session.state.pending_teach_utterance = None
    session.state.pending_reflection_action = None
    session.state.pending_micro_clarification = None

    if command in {"/quit", "/exit"}:
        raise SystemExit(0)
    if command == "/help":
        print(
            "/goals                        what I am trying to finish\n"
            "/remember <text>              save a personal note\n"
            "/timeline                     what happened recently\n"
            "/teach <phrase> = <meaning>   learn a nickname or a phrase\n"
            "/teach <name> => <body>       compile a verified routine from your own words\n"
            "/skills                       list compiled routines\n"
            "/forget-skill <name>          retire a compiled routine\n"
            "/sleep                        run the wake -> sleep -> dream consolidation once\n"
            "/sleep status|rollback        certified-sleep status or restore the pre-sleep backup\n"
            "/heartbeat                    evaluate proactive signals and show the decision\n"
            "/snooze <topic> [hours]       park a heartbeat topic\n"
            "/mute <topic>                 mute a heartbeat topic\n"
            "/reflect                      run the Wake-Sleep reflection cycle\n"
            "/repos                        live read-only git status across watched projects\n"
            "/diff <repo>                  read-only diff stat and bounded preview\n"
            "/read <repo> <path> [a-b]     line-numbered read-only file view\n"
            "/cortex                       micro-cortex, Cortex-v2, and VoiceRealizer-v1 status\n"
            "/quant                        INT8 quantization state for Cortex-v2 + VoiceRealizer-v1\n"
            "/voice [status|warm|unload]   inspect, warm, or unload voice models\n"
            "/run-tests <repo>             run the allowlisted core suite\n"
            "/search-code <repo> <symbol>  search Python definitions and calls\n"
            "/stage [draft]                list or view staged drafts\n"
            "/retrain [--model NAME]       train and shadow-check micro, cortex_v2, or voice_realizer\n"
            "                              cortex_v2 defaults to 120 epochs; add --epochs N to change it\n"
            "/watch list                   show watched projects\n"
            "/watch add <name> <path> [ro] watch a project (read-only by default)\n"
            "/watch remove <name>          stop watching a project\n"
            "/brief                        the current check-in: threads, friction, next step\n"
            "/eyes [on|off|status]         opt-in workspace inspection (read-only, scrubbed)\n"
            "/mode native|masked|snippet|offline   switch brain/privacy tier\n"
            "/context                      live desktop snapshot\n"
            "/threads                      ACT-R entity threads and continuity\n"
            "/why <topic>                  provenance, activation, and blockers for a thread\n"
            "/causes [topic]               verified causal chains behind recurring breakage\n"
            "/recall <query>               verified associative memory with live provenance\n"
            "/habits                       observed and crystallized habits\n"
            "/status                       Ring 0, mind backend, memory, repos, RSS\n"
            "/quit                         leave"
        )
        return True
    if command == "/teach" and "=>" in argument and session.skills is not None:
        built = session.skills.compile(line)
        if built.ok and built.skill is not None:
            steps = len(built.skill.steps)
            print(f"skill '{built.skill.name}' compiled: {steps} grounded step(s)")
            if built.reason:
                print(f"  {built.reason}")
        else:
            print(f"skill refused: {built.reason}")
        return True
    if command == "/skills":
        if session.skills is None:
            print("compiled skills are not available in this session")
            return True
        rows = session.skills.list_skills()
        if not rows:
            print("No compiled skills yet. Teach one: /teach <name> => <body>")
        for skill in rows:
            print(f"  {skill.name}: {len(skill.steps)} step(s), uses={skill.use_count}, "
                  f"ring={skill.max_risk_ring}")
        return True
    if command == "/forget-skill":
        if session.skills is None or not argument:
            print("usage: /forget-skill <name>")
            return True
        print(f"forgot '{argument}'" if session.skills.forget(argument)
              else f"no compiled skill named '{argument}'")
        return True
    if command == "/sleep":
        if session.sleep is None:
            print("sleep consolidation is not available in this session")
            return True
        sub = argument.strip().casefold()
        if sub == "status":
            st = session.sleep.status()
            print(
                f"sleep: wake={st.get('buffer')} "
                f"cortex={'active' if st.get('cortex_active') else 'inactive'} "
                f"voice={'active' if st.get('voice_active') else 'inactive'} "
                f"rollback={'available' if st.get('rollback_available') else 'none'}"
            )
            last = st.get("last_report")
            if last is not None:
                last_status = last.get("status") if isinstance(last, dict) else getattr(last, "status", "")
                last_promoted = last.get("promoted") if isinstance(last, dict) else getattr(last, "promoted", "")
                print(f"sleep: last status={last_status} promoted={last_promoted}")
            return True
        if sub.startswith("rollback"):
            brain = sub.split(maxsplit=1)[1] if len(sub.split(maxsplit=1)) > 1 else "both"
            try:
                res = session.sleep.rollback(brain=brain)
            except ValueError as error:
                print(f"sleep rollback: {error}")
                return True
            restored = res.get("restored") if isinstance(res, dict) else None
            print(f"sleep rollback: brain={res.get('brain', brain)} restored={restored}")
            return True
        if sub and sub not in {"run", "now", "consolidate"}:
            print("usage: /sleep [status|rollback [both|cortex|voice]]")
            return True
        report = session.sleep.consolidate(dry_run=False, grant_gpu=True)
        print(f"sleep: status={report.status} promoted={report.promoted}")
        for stage in report.stages:
            print(f"  {stage.stage}: {stage.status} {stage.detail.get('reason', '')}".rstrip())
        return True
    if command == "/heartbeat":
        if session.heartbeat is None:
            print("heartbeat is not available in this session")
            return True
        cue = session.heartbeat.tick()
        status = session.heartbeat.status()
        print(f"heartbeat: nudges_today={status.get('nudges_today')} "
              f"pending={len(session.heartbeat.pending_cues())} "
              f"muted={len(status.get('muted') or [])}")
        for signal in cue.get("delivered") or []:
            print(f"  [{signal.topic}] {signal.text}")
        return True
    if command in {"/snooze", "/mute"}:
        if session.heartbeat is None or not argument:
            print(f"usage: {command} <topic> [hours]")
            return True
        words = argument.split()
        topic, hours = words[0], 4.0
        if len(words) > 1:
            try:
                hours = float(words[1])
            except ValueError:
                print(f"usage: {command} <topic> [hours]")
                return True
        if command == "/snooze":
            session.heartbeat.snooze(topic, hours)
            print(f"snoozed '{topic}' for {hours:g}h")
        else:
            session.heartbeat.mute(topic)
            print(f"muted '{topic}'")
        return True
    if command == "/retrain":
        words = argument.split()
        cpu = "--cpu" in words
        words = [word for word in words if word != "--cpu"]
        epochs = None
        if "--epochs" in words:
            at = words.index("--epochs")
            try:
                epochs = int(words[at + 1])
                del words[at:at + 2]
            except (IndexError, ValueError):
                print("usage: /retrain [--model micro|cortex_v2|voice_realizer] [--cpu] [--epochs N]")
                return True
        if (
            words not in ([], ["--model", "micro"], ["--model", "cortex_v2"], ["--model", "voice_realizer"])
            or session.memory is None
        ):
            print("usage: /retrain [--model micro|cortex_v2|voice_realizer] [--cpu] [--epochs N]")
            return True
        from xaip_bridge.promotion_gate import retrain, status_text

        def reload(model):
            session.micro = model
            if session.mind is not None:
                session.mind.micro = model

        def reload_voice_realizer(model):
            session.voice_realizer = model
            if session._realizer is None or not isinstance(session._realizer, SFGRealizer):
                session._realizer = SFGRealizer(neural_realizer=model)
            else:
                session._realizer.neural_realizer = model

        try:
            if words == ["--model", "cortex_v2"]:
                from xaip_bridge.cortex_v2_promotion import retrain as train_v2

                report = train_v2(session.memory.mind_dir, cpu=cpu, epochs=epochs or 120,
                                  reload=lambda model: setattr(session, "cortex_v2", model))
            elif words == ["--model", "voice_realizer"]:
                from xaip_bridge.voice_realizer_promotion import retrain as train_vr

                report = train_vr(session.memory.mind_dir, cpu=cpu, epochs=epochs or 26,
                                  reload=reload_voice_realizer)
            else:
                report = session.last_retrain = retrain(session.memory.mind_dir, cpu=cpu, epochs=epochs or 90,
                                                        reload=reload)
            print(status_text(report))
        except (OSError, ValueError, RuntimeError) as error:
            print(f"Retraining refused: {error}")
        return True
    if command in {"/run-tests", "/search-code", "/stage"}:
        if not session.hands:
            print("Developer hands are unavailable in this session.")
        else:
            dag = session._compile(line, force=True)
            if dag:
                print(session._execute_dag(dag, time.perf_counter()).reply)
        return True
    if command == "/reflect":
        _print_reflection(session)
        return True
    if command == "/repos":
        _print_repos(session.registry)
        return True
    if command == "/diff":
        if not argument:
            print("usage: /diff <repo>")
            return True
        _print_diff(session, argument.strip())
        return True
    if command == "/read":
        _print_read(session, argument)
        return True
    if command == "/cortex":
        _print_cortex(session)
        _print_cortex_v2(session)
        _print_voice_realizer(session)
        return True
    if command == "/quant":
        _print_quant(session)
        return True
    if command == "/voice":
        _handle_voice_command(session, argument)
        return True
    if command == "/watch":
        parts = argument.split(maxsplit=1)
        action = parts[0].lower() if parts else "list"
        rest = parts[1] if len(parts) > 1 else ""
        if action in {"", "list"}:
            _print_watching(session.registry)
            return True
        if action == "add":
            parsed = _parse_watch_add(argument)
            if parsed is None or session.registry is None:
                print("usage: /watch add <name> <path> [ro|rw]")
                return True
            name, path, read_only = parsed
            try:
                workspace = session.registry.add(name, path, read_only=read_only)
            except (ValueError, OSError) as error:
                print(f"watch: {error}")
                return True
            access = "read-only" if workspace.read_only else "writable"
            note = ""
            if not read_only and workspace.read_only:
                note = " (only the active --root may be writable)"
            print(f"watching: {workspace.name} {access} at {workspace.path}{note}")
            return True
        if action == "remove":
            name = rest.strip()
            if not name or session.registry is None:
                print("usage: /watch remove <name>")
                return True
            removed = session.registry.remove(name)
            print(f"removed: {name}" if removed else f"not watching: {name}")
            return True
        print("usage: /watch list | /watch add <name> <path> [ro|rw] | /watch remove <name>")
        return True
    if command == "/brief":
        _print_brief(session)
        return True
    if command == "/eyes":
        _handle_eyes_command(session, argument)
        return True
    if command == "/mode":
        try:
            tier = session.set_mode(argument)
            print(f"privacy mode: {tier}")
        except ValueError:
            print("usage: /mode native | masked | snippet | offline")
        return True
    if command == "/context":
        _print_context(desktop, session)
        return True
    if command == "/threads":
        _print_threads(session, argument)
        return True
    if command == "/why":
        if not argument:
            print("usage: /why <topic>")
        elif session.world_model is None:
            print("why: the ACT-R world model is disabled in this session")
        else:
            print(session.world_model.format_why(argument, context={"query": argument}))
        return True
    if command == "/causes":
        from xaip_bridge.causal_graph import CausalGraph, query_causes

        mind_dir = getattr(session.memory, "mind_dir", None) if session.memory is not None else None
        result = query_causes(
            argument,
            world_model=session.world_model,
            memory=session.memory,
            causal_graph=CausalGraph(mind_dir) if mind_dir is not None else None,
            last_test_run=getattr(session, "last_test_run", None),
            skills=getattr(session, "skills", None),
        )
        print(strip_raw_iso_for_voice(result.formatted))
        return True
    if command == "/recall":
        if not argument:
            print("usage: /recall <query>")
        elif session.p1 is None:
            print("recall: associative memory is disabled in this session")
        else:
            try:
                session.p1.refresh()
                print(
                    strip_raw_iso_for_voice(
                        session.p1.format_recall(argument, limit=5, now=time.time())
                    )
                )
            except Exception as error:  # noqa: BLE001 - surface, never crash the CLI
                print(f"recall: unavailable ({error})")
        return True
    if command == "/habits":
        if habits is None:
            print("habits: disabled")
        else:
            _print_habits(habits)
        return True
    if command == "/status":
        _print_status(client, session, cortex)
        return True
    if command == "/goals":
        if memory is None:
            print("goals: native memory is disabled in this mode")
        else:
            _print_goals(memory)
        return True
    if command == "/remember":
        if memory is None or not argument:
            print("usage: /remember <text>")
        else:
            note = memory.add_note(argument)
            print(f"noted: {note.text}")
        return True
    if command == "/timeline":
        if memory is None:
            print("timeline: native memory is disabled in this mode")
        else:
            _print_timeline(memory)
        return True
    if command == "/teach":
        if memory is None or "=" not in argument:
            print("usage: /teach <phrase> = <meaning>")
            return True
        phrase, meaning = (part.strip() for part in argument.split("=", 1))
        if not phrase or not meaning:
            print("usage: /teach <phrase> = <meaning>")
            return True
        kind = "phrase" if WORKSPACE_COMMANDS.match(meaning) else "alias"
        alias = memory.add_alias(phrase, meaning, kind=kind)
        print(f"learned: '{alias.phrase}' -> {alias.meaning} ({alias.kind})")
        return True
    if command.startswith("/"):
        print("unknown command - try /help")
        return True
    return False


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    parser = argparse.ArgumentParser(description="ProjectX v32.1.1 daily driver")
    parser.add_argument("--root", required=True, help="authorized workspace root")
    parser.add_argument("--url", default="http://127.0.0.1:8765", help="Ring 0 Command Deck")
    parser.add_argument("--voice", action="store_true", help="enable microphone and speech")
    parser.add_argument("--trace-voice", action="store_true", help="show grounded spoken text and step outcomes")
    parser.add_argument("--speak", action="store_true", help="speak replies with Piper")
    parser.add_argument(
        "--voice-idle-seconds",
        type=float,
        default=None,
        help="idle timeout in seconds before unloading voice models",
    )
    parser.add_argument(
        "--mode",
        default=DEFAULT_MODE,
        choices=["native", "masked", "snippet", "offline"],
        help="privacy tier for the local mind",
    )
    parser.add_argument("--habits", default=None, help="habit ledger path")
    parser.add_argument("--mind-dir", default=None, help="native memory directory")
    parser.add_argument(
        "--watch",
        action="append",
        default=None,
        metavar="NAME=PATH[:ro|:rw|:dev]",
        help="watch a repo; :dev grants the fixed test suite and staging, :ro is default",
    )
    parser.add_argument("--once", help="run a single utterance and exit")
    args = parser.parse_args(argv)

    root = Path(args.root)
    if not root.is_dir():
        print(f"Workspace root does not exist: {root}")
        return 2

    if args.habits and overlaps_kernel(args.habits):
        print("Habit storage must be outside ProjectX.")
        return 2
    if args.mind_dir and overlaps_kernel(args.mind_dir):
        print("Mind storage must be outside ProjectX.")
        return 2
    client = XAIPClient(args.url)
    try:
        client.bootstrap()
    except XAIPError as error:
        print(f"Ring 0 is not reachable at {args.url}: {error}")
        client.close()
        return 3

    voice_manager = VoiceLifecycleManager(
        VoiceIO(),
        idle_timeout_s=args.voice_idle_seconds,
        start_watcher=bool(args.voice or args.speak),
    )
    try:
        masker = SymbolicMasker(root, tier=MODE_TIERS[args.mode])
        desktop = DesktopContext(root)
        habits = HabitCompiler(args.habits)
        memory = NativeMemory(args.mind_dir)
        registry = WorkspaceRegistry(memory.mind_dir, active_root=root)
        for spec in args.watch or []:
            try:
                dev_hands = spec.casefold().endswith(":dev")
                name, path, read_only = parse_watch_spec(spec[:-4] + ":rw" if dev_hands else spec)
                workspace = registry.add(name, path, read_only=read_only, dev_hands=dev_hands)
            except (ValueError, OSError) as error:
                print(f"watch: skipping {spec!r} ({error})")
                continue
            if not read_only and workspace.read_only:
                print(
                    f"watch: {workspace.name} is read-only; only the active --root "
                    "may be writable"
                )
        retriever = LocalRetriever(memory, root)
        retriever.refresh()
        wake = WakeSleep(memory, registry=registry, root=root, retriever=retriever)
        micro = MicroCortex(memory.mind_dir / "micro_cortex.npz")
        gate = BlastGate(root, registry=registry)
        world_model = WorldModel(memory.mind_dir)
        p1 = P1MemoryUnion(client=client, memory=memory, world_model=world_model)
        try:
            p1.refresh()
        except Exception:  # noqa: BLE001 - recall index is optional at boot
            pass
        stance = StanceEngine(
            world_model=world_model,
            memory=memory,
            registry=registry,
            memory_union=p1,
            blast_gate=gate,
        )
        # v31.0 living-cycle subsystems: all state in Ring 1 storage.
        wake_buffer = WakeBuffer(memory.mind_dir)
        sleep = SleepConsolidator(memory.mind_dir, world_model=world_model,
                                  buffer=wake_buffer, memory=memory, p1=p1)
        heartbeat = CognitiveHeartbeat(mind_dir=memory.mind_dir, world_model=world_model,
                                       registry=registry, wake_buffer=wake_buffer)
        skills = SkillCompiler(memory.mind_dir, gate=gate, root=root)

        cortex = None

        from xaip_bridge.cortex_v2_runtime import CortexV2
        from xaip_bridge.voice_realizer_runtime import VoiceRealizer

        voice_realizer = VoiceRealizer(memory.mind_dir / "voice_realizer", require_promoted=True)

        session = BridgeSession(
            client,
            root,
            voice=voice_manager,
            speak=args.speak,
            desktop=desktop,
            masker=masker,
            cortex=cortex,
            habits=habits,
            memory=memory,
            registry=registry,
            wake=wake,
            micro=micro,
            gate=gate,
            voice_realizer=voice_realizer if voice_realizer.active else None,
            world_model=world_model,
            p1=p1,
            stance=stance,
            wake_buffer=wake_buffer,
            sleep=sleep,
            heartbeat=heartbeat,
            skills=skills,
        )

        session.cortex_v2 = CortexV2(memory.mind_dir / "cortex_v2", require_promoted=True)
        session.voice_realizer = voice_realizer
        if voice_realizer.active:
            session._realizer = SFGRealizer(neural_realizer=voice_realizer)
        session.mind = NativeMind(
            memory, retriever, root, gate=session.gate, dispatch=session._dispatch,
            desktop=desktop, router=session.router, registry=registry, wake=wake, micro=micro,
        )

        if args.voice:
            readiness = voice_manager.ready()
            print(f"ears={readiness['whisper']} voice={readiness['piper']} mic={readiness['microphone']}")
            if args.trace_voice:
                status_detail = voice_manager.format_status(refresh_memory=True).split(":", 1)[1].strip()
                print(f"[voice lifecycle] {status_detail}")

        if args.once:
            result = session.handle(args.once)
            print(
                f"[Ring {result.ring} | {result.latency_ms:.0f} ms | "
                f"{result.rss_mib:.0f} MiB | {result.backend}] {result.reply}"
            )
            if args.trace_voice:
                print(f"[voice] {result.voice_text or result.reply}")
                if result.steps:
                    print("[steps] " + " / ".join(f"{step.ring} {step.op} {step.status}"
                                                   for step in result.steps))
                    print(f"[turn telemetry] synthesized={result.voice_rendered} RSS={rss_mib():.1f} MiB")
            return 0

        stats = memory.stats()
        if args.mode == "native":
            cortex_state = "active" if micro.active else "inactive"
            print(
                f"ProjectX v32.1.1 - self-built native mind + micro-cortex. "
                f"mode={NATIVE_SELF_BUILT} | goals={stats['active_goals']} | "
                f"notes={stats['notes']} | repos={len(registry.workspaces())} | "
                f"reflections={len(wake.reflection_items())} | cortex={cortex_state} | "
                "zero external APIs. /help for commands."
            )
        else:
            backend = cortex.backend_name if cortex is not None else "off"
            print(
                f"ProjectX v32.1.1 - mode={args.mode} cortex={backend}. /help for commands."
            )
        brief = wake.brief(registry=registry)
        if brief:
            print(brief)
        while True:
            try:
                line = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if _handle_command(line, session, client, cortex, habits, desktop):
                continue
            if not line and args.voice:
                heard = voice_manager.transcribe(seconds=5.0)
                if heard.get("status") == "degraded_low_mem":
                    print(heard.get("message") or LOW_MEM_MESSAGE)
                    continue
                line = (heard.get("text") or "").strip()
                if not line:
                    print("(I didn't hear anything)")
                    continue
                print(f"You said: {line}")
            if not line:
                continue
            result = session.handle(line)
            print(
                f"[Ring {result.ring} | {result.latency_ms:.0f} ms | "
                f"{result.rss_mib:.0f} MiB | {result.backend}] {result.reply}"
            )
            if args.trace_voice:
                print(f"[voice] {result.voice_text or result.reply}")
                if result.steps:
                    print("[steps] " + " / ".join(f"{step.ring} {step.op} {step.status}"
                                                   for step in result.steps))
                    print(f"[turn telemetry] synthesized={result.voice_rendered} RSS={rss_mib():.1f} MiB")
            if session.heartbeat is not None:
                cue = session.heartbeat.tick()
                for signal in cue.get("delivered") or []:
                    print(f"[heartbeat] {signal.text}")
        return 0
    finally:
        voice_manager.close()
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
