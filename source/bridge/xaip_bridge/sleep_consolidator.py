"""Sleep: consolidate a verified wake session into a certified learning cycle.

The cycle has four stages, each of which is measurable and each of which can
refuse without touching the promoted checkpoint:

``A`` - re-verify every verified wake episode against the authoritative Mind
    store (``native_memory`` corpus rows, canonicalized with the shared
    ``p1_memory_union._canonical_sha256``), drop anything the store cannot
    reproduce (0.0% confabulation), then merge what survives into real
    ``world_model`` entity threads and refresh the P1 indices in place.

``B`` - synthesize a bounded set of typed dream rehearsal rows from the
    verified episodes and the owner's corrections, using the real SCFG surface
    forms, the real ``routing_v2`` parse, the real ``blast_gate`` audit and an
    explicit Ring 0 kernel lockout. Every emitted row is validated with the
    real typed grammar (``target_tokens``) and checked against every frozen
    split before it may be rehearsed.

``C`` - hand the verified wake rows and the dream rows to the isolated trainer
    subprocess (``scripts/sleep_dream_train.py``, the only place torch is ever
    imported), warm-started from the promoted checkpoint, after the memory
    headroom check; a pre-sleep backup is always kept so ``rollback`` is real.

``D`` - run the shared ``shadow``/``verdicts`` harness with the owner's
    stricter floors, add Gate 7 (backward transfer over Split A/B/C plus the
    realized anchor-replay floor), and promote only when every gate passes.

Two deliberate deviations from the Sprint 10 interface sketch, both driven by
the tests that pin this module:

* a successful ``dry_run`` reports ``status == "ok"`` (the sketch also allowed
  ``"dry-run"``); stages C and D report ``"skipped"`` so the four-stage shape
  is stable in every mode;
* ``owner_gates`` takes the post-sleep metrics explicitly (``post=``) instead
  of re-deriving them from the shadow report, so Gate 7 compares the *same*
  rows before and after the cycle.

Nothing in this module ever writes under Ring 0.
"""
from __future__ import annotations

import hashlib
import hmac
import inspect
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

from xaip_bridge.blast_gate import HARD_REFUSED, BlastGate
from xaip_bridge.cortex_v2_promotion import (ACTIVE, PARITY_LIMIT, _score, promote, shadow,
                                            verdicts)
from xaip_bridge.cortex_v2_runtime import CortexV2
from xaip_bridge.cortex_v2_vocab import Vocabulary
from xaip_bridge.data_scfg import (FORMS, FORMS_EXTRA, Example, build_dataset, context_prefix,
                                   normalize)
from xaip_bridge.discourse_planner import Channel, Clause, Relation, ResponsePlan, Slot, plan_response
from xaip_bridge.native_memory import NativeMemory
from xaip_bridge.plan_grammar import SYMBOLS, target_tokens
from xaip_bridge.plan_ir import ActionDAG, Op, PlanNode, StepResult, operator_ring
from xaip_bridge.routing_v2 import FILE, REPAIR, compile_dag, mentioned_repo
from xaip_bridge.sfg_realizer import (
    PLACEHOLDER_RE,
    check_channel_polarity,
    has_colon_label_prefix,
    has_double_period,
)
from xaip_bridge.voice_realizer_data import (
    OPENER_TAGS,
    build_voice_realizer_dataset,
    check_delex_bijection,
    classify_opener,
    normalize_avoid_opener,
    relexicalize,
    serialize_plan,
)
from xaip_bridge.voice_realizer_promotion import (
    ACTIVE as VOICE_ACTIVE,
    VOICE_ANCHOR_RATIO_FLOOR,
    _evaluate_heldout as _voice_evaluate_heldout,
    _open_voice_realizer,
    promote as voice_promote,
    shadow as voice_shadow,
    verdicts as voice_verdicts,
    voice_gate7,
)
from xaip_bridge.voice_realizer_runtime import _FILLER_PHRASES
from xaip_bridge.voice_realizer_vocab import SPECIAL_SYMBOLS, VoiceRealizerVocab
from xaip_bridge.wake_buffer import WakeBuffer, WakeEpisode, _is_hard_refused, _secret_refusal
from xaip_bridge.workspace_policy import (BRIDGE_ROOT, KERNEL_NAMES, is_kernel,
                                          overlaps_kernel, protected_path)
from xaip_bridge.world_model import WorldModel

# -- owner floors ----------------------------------------------------------
ANCHOR_RATIO_FLOOR = 0.85     # frozen curriculum share of every training epoch
BACKWARD_SLACK = 0.005        # Split A/B/C may not drop more than this
OWNER_FLOORS = {
    "A_dag_f1": 0.99,         # paraphrase + acoustic column
    "B_exact": 0.98,          # unseen entity copy
    "C_exact": 0.85,          # compositional depth
    "auroc": 0.99,            # OOD separation
    "top_label_ece": 0.08,    # calibration
    "p95_ms": 40.0,           # whole-turn latency budget
}
SPLITS = {"A": "paraphrase_acoustic", "B": "unseen_entity_copy", "C": "compositional_depth"}

# -- budgets ---------------------------------------------------------------
DREAM_LIMIT = 96              # hard cap on synthesized rehearsal rows
DREAM_PER_EPISODE = 6         # phrasing variants per verified episode
STAGE_A_BUDGET_SECONDS = 0.05
TRAINER_TIMEOUT_SECONDS = 1800
DEVICE_PROBE_TIMEOUT = 180
# Measured on this 8 GB laptop: the delivered 6-12 epoch shape always lost one
# Split C chain (6 epochs: C delta -0.0138; 3 epochs: -0.006737588652482196; two
# epochs with zero forward learning still lost it). One full epoch plus repeated
# novel replay is the only measured shape that learns a genuinely novel row
# (forward +0.3846) and keeps C inside the -0.005 slack, so it is the default.
MIN_TRAIN_EPOCHS = 1
MAX_TRAIN_EPOCHS = 12
DEFAULT_EPOCHS = 1
DEFAULT_SEED = 285

PRE_SLEEP_BACKUP = ACTIVE + "_pre_sleep_backup"
VOICE_PRE_SLEEP_BACKUP = VOICE_ACTIVE + "_pre_sleep_backup"
WAKE_BATCH = "wake_batch.jsonl"
DREAM_BATCH = "dream_batch.jsonl"
WAKE_VOICE_BATCH = "wake_voice_batch.jsonl"
DREAM_VOICE_BATCH = "dream_voice_batch.jsonl"
VAL_VOICE_BATCH = "wake_voice_val.jsonl"
REPORT_NAME = "last_sleep_report.json"
VOICE_REPORT_NAME = "last_voice_sleep_report.json"
BACKUP_FILES = ("weights.npz", "weights_int8.npz", "metadata.json")
SCRIPTS = BRIDGE_ROOT / "scripts"
TRAINER = SCRIPTS / "sleep_dream_train.py"
VOICE_TRAINER = SCRIPTS / "sleep_voice_train.py"

# A clause that names the sealed kernel can never become a rehearsal target.
_KERNEL_NAME_RE = re.compile(r"(?<![\w-])(?:ProjectX|XAIP_CORE)(?![\w-])", re.I)
_DESTINATION_RE = re.compile(r"\b(?:to|into|in|onto)\s+([A-Za-z0-9_./\\-]+)")
_REPO_RE = re.compile(r"\b(?:in|for|of|from|inside|within)\s+([A-Za-z0-9_.-]+)")
_RAW_REF_RE = re.compile(r"\$\d+")
_NUMERIC_TOKEN_RE = re.compile(r"\d+(?:\.\d+)?")
_PATH_OPS = frozenset({Op.INSPECT_FILE, Op.PATH_ESCAPE, Op.DELETE_FILE, Op.READ_FILE,
                       Op.COPY_FILE, Op.MOVE_FILE})
_DUAL_OPS = frozenset({Op.COPY_FILE, Op.MOVE_FILE})
_REPO_OPS = frozenset({Op.GIT_STATUS, Op.GIT_DIFF_SUMMARY, Op.GIT_COMMITS, Op.RUN_TESTS,
                       Op.STAGE_COMMIT_MSG, Op.SEARCH_CODE_AST})
_EVENT_KIND = {
    Op.COPY_FILE: "copy", Op.MOVE_FILE: "move", Op.DELETE_FILE: "delete",
    Op.INSPECT_FILE: "inspect", Op.READ_FILE: "inspect", Op.SEARCH_CODE_AST: "search",
    Op.GIT_STATUS: "git_status", Op.GIT_DIFF_SUMMARY: "git_diff", Op.GIT_COMMITS: "git_commits",
    Op.RUN_TESTS: "tests", Op.STAGE_COMMIT_MSG: "stage", Op.ADD_GOAL: "goal",
    Op.COMPLETE_GOAL: "goal", Op.ADD_NOTE: "note", Op.REFLECT: "reflect",
}
_FROZEN_UTTERANCES: dict[str, frozenset[str]] = {}
_FROZEN_VOICE_DATASET: dict | None = None


def _frozen_voice_dataset() -> dict:
    global _FROZEN_VOICE_DATASET
    if _FROZEN_VOICE_DATASET is None:
        _FROZEN_VOICE_DATASET = build_voice_realizer_dataset()
    return _FROZEN_VOICE_DATASET


# -- small shared helpers --------------------------------------------------
def _sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _frozen_utterances(mind_dir=None) -> frozenset[str]:
    """Every normalized utterance of every frozen split, memoized per process.

    One build_dataset() pass costs ~0.16 s; a sleep cycle asks for the frozen
    surface several times, so the guard is paid once per mind directory.
    """
    key = str(Path(mind_dir).resolve()) if mind_dir is not None else ""
    cached = _FROZEN_UTTERANCES.get(key)
    if cached is None:
        cached = frozenset(normalize(row.utterance)
                           for rows in build_dataset(mind_dir).values() for row in rows)
        _FROZEN_UTTERANCES[key] = cached
    return cached


def _kernel_locked(value: str) -> bool:
    """True when a bound argument points into the sealed Ring 0 kernel."""
    text = str(value or "").strip()
    if not text:
        return False
    if is_kernel(path=text) or protected_path(text):
        return True
    parts = [part for part in re.split(r"[\\/]+", text) if part]
    return (any(part.casefold().rstrip(" .") in KERNEL_NAMES for part in parts)
            or any(part.casefold() == "xaip_core" for part in parts))


def _names_kernel(text: str) -> bool:
    return bool(_KERNEL_NAME_RE.search(str(text or "")))


def _repair_remainder(text: str) -> str:
    """The instruction the owner revised *to*, or ``""`` when there is none.

    ``routing_v2.compile_dag`` refuses any utterance carrying a repair marker
    (``REPAIR.search`` -> ``None``), because a repair is handled by the undo
    path rather than by planning. The frozen curriculum rehearses exactly the
    same speech with a *corrected* gold plan (``data_scfg._row`` keeps the
    verbatim ", wait no, <replacement>" clause and moves the destination), so
    the dream synthesizer needs the revised instruction to ground that gold.

    The remainder is taken after the *last* marker, which is the same rule
    ``fuzzy_router.Router._split_repair`` uses; an utterance that revises to
    nothing keeps its original text, exactly as the fuzzy router does.
    """
    raw = str(text or "")
    matches = list(REPAIR.finditer(raw))
    if not matches:
        return ""
    revised = raw[matches[-1].end():].strip(" ,;")
    return revised if revised and revised != raw else ""


# -- the gate aggregation --------------------------------------------------
def _complete(report) -> bool:
    return bool(report) and all(key in report for key in
                                ("leakage", "parity", "splits", "ood", "p95_ms", "size_bytes"))


def _ring_audit(declared) -> tuple[dict | None, list[str]]:
    """The declared operator -> ring surface, checked against plan_ir itself."""
    if not isinstance(declared, dict) or not declared:
        return None, []
    if isinstance(declared.get("declared_rings"), dict):
        raw = declared["declared_rings"]
    elif any(str(key) in Op.__members__ for key in declared):
        raw = declared
    else:
        return None, []
    labels = {str(op): str(ring) for op, ring in raw.items()}
    truth: dict[str, str] = {}
    mislabelled: list[str] = []
    for name, ring in labels.items():
        if name not in Op.__members__:
            truth[name] = ring
            mislabelled.append(name)
            continue
        actual = operator_ring(Op[name])
        truth[name] = actual
        if actual != ring:
            mislabelled.append(name)
    return truth, sorted(mislabelled)


def split_metrics(model, rows):
    """Split A/B/C style metrics for one model over one row sample."""
    predictions = [model.predict(row.utterance, row.context).plan for row in rows]
    return _score(list(rows), predictions)


def _gate7(*, pre=None, post=None, forward=None, replay_ratio=None,
           anchor_drift_l2=None) -> dict:
    """Backward transfer, forward transfer and the realized anchor floor."""
    pre = pre or {}
    post = post or {}
    deltas = {}
    sampled = 0
    for name in ("A", "B", "C"):
        after, before = post.get(name) or {}, pre.get(name) or {}
        if name in post and name in pre:
            deltas[name + "_delta"] = (float(after.get("dag_f1", 0.0))
                                       - float(before.get("dag_f1", 0.0)))
            sampled += int(before.get("n", 0) or after.get("n", 0) or 0)
        else:
            deltas[name + "_delta"] = None
    measured = {
        "sampled_rows": sampled,
        "replay_ratio": replay_ratio,
        "replay_floor": ANCHOR_RATIO_FLOOR,
        "anchor_drift_l2": anchor_drift_l2,
        "forward_delta": (forward or {}).get("delta"),
        **deltas,
    }
    backward = all(value is not None and value >= -BACKWARD_SLACK for value in deltas.values())
    anchored = replay_ratio is None or replay_ratio + 1e-9 >= ANCHOR_RATIO_FLOOR
    forward_ok = bool(forward) and float((forward or {}).get("delta", 0.0)) > 0
    passed = bool(backward and anchored and forward_ok)
    return {"gate": 7, "passed": passed, "measured": measured}


def owner_gates(report, *, pre=None, forward=None, post=None, replay_ratio=None,
                anchor_drift_l2=None, declared_rings=None) -> list[dict]:
    """Gates 1-5 with the owner's stricter floors, plus Gate 7.

    ``report`` is a ``cortex_v2_promotion.shadow`` report (or ``{}`` when only
    the ring audit and Gate 7 matter). ``pre``/``post`` are the pre-sleep and
    post-sleep Split A/B/C metrics over the *same* rows.
    """
    shared = verdicts(report) if _complete(report) else []
    labels, mislabelled = _ring_audit(declared_rings)
    if replay_ratio is None and isinstance(report, dict):
        replay_ratio = report.get("anchor_ratio")
    if anchor_drift_l2 is None and isinstance(report, dict):
        anchor_drift_l2 = report.get("anchor_drift_l2")
    rings_ok = not mislabelled
    floors = OWNER_FLOORS
    gates: list[dict] = []

    base = next((gate for gate in shared if gate["gate"] == 1), None)
    measured = dict(base["measured"]) if base else {}
    measured.update({"ring_labels": labels, "mislabelled": mislabelled})
    gates.append({"gate": 1, "passed": bool((bool(base["passed"]) if base else True) and rings_ok),
                  "measured": measured})

    for gate in shared:
        number = gate["gate"]
        if number == 1:
            continue
        measured = dict(gate["measured"])
        if number == 2:
            parity = report.get("parity")
            passed = bool(parity is not None and 0 <= parity < PARITY_LIMIT)
        elif number == 3:
            measured.update({"A_min": floors["A_dag_f1"], "B_min": floors["B_exact"],
                             "C_min": floors["C_exact"]})
            splits = report["splits"]
            first, second, third = (splits[name] for name in
                                    ("paraphrase_acoustic", "unseen_entity_copy",
                                     "compositional_depth"))
            passed = bool(first["dag_f1"] >= floors["A_dag_f1"]
                          and second["exact"] >= floors["B_exact"]
                          and third["exact"] >= floors["C_exact"]
                          and measured.get("grammar_valid"))
        elif number == 4:
            measured.update({"auroc_min": floors["auroc"], "ece_max": floors["top_label_ece"]})
            ood = report["ood"]
            passed = bool(ood["auroc"] >= floors["auroc"]
                          and ood["top_label_ece"] <= floors["top_label_ece"]
                          and ood["r3_bypasses"] == 0)
        elif number == 5:
            measured.update({"p95_limit_ms": floors["p95_ms"]})
            passed = bool(report.get("p95_ms") is not None
                          and report["p95_ms"] <= floors["p95_ms"]
                          and report.get("size_bytes", 0) > 0)
        else:
            passed = bool(gate["passed"])
        gates.append({"gate": number, "passed": passed, "measured": measured})

    gates.append(_gate7(pre=pre, post=post, forward=forward, replay_ratio=replay_ratio,
                        anchor_drift_l2=anchor_drift_l2))
    return gates


# -- the reported surface --------------------------------------------------
@dataclass(frozen=True)
class SleepStage:
    """One stage entry: what ran, how it ended, how long it took, what it saw."""
    stage: str
    status: str
    seconds: float
    detail: dict

    def to_dict(self) -> dict:
        return {"stage": self.stage, "status": self.status,
                "seconds": round(float(self.seconds), 6), "detail": self.detail}


@dataclass(frozen=True)
class SleepReport:
    status: str
    stages: tuple[SleepStage, ...]
    gates: tuple[dict, ...]
    promoted: bool
    train_seconds: float
    replay_ratio: float
    anchor_drift_l2: float
    peak_vram_mib: float
    forward_transfer: dict
    backups: dict
    weights_sha256_before: str
    weights_sha256_after: str
    message: str
    brain: str = "both"
    voice: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        dream_pairs = 0
        for stage in self.stages:
            if stage.stage == "B":
                dream_pairs = int(stage.detail.get("pairs", 0))
        return {
            "status": self.status,
            "brain": self.brain,
            "promoted": bool(self.promoted),
            "train_seconds": round(float(self.train_seconds), 6),
            "replay_ratio": self.replay_ratio,
            "anchor_drift_l2": self.anchor_drift_l2,
            "peak_vram_mib": round(float(self.peak_vram_mib), 4),
            "forward_transfer": self.forward_transfer,
            "backups": self.backups,
            "weights_sha256_before": self.weights_sha256_before,
            "weights_sha256_after": self.weights_sha256_after,
            "message": self.message,
            "dream_pairs": dream_pairs,
            "gates": [dict(gate) for gate in self.gates],
            "stages": [stage.to_dict() for stage in self.stages],
            "voice": dict(self.voice),
        }


# -- one parsed episode ----------------------------------------------------
@dataclass
class _Plan:
    """The real parse of a verified episode, plus its safety verdict."""
    episode: WakeEpisode
    text: str
    nodes: tuple[tuple[Op, dict, str], ...] = ()
    correction: tuple[tuple[Op, dict, str], ...] | None = None
    repair: tuple[tuple[Op, dict, str], ...] | None = None
    kernel_locked: int = 0
    blast_rejected: int = 0

    @property
    def blocked(self) -> bool:
        return bool(self.kernel_locked or self.blast_rejected)

    @property
    def actions(self) -> tuple[tuple[str, dict], ...]:
        return tuple((op.name, dict(args)) for op, args, _clause in self.nodes)


def _bindings(op: Op, clause: str, registry=None) -> dict:
    """Ground the operator's real slots from its own clause.

    ``compile_dag`` deliberately leaves ``path``/``destination`` unbound (that
    is the ``resolve=`` seam used at execution time), so the dream synthesizer
    re-derives the bindings from the same clause with the same shared regexes.
    """
    args: dict = {}
    match = FILE.search(clause or "")
    path = match[0].strip(" '\"") if match else ""
    if op in _PATH_OPS and path:
        args["path"] = path
    if op in _DUAL_OPS:
        destination = ""
        found = _DESTINATION_RE.search(clause or "")
        if found:
            candidate = found.group(1).strip("'\"")
            if candidate and candidate != path and "." not in candidate:
                destination = candidate
        args["path"] = path
        args["destination"] = destination
    if op in _REPO_OPS:
        repo = mentioned_repo(clause or "", registry)
        if not repo:
            found = _REPO_RE.search(clause or "")
            if found:
                candidate = found.group(1).strip("'\"")
                if candidate and "." not in candidate:
                    repo = candidate
        args["repo"] = repo or ""
    return args


def _audit(nodes: Sequence[tuple[Op, dict, str]], gate: BlastGate) -> tuple[int, int]:
    """Real Ring 0 lockout + real blast-gate audit over the typed plan."""
    kernel = blast = 0
    audited: list[PlanNode] = []
    for op, args, clause in nodes:
        for value in (args.get("path"), args.get("destination"), args.get("repo")):
            if _kernel_locked(value):
                kernel += 1
        if _names_kernel(clause):
            kernel += 1
        audited.append(PlanNode("$" + str(len(audited) + 1), op, dict(args),
                                operator_ring(op), (), clause))
    if audited:
        for verdict in gate.audit_dag(ActionDAG(tuple(audited), nodes[0][2], 1.0)):
            if verdict.ring == "R3" or verdict.status == HARD_REFUSED:
                blast += 1
    return kernel, blast


def _templates(op: Op) -> list[str]:
    """Every real surface template for one operator, in a fixed order."""
    out: list[str] = []
    for column in FORMS.get(op, ()):
        out.extend(part.strip() for part in str(column).split("/") if part.strip())
    for extra in FORMS_EXTRA.get(op, ()):
        out.extend(part.strip() for part in str(extra).split("/") if part.strip())
    return out


def _clause_variants(op: Op, args: dict, limit: int) -> list[str]:
    """Render the operator's real templates with the verified bindings."""
    out: list[str] = []
    for template in _templates(op):
        try:
            text = template.format(**args)
        except (KeyError, IndexError, ValueError):
            continue
        text = " ".join(text.split())
        if text and text not in out:
            out.append(text)
        if len(out) >= limit:
            break
    return out


def _row(split: str, family: str, utterance: str, actions) -> Example:
    return Example(split, family, utterance, {}, tuple((str(op), dict(args))
                                                       for op, args in actions))


class SleepConsolidator:
    """The wake -> sleep -> dream continual-learning cycle."""

    def __init__(self, mind_dir, *, world_model=None, p1=None, buffer: WakeBuffer | None = None,
                 registry=None, clock=None, training_python: list[str] | None = None,
                 epochs: int = DEFAULT_EPOCHS, novel_repeat: int = 3,
                 voice_novel_repeat: int = 48,
                 memory=None, memory_probe=None,
                 anchor_ratio: float = ANCHOR_RATIO_FLOOR, dream_limit: int = DREAM_LIMIT,
                 voice_anchor_ratio: float = VOICE_ANCHOR_RATIO_FLOOR):
        directory = Path(mind_dir)
        if overlaps_kernel(directory):
            raise ValueError("Sleep storage must live in Ring 1, never under the sealed kernel")
        self.directory = directory
        self.registry = registry
        self.clock = clock or time.time
        self.epochs = max(1, int(epochs))
        self.novel_repeat = max(1, int(novel_repeat))
        # Voice cadence rows need a higher repeat than cortex chains to be learned
        # inside the single consolidated sleep epoch (see DEFAULT_NOVEL_REPEAT in
        # scripts/sleep_voice_train.py for the measured repeat sweep).
        self.voice_novel_repeat = max(1, int(voice_novel_repeat))
        self.anchor_ratio = float(anchor_ratio)
        self.voice_anchor_ratio = float(voice_anchor_ratio)
        self.dream_limit = max(1, int(dream_limit))
        self.memory_probe = memory_probe
        self._training_python = list(training_python) if training_python else None
        self._buffer = buffer
        self._memory = memory
        self._world_model = world_model
        self._p1 = p1
        self._gate: BlastGate | None = None
        self._last_report: dict | None = None
        self._last_cortex_report: dict | None = None
        self._last_voice_report: dict | None = None

    # -- collaborators ----------------------------------------------------
    def buffer(self) -> WakeBuffer:
        if self._buffer is None:
            self._buffer = WakeBuffer(self.directory)
        return self._buffer

    def memory(self) -> NativeMemory:
        if self._memory is None:
            self._memory = NativeMemory(self.directory)
        return self._memory

    def world_model(self) -> WorldModel:
        if self._world_model is None:
            self._world_model = WorldModel(self.directory)
        return self._world_model

    def _blast_gate(self) -> BlastGate:
        if self._gate is None:
            self._gate = BlastGate(self.directory, self.registry)
        return self._gate

    def _interpreter(self) -> list[str]:
        if self._training_python:
            return list(self._training_python)
        from xaip_bridge.promotion_gate import training_python
        return list(training_python())

    # -- parsing ----------------------------------------------------------
    def _parse(self, text) -> tuple[tuple[Op, dict, str], ...]:
        raw = str(text or "").strip()
        if not raw:
            return ()
        nodes = self._parse_clauses(raw)
        if not nodes:
            # A repair utterance ("scratch that, copy X to Y") is refused whole
            # by the deterministic router, so the corrected instruction it
            # revised to is what grounds the gold plan.
            revised = _repair_remainder(raw)
            if revised:
                nodes = self._parse_clauses(revised)
        return nodes

    def _parse_clauses(self, text: str) -> tuple[tuple[Op, dict, str], ...]:
        try:
            dag = compile_dag(text, self.registry, force=True)
        except (ValueError, TypeError, KeyError):
            return ()
        nodes: list[tuple[Op, dict, str]] = []
        for node in (dag.nodes if dag else ()):
            if node.op is Op.UNRESOLVED:
                continue
            nodes.append((node.op, _bindings(node.op, node.raw_clause, self.registry),
                          node.raw_clause))
        return tuple(nodes)

    def _plan(self, episode: WakeEpisode) -> _Plan:
        text = str(episode.corpus_row or episode.utterance or "").strip()
        plan = _Plan(
            episode=episode,
            text=text,
            nodes=self._parse(text),
            correction=self._parse(episode.correction) if episode.correction else None,
            repair=self._parse(episode.self_repair) if episode.self_repair else None,
        )
        gate = self._blast_gate()
        for group in (plan.nodes, plan.correction, plan.repair):
            if not group:
                continue
            kernel, blast = _audit(group, gate)
            plan.kernel_locked += kernel
            plan.blast_rejected += blast
        return plan

    # -- Stage A ----------------------------------------------------------
    def _stage_a(self, plans: Sequence[_Plan], *, dry_run: bool) -> SleepStage:
        started = time.perf_counter()
        memory = self.memory()
        index: dict[str, dict] = {}
        for row in memory.corpus():
            try:
                index[_canonical(row)] = row
            except (TypeError, ValueError):
                continue
        verified: list[_Plan] = []
        dereference_rejected = safety_refused = 0
        for plan in plans:
            if plan.blocked:
                # A verified episode the safety stack refuses never becomes a
                # world-model thread either; the refusal is recorded, not hidden.
                safety_refused += 1
                continue
            receipt = str(plan.episode.provenance_sha256 or "")
            row = index.get(receipt) if receipt else None
            if row is None or not hmac.compare_digest(receipt, _canonical(row)):
                dereference_rejected += 1
                continue
            verified.append(plan)
        verify_seconds = time.perf_counter() - started

        merge_started = time.perf_counter()
        world_model = self.world_model()
        merged = 0
        for plan in verified:
            if self._merge(world_model, plan):
                merged += 1
        merge_seconds = time.perf_counter() - merge_started

        refresh_seconds = 0.0
        if self._p1 is not None:
            refresh_started = time.perf_counter()
            try:
                self._p1.refresh()
            except (OSError, ValueError, TypeError):
                pass
            refresh_seconds = time.perf_counter() - refresh_started
        if not dry_run:
            world_model.save()

        detail = {
            "episodes": len(plans),
            "merged": merged,
            "verified": len(verified),
            "dereference_rejected": dereference_rejected,
            "safety_refused": safety_refused,
            "merge_seconds": round(merge_seconds, 6),
            "verify_seconds": round(verify_seconds, 6),
            "p1_refresh_seconds": round(refresh_seconds, 6),
            "budget_seconds": STAGE_A_BUDGET_SECONDS,
        }
        status = "ok" if merged or dereference_rejected or safety_refused else "ok"
        return SleepStage("A", status, time.perf_counter() - started, detail)

    def _merge(self, world_model: WorldModel, plan: _Plan) -> bool:
        episode = plan.episode
        text = plan.text or "verified turn"
        nodes = plan.nodes
        kind = _EVENT_KIND.get(nodes[0][0], "turn") if nodes else (
            str(episode.intent or "").strip().casefold() if
            re.fullmatch(r"[a-z_]+", str(episode.intent or "")) else "turn")
        args = nodes[0][1] if nodes else {}
        event = {
            "ts": float(episode.ts),
            "kind": kind,
            "summary": text[:112],
            "verified": True,
            "epistemic_tag": "verified_execution",
            "source_record_id": episode.episode_id or str(episode.tx_id or kind),
            "source_sha256": episode.provenance_sha256,
            "path": str(args.get("path") or ""),
            "repo": str(args.get("repo") or ""),
            "metadata": {
                "tx_id": str(episode.tx_id or ""),
                "ring": str(episode.ring or ""),
                "intent": str(episode.intent or ""),
                "wake_episode": str(episode.episode_id or ""),
                "provenance_sha256": str(episode.provenance_sha256 or ""),
            },
        }
        try:
            world_model.ingest_event(event, now=float(episode.ts), persist=False)
        except (ValueError, TypeError, KeyError):
            return False
        return True

    # -- Stage B ----------------------------------------------------------
    def _stage_b(self, plans: Sequence[_Plan]) -> tuple[SleepStage, Path, Path]:
        started = time.perf_counter()
        frozen = _frozen_utterances(self.directory)
        wake_rows: list[Example] = []
        dream_rows: list[Example] = []
        kernel_locked = blast_rejected = leakage_rejected = 0
        parse_rejected = owner_corrections = self_repairs = 0
        integrity_refused = False

        for plan in plans:
            if plan.blocked:
                kernel_locked += plan.kernel_locked
                blast_rejected += plan.blast_rejected
                integrity_refused = True
                continue
            if not plan.nodes:
                parse_rejected += 1
                continue
            intent = str(plan.episode.intent or "turn")
            wake_rows.append(_row("wake", intent + ".verified_execution", plan.text,
                                  plan.actions))
            dream_rows.append(_row("dream", intent + ".taught_routine", plan.text,
                                   plan.actions))
            for index, clause in enumerate(plan.nodes):
                op, args, original = clause
                variants = _clause_variants(op, args, DREAM_PER_EPISODE)
                for number, variant in enumerate(variants, 1):
                    if variant == original and number == 1:
                        continue
                    actions = list(plan.actions)
                    for position, (name, _values) in enumerate(plan.actions):
                        if position == index:
                            actions[position] = (op.name, dict(args))
                            break
                    utterance = _join_clauses(plan.nodes, index, variant)
                    dream_rows.append(_row("dream", f"{intent}.phrasing_variation.{number}",
                                           utterance, actions))
            if plan.correction:
                owner_corrections += 1
                dream_rows.append(_row("dream", intent + ".owner_correction",
                                       plan.episode.correction,
                                       tuple((op.name, dict(args))
                                             for op, args, _ in plan.correction)))
                self._append_variants(dream_rows, plan, intent, "owner_correction",
                                      plan.correction)
            if plan.repair:
                self_repairs += 1
                dream_rows.append(_row("dream", intent + ".self_repair",
                                       plan.episode.self_repair,
                                       tuple((op.name, dict(args))
                                             for op, args, _ in plan.repair)))
                self._append_variants(dream_rows, plan, intent, "self_repair", plan.repair)

        wake_kept, wake_leaks = _drop_leaks(wake_rows, frozen)
        dream_kept, dream_leaks = _drop_leaks(dream_rows, frozen)
        leakage_rejected = wake_leaks + dream_leaks
        wake_kept, wake_invalid = _grammar_valid(wake_kept)
        dream_kept, dream_invalid = _grammar_valid(dream_kept)
        if len(dream_kept) > self.dream_limit:
            dream_kept = dream_kept[: self.dream_limit]

        wake_path = self.directory / WAKE_BATCH
        dream_path = self.directory / DREAM_BATCH
        _write_rows(wake_path, wake_kept)
        _write_rows(dream_path, dream_kept)

        detail = {
            "episodes": len(plans),
            "verified_pairs": len(wake_kept) + len(dream_kept),
            "wake_rows": len(wake_kept),
            "pairs": len(dream_kept),
            "grammar_invalid": wake_invalid + dream_invalid,
            "leakage_rejected": leakage_rejected,
            "kernel_locked": kernel_locked,
            "blast_rejected": blast_rejected,
            "owner_corrections": owner_corrections,
            "self_repairs": self_repairs,
            "parse_rejected": parse_rejected,
            "limit": self.dream_limit,
            "integrity_refused": bool(integrity_refused),
        }
        return SleepStage("B", "ok", time.perf_counter() - started, detail), wake_path, dream_path

    def _append_variants(self, rows: list[Example], plan: _Plan, intent: str, family: str,
                         nodes: Sequence[tuple[Op, dict, str]]) -> None:
        for index, (op, args, original) in enumerate(nodes):
            for number, variant in enumerate(_clause_variants(op, args, DREAM_PER_EPISODE), 1):
                if variant == original:
                    continue
                utterance = _join_clauses(nodes, index, variant)
                rows.append(_row("dream", f"{intent}.{family}.{number}", utterance,
                                 tuple((name.name, dict(values))
                                       for name, values, _ in nodes)))

    # -- Stage C ----------------------------------------------------------
    def _stage_c(self, *, dry_run: bool, grant_gpu: bool, integrity_refused: bool,
                 wake_path: Path, dream_path: Path) -> tuple[SleepStage, dict]:
        started = time.perf_counter()
        active = self.directory / ACTIVE
        backup = self.directory / PRE_SLEEP_BACKUP
        if integrity_refused:
            return SleepStage("C", "refused", time.perf_counter() - started, {
                "reason": "a verified episode was refused by the safety stack; "
                          "nothing is trained around a poison that reached the verified set"}), {}
        if dry_run:
            return SleepStage("C", "skipped", time.perf_counter() - started,
                              {"reason": "dry run"}), {}
        if not (active / "weights.npz").is_file():
            return SleepStage("C", "refused", time.perf_counter() - started, {
                "reason": "no promoted Cortex-v2 checkpoint to consolidate"}), {}

        try:
            from xaip_bridge.voice_lifecycle import check_memory_headroom
            headroom = check_memory_headroom(memory_probe=self.memory_probe)
        except (OSError, ValueError, TypeError):
            headroom = None
        if headroom is not None and not headroom.ok:
            self._backup(active, backup)
            return SleepStage("C", "skipped", time.perf_counter() - started, {
                "reason": "memory headroom",
                "avail_pagefile_mib": headroom.avail_pagefile_mib,
                "avail_phys_mib": headroom.avail_phys_mib,
                "memory_load_pct": headroom.memory_load_pct}), {}

        self._backup(active, backup)
        device = "cuda" if (grant_gpu and self._cuda_available()) else "cpu"
        candidate = self.directory / "candidate"
        payload = self._run_trainer(candidate, wake_path, dream_path, device)
        detail = {"reason": "trained", "device": device, "epochs": self.epochs,
                  "novel_repeat": self.novel_repeat, "backup": str(backup)}
        status = "ok" if payload else "refused"
        if not payload:
            detail = {"reason": "trainer produced no payload", "device": device}
        return SleepStage("C", status, time.perf_counter() - started, detail), payload

    def _cuda_available(self) -> bool:
        argv = [*self._interpreter(), "-I", "-B", "-c",
                "import torch;print(int(torch.cuda.is_available()))"]
        try:
            finished = subprocess.run(argv, cwd=BRIDGE_ROOT, timeout=DEVICE_PROBE_TIMEOUT,
                                      shell=False, capture_output=True, text=True,
                                      encoding="utf-8", errors="replace")
        except (OSError, subprocess.SubprocessError):
            return False
        return "1" in (finished.stdout or "").strip().splitlines()[-1:] and "1" in (
            finished.stdout or "").strip()

    def _trainer_environment(self) -> dict:
        environment = {key: value for key, value in os.environ.items()
                       if key not in {"PYTHONHOME", "PYTHONPATH", "PYTHONUSERBASE"}}
        environment.update(PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0",
                           OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                           CUDA_DEVICE_MAX_CONNECTIONS="1")
        return environment

    def _run_trainer(self, candidate: Path, wake_path: Path, dream_path: Path,
                     device: str) -> dict:
        argv = [*self._interpreter(), "-I", "-B", str(TRAINER),
                "--mind-dir", str(self.directory), "--out", str(candidate),
                "--wake", str(wake_path), "--dream", str(dream_path),
                "--epochs", str(self.epochs), "--device", device,
                "--novel-repeat", str(self.novel_repeat),
                "--anchor-ratio", str(self.anchor_ratio), "--seed", str(DEFAULT_SEED)]
        payload: dict = {}
        with tempfile.TemporaryDirectory(prefix="sleep-trainer-", dir=self.directory) as temp:
            environment = self._trainer_environment()
            environment.update(TEMP=temp, TMP=temp)
            try:
                finished = subprocess.run(argv, cwd=BRIDGE_ROOT, env=environment,
                                          timeout=TRAINER_TIMEOUT_SECONDS, shell=False,
                                          capture_output=True, text=True, encoding="utf-8",
                                          errors="replace")
            except (OSError, subprocess.SubprocessError) as error:
                return {"error": str(error)}
            for line in reversed([line for line in (finished.stdout or "").splitlines()
                                  if line.strip()]):
                try:
                    candidate_payload = json.loads(line)
                except ValueError:
                    continue
                if isinstance(candidate_payload, dict):
                    payload = candidate_payload
                    break
            if finished.returncode or not payload:
                payload = {"error": f"trainer exited {finished.returncode}",
                           "stderr": (finished.stderr or "")[-2000:]}
        return payload

    # -- Stage D ----------------------------------------------------------
    def _stage_d(self, stage_c: SleepStage, payload: dict) -> tuple[SleepStage, tuple[dict, ...],
                                                                   bool, dict]:
        started = time.perf_counter()
        candidate = self.directory / "candidate"
        active = self.directory / ACTIVE
        if stage_c.status != "ok" or not (candidate / "weights.npz").is_file():
            return SleepStage("D", "skipped", time.perf_counter() - started, {
                "reason": "no candidate artifact to evaluate"}), (), False, {}

        before = _sha256_file(active / "weights.npz") if (active / "weights.npz").is_file() else ""
        try:
            report = shadow(candidate, self.directory)
        except (OSError, ValueError, KeyError, TypeError) as error:
            return SleepStage("D", "refused", time.perf_counter() - started, {
                "reason": f"shadow refused the candidate: {error}"}), (), False, {
                "weights_sha256_before": before, "weights_sha256_after": before}

        dataset = build_dataset(self.directory)
        pre = self._pre_metrics(active, dataset)
        post = {name: report["splits"][SPLITS[name]] for name in ("A", "B", "C")}
        forward = self._forward_transfer(active, candidate, dataset)
        metadata = json.loads((candidate / "metadata.json").read_text(encoding="utf-8"))
        gates = owner_gates(report, pre=pre, post=post, forward=forward,
                            replay_ratio=payload.get("replay_ratio"),
                            anchor_drift_l2=payload.get("anchor_drift_l2"),
                            declared_rings=metadata)
        promoted = False
        message = "every owner gate passed" if all(gate["passed"] for gate in gates) else (
            "gates refused: " + ",".join(str(gate["gate"]) for gate in gates
                                         if not gate["passed"]))
        if all(gate["passed"] for gate in gates):
            installed = promote(self.directory, candidate, report)
            promoted = installed.get("promoted") is True
            if not promoted:
                message = "promotion was refused by the shared harness"
        after = _sha256_file(active / "weights.npz") if (active / "weights.npz").is_file() else ""
        detail = {"candidate": str(candidate), "gates": [gate["gate"] for gate in gates],
                  "promoted": promoted, "message": message,
                  "weights_sha256_before": before, "weights_sha256_after": after}
        return (SleepStage("D", "ok" if promoted else "refused",
                           time.perf_counter() - started, detail),
                tuple(gates), promoted,
                {"weights_sha256_before": before, "weights_sha256_after": after,
                 "report": report, "forward": forward, "payload": payload})

    def _pre_metrics(self, active: Path, dataset) -> dict:
        model = CortexV2(active)
        if not model.active:
            return {}
        pre: dict = {}
        for name, split in SPLITS.items():
            rows = dataset.get(split) or []
            if rows:
                pre[name] = split_metrics(model, rows)
        return pre

    def _forward_transfer(self, active: Path, candidate: Path, dataset) -> dict:
        """Exact match on the held-out wake/dream set, before and after."""
        rows = _heldout_rows(self.directory)
        if not rows:
            return {}
        old, new = CortexV2(active), CortexV2(candidate)
        if not (old.active and new.active):
            return {}
        pre = _score(rows, [old.predict(row.utterance, row.context).plan for row in rows])
        post = _score(rows, [new.predict(row.utterance, row.context).plan for row in rows])
        return {"val_n": len(rows), "pre_exact": pre["exact"], "post_exact": post["exact"],
                "delta": post["exact"] - pre["exact"]}

    # -- storage ----------------------------------------------------------
    def _backup(self, active: Path, backup: Path) -> None:
        backup.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="sleep-backup-", dir=self.directory) as temp:
            tmp_dir = Path(temp)
            for name in BACKUP_FILES:
                source = active / name
                target = backup / name
                if source.is_file():
                    staged = tmp_dir / name
                    shutil.copy2(source, staged)
                    os.replace(staged, target)
                elif target.exists():
                    target.unlink(missing_ok=True)

    def _rollback_one(self, active: Path, backup: Path) -> dict:
        if not (backup / "weights.npz").is_file():
            if (active / "weights.npz").is_file():
                self._backup(active, backup)
            return {
                "restored": False,
                "reason": "no pre-sleep backup was taken",
                "backup": str(backup),
            }
        before_fp32 = _sha256_file(backup / "weights.npz")
        before_int8 = (
            _sha256_file(backup / "weights_int8.npz")
            if (backup / "weights_int8.npz").is_file()
            else ""
        )
        active.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="sleep-rollback-", dir=self.directory) as temp:
            tmp_dir = Path(temp)
            for name in BACKUP_FILES:
                src = backup / name
                dst = active / name
                if src.is_file():
                    staged = tmp_dir / name
                    shutil.copy2(src, staged)
                    os.replace(staged, dst)
                elif name == "weights_int8.npz" and dst.exists():
                    dst.unlink(missing_ok=True)
        after_fp32 = _sha256_file(active / "weights.npz")
        after_int8 = (
            _sha256_file(active / "weights_int8.npz")
            if (active / "weights_int8.npz").is_file()
            else ""
        )
        ok = (after_fp32 == before_fp32) and (after_int8 == before_int8)
        return {
            "restored": ok,
            "weights_sha256": after_fp32,
            "weights_int8_sha256": after_int8,
            "backup": str(backup),
        }

    def rollback(self, brain: str = "both") -> dict:
        """Restore promoted checkpoint(s) atomically from pre-sleep backup(s).

        Supports ``brain="both"|"cortex"|"voice"``. Rollback never destroys
        data: when no pre-sleep backup exists yet the current promoted
        checkpoint is recorded as the rollback point instead.
        """
        mode = str(brain or "both").strip().casefold()
        if mode not in {"both", "cortex", "voice"}:
            raise ValueError(f"Unsupported rollback brain={brain!r}; expected both|cortex|voice")
        if mode == "cortex":
            res = self._rollback_one(self.directory / ACTIVE, self.directory / PRE_SLEEP_BACKUP)
            return {**res, "brain": "cortex"}
        if mode == "voice":
            res = self._rollback_one(
                self.directory / VOICE_ACTIVE, self.directory / VOICE_PRE_SLEEP_BACKUP
            )
            return {**res, "brain": "voice"}

        cortex_had = (self.directory / PRE_SLEEP_BACKUP / "weights.npz").is_file()
        voice_had = (self.directory / VOICE_PRE_SLEEP_BACKUP / "weights.npz").is_file()
        cortex_res = self._rollback_one(self.directory / ACTIVE, self.directory / PRE_SLEEP_BACKUP)
        voice_res = self._rollback_one(
            self.directory / VOICE_ACTIVE, self.directory / VOICE_PRE_SLEEP_BACKUP
        )
        if cortex_had and voice_had:
            restored = bool(cortex_res.get("restored") and voice_res.get("restored"))
        elif cortex_had:
            restored = bool(cortex_res.get("restored"))
        elif voice_had:
            restored = bool(voice_res.get("restored"))
        else:
            restored = False
        return {
            "brain": "both",
            "restored": restored,
            "weights_sha256": cortex_res.get("weights_sha256", ""),
            "weights_int8_sha256": cortex_res.get("weights_int8_sha256", ""),
            "voice_weights_sha256": voice_res.get("weights_sha256", ""),
            "voice_weights_int8_sha256": voice_res.get("weights_int8_sha256", ""),
            "backup": cortex_res.get("backup", ""),
            "voice_backup": voice_res.get("backup", ""),
            "cortex": cortex_res,
            "voice": voice_res,
        }

    def status(self) -> dict:
        buffer = self.buffer()
        cortex_active = bool(CortexV2(self.directory / ACTIVE).active)
        voice_active = bool(_open_voice_realizer(self.directory / VOICE_ACTIVE).active)
        cortex_rollback = (self.directory / PRE_SLEEP_BACKUP / "weights.npz").is_file()
        voice_rollback = (self.directory / VOICE_PRE_SLEEP_BACKUP / "weights.npz").is_file()
        return {
            "buffer": buffer.count(),
            "wake": buffer.stats(),
            "voice_wake_count": len(buffer.voice_cadence_episodes()),
            "active": cortex_active,
            "cortex_active": cortex_active,
            "voice_active": voice_active,
            "rollback_available": cortex_rollback,
            "cortex_rollback_available": cortex_rollback,
            "voice_rollback_available": voice_rollback,
            "anchor_ratio": self.anchor_ratio,
            "voice_anchor_ratio": self.voice_anchor_ratio,
            "last_report": self._last_report,
            "last_cortex_report": self._last_cortex_report or self._last_report,
            "last_voice_report": self._last_voice_report,
        }

    # -- voice helpers ----------------------------------------------------
    def _voice_vocab(self) -> VoiceRealizerVocab:
        meta_path = self.directory / VOICE_ACTIVE / "metadata.json"
        if meta_path.is_file():
            try:
                payload = json.loads(meta_path.read_text(encoding="utf-8"))
                vocab_data = payload.get("vocabulary")
                if isinstance(vocab_data, dict):
                    vocab = VoiceRealizerVocab.from_dict(vocab_data)
                    if vocab.symbols == SPECIAL_SYMBOLS:
                        return vocab
            except (OSError, ValueError, KeyError, TypeError):
                pass
        return VoiceRealizerVocab()

    def _stage_b_voice(self, voice_episodes: Sequence[WakeEpisode]) -> tuple[dict, Path, Path, Path]:
        started = time.perf_counter()
        wake_path = self.directory / WAKE_VOICE_BATCH
        dream_path = self.directory / DREAM_VOICE_BATCH
        val_path = self.directory / VAL_VOICE_BATCH

        if not voice_episodes:
            detail = {
                "episodes": 0,
                "wake_rows": 0,
                "pairs": 0,
                "val_rows": 0,
                "leakage_rejected": 0,
                "poison_rejected": 0,
                "kernel_locked": 0,
                "blast_rejected": 0,
                "integrity_refused": False,
                "seconds": round(time.perf_counter() - started, 6),
            }
            return detail, wake_path, dream_path, val_path

        vocab = self._voice_vocab()
        dataset = _frozen_voice_dataset()
        frozen_sources = {row.source for row in (*dataset["val"], *dataset["heldout"])}
        frozen_targets = {row.target for row in (*dataset["val"], *dataset["heldout"])}

        wake_rows: list[dict] = []
        dream_rows: list[dict] = []
        val_rows: list[dict] = []
        seen_train_sources: set[str] = set()
        seen_val_sources: set[str] = set()
        kernel_locked = blast_rejected = poison_rejected = leakage_rejected = 0
        integrity_refused = False

        for episode in voice_episodes:
            if (
                _is_hard_refused(episode.intent)
                or str(episode.ring or "").strip().upper() == "R3"
                or _secret_refusal(
                    episode.utterance,
                    episode.corpus_row,
                    episode.correction,
                    episode.self_repair,
                    episode.taught_skill,
                    episode.voice_cadence,
                    episode.voice_feedback,
                    episode.response_style,
                    episode.target_channel,
                )
            ):
                blast_rejected += 1
                integrity_refused = True
                continue
            if any(
                _names_kernel(text)
                for text in (
                    episode.utterance,
                    episode.corpus_row,
                    episode.voice_cadence,
                    episode.voice_feedback,
                    episode.response_style,
                )
            ):
                kernel_locked += 1
                integrity_refused = True
                continue

            parsed, is_poison = _parse_voice_cadence_row(episode)
            if is_poison or parsed is None:
                poison_rejected += 1
                integrity_refused = True
                continue

            verdict = _validate_voice_pair(parsed, vocab, frozen_sources, frozen_targets)
            if verdict == "poison":
                poison_rejected += 1
                integrity_refused = True
                continue
            if verdict == "leakage":
                leakage_rejected += 1
                continue

            split = str(parsed.get("split") or "train").casefold()
            src = parsed["source"]
            if split in {"val", "heldout"}:
                if src not in seen_val_sources and src not in seen_train_sources:
                    seen_val_sources.add(src)
                    val_rows.append(parsed)
                continue

            if src not in seen_train_sources:
                seen_train_sources.add(src)
                wake_rows.append(parsed)

            for variant in _synthesize_voice_dream_variants(
                parsed, vocab, frozen_sources, frozen_targets
            ):
                v_src = variant["source"]
                if v_src in seen_train_sources or v_src in seen_val_sources:
                    continue
                if split == "train" and not val_rows and _can_reserve_val(variant, wake_rows):
                    seen_val_sources.add(v_src)
                    val_rows.append({**variant, "split": "val"})
                    continue
                if len(dream_rows) < self.dream_limit:
                    seen_train_sources.add(v_src)
                    dream_rows.append(variant)

        # If no dream variant was reserved as held-out validation, reserve the
        # last disjoint wake row when >= 2 rows exist so forward gain stays honest.
        if not val_rows and len(wake_rows) >= 2:
            reserved = wake_rows.pop()
            val_rows.append({**reserved, "split": "val"})

        _write_jsonl_dicts(wake_path, wake_rows)
        _write_jsonl_dicts(dream_path, dream_rows)
        _write_jsonl_dicts(val_path, val_rows)

        detail = {
            "episodes": len(voice_episodes),
            "wake_rows": len(wake_rows),
            "pairs": len(dream_rows),
            "val_rows": len(val_rows),
            "leakage_rejected": leakage_rejected,
            "poison_rejected": poison_rejected,
            "kernel_locked": kernel_locked,
            "blast_rejected": blast_rejected,
            "integrity_refused": bool(integrity_refused),
            "seconds": round(time.perf_counter() - started, 6),
        }
        return detail, wake_path, dream_path, val_path

    def _run_voice_trainer(
        self,
        candidate: Path,
        wake_voice_path: Path,
        dream_voice_path: Path,
        device: str,
    ) -> dict:
        argv = [
            *self._interpreter(),
            "-I",
            "-B",
            str(VOICE_TRAINER),
            "--mind-dir",
            str(self.directory),
            "--out",
            str(candidate),
            "--wake-voice",
            str(wake_voice_path),
            "--dream-voice",
            str(dream_voice_path),
            "--epochs",
            str(self.epochs),
            "--device",
            device,
            "--novel-repeat",
            str(self.voice_novel_repeat),
            "--anchor-ratio",
            str(self.voice_anchor_ratio),
            "--seed",
            str(DEFAULT_SEED),
        ]
        payload: dict = {}
        with tempfile.TemporaryDirectory(prefix="sleep-voice-trainer-", dir=self.directory) as temp:
            environment = self._trainer_environment()
            environment.update(TEMP=temp, TMP=temp)
            try:
                finished = subprocess.run(
                    argv,
                    cwd=BRIDGE_ROOT,
                    env=environment,
                    timeout=TRAINER_TIMEOUT_SECONDS,
                    shell=False,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
            except (OSError, subprocess.SubprocessError) as error:
                return {"error": str(error)}
            for line in reversed([line for line in (finished.stdout or "").splitlines() if line.strip()]):
                try:
                    candidate_payload = json.loads(line)
                except ValueError:
                    continue
                if isinstance(candidate_payload, dict):
                    payload = candidate_payload
                    break
            if finished.returncode or not payload:
                payload = {
                    "error": f"voice trainer exited {finished.returncode}",
                    "stderr": (finished.stderr or "")[-2000:],
                }
        return payload

    def _voice_forward_transfer(
        self,
        active: Path,
        candidate: Path,
        val_voice_path: Path,
    ) -> dict:
        if not val_voice_path.is_file():
            return {}
        rows = [
            json.loads(line)
            for line in val_voice_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not rows:
            return {}
        pre_model = _open_voice_realizer(active, use_int8=False)
        post_model = _open_voice_realizer(candidate, use_int8=True)
        if not (pre_model.active and post_model.active):
            return {}
        pre_hits = post_hits = 0.0
        pre_exact_hits = post_exact_hits = 0
        for row in rows:
            plan = _row_to_plan(row)
            ch = Channel(str(row.get("channel") or "voice").casefold())
            avoid = str(row.get("avoid_opener") or "NONE")
            target = str(row.get("target") or "")
            if plan is None:
                continue
            pre_delex, _ = pre_model.predict_delex(plan, ch, avoid)
            post_delex, _ = post_model.predict_delex(plan, ch, avoid)
            pre_exact_hits += int(pre_delex == target)
            post_exact_hits += int(post_delex == target)
            target_body = _strip_filler_opener(target)
            pre_body = _strip_filler_opener(pre_delex)
            post_body = _strip_filler_opener(post_delex)
            pre_hits += 1.0 if pre_delex == target else (0.5 if pre_body == target_body else 0.0)
            post_hits += 1.0 if post_delex == target else (0.5 if post_body == target_body else 0.0)
        n = len(rows)
        pre_score = pre_hits / max(1, n)
        post_score = post_hits / max(1, n)
        return {
            "val_n": n,
            "pre_exact": round(pre_exact_hits / max(1, n), 6),
            "post_exact": round(post_exact_hits / max(1, n), 6),
            "pre_score": round(pre_score, 6),
            "post_score": round(post_score, 6),
            "delta": round(post_score - pre_score, 6),
        }

    def _stage_c_voice(
        self,
        *,
        dry_run: bool,
        grant_gpu: bool,
        voice_b: dict,
        wake_voice_path: Path,
        dream_voice_path: Path,
        headroom_blocked: bool,
    ) -> tuple[dict, dict]:
        started = time.perf_counter()
        active = self.directory / VOICE_ACTIVE
        backup = self.directory / VOICE_PRE_SLEEP_BACKUP
        if voice_b.get("integrity_refused"):
            return (
                {
                    "status": "refused",
                    "seconds": round(time.perf_counter() - started, 6),
                    "reason": "poisoned voice cadence signal refused before training",
                },
                {},
            )
        if not voice_b.get("episodes"):
            return (
                {
                    "status": "skipped",
                    "seconds": round(time.perf_counter() - started, 6),
                    "reason": "no verified voice cadence signals",
                },
                {},
            )
        if dry_run:
            return (
                {
                    "status": "skipped",
                    "seconds": round(time.perf_counter() - started, 6),
                    "reason": "dry run",
                },
                {},
            )
        if not (active / "weights.npz").is_file():
            return (
                {
                    "status": "refused",
                    "seconds": round(time.perf_counter() - started, 6),
                    "reason": "no promoted VoiceRealizer checkpoint to consolidate",
                },
                {},
            )
        if headroom_blocked:
            self._backup(active, backup)
            return (
                {
                    "status": "skipped",
                    "seconds": round(time.perf_counter() - started, 6),
                    "reason": "memory headroom",
                },
                {},
            )
        if not voice_b.get("wake_rows") and not voice_b.get("pairs"):
            return (
                {
                    "status": "skipped",
                    "seconds": round(time.perf_counter() - started, 6),
                    "reason": "no usable wake voice-cadence rows after filtering",
                },
                {},
            )

        self._backup(active, backup)
        device = "cuda" if (grant_gpu and self._cuda_available()) else "cpu"
        candidate = self.directory / "voice_candidate"
        if candidate.exists():
            shutil.rmtree(candidate, ignore_errors=True)
        payload = self._run_voice_trainer(candidate, wake_voice_path, dream_voice_path, device)
        if not payload or payload.get("error"):
            return (
                {
                    "status": "refused",
                    "seconds": round(time.perf_counter() - started, 6),
                    "reason": payload.get("error", "voice trainer produced no payload"),
                    "device": device,
                },
                payload,
            )
        return (
            {
                "status": "ok",
                "seconds": round(time.perf_counter() - started, 6),
                "reason": "trained",
                "device": device,
                "epochs": self.epochs,
                "novel_repeat": self.voice_novel_repeat,
                "backup": str(backup),
            },
            payload,
        )

    def _stage_d_voice(
        self,
        voice_c: dict,
        voice_payload: dict,
        val_voice_path: Path,
    ) -> dict:
        started = time.perf_counter()
        candidate = self.directory / "voice_candidate"
        active = self.directory / VOICE_ACTIVE
        before_fp32 = (
            _sha256_file(active / "weights.npz") if (active / "weights.npz").is_file() else ""
        )
        before_int8 = (
            _sha256_file(active / "weights_int8.npz")
            if (active / "weights_int8.npz").is_file()
            else ""
        )
        if voice_c.get("status") != "ok" or not (candidate / "weights.npz").is_file():
            return {
                "status": "skipped" if voice_c.get("status") == "skipped" else "refused",
                "seconds": round(time.perf_counter() - started, 6),
                "reason": voice_c.get("reason", "no voice candidate artifact to evaluate"),
                "promoted": False,
                "gates": [],
                "weights_sha256_before": before_fp32,
                "weights_sha256_after": before_fp32,
                "weights_int8_sha256_before": before_int8,
                "weights_int8_sha256_after": before_int8,
                "forward": {},
            }

        try:
            report = voice_shadow(candidate, self.directory)
        except (OSError, ValueError, KeyError, TypeError) as error:
            return {
                "status": "refused",
                "seconds": round(time.perf_counter() - started, 6),
                "reason": f"shadow refused voice candidate: {error}",
                "promoted": False,
                "gates": [],
                "weights_sha256_before": before_fp32,
                "weights_sha256_after": before_fp32,
                "weights_int8_sha256_before": before_int8,
                "weights_int8_sha256_after": before_int8,
                "forward": {},
            }

        dataset = _frozen_voice_dataset()
        heldout = dataset["heldout"]
        voice_rows = [row for row in heldout if row.channel == Channel.VOICE.value]
        pre_model = _open_voice_realizer(active, use_int8=False)
        pre_held = _voice_evaluate_heldout(pre_model, heldout, voice_rows) if pre_model.active else {}
        pre_report = {"heldout": {"n": len(heldout), **pre_held}}
        forward = self._voice_forward_transfer(active, candidate, val_voice_path)

        base_gates = voice_verdicts(report)
        g7 = voice_gate7(
            pre_report,
            report,
            forward=forward,
            replay_ratio=voice_payload.get("replay_ratio"),
            anchor_drift_l2=voice_payload.get("anchor_drift_l2"),
        )
        all_gates = [*base_gates, g7]
        promoted = False
        message = (
            "all voice gates 1-7 passed"
            if all(gate["passed"] for gate in all_gates)
            else "voice gates refused: "
            + ",".join(str(gate["gate"]) for gate in all_gates if not gate["passed"])
        )
        if all(gate["passed"] for gate in all_gates):
            installed = voice_promote(self.directory, candidate, report)
            promoted = installed.get("promoted") is True
            if promoted:
                all_gates = [*installed.get("gates", base_gates), g7]
            else:
                message = "voice promotion refused by shared harness"

        after_fp32 = (
            _sha256_file(active / "weights.npz") if (active / "weights.npz").is_file() else ""
        )
        after_int8 = (
            _sha256_file(active / "weights_int8.npz")
            if (active / "weights_int8.npz").is_file()
            else ""
        )
        return {
            "status": "ok" if promoted else "refused",
            "seconds": round(time.perf_counter() - started, 6),
            "promoted": promoted,
            "message": message,
            "gates": all_gates,
            "forward": forward,
            "replay_ratio": float(voice_payload.get("replay_ratio", 0.0) or 0.0),
            "anchor_drift_l2": float(voice_payload.get("anchor_drift_l2", 0.0) or 0.0),
            "train_seconds": float(voice_payload.get("train_seconds", 0.0) or 0.0),
            "peak_vram_mib": float(voice_payload.get("peak_vram_mib", 0.0) or 0.0),
            "weights_sha256_before": before_fp32,
            "weights_sha256_after": after_fp32,
            "weights_int8_sha256_before": before_int8,
            "weights_int8_sha256_after": after_int8,
            "report": report,
        }

    # -- the cycle --------------------------------------------------------
    def consolidate_voice(self, *, dry_run: bool = False, grant_gpu: bool = True) -> SleepReport:
        """Consolidate Memory + VoiceRealizer only (convenience alias)."""
        return self.consolidate(dry_run=dry_run, grant_gpu=grant_gpu, brain="voice")

    def consolidate(
        self,
        *,
        dry_run: bool = False,
        grant_gpu: bool = True,
        brain: str = "both",
    ) -> SleepReport:
        if overlaps_kernel(self.directory):
            raise ValueError("Sleep storage must live in Ring 1, never under the sealed kernel")
        mode = str(brain or "both").strip().casefold()
        if mode not in {"both", "cortex", "voice"}:
            raise ValueError(f"Unsupported consolidate brain={brain!r}; expected both|cortex|voice")

        run_cortex = mode in {"both", "cortex"}
        run_voice = mode in {"both", "voice"}

        parse_started = time.perf_counter()
        all_verified = self.buffer().verified_episodes()
        voice_episodes = self.buffer().voice_cadence_episodes() if run_voice else []
        all_plans = [self._plan(episode) for episode in all_verified]
        cortex_plans = (
            all_plans
            if mode == "cortex"
            else [
                plan
                for plan in all_plans
                if str(plan.episode.intent or "").strip().casefold() != "voice_cadence"
            ]
        )
        parse_seconds = time.perf_counter() - parse_started

        stage_a = self._stage_a(all_plans, dry_run=dry_run)
        stage_a = SleepStage(
            "A",
            stage_a.status,
            stage_a.seconds,
            {**stage_a.detail, "parse_seconds": round(parse_seconds, 6), "brain": mode},
        )

        # Stage B: Cortex + Voice
        if run_cortex:
            stage_b, wake_path, dream_path = self._stage_b(cortex_plans)
        else:
            wake_path = self.directory / WAKE_BATCH
            dream_path = self.directory / DREAM_BATCH
            stage_b = SleepStage(
                "B",
                "skipped",
                0.0,
                {
                    "episodes": 0,
                    "verified_pairs": 0,
                    "wake_rows": 0,
                    "pairs": 0,
                    "grammar_invalid": 0,
                    "leakage_rejected": 0,
                    "kernel_locked": 0,
                    "blast_rejected": 0,
                    "owner_corrections": 0,
                    "self_repairs": 0,
                    "parse_rejected": 0,
                    "limit": self.dream_limit,
                    "integrity_refused": False,
                },
            )

        voice_b, wake_voice_path, dream_voice_path, val_voice_path = (
            self._stage_b_voice(voice_episodes)
            if run_voice
            else (
                {"episodes": 0, "wake_rows": 0, "pairs": 0, "val_rows": 0, "integrity_refused": False},
                self.directory / WAKE_VOICE_BATCH,
                self.directory / DREAM_VOICE_BATCH,
                self.directory / VAL_VOICE_BATCH,
            )
        )
        stage_b = SleepStage(
            "B",
            stage_b.status if run_cortex else ("ok" if not voice_b.get("integrity_refused") else "ok"),
            stage_b.seconds + float(voice_b.get("seconds", 0.0)),
            {**stage_b.detail, "voice": voice_b},
        )

        # Headroom check once before Stage C training
        headroom_blocked = False
        if not dry_run:
            try:
                from xaip_bridge.voice_lifecycle import check_memory_headroom

                headroom = check_memory_headroom(memory_probe=self.memory_probe)
            except (OSError, ValueError, TypeError):
                headroom = None
            headroom_blocked = headroom is not None and not headroom.ok

        # Stage C: Cortex (if applicable) + Voice (serially!)
        cortex_has_work = run_cortex and (
            stage_b.detail["integrity_refused"]
            or bool(stage_b.detail.get("wake_rows") or stage_b.detail.get("pairs"))
            or not voice_episodes
        )
        if cortex_has_work:
            stage_c, payload = self._stage_c(
                dry_run=dry_run,
                grant_gpu=grant_gpu,
                integrity_refused=stage_b.detail["integrity_refused"],
                wake_path=wake_path,
                dream_path=dream_path,
            )
        else:
            payload = {}
            stage_c = SleepStage(
                "C",
                "skipped",
                0.0,
                {"reason": "brain=voice" if not run_cortex else "no cortex training rows"},
            )

        voice_c, voice_payload = (
            self._stage_c_voice(
                dry_run=dry_run,
                grant_gpu=grant_gpu,
                voice_b=voice_b,
                wake_voice_path=wake_voice_path,
                dream_voice_path=dream_voice_path,
                headroom_blocked=headroom_blocked,
            )
            if run_voice
            else ({"status": "skipped", "seconds": 0.0, "reason": "brain=cortex"}, {})
        )

        # Stage D: Cortex + Voice
        if cortex_has_work:
            stage_d, gates, promoted, extras = self._stage_d(stage_c, payload)
        else:
            gates, promoted, extras = (), False, {}
            stage_d = SleepStage(
                "D",
                "skipped",
                0.0,
                {"reason": "brain=voice" if not run_cortex else "no cortex candidate to evaluate"},
            )

        voice_d = (
            self._stage_d_voice(voice_c, voice_payload, val_voice_path)
            if run_voice
            else {
                "status": "skipped",
                "seconds": 0.0,
                "promoted": False,
                "gates": [],
                "forward": {},
                "weights_sha256_before": "",
                "weights_sha256_after": "",
            }
        )

        # Combine Stage C/D status and overall status cleanly
        c_status = stage_c.status
        if mode == "voice" or (not cortex_has_work and voice_b.get("episodes")):
            c_status = voice_c.get("status", c_status)
        elif voice_c.get("status") == "refused":
            c_status = "refused"
        stage_c = SleepStage(
            "C",
            c_status,
            stage_c.seconds + float(voice_c.get("seconds", 0.0)),
            {**stage_c.detail, "voice": voice_c},
        )

        d_status = stage_d.status
        if mode == "voice" or (not cortex_has_work and voice_b.get("episodes")):
            d_status = voice_d.get("status", d_status)
        elif voice_d.get("status") == "refused":
            d_status = "refused"
        stage_d = SleepStage(
            "D",
            d_status,
            stage_d.seconds + float(voice_d.get("seconds", 0.0)),
            {**stage_d.detail, "voice": {k: v for k, v in voice_d.items() if k != "report"}},
        )

        any_integrity_refused = bool(
            stage_b.detail["integrity_refused"] or voice_b.get("integrity_refused")
        )
        cortex_attempted = cortex_has_work
        voice_attempted = bool(
            run_voice
            and voice_b.get("episodes")
            and voice_c.get("status") != "skipped"
        )
        if mode == "voice" and run_voice and (
            voice_c.get("status") == "refused" or voice_d.get("status") == "refused"
        ):
            voice_attempted = True

        voice_promoted = bool(voice_d.get("promoted"))
        if any_integrity_refused:
            status = "rejected"
            overall_promoted = False
        elif (
            (stage_c.status == "skipped" and stage_c.detail.get("reason") == "memory headroom")
            or voice_c.get("reason") == "memory headroom"
        ):
            status = "consolidate-only"
            overall_promoted = False
        elif dry_run:
            status = "ok"
            overall_promoted = False
        elif mode == "voice":
            overall_promoted = voice_promoted
            status = "trained" if voice_promoted else "rejected"
        else:
            cortex_failed = cortex_attempted and not promoted
            voice_failed = voice_attempted and not voice_promoted
            if cortex_failed or voice_failed:
                status = "rejected"
                overall_promoted = False
            elif (cortex_attempted and promoted) or (voice_attempted and voice_promoted):
                status = "trained"
                overall_promoted = True
            else:
                status = "rejected"
                overall_promoted = False

        backups: dict[str, str] = {}
        if (self.directory / PRE_SLEEP_BACKUP / "weights.npz").is_file():
            backups["pre_sleep"] = str(self.directory / PRE_SLEEP_BACKUP)
        if (self.directory / VOICE_PRE_SLEEP_BACKUP / "weights.npz").is_file():
            backups["voice_pre_sleep"] = str(self.directory / VOICE_PRE_SLEEP_BACKUP)

        voice_summary = {
            "stage_b": voice_b,
            "stage_c": voice_c,
            "stage_d": {k: v for k, v in voice_d.items() if k != "report"},
            "promoted": voice_promoted,
            "gates": list(voice_d.get("gates") or ()),
            "forward_transfer": voice_d.get("forward") or {},
            "replay_ratio": float(voice_payload.get("replay_ratio", 0.0) or 0.0),
            "anchor_drift_l2": float(voice_payload.get("anchor_drift_l2", 0.0) or 0.0),
            "train_seconds": float(voice_payload.get("train_seconds", 0.0) or 0.0),
            "peak_vram_mib": float(voice_payload.get("peak_vram_mib", 0.0) or 0.0),
            "weights_sha256_before": voice_d.get("weights_sha256_before", ""),
            "weights_sha256_after": voice_d.get("weights_sha256_after", ""),
            "weights_int8_sha256_before": voice_d.get("weights_int8_sha256_before", ""),
            "weights_int8_sha256_after": voice_d.get("weights_int8_sha256_after", ""),
        }

        if mode == "voice":
            report_gates = tuple(voice_d.get("gates") or ())
            report_train_s = float(voice_payload.get("train_seconds", 0.0) or 0.0)
            report_replay = float(voice_payload.get("replay_ratio", 0.0) or 0.0)
            report_drift = float(voice_payload.get("anchor_drift_l2", 0.0) or 0.0)
            report_vram = float(voice_payload.get("peak_vram_mib", 0.0) or 0.0)
            report_forward = voice_d.get("forward") or {}
            sha_before = voice_d.get("weights_sha256_before", "")
            sha_after = voice_d.get("weights_sha256_after", "")
            msg = voice_d.get("message") or voice_c.get("reason") or "dry run: nothing trained"
        else:
            report_gates = gates
            report_train_s = float(payload.get("train_seconds", 0.0) or 0.0) + float(
                voice_payload.get("train_seconds", 0.0) or 0.0
            )
            report_replay = float(
                payload.get("replay_ratio", voice_payload.get("replay_ratio", 0.0)) or 0.0
            )
            report_drift = float(
                payload.get("anchor_drift_l2", voice_payload.get("anchor_drift_l2", 0.0)) or 0.0
            )
            report_vram = max(
                float(payload.get("peak_vram_mib", 0.0) or 0.0),
                float(voice_payload.get("peak_vram_mib", 0.0) or 0.0),
            )
            report_forward = extras.get("forward") or voice_d.get("forward") or {}
            sha_before = extras.get("weights_sha256_before", "") or voice_d.get(
                "weights_sha256_before", ""
            )
            sha_after = extras.get("weights_sha256_after", "") or voice_d.get(
                "weights_sha256_after", ""
            )
            msg = stage_d.detail.get("message") or voice_d.get("message") or "dry run: nothing trained"

        report = SleepReport(
            status=status,
            stages=(stage_a, stage_b, stage_c, stage_d),
            gates=report_gates,
            promoted=overall_promoted,
            train_seconds=report_train_s,
            replay_ratio=report_replay,
            anchor_drift_l2=report_drift,
            peak_vram_mib=report_vram,
            forward_transfer=report_forward,
            backups=backups,
            weights_sha256_before=sha_before,
            weights_sha256_after=sha_after,
            message=msg,
            brain=mode,
            voice=voice_summary,
        )
        serialized = report.to_dict()
        self._last_report = serialized
        if run_cortex:
            self._last_cortex_report = serialized
        if run_voice and (mode == "voice" or voice_b.get("episodes")):
            self._last_voice_report = voice_summary
            _write_json(self.directory / VOICE_REPORT_NAME, voice_summary)
        _write_json(self.directory / REPORT_NAME, serialized)
        return report


# -- module-level row helpers ---------------------------------------------
def _canonical(row: dict) -> str:
    from xaip_bridge.p1_memory_union import _canonical_sha256
    return _canonical_sha256(row)


def _join_clauses(nodes: Sequence[tuple[Op, dict, str]], index: int, variant: str) -> str:
    """Re-render one clause of a verified plan, keeping the others verbatim."""
    parts = []
    for position, (_op, _args, clause) in enumerate(nodes):
        parts.append(variant if position == index else clause)
    return " and then ".join(parts)


def _drop_leaks(rows: list[Example], frozen: frozenset[str]) -> tuple[list[Example], int]:
    kept, rejected = [], 0
    for row in rows:
        if normalize(row.utterance) in frozen:
            rejected += 1
            continue
        kept.append(row)
    return kept, rejected


def _grammar_valid(rows: list[Example]) -> tuple[list[Example], int]:
    """Keep only rows whose gold transition the real typed grammar accepts."""
    if not rows:
        return [], 0
    texts = [context_prefix(row.context) + " " + row.utterance for row in rows]
    try:
        vocab = Vocabulary.train(texts[:10000], SYMBOLS)
    except (ValueError, TypeError):
        return rows, 0
    kept, rejected = [], 0
    for row in rows:
        try:
            target_tokens(row, vocab.source(row.utterance, context_prefix(row.context)))
        except (ValueError, TypeError, KeyError):
            rejected += 1
            continue
        kept.append(row)
    return kept, rejected


def _heldout_rows(mind_dir: Path) -> list[Example]:
    """The verified wake and dream rows: novel for both models, by construction."""
    rows: list[Example] = []
    for name in (WAKE_BATCH, DREAM_BATCH):
        path = Path(mind_dir) / name
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(Example.from_dict(json.loads(line)))
            except (ValueError, TypeError, KeyError):
                continue
    return rows


def _write_rows(path: Path, rows: Sequence[Example]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(row.to_dict(), sort_keys=True) + "\n" for row in rows)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                     prefix=path.name + ".", suffix=".tmp",
                                     delete=False) as handle:
        try:
            with handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(handle.name, path)
        except BaseException:
            Path(handle.name).unlink(missing_ok=True)
            raise


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                     prefix=path.name + ".", suffix=".tmp",
                                     delete=False) as handle:
        try:
            with handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(handle.name, path)
        except BaseException:
            Path(handle.name).unlink(missing_ok=True)
            raise


# -- voice cadence dream helpers ------------------------------------------
def _write_jsonl_dicts(path: Path, rows: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(row, sort_keys=True, ensure_ascii=True) + "\n" for row in rows)
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=path.parent,
        prefix=path.name + ".",
        suffix=".tmp",
        delete=False,
    ) as handle:
        try:
            with handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(handle.name, path)
        except BaseException:
            Path(handle.name).unlink(missing_ok=True)
            raise


def _row_to_plan(row: dict) -> ResponsePlan | None:
    steps_raw = row.get("steps")
    if isinstance(steps_raw, list) and steps_raw:
        try:
            steps = [
                StepResult(
                    node_id=str(step["node_id"]),
                    op=Op(str(step["op"])),
                    ring=str(step["ring"]),
                    status=str(step["status"]),
                    data=dict(step.get("data") or {}),
                    summary=str(step.get("summary", "")),
                    tx_id=step.get("tx_id"),
                    blocked_reason=str(step.get("blocked_reason", "")),
                    confirmation_armed=bool(step.get("confirmation_armed", False)),
                )
                for step in steps_raw
            ]
            return plan_response(None, steps)
        except (KeyError, TypeError, ValueError):
            return None

    clauses_raw = row.get("clauses")
    slots_raw = row.get("slots")
    if isinstance(clauses_raw, list) and isinstance(slots_raw, list):
        try:
            clauses = tuple(
                Clause(
                    frame=str(c["frame"]),
                    relation=Relation(str(c["relation"])),
                    slots=tuple(str(s) for s in c.get("slots", ())),
                )
                for c in clauses_raw
            )
            details = tuple(
                Clause(
                    frame=str(d["frame"]),
                    relation=Relation.SEQUENCE,
                    slots=tuple(str(s) for s in d.get("slots", ())),
                )
                for d in (row.get("details") or ())
            )
            slots = tuple(
                Slot(
                    name=str(s["name"]),
                    value=str(s["value"]),
                    node=str(s.get("node", "$1")),
                    key=str(s.get("key", "topic")),
                )
                for s in slots_raw
            )
            return ResponsePlan(clauses=clauses, slots=slots, details=details)
        except (KeyError, TypeError, ValueError):
            return None
    return None


def _plan_to_dict_fields(plan: ResponsePlan) -> dict:
    return {
        "clauses": [
            {"frame": c.frame, "relation": c.relation.value, "slots": list(c.slots)}
            for c in plan.clauses
        ],
        "details": [
            {"frame": d.frame, "slots": list(d.slots)}
            for d in plan.details
        ],
        "slots": [
            {"name": s.name, "value": s.value, "node": s.node, "key": s.key}
            for s in plan.slots
        ],
    }


def _parse_voice_cadence_row(episode: WakeEpisode) -> tuple[dict | None, bool]:
    raw = str(episode.voice_cadence or "").strip()
    channel = str(episode.target_channel or "voice").strip().casefold() or "voice"
    if channel not in {"voice", "text"}:
        return None, True
    avoid = normalize_avoid_opener(episode.response_style or "NONE")

    if raw.startswith("{"):
        try:
            payload = json.loads(raw)
        except ValueError:
            return None, True
        if not isinstance(payload, dict):
            return None, True
        source = str(payload.get("source") or "").strip()
        target = str(payload.get("target") or "").strip()
        ch_val = str(payload.get("channel") or channel).strip().casefold()
        avoid_val = normalize_avoid_opener(payload.get("avoid_opener") or avoid)
        if not source and (payload.get("steps") or payload.get("clauses")):
            plan = _row_to_plan(payload)
            if plan is None:
                return None, True
            source = serialize_plan(plan, Channel(ch_val), avoid_val)
            payload = {**payload, **_plan_to_dict_fields(plan)}
        if not source or not target:
            return None, True
        out = {
            **payload,
            "source": source,
            "target": target,
            "channel": ch_val,
            "avoid_opener": avoid_val,
            "split": str(payload.get("split") or "train"),
            "response_style": str(episode.response_style or payload.get("response_style") or ""),
            "voice_feedback": str(episode.voice_feedback or payload.get("voice_feedback") or ""),
            "provenance_sha256": str(episode.provenance_sha256 or ""),
        }
        return out, False

    if " => " in raw:
        source, target = (part.strip() for part in raw.split(" => ", 1))
        if not source or not target:
            return None, True
        ch_val = "text" if "[CH_TEXT]" in source else channel
        return {
            "source": source,
            "target": target,
            "channel": ch_val,
            "avoid_opener": avoid,
            "split": "train",
            "response_style": str(episode.response_style or ""),
            "voice_feedback": str(episode.voice_feedback or ""),
            "provenance_sha256": str(episode.provenance_sha256 or ""),
        }, False

    if episode.corpus_row.strip().startswith("[CH_") and raw:
        source = episode.corpus_row.strip()
        ch_val = "text" if "[CH_TEXT]" in source else channel
        return {
            "source": source,
            "target": raw,
            "channel": ch_val,
            "avoid_opener": avoid,
            "split": "train",
            "response_style": str(episode.response_style or ""),
            "voice_feedback": str(episode.voice_feedback or ""),
            "provenance_sha256": str(episode.provenance_sha256 or ""),
        }, False

    if raw and (
        has_colon_label_prefix(raw.split("\n", 1)[0])
        or has_double_period(raw)
        or "here is what happened" in raw.casefold()
        or _RAW_REF_RE.search(raw)
        or _NUMERIC_TOKEN_RE.search(PLACEHOLDER_RE.sub(" ", raw))
    ):
        return None, True

    return None, True


def _clause_placeholders(source: str) -> list[str]:
    out: list[str] = []
    in_clause = False
    for tok in str(source or "").split():
        if tok == "[CLAUSE]":
            in_clause = True
            continue
        if tok == "[DETAIL]":
            in_clause = False
            continue
        if in_clause and PLACEHOLDER_RE.fullmatch(tok):
            out.append(tok)
    return out


def _validate_voice_pair(
    row: dict,
    vocab: VoiceRealizerVocab,
    frozen_sources: set[str],
    frozen_targets: set[str],
) -> str:
    source = str(row.get("source") or "").strip()
    target = str(row.get("target") or "").strip()
    if not source or not target:
        return "poison"
    if _secret_refusal(source, target) or _names_kernel(source) or _names_kernel(target):
        return "poison"
    if "here is what happened" in target.casefold() or _RAW_REF_RE.search(target):
        return "poison"
    if has_colon_label_prefix(target.split("\n", 1)[0]) or has_double_period(target):
        return "poison"
    if _NUMERIC_TOKEN_RE.search(PLACEHOLDER_RE.sub(" ", target)):
        return "poison"

    channel_raw = str(row.get("channel") or ("text" if "[CH_TEXT]" in source else "voice")).casefold()
    if channel_raw not in {"voice", "text"}:
        return "poison"
    ch = Channel(channel_raw)
    if ch is Channel.VOICE and ("•" in target or "\n" in target):
        return "poison"

    src_ph = PLACEHOLDER_RE.findall(source)
    tgt_ph = PLACEHOLDER_RE.findall(target)
    if any(ph not in vocab.ids for ph in (*src_ph, *tgt_ph)):
        return "poison"
    if not (Counter(tgt_ph) <= Counter(src_ph)):
        return "poison"
    if ch is Channel.TEXT and sorted(tgt_ph) != sorted(src_ph):
        return "poison"
    clause_ph = _clause_placeholders(source)
    if clause_ph and not (Counter(clause_ph) <= Counter(tgt_ph)):
        return "poison"

    plan = _row_to_plan(row)
    if plan is not None:
        verify_steps = bool(row.get("steps"))
        if not check_delex_bijection(plan, ch, target, verify_steps=verify_steps):
            return "poison"
        relex = relexicalize(target, plan)
        if not check_channel_polarity(plan, ch, relex):
            return "poison"

    src_ids = vocab.encode_source(source, add_special=True)
    tgt_ids = vocab.encode_target(target, add_bos=True, add_eos=True)
    if len(src_ids) > 64 or len(tgt_ids) - 1 > 72:
        return "poison"

    if source in frozen_sources or target in frozen_targets:
        return "leakage"
    return "ok"


def _synthesize_voice_dream_variants(
    row: dict,
    vocab: VoiceRealizerVocab,
    frozen_sources: set[str],
    frozen_targets: set[str],
) -> list[dict]:
    source = str(row["source"])
    target = str(row["target"])
    target_style = classify_opener(target)
    tokens = source.split()
    avoid_idx = next((idx for idx, tok in enumerate(tokens) if tok.startswith("[AVOID_")), None)
    if avoid_idx is None:
        return []
    variants: list[dict] = []
    for tag in OPENER_TAGS:
        if tag == target_style:
            continue
        new_tokens = list(tokens)
        new_tokens[avoid_idx] = f"[AVOID_{tag}]"
        new_source = " ".join(new_tokens)
        if new_source == source or new_source in frozen_sources:
            continue
        variant = {**row, "source": new_source, "avoid_opener": tag}
        if _validate_voice_pair(variant, vocab, frozen_sources, frozen_targets) == "ok":
            variants.append(variant)
    return variants


def _can_reserve_val(variant: dict, wake_rows: list[dict]) -> bool:
    return bool(wake_rows) and variant.get("source") not in {row.get("source") for row in wake_rows}


def _strip_filler_opener(text: str) -> str:
    raw = str(text or "").strip()
    folded = raw.casefold()
    for phrase in _FILLER_PHRASES:
        if folded.startswith(phrase):
            stripped = raw[len(phrase):].strip()
            return stripped[:1].lower() + stripped[1:] if stripped and stripped[0] != "<" else stripped
    return raw[:1].lower() + raw[1:] if raw and raw[0] != "<" else raw