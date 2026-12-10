"""Teachable procedural skills: an owner-taught multi-step routine.

A skill is a *verified* plan, never a shortcut around the live pipeline:

* every clause is compiled with the real ``routing_v2.compile_dag`` lexer,
* every step is re-checked here against the ``plan_grammar`` operator/slot
  taxonomy and the workspace policy (sealed kernel, ``..`` traversal,
  secret-shaped names, unwatched repositories),
* every step is re-audited by the live ``blast_gate.BlastGate`` - a step the
  live gate would refuse is refused at teach time,
* the risk ring of a step is *computed* from its operator
  (``plan_ir.operator_ring``) and never trusted from text or from the record,
* ``hydrate`` only *builds* an ``ActionDAG``. It never executes anything:
  execution stays the Lead's live_chat wiring
  (stance -> blast_gate -> dag_executor -> undo).

Records persist atomically to ``<mind-dir>/compiled_skills.json`` and are fully
re-verified on load: a tampered digest, a re-hashed malicious record or a
forged downgraded ring is dropped and reported by ``stats()``.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

from xaip_bridge.blast_gate import BlastGate
from xaip_bridge.code_inspector import is_sensitive_path
from xaip_bridge.data_scfg import LINK_FIELDS
from xaip_bridge.plan_grammar import OPERATORS, SLOTS
from xaip_bridge.plan_ir import ActionDAG, NodeRef, Op, PlanNode, operator_ring
from xaip_bridge.routing_v2 import REPO_OPS, compile_dag, split_clauses, unsafe_operator
from xaip_bridge.workspace_policy import is_kernel, overlaps_kernel, protected_path

try:  # reuse Ring 1's own secret detector instead of re-inventing one
    from xaip_bridge.p1_memory_union import _contains_secret_or_redaction
except Exception:  # pragma: no cover - only if the memory union is unavailable
    from xaip_bridge.native_memory import HEX_SECRET as _HEX

    def _contains_secret_or_redaction(text: str) -> bool:
        return bool(_HEX.search(text or "")) or is_sensitive_path(text or "")

from xaip_bridge.native_memory import HEX_SECRET

SCHEMA = "xaip-bridge-compiled-skills-v1"
STORE_NAME = "compiled_skills.json"
MAX_STEPS = 6
MAX_NAME_CHARS = 64
MAX_CLAUSE_CHARS = 240
DEFAULT_THRESHOLD = 3
OWNER_TAUGHT = "owner_taught"
ROUTINE_MINED = "routine_mined"
TEACHABLE_OPS = frozenset(op.name for op in OPERATORS.values())
DIGEST_KEYS = frozenset({"provenance_sha256", "use_count", "approved"})
RECORD_KEYS = (
    "skill_id", "name", "trigger_phrases", "steps", "param_slots", "max_risk_ring",
    "created_at", "use_count", "provenance_sha256", "origin", "approved",
)
PATH_SLOTS = ("path", "destination")
REFUSED_INTENTS = {"hard_refused", "blocked", "refused", "unknown", "unsafe", ""}
CALL_VERBS = r"(?:run|call|do|use|invoke|start|repeat|perform|trigger|fire|play)"
TEACH_PREFIX = re.compile(r"^(?:/teach|teach(?:\s+me)?(?:\s+the\s+skill)?|/skill\s+teach)\s+", re.I)
NATURAL_QUOTED = re.compile(
    r"""^\s*(?:when|whenever|if)\s+i\s+say\s+(?P<quote>["'\u201c\u201d])(?P<name>.+?)"""
    r"""(?P=quote)\s*[,;:]?\s*(?P<body>.*)$""",
    re.I | re.S,
)
NATURAL_PLAIN = re.compile(
    r"^\s*(?:when|whenever|if)\s+i\s+say\s+(?P<name>[^,;:]+?)\s*[,;:]\s*(?P<body>.*)$", re.I | re.S
)
PLACEHOLDER = re.compile(r"<([A-Za-z][\w-]*)>")
REF_VALUE = re.compile(r"^\$\d{1,3}$")
SEMANTIC_SLOTS = {
    "repo": ("repo", "repository", "project", "projectx"),
    "path": ("path", "file", "filename", "document", "source", "target", "destination",
             "folder", "directory", "dest"),
    "query": ("query", "search", "symbol", "needle"),
    "text": ("text", "note", "message", "body", "detail"),
}


# ------------------------------------------------------------------ helpers --


def _clean(value) -> str:
    return " ".join(str(value if value is not None else "").split())


def normalize(value) -> str:
    return _clean(value).casefold()


def _digest(record: dict) -> str:
    """Canonical 64-hex provenance over a stored record."""
    payload = {key: value for key, value in record.items() if key not in DIGEST_KEYS}
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        .encode("utf-8")
    ).hexdigest()


def _op_name(value) -> str:
    """Map a textual operator onto a registered ``plan_ir.Op`` name."""
    raw = _clean(value)
    if not raw:
        raise ValueError("a step needs a registered operator")
    op = None
    for candidate in (raw.upper(), raw.lower()):
        try:
            op = Op[candidate]
            break
        except KeyError:
            op = None
    if op is None:
        op = next((item for item in Op if item.value == raw.lower()), None)
    if op is None or op is Op.UNRESOLVED or op.name not in TEACHABLE_OPS:
        raise ValueError(f"'{raw}' is not a registered plan operator")
    return op.name


def _step_reason(op: str, args: dict, clause: str, registry=None) -> str:
    """Static, argument-level safety verdict for one step ("" == safe).

    The operator's own risk ring is *computed* elsewhere; this only judges the
    bound arguments, the recorded clause and the repository they point at.
    """
    if clause and (unsafe_operator(clause) is not None):
        return f"clause is refused: '{clause}'"
    if clause and (_contains_secret_or_redaction(clause) or HEX_SECRET.search(clause)):
        return "secret-shaped text is refused"
    for slot, value in args.items():
        if slot in PATH_SLOTS:
            text = str(value)
            if any(part == ".." for part in re.split(r"[\\/]+", text)):
                return "path traversal is refused"
            if re.match(r"^[A-Za-z]:", text) or text.startswith(("/", "\\", "\\\\")):
                return "absolute paths are refused"
            if protected_path(text) or is_sensitive_path(text) or unsafe_operator(text):
                return "protected or secret-shaped paths are refused"
        if slot == "repo":
            name = str(value)
            if is_kernel(name):
                return "the sealed kernel is never a skill target"
            workspace = registry.find(name) if registry is not None else None
            if registry is not None and workspace is None:
                return f"'{name}' is not a watched repository"
            if workspace is not None and overlaps_kernel(workspace.path):
                return "that repository resolves into the sealed kernel"
        if isinstance(value, str) and (
            _contains_secret_or_redaction(value) or HEX_SECRET.search(value)
        ):
            return "secret-shaped text is refused"
    return ""


@dataclass(frozen=True)
class SkillStep:
    """One verified step. ``ring`` is computed, never taken on trust."""

    op: str
    args: dict = field(default_factory=dict)
    ring: str = "R0"
    clause: str = ""

    def __post_init__(self) -> None:
        name = _op_name(self.op)  # raises ValueError on an unregistered operator
        raw = self.args if isinstance(self.args, dict) else {}
        args: dict[str, str | int] = {}
        for slot, value in raw.items():
            if isinstance(value, NodeRef):
                value = value.node_id
            if isinstance(value, bool) or not isinstance(value, (str, int)):
                raise ValueError(f"argument '{slot}' of '{name}' has an invalid type")
            args[str(slot)] = value
        clause = _clean(self.clause)[:MAX_CLAUSE_CHARS]
        reason = _step_reason(name, args, clause)
        if reason:
            raise ValueError(reason)
        object.__setattr__(self, "op", name)
        object.__setattr__(self, "args", args)
        object.__setattr__(self, "ring", operator_ring(Op[name]))
        object.__setattr__(self, "clause", clause)

    def to_dict(self) -> dict:
        return {"op": self.op, "args": dict(self.args), "ring": self.ring, "clause": self.clause}

    @classmethod
    def from_dict(cls, row: dict) -> "SkillStep":
        if not isinstance(row, dict):
            raise ValueError("a step record must be an object")
        return cls(row.get("op"), row.get("args") or {}, row.get("ring", "R0"), row.get("clause", ""))


@dataclass(frozen=True)
class CompiledSkill:
    """A persisted, re-verifiable teachable routine."""

    skill_id: str
    name: str
    trigger_phrases: tuple[str, ...] = ()
    steps: tuple[SkillStep, ...] = ()
    param_slots: dict[str, str] = field(default_factory=dict)
    max_risk_ring: str = "R0"
    created_at: float = 0.0
    use_count: int = 0
    provenance_sha256: str = ""
    origin: str = OWNER_TAUGHT
    approved: bool = True

    def __post_init__(self) -> None:
        # The safety ceiling is derived from the operators, always.
        object.__setattr__(
            self, "max_risk_ring", max((step.ring for step in self.steps), default="R0")
        )

    @property
    def trigger_keys(self) -> tuple[str, ...]:
        return tuple(normalize(phrase) for phrase in self.trigger_phrases)

    def to_dict(self) -> dict:
        record: dict = {
            "skill_id": self.skill_id,
            "name": self.name,
            "trigger_phrases": [str(phrase) for phrase in self.trigger_phrases],
            "steps": [step.to_dict() for step in self.steps],
            "param_slots": {str(key): str(value) for key, value in self.param_slots.items()},
            "max_risk_ring": self.max_risk_ring,
            "created_at": float(self.created_at),
            "use_count": int(self.use_count),
            "origin": str(self.origin),
            "approved": bool(self.approved),
        }
        record["provenance_sha256"] = _digest(record)
        return {key: record[key] for key in RECORD_KEYS}

    @classmethod
    def from_dict(cls, row: dict) -> "CompiledSkill":
        if not isinstance(row, dict):
            raise ValueError("a skill record must be an object")
        steps = row.get("steps")
        if not isinstance(steps, list) or not steps or len(steps) > MAX_STEPS:
            raise ValueError("a skill needs between one and six steps")
        trigger = row.get("trigger_phrases")
        if not isinstance(trigger, list) or not trigger:
            raise ValueError("a skill needs a trigger phrase")
        built = tuple(SkillStep.from_dict(item) for item in steps)
        return cls(
            skill_id=str(row.get("skill_id") or ""),
            name=str(row.get("name") or ""),
            trigger_phrases=tuple(str(phrase) for phrase in trigger),
            steps=built,
            param_slots={str(key): str(value) for key, value in (row.get("param_slots") or {}).items()},
            max_risk_ring=str(row.get("max_risk_ring") or ""),
            created_at=float(row.get("created_at") or 0.0),
            use_count=int(row.get("use_count") or 0),
            provenance_sha256=str(row.get("provenance_sha256") or ""),
            origin=str(row.get("origin") or OWNER_TAUGHT),
            approved=bool(row.get("approved")),
        )


@dataclass(frozen=True)
class SkillCompileResult:
    """What teaching a routine produced: a skill, or an honest refusal."""

    ok: bool
    skill: CompiledSkill | None = None
    reason: str = ""


def _refused(reason: str) -> SkillCompileResult:
    return SkillCompileResult(False, None, reason)


def _storable(args: dict) -> dict[str, str | int]:
    stored: dict[str, str | int] = {}
    for slot, value in (args or {}).items():
        stored[str(slot)] = value.node_id if isinstance(value, NodeRef) else value
    return stored


def _slot_type(placeholder: str, available: set[str]) -> str:
    wanted = placeholder.casefold().strip()
    for slot_type, aliases in SEMANTIC_SLOTS.items():
        if wanted in aliases and slot_type in available:
            return slot_type
    for slot in sorted(available):
        if normalize(slot) == wanted:
            return slot
    return ""


class SkillCompiler:
    """Compile, verify, persist and hydrate owner-teachable skills."""

    def __init__(self, mind_dir, *, gate: BlastGate | None = None, root=None,
                 threshold: int = DEFAULT_THRESHOLD):
        self.mind_dir = Path(mind_dir)
        self.path = self.mind_dir / STORE_NAME
        self.root = (
            Path(root).resolve()
            if root is not None
            else (Path(gate.root).resolve() if gate is not None else None)
        )
        self.gate = gate or (BlastGate(self.root) if self.root is not None else None)
        self.registry = getattr(self.gate, "registry", None) if self.gate is not None else None
        self.threshold = max(1, int(threshold))
        self.write_errors = 0
        self._skills: dict[str, CompiledSkill] = {}
        self._dropped: list[dict] = []
        self._load()

    # -- parsing ----------------------------------------------------------
    @staticmethod
    def _parse(name, instruction) -> tuple[str, str]:
        """Return (trigger phrase, body) for the two documented phrasings."""
        command = _clean(name)
        text = _clean(instruction)
        if command.casefold().startswith(("/teach", "teach")) or (
            command.casefold().startswith("/skill")
        ):
            left, marker, right = command.partition("=>")
            trigger = TEACH_PREFIX.sub("", _clean(left), count=1)
            body = _clean(right) or text
            return _clean(trigger), body
        for pattern in (NATURAL_QUOTED, NATURAL_PLAIN):
            match = pattern.match(text)
            if match:
                return _clean(match.group("name")), _clean(match.group("body"))
        for pattern in (NATURAL_QUOTED, NATURAL_PLAIN):
            match = pattern.match(command)
            if match:
                return _clean(match.group("name")), _clean(match.group("body"))
        return command, text

    # -- persistence ------------------------------------------------------
    def _load(self) -> None:
        self._dropped = []
        try:
            raw = self.path.read_text(encoding="utf-8")
        except OSError:
            return
        try:
            payload = json.loads(raw)
        except ValueError:
            self._drop("", "", "compiled skill store is not valid JSON", tampered=False)
            return
        rows = payload.get("skills") if isinstance(payload, dict) else None
        if not isinstance(rows, list):
            self._drop("", "", "compiled skill store has no skill list", tampered=False)
            return
        for row in rows:
            self._load_one(row)

    def _load_one(self, row) -> None:
        name = _clean((row or {}).get("name") if isinstance(row, dict) else "")
        skill_id = _clean((row or {}).get("skill_id") if isinstance(row, dict) else "")
        try:
            if not isinstance(row, dict):
                raise ValueError("a skill record must be an object")
            stored = str(row.get("provenance_sha256") or "")
            if len(stored) != 64 or _digest(row) != stored.casefold():
                raise ValueError("provenance digest mismatch")
            skill = CompiledSkill.from_dict(row)
            if not skill.skill_id or not skill.name or not skill.trigger_phrases:
                raise ValueError("skill record is missing its identity")
            reason = self._verify(skill)
            if reason:
                raise ValueError(reason)
        except (TypeError, ValueError, KeyError) as error:
            self._drop(skill_id, name, f"{error}", tampered=True)
            return
        self._skills[skill.skill_id] = skill

    def _drop(self, skill_id: str, name: str, reason: str, *, tampered: bool) -> None:
        self._dropped.append(
            {"skill_id": skill_id, "name": name, "reason": reason, "tampered": bool(tampered)}
        )

    def _save(self) -> None:
        payload = {
            "schema": SCHEMA,
            "updated": round(time.time(), 3),
            "skills": [skill.to_dict() for skill in self.list_skills()],
        }
        try:
            self.mind_dir.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_name(self.path.name + ".tmp")
            with open(temporary, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps(payload, indent=1, ensure_ascii=True))
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.path)
        except OSError:
            self.write_errors += 1

    # -- verification -----------------------------------------------------
    def _verify(self, skill: CompiledSkill) -> str:
        """Re-verify a compiled or loaded skill against the live gate."""
        if not skill.steps:
            return "a skill needs at least one step"
        if len(skill.steps) > MAX_STEPS:
            return f"a skill may hold at most six steps (this one has {len(skill.steps)})"
        for step in skill.steps:
            if step.ring == "R3":
                return f"operator '{step.op}' is never teachable"
            reason = _step_reason(step.op, step.args, step.clause, self.registry)
            if reason:
                return reason
            allowed = set(SLOTS.get(Op[step.op], ())) | set(LINK_FIELDS.get(Op[step.op], ()))
            if Op[step.op] is Op.RUN_TESTS:
                allowed.add("suite")
            if Op[step.op] in SLOTS and not set(step.args) <= allowed:
                return f"operator '{step.op}' got an unknown argument slot"
        if self.gate is None:
            return ""
        try:
            # hydrate() re-runs the live gate over the whole plan.
            self.hydrate(skill)
        except ValueError as error:
            return str(error)
        return ""

    def _recursive_call(self, body: str) -> str:
        """Refuse a body that invokes another compiled skill."""
        for skill in self.list_skills():
            for phrase in skill.trigger_keys:
                if len(phrase) < 6:
                    continue
                if normalize(body) == phrase:
                    return f"a skill cannot call the skill '{skill.name}'"
                pattern = r"(?<![\w-])" + re.escape(phrase) + r"(?![\w-])"
                if re.search(CALL_VERBS + r"(?:\s+(?:the|that|it|my|your|a))?\s+" + pattern,
                             body, re.I):
                    return f"a skill cannot call the skill '{skill.name}'"
                if any(normalize(clause) == phrase for clause in split_clauses(body)):
                    return f"a skill cannot call the skill '{skill.name}'"
        return ""

    # -- teaching ---------------------------------------------------------
    def compile(self, name: str = "", instruction: str = "", *,
                dry_run: bool = False) -> SkillCompileResult:
        trigger, body = self._parse(name, instruction)
        if not trigger:
            return _refused("name the skill so it can be triggered")
        if len(trigger) > MAX_NAME_CHARS:
            return _refused("a skill name must be 64 characters or fewer")
        if not body:
            return _refused("teach the skill what to do")
        if self.gate is None or self.registry is None:
            return _refused(
                "a BlastGate with a watched-repository registry is required to compile a skill"
            )
        key = normalize(trigger)
        if not re.search(r"[A-Za-z0-9]", key):
            return _refused("a skill name needs real words")
        if _contains_secret_or_redaction(trigger) or HEX_SECRET.search(trigger):
            return _refused("secret-shaped text is refused")
        reason = self._recursive_call(body)
        if reason:
            return _refused(reason)

        built = self._build(key, body, origin=OWNER_TAUGHT, approved=True, use_count=0)
        if not built.ok:
            return built
        skill = built.skill
        if dry_run:
            return SkillCompileResult(True, skill, "verified (dry run - nothing was saved)")
        previous = self._skills.get(skill.skill_id)
        if previous is not None:
            skill = replace(skill, created_at=previous.created_at,
                            use_count=max(previous.use_count, skill.use_count))
        self._skills[skill.skill_id] = skill
        self._save()
        return SkillCompileResult(True, skill, f"compiled '{skill.name}' ({len(skill.steps)} steps)")

    def _build(self, key: str, body: str, *, origin: str, approved: bool,
               use_count: int) -> SkillCompileResult:
        if not body.strip():
            return _refused("teach the skill what to do")
        dag = compile_dag(body, self.registry)
        if dag is None or not dag.nodes:
            return _refused("I could not turn that into a plan")
        if any(node.op is Op.UNRESOLVED for node in dag.nodes):
            return _refused("one of those steps is not a grounded action")
        if len(dag.nodes) > MAX_STEPS:
            return _refused(
                f"a skill may hold at most six steps (this one has {len(dag.nodes)})"
            )
        try:
            steps = tuple(
                SkillStep(node.op.name, _storable(node.args), node.ring, node.raw_clause)
                for node in dag.nodes
            )
        except ValueError as error:
            return _refused(str(error))
        skill = CompiledSkill(
            skill_id=self._skill_id(key, steps),
            name=key,
            trigger_phrases=(key,),
            steps=steps,
            param_slots=self._param_slots(key, steps),
            max_risk_ring=max((step.ring for step in steps), default="R0"),
            created_at=round(time.time(), 3),
            use_count=max(0, int(use_count)),
            provenance_sha256="",
            origin=origin,
            approved=approved,
        )
        reason = self._verify(skill)
        if reason:
            return _refused(reason)
        return SkillCompileResult(True, self._attest(skill), "verified")

    @staticmethod
    def _attest(skill: CompiledSkill) -> CompiledSkill:
        """Stamp the canonical provenance digest onto the live record."""
        return replace(skill, provenance_sha256=skill.to_dict()["provenance_sha256"])

    @staticmethod
    def _skill_id(key: str, steps: tuple[SkillStep, ...]) -> str:
        payload = json.dumps(
            [key, [step.to_dict() for step in steps]], sort_keys=True, separators=(",", ":"),
            ensure_ascii=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8]

    @staticmethod
    def _param_slots(key: str, steps: tuple[SkillStep, ...]) -> dict[str, str]:
        placeholders = PLACEHOLDER.findall(key)
        if not placeholders:
            return {}
        available = set()
        for step in steps:
            available.update(step.args)
        slots: dict[str, str] = {}
        for placeholder in placeholders:
            slot_type = _slot_type(placeholder, available)
            if slot_type:
                slots[f"<{placeholder}>"] = slot_type
        return slots

    # -- lifecycle --------------------------------------------------------
    def list_skills(self) -> list[CompiledSkill]:
        return sorted(self._skills.values(), key=lambda skill: (skill.name, skill.skill_id))

    def match(self, utterance: str) -> CompiledSkill | None:
        wanted = normalize(utterance)
        if not wanted:
            return None
        for skill in self.list_skills():
            if not skill.approved:
                continue
            if wanted in skill.trigger_keys:
                return skill
        return None

    def hydrate(self, skill: CompiledSkill, *, params: dict | None = None) -> ActionDAG:
        """Build the live ActionDAG for a skill. Never executes anything."""
        requested: dict[str, str] = {}
        for slot, value in (params or {}).items():
            name = str(slot).strip()
            if name.startswith("<") and name.endswith(">"):
                name = name[1:-1]
            requested[normalize(name)] = "" if value is None else str(value).strip()
        nodes: list[PlanNode] = []
        for index, step in enumerate(skill.steps, 1):
            op = Op[step.op]
            args: dict[str, str | int | NodeRef] = {}
            for slot, value in step.args.items():
                if isinstance(value, str) and REF_VALUE.fullmatch(value):
                    args[slot] = NodeRef(value, "data")
                else:
                    args[slot] = value
            for placeholder, slot_type in skill.param_slots.items():
                live = requested.get(normalize(placeholder.strip("<>")))
                if not live:
                    continue
                if slot_type in args:
                    args[slot_type] = live
                elif slot_type == "repo" and op in REPO_OPS:
                    args[slot_type] = live
            nodes.append(PlanNode("$" + str(index), op, args, operator_ring(op), (), step.clause))
        for node in nodes:
            node.depends_on = tuple(
                dict.fromkeys(value.node_id for value in node.args.values()
                              if isinstance(value, NodeRef))
            )
        dag = ActionDAG(nodes, skill.name, 1.0)
        if self.gate is not None:
            verdicts = self.gate.audit_dag(dag)
            for verdict in verdicts:
                if verdict.status != "execute":
                    raise ValueError(
                        f"the live gate refuses a step of '{skill.name}': "
                        f"{verdict.reason or verdict.status}"
                    )
        return dag

    # -- routine mining ---------------------------------------------------
    def mine_repeated_routines(self, wake_episodes, *, threshold: int | None = None
                               ) -> list[CompiledSkill]:
        """Draft a routine the owner repeated. NEVER auto-activates it."""
        limit = self.threshold if threshold is None else max(1, int(threshold))
        groups: dict[str, list[dict]] = {}
        for row in wake_episodes or []:
            if not isinstance(row, dict) or not self._minable(row):
                continue
            key = normalize(row.get("utterance"))
            if key:
                groups.setdefault(key, []).append(row)
        drafts: list[CompiledSkill] = []
        for key, rows in sorted(groups.items()):
            if len(rows) < limit:
                continue
            body = self._routine_body(rows)
            built = self._build(key, body, origin=ROUTINE_MINED, approved=False,
                                use_count=len(rows))
            if not built.ok or built.skill is None:
                continue
            previous = self._skills.get(built.skill.skill_id)
            if previous is not None:
                built = SkillCompileResult(
                    True,
                    replace(built.skill, created_at=previous.created_at,
                            use_count=max(previous.use_count, built.skill.use_count)),
                    built.reason,
                )
            drafts.append(built.skill)
            self._skills[built.skill.skill_id] = built.skill
        if drafts:
            self._save()
        return drafts

    @staticmethod
    def _minable(row: dict) -> bool:
        if not row.get("verified") or not row.get("committed") or row.get("abstained"):
            return False
        if str(row.get("intent") or "").strip().casefold() in REFUSED_INTENTS:
            return False
        ring = str(row.get("ring") or "").strip().upper()
        if ring not in {"R0", "R1", "R2"}:
            return False
        if _clean(row.get("correction")) or _clean(row.get("self_repair")):
            return False
        if not _clean(row.get("dag_signature")):
            return False
        return bool(_clean(row.get("corpus_row")))

    @staticmethod
    def _routine_body(rows: list[dict]) -> str:
        counts: dict[str, int] = {}
        for row in rows:
            body = _clean(row.get("corpus_row"))
            if body:
                counts[body] = counts.get(body, 0) + 1
        return max(sorted(counts), key=lambda body: counts[body]) if counts else ""

    def approve_routine(self, name: str) -> bool:
        wanted = normalize(name)
        for skill in self.list_skills():
            if skill.approved:
                continue
            if wanted in skill.trigger_keys:
                self._skills[skill.skill_id] = replace(skill, approved=True)
                self._save()
                return True
        return False

    def forget(self, name: str) -> bool:
        wanted = normalize(name)
        for skill_id, skill in list(self._skills.items()):
            if wanted in skill.trigger_keys or wanted == normalize(skill.name):
                del self._skills[skill_id]
                self._save()
                return True
        return False

    # -- introspection ----------------------------------------------------
    def stats(self) -> dict:
        skills = self.list_skills()
        by_origin: dict[str, int] = {}
        for skill in skills:
            by_origin[skill.origin] = by_origin.get(skill.origin, 0) + 1
        return {
            "skills": len(skills),
            "approved": sum(1 for skill in skills if skill.approved),
            "drafts": sum(1 for skill in skills if not skill.approved),
            "by_origin": by_origin,
            "steps": sum(len(skill.steps) for skill in skills),
            "max_risk_ring": max((skill.max_risk_ring for skill in skills), default="R0"),
            "threshold": self.threshold,
            "bytes": self.path.stat().st_size if self.path.exists() else 0,
            "dropped": list(self._dropped),
            "dropped_tampered": sum(1 for item in self._dropped if item.get("tampered")),
            "write_errors": self.write_errors,
        }