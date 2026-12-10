"""Persistent personal memory for the self-built mind.

Five stores, all plain files under ``--mind-dir`` (default
``ProjectX_Bridge/.scratch/native_mind``, which is gitignored and never touches
Ring 0's ``brain/``):

    goals.json      what I am trying to finish
    notes.json      what the owner told me to remember
    aliases.json    learned nicknames and phrase meanings
    episodes.jsonl  what actually happened, in order
    corpus.jsonl    clean training rows for future local experiments

Every JSON write is atomic (temp file, ``fsync``, ``os.replace``) and carries a
SHA-256 digest so silent corruption is detectable rather than invisible.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import os
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

DEFAULT_DIR = Path(__file__).resolve().parents[1] / ".scratch" / "native_mind"

HEX_SECRET = re.compile(r"\b[0-9a-fA-F]{24,}\b")
REDACTED = "<REDACTED>"

STORE_SCHEMAS = {
    "goals": "xaip-native-goals-v1",
    "notes": "xaip-native-notes-v1",
    "aliases": "xaip-native-aliases-v1",
}


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (text or "").lower())


def _phrase_key(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9 ]+", " ", (text or "").lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def _tokens(text: str) -> list[str]:
    return [token for token in re.findall(r"[a-z0-9]+", (text or "").lower()) if len(token) >= 3]


def _prefix_equal(left: str, right: str) -> bool:
    shortest = min(len(left), len(right))
    return shortest >= 4 and left[:5] == right[:5]


def redact(text: str) -> str:
    """Strip anything that looks like a credential before it is ever stored."""
    return HEX_SECRET.sub(REDACTED, text or "")


@dataclass
class Goal:
    id: str
    title: str
    status: str = "active"
    priority: str = "normal"
    project: str = ""
    blocker: str = ""
    created_at: float = 0.0
    updated_at: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict) -> "Goal":
        allowed = {key: value[key] for key in cls.__dataclass_fields__ if key in value}
        return cls(**allowed)


@dataclass
class Note:
    id: str
    text: str
    tags: list[str] = field(default_factory=list)
    created_at: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict) -> "Note":
        allowed = {key: value[key] for key in cls.__dataclass_fields__ if key in value}
        return cls(**allowed)


@dataclass
class Alias:
    phrase: str
    meaning: str
    kind: str = "alias"
    created_at: float = 0.0
    hits: int = 0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict) -> "Alias":
        allowed = {key: value[key] for key in cls.__dataclass_fields__ if key in value}
        return cls(**allowed)


class NativeMemory:
    def __init__(self, mind_dir=None):
        self.mind_dir = Path(mind_dir) if mind_dir is not None else DEFAULT_DIR
        self.mind_dir.mkdir(parents=True, exist_ok=True)
        self._integrity_errors: list[str] = []
        self._goals: list[Goal] = []
        self._notes: list[Note] = []
        self._aliases: list[Alias] = []
        self._load_goals()
        self._load_notes()
        self._load_aliases()

    # -- atomic persistence ----------------------------------------------
    def _atomic_write(self, name: str, payload: dict) -> None:
        target = self.mind_dir / name
        temporary = target.with_suffix(target.suffix + ".tmp")
        data = json.dumps(payload, indent=1, sort_keys=True, ensure_ascii=True)
        with open(temporary, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)

    def _digest(self, items: list[dict]) -> str:
        canonical = json.dumps(items, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _save_store(self, name: str, items: list[dict]) -> None:
        self._atomic_write(
            f"{name}.json",
            {
                "schema": STORE_SCHEMAS[name],
                "digest": self._digest(items),
                "updated": round(time.time(), 3),
                "items": items,
            },
        )

    def _load_store(self, name: str) -> list[dict]:
        path = self.mind_dir / f"{name}.json"
        try:
            raw = path.read_text(encoding="utf-8")
        except OSError:
            return []
        try:
            payload = json.loads(raw)
        except ValueError:
            self._integrity_errors.append(f"{name}: unreadable")
            return []
        items = payload.get("items") if isinstance(payload, dict) else payload
        if not isinstance(items, list):
            self._integrity_errors.append(f"{name}: malformed")
            return []
        expected = payload.get("digest") if isinstance(payload, dict) else None
        if expected and expected != self._digest(items):
            self._integrity_errors.append(f"{name}: digest mismatch")
        return [item for item in items if isinstance(item, dict)]

    def _append_jsonl(self, name: str, row: dict) -> None:
        path = self.mind_dir / name
        with open(path, "a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def _read_jsonl(self, name: str) -> list[dict]:
        path = self.mind_dir / name
        rows: list[dict] = []
        try:
            with open(path, "r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        value = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(value, dict):
                        rows.append(value)
        except OSError:
            return []
        return rows

    # -- goals ------------------------------------------------------------
    def _load_goals(self) -> None:
        self._goals = []
        for item in self._load_store("goals"):
            try:
                self._goals.append(Goal.from_dict(item))
            except (TypeError, ValueError):
                continue

    def _save_goals(self) -> None:
        self._save_store("goals", [goal.to_dict() for goal in self._goals])

    def add_goal(
        self, title: str, priority: str = "normal", project: str = "", blocker: str = ""
    ) -> Goal:
        cleaned = (title or "").strip().rstrip(".")
        now = time.time()
        goal = Goal(
            id=uuid.uuid4().hex[:12],
            title=cleaned,
            status="active",
            priority=priority if priority in {"high", "normal", "low"} else "normal",
            project=project,
            blocker=blocker,
            created_at=now,
            updated_at=now,
        )
        self._goals.append(goal)
        self._save_goals()
        return goal

    def goals(self, status: str | None = None) -> list[Goal]:
        items = [goal for goal in self._goals if status is None or goal.status == status]
        order = {"high": 0, "normal": 1, "low": 2}
        return sorted(items, key=lambda goal: (order.get(goal.priority, 1), goal.created_at))

    def set_goal_status(self, goal_id: str, status: str) -> Goal | None:
        for goal in self._goals:
            if goal.id == goal_id:
                goal.status = status
                goal.updated_at = time.time()
                self._save_goals()
                return goal
        return None

    def _match_score(self, text: str, title: str) -> float:
        needle = _norm(text)
        target = _norm(title)
        if not needle or not target:
            return 0.0
        if target in needle or needle in target:
            return 1.0
        needle_tokens = _tokens(text)
        target_tokens = _tokens(title)
        # A shared version-like token ("v24" in v24.0.1) is a strong identifier.
        for token in target_tokens:
            if any(char.isdigit() for char in token) and any(
                token == other or _prefix_equal(token, other) for other in needle_tokens
            ):
                return 0.8
        ratio = difflib.SequenceMatcher(None, needle, target).ratio()
        shared = sum(
            1
            for token in target_tokens
            if any(_prefix_equal(token, other) for other in needle_tokens)
        )
        overlap = shared / len(target_tokens) if target_tokens else 0.0
        return max(ratio, overlap)

    def find_goal(self, text: str) -> Goal | None:
        """Match casual speech to a real goal title, conservatively."""
        if not (text or "").strip():
            return None
        best: tuple[float, Goal] | None = None
        for goal in self._goals:
            score = self._match_score(text, goal.title)
            if best is None or score > best[0]:
                best = (score, goal)
        if best is not None and best[0] >= 0.5:
            return best[1]
        return None

    # -- notes ------------------------------------------------------------
    def _load_notes(self) -> None:
        self._notes = []
        for item in self._load_store("notes"):
            try:
                self._notes.append(Note.from_dict(item))
            except (TypeError, ValueError):
                continue

    def _save_notes(self) -> None:
        self._save_store("notes", [note.to_dict() for note in self._notes])

    def add_note(self, text: str, tags=None) -> Note:
        note = Note(
            id=uuid.uuid4().hex[:12],
            text=(text or "").strip(),
            tags=list(tags or []),
            created_at=time.time(),
        )
        self._notes.append(note)
        self._save_notes()
        return note

    def notes(self) -> list[Note]:
        return sorted(self._notes, key=lambda note: note.created_at, reverse=True)

    # -- aliases ----------------------------------------------------------
    def _load_aliases(self) -> None:
        self._aliases = []
        for item in self._load_store("aliases"):
            try:
                self._aliases.append(Alias.from_dict(item))
            except (TypeError, ValueError):
                continue

    def _save_aliases(self) -> None:
        self._save_store("aliases", [alias.to_dict() for alias in self._aliases])

    def add_alias(self, phrase: str, meaning: str, kind: str = "alias") -> Alias:
        key = _phrase_key(phrase)
        for existing in self._aliases:
            if _phrase_key(existing.phrase) == key and existing.kind == kind:
                existing.meaning = meaning
                existing.created_at = time.time()
                self._save_aliases()
                return existing
        alias = Alias(
            phrase=(phrase or "").strip(),
            meaning=(meaning or "").strip(),
            kind="phrase" if kind == "phrase" else "alias",
            created_at=time.time(),
        )
        self._aliases.append(alias)
        self._save_aliases()
        return alias

    def aliases(self) -> list[Alias]:
        return sorted(self._aliases, key=lambda alias: alias.created_at, reverse=True)

    def alias_map(self) -> dict[str, str]:
        return {
            _phrase_key(alias.phrase): alias.meaning
            for alias in self._aliases
            if alias.kind == "alias"
        }

    def phrase_map(self) -> dict[str, str]:
        return {
            _phrase_key(alias.phrase): alias.meaning
            for alias in self._aliases
            if alias.kind == "phrase"
        }

    def phrase_for(
        self,
        text: str,
        *,
        threshold: float = 0.88,
        margin: float = 0.05,
        min_length: int = 6,
    ) -> str | None:
        """Resolve a learned phrase, tolerating a small typo.

        Exact matches always win. A fuzzy match needs a high ratio, a clear lead
        over the runner-up, and enough characters that a stray word cannot fire
        it by accident.
        """
        key = _phrase_key(text)
        if not key:
            return None
        table = self.phrase_map()
        exact = table.get(key)
        if exact is not None:
            return exact
        if len(key) < min_length or not table:
            return None

        scored = sorted(
            (
                (difflib.SequenceMatcher(None, key, phrase).ratio(), meaning)
                for phrase, meaning in table.items()
            ),
            key=lambda pair: pair[0],
            reverse=True,
        )
        best_score, best_meaning = scored[0]
        runner_up = scored[1][0] if len(scored) > 1 else 0.0
        if best_score >= threshold and (best_score - runner_up) >= margin:
            return best_meaning
        return None

    def apply_aliases(self, text: str) -> str:
        """Whole-word alias substitution, longest phrase first."""
        value = text or ""
        pairs = sorted(
            ((alias.phrase, alias.meaning) for alias in self._aliases if alias.kind == "alias"),
            key=lambda pair: len(pair[0]),
            reverse=True,
        )
        for phrase, meaning in pairs:
            if not phrase:
                continue
            pattern = re.compile(
                r"(?<![A-Za-z0-9_])" + re.escape(phrase) + r"(?![A-Za-z0-9_])", re.IGNORECASE
            )
            # A lambda keeps backslashes in the meaning from being read as
            # regex escapes ("\W", "\S") during substitution.
            value = pattern.sub(lambda _match, replacement=meaning: replacement, value)
        return value

    # -- episodes ---------------------------------------------------------
    def log_episode(self, **fields) -> dict:
        row = {
            "ts": round(time.time(), 3),
            "turn": fields.get("turn", 0),
            "utterance": redact(str(fields.get("utterance", ""))),
            "intent": fields.get("intent", ""),
            "ring": fields.get("ring", "R0"),
            "outcome": fields.get("outcome", ""),
            "executed": bool(fields.get("executed", False)),
            "tx_id": fields.get("tx_id"),
            "undone_tx_id": fields.get("undone_tx_id"),
            "window": fields.get("window", ""),
            "workspace": fields.get("workspace", ""),
        }
        self._append_jsonl("episodes.jsonl", row)
        return row

    def episodes(self, limit: int | None = None) -> list[dict]:
        rows = self._read_jsonl("episodes.jsonl")
        return rows[-limit:] if limit else rows

    # -- reflections ------------------------------------------------------
    def reflections(self, limit: int | None = None) -> list[dict]:
        """Wake-Sleep summaries, newest last (owned by ``wake_sleep.py``)."""
        rows = [
            item
            for item in self._load_store("reflections")
            if isinstance(item, dict) and item.get("summary")
        ]
        rows.sort(key=lambda item: item.get("timestamp", 0.0))
        return rows[-limit:] if limit else rows

    # -- training corpus --------------------------------------------------
    def log_corpus(
        self,
        utterance: str,
        intent: str,
        ring: str,
        reply: str,
        corrected: bool = False,
        *,
        verified: bool = False,
        outcome: str = "",
        tx_id: str | None = None,
    ) -> dict:
        row = {
            "ts": round(time.time(), 3),
            "utterance": redact(str(utterance)),
            "resolved_intent": intent,
            "ring": ring,
            "grounded_reply": redact(str(reply)),
            "user_corrected": bool(corrected),
            "verified": bool(verified),
            "outcome": outcome,
            "tx_id": tx_id,
        }
        self._append_jsonl("corpus.jsonl", row)
        return row

    def corpus(self, limit: int | None = None) -> list[dict]:
        rows = self._read_jsonl("corpus.jsonl")
        return rows[-limit:] if limit else rows

    # -- introspection ----------------------------------------------------
    def integrity(self) -> dict:
        report: dict[str, bool] = {}
        for name in STORE_SCHEMAS:
            path = self.mind_dir / f"{name}.json"
            if not path.exists():
                report[name] = True
                continue
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                items = payload.get("items", [])
                report[name] = payload.get("digest") == self._digest(items)
            except (OSError, ValueError):
                report[name] = False
        return report

    def stats(self) -> dict:
        return {
            "goals": len(self._goals),
            "active_goals": sum(1 for goal in self._goals if goal.status == "active"),
            "notes": len(self._notes),
            "aliases": len(self._aliases),
            "episodes": len(self._read_jsonl("episodes.jsonl")),
            "corpus": len(self._read_jsonl("corpus.jsonl")),
            "reflections": len(self.reflections()),
            "integrity_errors": len(self._integrity_errors),
        }

    def active_goals(self) -> list[Goal]:
        return self.goals("active")
