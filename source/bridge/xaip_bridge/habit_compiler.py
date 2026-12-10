"""Online habit crystallization: System 2 work distilled into System 1 reflex.

A verified Cortex-assisted resolution is logged as ``phrase -> canonical action``.
Two verified successes are enough to teach Ring 0 and register a local reflex, so
the third occurrence costs a dictionary lookup instead of a language model.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parents[1] / ".scratch" / "habits.json"
TEACH_THRESHOLD = 2
NOISE = re.compile(r"[^a-z0-9 ]+")
SPACE = re.compile(r"\s+")

# Ring 0's phrase teacher only accepts deterministic, slot-bound XAIP commands.
# Offering it a workspace command is refused AND still burns a bounded proposal
# slot, which can eventually lock /api/projectx out entirely. So: never ask.
TEACHABLE_VERBS = {"ask"}


def is_teachable(command: str) -> bool:
    """True only for command families Ring 0 can actually learn."""
    parts = (command or "").strip().split()
    if not parts:
        return False
    return parts[0].lower() in TEACHABLE_VERBS


@dataclass
class Habit:
    phrase: str
    canonical_command: str
    intent: str
    sample: str = ""
    count: int = 1
    crystallized: bool = False
    attempted: bool = False
    taught: bool = False
    taught_reason: str = ""
    first_seen: float = 0.0
    last_seen: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict) -> "Habit":
        allowed = {key: value[key] for key in cls.__dataclass_fields__ if key in value}
        return cls(**allowed)


class HabitCompiler:
    def __init__(self, path=None, teach_threshold: int = TEACH_THRESHOLD):
        self.path = Path(path) if path is not None else DEFAULT_PATH
        self.teach_threshold = max(1, int(teach_threshold))
        self._habits: dict[str, Habit] = {}
        self._load()

    # -- normalization ---------------------------------------------------
    @staticmethod
    def normalize(text: str) -> str:
        cleaned = NOISE.sub(" ", (text or "").lower())
        return SPACE.sub(" ", cleaned).strip()

    # -- persistence -----------------------------------------------------
    def _load(self) -> None:
        try:
            raw = self.path.read_text(encoding="utf-8")
        except OSError:
            return
        try:
            data = json.loads(raw)
        except ValueError:
            return
        entries = data.get("habits", []) if isinstance(data, dict) else data
        for entry in entries or []:
            if not isinstance(entry, dict):
                continue
            try:
                habit = Habit.from_dict(entry)
            except (TypeError, ValueError):
                continue
            if habit.phrase:
                self._habits[habit.phrase] = habit

    def _save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "schema": "xaip-bridge-habits-v1",
                "updated": round(time.time(), 3),
                "habits": [habit.to_dict() for habit in self.all()],
            }
            self.path.write_text(
                json.dumps(payload, indent=1, ensure_ascii=True), encoding="utf-8"
            )
        except OSError:
            pass

    # -- lifecycle -------------------------------------------------------
    def observe(
        self,
        phrase: str,
        canonical_command: str,
        intent: str,
        *,
        verified: bool = True,
    ) -> Habit:
        key = self.normalize(phrase)
        now = time.time()
        habit = self._habits.get(key)
        if habit is None:
            habit = Habit(
                phrase=key,
                canonical_command=canonical_command,
                intent=intent,
                sample=(phrase or "").strip(),
                count=1,
                first_seen=now,
                last_seen=now,
            )
            self._habits[key] = habit
        else:
            if verified:
                habit.count += 1
            habit.canonical_command = canonical_command or habit.canonical_command
            habit.intent = intent or habit.intent
            habit.last_seen = now
        if habit.count >= self.teach_threshold:
            habit.crystallized = True
        self._save()
        return habit

    def lookup(self, text: str) -> Habit | None:
        habit = self._habits.get(self.normalize(text))
        if habit is None or not habit.crystallized:
            return None
        return habit

    def pending_teach(self) -> list[Habit]:
        return [
            habit
            for habit in self.all()
            if habit.crystallized and not habit.attempted
        ]

    def crystallize_pending(self, client) -> list[Habit]:
        """Offer every crystallized-but-untaught habit to Ring 0, honestly.

        Ring 0's phrase teacher only accepts deterministic, slot-bound XAIP
        commands; a workspace command like ``copy a into b`` is refused. The
        local reflex is registered either way, and ``taught`` reports what the
        kernel actually accepted rather than what we hoped it would.
        """
        if client is None:
            return []
        accepted: list[Habit] = []
        changed = False
        for habit in self.pending_teach():
            if not is_teachable(habit.canonical_command):
                # Workspace habits live purely in the local reflex ledger.
                habit.attempted = True
                habit.taught = False
                habit.taught_reason = (
                    "local reflex only - Ring 0 teaches deterministic ask commands"
                )
                changed = True
                continue
            try:
                response = client.teach_phrase(habit.sample or habit.phrase, habit.canonical_command)
            except Exception as error:  # noqa: BLE001 - a failed lesson must not break a turn
                habit.taught_reason = f"transport: {type(error).__name__}"
                changed = True
                continue
            ok, reason = _acceptance(response)
            habit.attempted = True
            habit.taught = ok
            habit.taught_reason = reason
            changed = True
            if ok:
                accepted.append(habit)
        if changed:
            self._save()
        return accepted

    # -- introspection ---------------------------------------------------
    def all(self) -> list[Habit]:
        return sorted(
            self._habits.values(), key=lambda item: (-item.count, item.phrase)
        )

    def stats(self) -> dict:
        habits = self.all()
        return {
            "observed": len(habits),
            "crystallized": sum(1 for habit in habits if habit.crystallized),
            "taught": sum(1 for habit in habits if habit.taught),
            "refused": sum(
                1 for habit in habits if habit.attempted and not habit.taught
            ),
            "threshold": self.teach_threshold,
        }

    def forget(self, phrase: str) -> bool:
        removed = self._habits.pop(self.normalize(phrase), None)
        if removed is not None:
            self._save()
        return removed is not None


def _acceptance(response) -> tuple[bool, str]:
    """Read what Ring 0 actually did with a taught phrase."""
    if not isinstance(response, dict):
        return False, "non-json response"
    if "accepted" in response:
        ok = bool(response.get("accepted"))
        reason = ""
        if not ok:
            for item in response.get("results") or []:
                if isinstance(item, dict) and item.get("reason"):
                    reason = str(item["reason"])
                    break
        return ok, reason or ("" if ok else "rejected")
    if "rejected" in response:
        ok = not bool(response.get("rejected"))
        return ok, str(response.get("reason") or ("" if ok else "rejected"))
    status = str(response.get("status") or "").lower()
    if status in {"ok", "success", "completed", "planned", "taught", "accepted"}:
        return True, f"status:{status}"
    if response.get("success") is True:
        return True, "success"
    return False, "unrecognised response"
