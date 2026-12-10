"""Autobiographical Wake-Sleep reflection for the self-built mind.

The cycle is deliberately small and inspectable:

* compress new episodes into wins, reversals and focus areas;
* notice stale goals and goals that a recent milestone probably finished;
* extract safe folder/file aliases from taught phrase pairs;
* keep a strict per-day interruption budget for proactive nudges.

Everything is local, deterministic under an injected clock, and persisted
atomically in ``<mind-dir>/reflections.json`` with a SHA-256 digest that
``NativeMemory.integrity`` can verify.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import uuid
from collections import Counter
from pathlib import Path

from xaip_bridge.native_memory import HEX_SECRET

SCHEMA = "xaip-native-reflections-v1"
DEFAULT_STALE_DAYS = 3.0

STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "to", "into", "in", "on", "at", "for",
    "of", "with", "my", "me", "i", "it", "that", "this", "is", "are", "was",
    "were", "be", "been", "just", "now", "then", "so", "please", "hey", "hi",
    "hello", "ok", "okay", "did", "do", "does", "done", "goal", "add", "set",
    "create", "new", "what", "which", "should", "focus", "today", "work",
    "working", "worked", "recent", "recently", "recent", "sessions", "session",
}

VERBS = {
    "copy", "duplicate", "move", "relocate", "shift", "drag", "transfer",
    "rename", "retitle", "back", "backup", "save", "throw", "make", "stage",
    "send", "put", "inspect", "peek", "look", "show", "display", "view",
    "read", "check", "see", "open", "preview", "list", "enumerate",
}

SAFE_MEANING_VERBS = {
    "copy", "duplicate", "move", "relocate", "shift", "drag", "transfer",
    "rename", "retitle", "back", "backup", "save", "throw", "stage", "put",
}

# Only real work can close a goal. Creating, querying or reflecting on a goal
# must never look like a milestone, even when its wording contains a cue verb.
MILESTONE_INTENTS = {
    "completion", "copy", "move", "rename", "report", "teach_phrase", "teach_alias",
}

DANGEROUS = re.compile(
    r"\b(?:delete|remove|erase|wipe|trash|nuke|purge|destroy|drop|rm|del|format|"
    r"fdisk|mkfs|kill|terminate|taskkill|run|exec|execute|powershell|pwsh|cmd|bash|shell)\b",
    re.I,
)
CUE = re.compile(
    r"\b(?:finished|finish|completed|complete|done|shipped|ship|pushed|push|"
    r"merged|merge|landed|delivered|wrapped|built|build)\b",
    re.I,
)
DEST_MARKER = re.compile(r"\b(?:into|to|in|inside)\s+(.+)$", re.I)
SIMPLE_NAME = re.compile(r"^[A-Za-z0-9._ -]{2,60}$")


def _epoch(value) -> float:
    if value is None:
        return time.time()
    if hasattr(value, "timestamp"):
        return float(value.timestamp())
    return float(value)


def _key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (value or "").lower())


def _norm(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (value or "").lower())


def _tokens(value: str) -> list[str]:
    return [token for token in re.findall(r"[a-z0-9]+", (value or "").lower()) if len(token) >= 2]


def _significant(value: str) -> list[str]:
    return [
        token
        for token in _tokens(value)
        if token not in STOPWORDS and token not in VERBS and len(token) >= 2
    ]


def _token_match(left: str, right: str) -> bool:
    if left == right:
        return True
    shortest = min(len(left), len(right))
    return shortest >= 4 and left[:5] == right[:5]


def _overlap(goal_tokens: list[str], episode_tokens: list[str]) -> tuple[float, int]:
    if not goal_tokens:
        return 0.0, 0
    matched = 0
    for token in goal_tokens:
        if any(_token_match(token, other) for other in episode_tokens):
            matched += 1
    return matched / len(goal_tokens), matched


def _summaries(value) -> list[dict]:
    return [item for item in (value or []) if isinstance(item, dict)]


class WakeSleep:
    def __init__(
        self,
        memory,
        registry=None,
        root=None,
        *,
        retriever=None,
        stale_days: float = DEFAULT_STALE_DAYS,
        clock=None,
    ):
        self.memory = memory
        self.registry = registry
        self.root = Path(root) if root is not None else Path(memory.mind_dir)
        self.retriever = retriever
        self.stale_days = max(0.0, float(stale_days))
        self.clock = clock or time.time
        self.path = Path(memory.mind_dir) / "reflections.json"
        self._items: list[dict] = []
        self._pending: list[dict] = []
        self._dismissed_aliases: list[dict] = []
        self._dismissed_nudges: list[str] = []
        self._last_index = 0
        self._integrity_errors: list[str] = []
        self.last_rejections: list[dict] = []
        self._load()

    # -- persistence ------------------------------------------------------
    def _digest_items(self, items: list[dict]) -> str:
        canonical = json.dumps(items, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _state_body(self) -> dict:
        return {
            "last_reflected_episode_index": self._last_index,
            "dismissed_nudges": self._dismissed_nudges,
            "items": self._items,
            "pending_alias_candidates": self._pending,
            "dismissed_alias_candidates": self._dismissed_aliases,
        }

    def _state_digest(self) -> str:
        canonical = json.dumps(self._state_body(), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _save(self) -> None:
        payload = {
            "schema": SCHEMA,
            "digest": self._digest_items(self._items),
            "state_digest": self._state_digest(),
            "updated": round(time.time(), 3),
            **self._state_body(),
        }
        target = self.path
        temporary = target.with_suffix(target.suffix + ".tmp")
        data = json.dumps(payload, indent=1, sort_keys=True, ensure_ascii=True)
        with open(temporary, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)

    def _load(self) -> None:
        try:
            raw = self.path.read_text(encoding="utf-8")
        except OSError:
            return
        try:
            payload = json.loads(raw)
        except ValueError:
            self._integrity_errors.append("reflections: unreadable")
            return
        if not isinstance(payload, dict):
            self._integrity_errors.append("reflections: malformed")
            return
        items = payload.get("items", [])
        if not isinstance(items, list):
            self._integrity_errors.append("reflections: malformed items")
            items = []
        expected = payload.get("digest")
        if expected and expected != self._digest_items(items):
            self._integrity_errors.append("reflections: digest mismatch")
        self._items = [item for item in items if isinstance(item, dict)]
        self._pending = _summaries(payload.get("pending_alias_candidates"))
        self._dismissed_aliases = _summaries(payload.get("dismissed_alias_candidates"))
        dismissed = payload.get("dismissed_nudges", [])
        self._dismissed_nudges = [str(item) for item in dismissed if isinstance(item, str)]
        try:
            self._last_index = max(0, int(payload.get("last_reflected_episode_index", 0)))
        except (TypeError, ValueError):
            self._last_index = 0
        expected_state = payload.get("state_digest")
        if expected_state and expected_state != self._state_digest():
            self._integrity_errors.append("reflections: state digest mismatch")

    # -- A. digest --------------------------------------------------------
    def run_reflection(self, memory=None, registry=None, now=None) -> dict:
        memory = memory or self.memory
        if registry is not None:
            self.registry = registry
        now_epoch = _epoch(now)
        episodes = memory.episodes()
        start = min(self._last_index, len(episodes))
        new_rows = episodes[start:]

        reversed_actions: set[int] = set()
        undo_by_action: dict[int, int] = {}
        action_stack: list[int] = []
        for index, row in enumerate(episodes):
            utterance = str(row.get("utterance", ""))
            is_undo = str(row.get("intent", "")) == "undo" or bool(
                re.match(r"^\s*(?:undo|revert|roll ?back)\b", utterance, re.I)
            )
            if is_undo:
                if row.get("executed") and action_stack:
                    action_index = action_stack.pop()
                    reversed_actions.add(action_index)
                    undo_by_action[action_index] = index
                continue
            if row.get("executed") and str(row.get("ring", "")) == "R2":
                action_stack.append(index)

        def entry(row: dict) -> dict:
            return {
                "utterance": str(row.get("utterance", "")),
                "intent": str(row.get("intent", "")),
                "ring": str(row.get("ring", "R0")),
                "tx_id": row.get("tx_id"),
                "ts": row.get("ts", 0.0),
            }

        wins: list[dict] = []
        reversals: list[dict] = []
        for index, row in enumerate(episodes):
            if index < start:
                continue
            utterance = str(row.get("utterance", ""))
            intent = str(row.get("intent", ""))
            if intent == "undo" or re.match(r"^\s*(?:undo|revert|roll ?back)\b", utterance, re.I):
                continue
            if not row.get("executed"):
                continue
            if str(row.get("ring", "")) == "R2" and index not in reversed_actions:
                wins.append(entry(row))
            elif intent == "completion" and index not in reversed_actions:
                wins.append(entry(row))
        for action_index, undo_index in sorted(undo_by_action.items()):
            if action_index < start and undo_index < start:
                continue
            action = episodes[action_index]
            undo = episodes[undo_index]
            reversals.append(
                {
                    "utterance": str(action.get("utterance", "")),
                    "undo_utterance": str(undo.get("utterance", "")),
                    "intent": str(action.get("intent", "")),
                    "tx_id": action.get("tx_id"),
                    "ts": action.get("ts", 0.0),
                }
            )

        if new_rows:
            window_start = 0.0 if not self._items else float(self._items[-1].get("timestamp", 0.0))
        elif self._items:
            window_start = float(self._items[-1].get("timestamp", 0.0))
        else:
            window_start = 0.0
        learned_count = sum(
            1
            for alias in memory.aliases()
            if window_start <= float(alias.created_at or 0.0) <= now_epoch
        )
        active_snapshot = [
            {"id": goal.id, "title": goal.title, "priority": goal.priority}
            for goal in memory.active_goals()[:8]
        ]
        focus_counter: Counter = Counter()
        for row in new_rows:
            for token in _significant(str(row.get("utterance", ""))):
                focus_counter[token] += 1
        for goal in memory.active_goals()[:8]:
            for token in _significant(goal.title):
                focus_counter[token] += 1
        top_focus = [token for token, _ in focus_counter.most_common(4)]

        if new_rows:
            summary = (
                f"Across {len(new_rows)} recent turn{'s' if len(new_rows) != 1 else ''}: "
                f"{len(wins)} win{'s' if len(wins) != 1 else ''}, "
                f"{len(reversals)} reversal{'s' if len(reversals) != 1 else ''}, "
                f"{learned_count} new rule{'s' if learned_count != 1 else ''}."
            )
            if top_focus:
                summary += " Focus: " + ", ".join(top_focus) + "."
            item = {
                "id": "refl-" + uuid.uuid4().hex[:10],
                "timestamp": round(now_epoch, 3),
                "episode_start": start,
                "episode_end": len(episodes),
                "new_episodes": len(new_rows),
                "wins": wins[:6],
                "reversals": reversals[:6],
                "win_count": len(wins),
                "reversal_count": len(reversals),
                "learned_count": learned_count,
                "active_goals_snapshot": active_snapshot,
                "top_focus_areas": top_focus,
                "summary": summary[:320],
            }
            self._items.append(item)
            self._last_index = len(episodes)
        elif self._items:
            item = dict(self._items[-1])
            summary = "No new episodes since the last reflection. " + str(item.get("summary", ""))
            item["summary"] = summary[:320]
        else:
            item = {
                "id": "",
                "timestamp": round(now_epoch, 3),
                "episode_start": 0,
                "episode_end": 0,
                "new_episodes": 0,
                "wins": [],
                "reversals": [],
                "win_count": 0,
                "reversal_count": 0,
                "learned_count": 0,
                "active_goals_snapshot": active_snapshot,
                "top_focus_areas": top_focus,
                "summary": "I haven't logged any turns yet, so there is no autobiography to compress.",
            }

        promoted = self.extract_alias_candidates(memory=memory)
        self._save()
        if self.retriever is not None:
            try:
                self.retriever.refresh()
            except Exception:  # noqa: BLE001 - reflection must never break a turn
                pass

        return {
            "item": item,
            "new_episodes": len(new_rows),
            "wins": item.get("wins", []),
            "reversals": item.get("reversals", []),
            "win_count": item.get("win_count", 0),
            "reversal_count": item.get("reversal_count", 0),
            "learned_count": learned_count,
            "active_goals_snapshot": active_snapshot,
            "top_focus_areas": top_focus,
            "summary": item.get("summary", ""),
            "unchanged": not bool(new_rows),
            "stale_goals": self.stale_goals(now=now_epoch),
            "likely_completed": self.likely_completed(now=now_epoch),
            "alias_candidates": [dict(item) for item in self._pending],
            "promoted_aliases": promoted,
            "corpus": self.corpus_stats(memory=memory),
        }

    # -- B. drift --------------------------------------------------------
    def stale_goals(self, now=None) -> list[dict]:
        now_epoch = _epoch(now)
        rows: list[dict] = []
        for goal in self.memory.active_goals():
            last = max(float(goal.updated_at or 0.0), float(goal.created_at or 0.0))
            days = max(0.0, now_epoch - last) / 86400.0
            if days >= self.stale_days:
                rows.append(
                    {
                        "id": goal.id,
                        "title": goal.title,
                        "priority": goal.priority,
                        "days": round(days, 1),
                        "text": (
                            f"'{goal.title}' has been active for {days:.0f} day"
                            f"{'s' if days != 1 else ''} without movement - still real?"
                        ),
                    }
                )
        rows.sort(key=lambda item: (-item["days"], item["title"]))
        return rows

    def likely_completed(self, now=None, scan: int = 80) -> list[dict]:
        now_epoch = _epoch(now)
        episodes = self.memory.episodes(limit=scan)
        rows: list[dict] = []
        for goal in self.memory.active_goals():
            if goal.status != "active":
                continue
            goal_tokens = _significant(goal.title)
            best: tuple[float, int, dict] | None = None
            for index, episode in enumerate(episodes):
                timestamp = float(episode.get("ts", 0.0) or 0.0)
                if timestamp and timestamp < float(goal.created_at or 0.0) - 1.0:
                    continue
                intent = str(episode.get("intent", ""))
                if intent not in MILESTONE_INTENTS:
                    continue
                if not episode.get("executed"):
                    continue
                utterance = str(episode.get("utterance", ""))
                outcome = str(episode.get("outcome", ""))
                if not CUE.search(utterance + " " + outcome):
                    continue
                episode_tokens = _significant(utterance)
                score, matched = _overlap(goal_tokens, episode_tokens)
                if _norm(goal.title) and _norm(goal.title) in _norm(utterance):
                    score = 1.0
                    matched = max(matched, len(goal_tokens))
                distinctive = any(
                    len(token) >= 4 or any(char.isdigit() for char in token)
                    for token in goal_tokens
                )
                if score >= 0.72 and matched >= 2 and distinctive:
                    if best is None or score >= best[0]:
                        best = (score, index, episode)
            if best is None:
                continue
            score, index, episode = best
            rows.append(
                {
                    "id": goal.id,
                    "title": goal.title,
                    "episode": str(episode.get("utterance", "")),
                    "episode_index": index,
                    "confidence": round(score, 3),
                    "text": f"Looks like you finished '{goal.title}' - want me to mark it done?",
                }
            )
        rows.sort(key=lambda item: -item["confidence"])
        return rows

    # -- C. slot generalization ------------------------------------------
    def _verify_target(self, target: str) -> tuple[bool, str, str]:
        cleaned = (target or "").strip().strip("\"'").strip()
        if not cleaned or not SIMPLE_NAME.match(cleaned):
            return False, "", "target is not a simple local name"
        if cleaned in {".", ".."} or ".." in Path(cleaned).parts:
            return False, "", "target contains traversal"
        if re.match(r"^[A-Za-z]:", cleaned):
            return False, "", "target is an absolute path"
        if DANGEROUS.search(cleaned):
            return False, "", "target contains a destructive or shell token"
        root = self.root
        if root is None or not Path(root).is_dir():
            return False, "", "no verified local workspace root"
        candidate = Path(root) / cleaned
        if not candidate.exists():
            # Windows is case-insensitive, other platforms may not be.
            try:
                for child in Path(root).iterdir():
                    if child.name.lower() == cleaned.lower():
                        candidate = child
                        break
            except OSError:
                pass
        if not candidate.exists():
            return False, "", "target does not exist in the active workspace"
        try:
            resolved = candidate.resolve()
            root_resolved = Path(root).resolve()
            if not (resolved == root_resolved or resolved.is_relative_to(root_resolved)):
                return False, "", "target resolves outside the active workspace"
        except (OSError, ValueError):
            return False, "", "target could not be resolved safely"
        return True, cleaned, ""

    def _candidate_pair(self, phrase: str, meaning: str) -> tuple[dict | None, str]:
        first = (meaning or "").strip().split()
        if not first or first[0].lower() not in SAFE_MEANING_VERBS:
            return None, "meaning is not a safe copy/move/rename action"
        destination = DEST_MARKER.search(meaning or "")
        if destination is None:
            return None, "meaning has no destination slot"
        target_text = destination.group(1)
        phrase_destination = DEST_MARKER.search(phrase or "")
        if phrase_destination is None:
            return None, "phrase has no destination slot"
        alias_text = phrase_destination.group(1).strip().strip("\"'")
        alias_text = re.sub(r"^(?:the|my|our)\s+", "", alias_text, flags=re.I).strip()
        if not alias_text or not SIMPLE_NAME.match(alias_text):
            return None, "alias is not a simple spoken name"
        if DANGEROUS.search(alias_text):
            return None, "alias contains a destructive or shell token"
        ok, target, reason = self._verify_target(target_text)
        if not ok:
            return None, reason
        left = phrase[: phrase_destination.start()]
        left_tokens = _significant(left)
        source_tokens = _significant(meaning[: destination.start()])
        shared = sum(
            1 for token in left_tokens if any(_token_match(token, other) for other in source_tokens)
        )
        if shared < 1:
            return None, "phrase does not structurally align with the taught action"
        if _key(alias_text) == _key(target):
            return None, "alias is already the target name"
        if _token_similar(alias_text, target):
            return None, "alias is already close to the target name"
        existing = self.memory.alias_map().get(_key(alias_text))
        if existing is not None:
            if _key(existing) == _key(target):
                return None, "alias already learned"
            return None, "alias already means something else"
        return (
            {
                "alias": alias_text,
                "target": target,
                "phrases": [phrase],
                "count": 1,
                "verified": True,
                "status": "pending",
                "created_at": round(self.clock(), 3),
            },
            "",
        )

    def extract_alias_candidates(self, memory=None) -> list[dict]:
        memory = memory or self.memory
        self.last_rejections = []
        promoted: list[dict] = []
        for phrase, meaning in memory.phrase_map().items():
            candidate, reason = self._candidate_pair(phrase, meaning)
            if candidate is None:
                if reason:
                    self.last_rejections.append({"phrase": phrase, "reason": reason})
                continue
            key = (_key(candidate["alias"]), _key(candidate["target"]))
            existing = next(
                (
                    item
                    for item in self._pending
                    if (_key(item.get("alias", "")), _key(item.get("target", ""))) == key
                ),
                None,
            )
            if existing is None:
                self._pending.append(candidate)
                existing = candidate
            else:
                phrases = list(existing.get("phrases") or [])
                if phrase not in phrases:
                    phrases.append(phrase)
                existing["phrases"] = phrases
                existing["count"] = len(phrases)
                existing["verified"] = bool(existing.get("verified"))
                existing["status"] = "pending"
            if int(existing.get("count", 0)) >= 2 and existing.get("verified"):
                if self._promote(existing):
                    promoted.append(dict(existing))
        return promoted

    def _promote(self, candidate: dict) -> bool:
        # Re-verify the concrete target immediately before writing anything into
        # aliases.json; the candidate may have been loaded from disk.
        alias = str(candidate.get("alias", "")).strip()
        if not SIMPLE_NAME.match(alias) or alias in {".", ".."} or ".." in Path(alias).parts:
            self.last_rejections.append(
                {"alias": alias, "reason": "alias is not a simple local spoken name"}
            )
            return False
        ok_target, clean_target, reason = self._verify_target(candidate.get("target", ""))
        if not ok_target or DANGEROUS.search(alias):
            self.last_rejections.append(
                {"alias": alias, "reason": reason or "unsafe candidate"}
            )
            return False
        self.memory.add_alias(alias, clean_target, kind="alias")
        key = (_key(candidate["alias"]), _key(candidate["target"]))
        self._pending = [
            item
            for item in self._pending
            if (_key(item.get("alias", "")), _key(item.get("target", ""))) != key
        ]
        return True

    def pending_alias_candidates(self) -> list[dict]:
        return [dict(item) for item in self._pending]

    def approve_alias(self, alias: str | None = None) -> dict | None:
        if not self._pending:
            return None
        candidate = None
        if alias:
            wanted = _key(alias)
            candidate = next(
                (item for item in self._pending if _key(item.get("alias", "")) == wanted),
                None,
            )
        if candidate is None and alias is None:
            candidate = sorted(
                self._pending, key=lambda item: (-int(item.get("count", 0)), str(item.get("alias")))
            )[0]
        if candidate is None:
            return None
        if not self._promote(candidate):
            return None
        self._save()
        if self.retriever is not None:
            try:
                self.retriever.refresh()
            except Exception:  # noqa: BLE001
                pass
        return dict(candidate)

    def dismiss_alias(self, alias: str) -> bool:
        wanted = _key(alias)
        for index, item in enumerate(self._pending):
            if _key(item.get("alias", "")) == wanted:
                removed = self._pending.pop(index)
                removed["dismissed_at"] = round(self.clock(), 3)
                self._dismissed_aliases.append(removed)
                self._save()
                return True
        return False

    # -- D. corpus --------------------------------------------------------
    def corpus_stats(self, memory=None) -> dict:
        memory = memory or self.memory
        rows = memory.corpus()
        intents = {str(row.get("resolved_intent", "")) for row in rows}
        intents.discard("")
        rings = {"R0": 0, "R1": 0, "R2": 0, "R3": 0}
        leaks = 0
        for row in rows:
            ring = str(row.get("ring", "R0"))
            rings[ring] = rings.get(ring, 0) + 1
            for field in ("utterance", "grounded_reply"):
                if HEX_SECRET.search(str(row.get(field, ""))):
                    leaks += 1
        return {
            "total_turns": len(rows),
            "unique_intents": len(intents),
            "taught_rules": len(memory.aliases()),
            "phrases": len(memory.phrase_map()),
            "rings": rings,
            "hex_secret_leaks": leaks,
            "clean": leaks == 0,
        }

    # -- interruption budget ---------------------------------------------
    @staticmethod
    def _day(now_epoch: float) -> str:
        return time.strftime("%Y-%m-%d", time.localtime(now_epoch))

    def _is_dismissed(self, key: str, now_epoch: float) -> bool:
        return f"{self._day(now_epoch)}|{key}" in self._dismissed_nudges

    def actionable(self, now=None, registry=None, include_repos: bool = True) -> list[dict]:
        now_epoch = _epoch(now)
        registry = registry or self.registry
        rows: list[dict] = []
        likely = self.likely_completed(now=now_epoch)
        likely_ids = {item["id"] for item in likely}
        for item in likely:
            rows.append(
                {"key": f"complete:{item['id']}", "kind": "likely_complete", "text": item["text"]}
            )
        for item in self.stale_goals(now=now_epoch):
            if item["id"] in likely_ids:
                continue
            rows.append(
                {"key": f"stale:{item['id']}", "kind": "stale_goal", "text": item["text"]}
            )
        for item in self._pending:
            if not item.get("verified"):
                continue
            rows.append(
                {
                    "key": f"alias:{_key(item.get('alias', ''))}:{_key(item.get('target', ''))}",
                    "kind": "alias",
                    "text": (
                        f"I can generalize '{item.get('alias')}' to "
                        f"'{item.get('target')}' - say approve alias."
                    ),
                }
            )
        if include_repos and registry is not None:
            try:
                snapshots = registry.inspect_all()
            except Exception:  # noqa: BLE001 - a bad repo never breaks a nudge
                snapshots = []
            for snapshot in snapshots:
                if not snapshot.get("available") or snapshot.get("kind") != "git":
                    continue
                if snapshot.get("dirty_count", 0) <= 0:
                    continue
                rows.append(
                    {
                        "key": f"dirty:{_key(snapshot['name'])}",
                        "kind": "dirty_repo",
                        "text": (
                            f"{snapshot['name']} has {snapshot['dirty_count']} uncommitted "
                            f"change{'s' if snapshot['dirty_count'] != 1 else ''} - say /repos "
                            "for the live table."
                        ),
                    }
                )
        return [row for row in rows if not self._is_dismissed(row["key"], now_epoch)]

    def brief(self, now=None, registry=None) -> str:
        rows = self.actionable(now=now, registry=registry)
        if not rows:
            return ""
        return ("Check-in: " + rows[0]["text"])[:240]

    def dismiss(self, key: str, now=None) -> None:
        now_epoch = _epoch(now)
        entry = f"{self._day(now_epoch)}|{key}"
        if entry not in self._dismissed_nudges:
            self._dismissed_nudges.append(entry)
        cutoff = now_epoch - 14 * 86400
        self._dismissed_nudges = [
            item
            for item in self._dismissed_nudges
            if _entry_epoch(item) >= cutoff
        ]
        self._save()

    def snooze(self, now=None, registry=None) -> int:
        rows = self.actionable(now=now, registry=registry)
        for row in rows:
            self.dismiss(row["key"], now=now)
        return len(rows)

    def dismissed_nudges(self) -> list[str]:
        return list(self._dismissed_nudges)

    # -- introspection ----------------------------------------------------
    def reflection_items(self) -> list[dict]:
        return [dict(item) for item in self._items]

    def latest_reflection(self) -> dict | None:
        return dict(self._items[-1]) if self._items else None

    def integrity(self) -> dict:
        if not self.path.exists():
            return {"reflections": True}
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            return {
                "reflections": payload.get("digest")
                == self._digest_items(payload.get("items", []))
            }
        except (OSError, ValueError):
            return {"reflections": False}

    def stats(self) -> dict:
        return {
            "reflections": len(self._items),
            "last_reflected_episode_index": self._last_index,
            "pending_aliases": len(self._pending),
            "dismissed_nudges": len(self._dismissed_nudges),
            "integrity_errors": len(self._integrity_errors),
        }


def _entry_epoch(entry: str) -> float:
    try:
        day = entry.split("|", 1)[0]
        return time.mktime(time.strptime(day, "%Y-%m-%d"))
    except (ValueError, IndexError):
        return 0.0


def _token_similar(alias: str, target: str) -> bool:
    left = _norm(alias)
    right = _norm(Path(target).stem)
    if not left or not right:
        return False
    if left == right:
        return True
    shortest = min(len(left), len(right))
    return shortest >= 4 and left[:5] == right[:5]


def run_reflection(memory, registry=None, now=None, *, root=None, retriever=None):
    """Module-level convenience used by callers that do not keep an engine."""
    engine = WakeSleep(memory, registry=registry, root=root, retriever=retriever)
    return engine.run_reflection(memory, registry=registry, now=now)
