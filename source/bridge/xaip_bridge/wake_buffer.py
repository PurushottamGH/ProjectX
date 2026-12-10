"""Wake: the redacted, verified record of what actually happened this session.

The buffer is the only input Sleep may learn from. Every row is written after
three shared guards run, in this order:

1. a secret-semantics check on the utterance and the canonical command text,
   reusing ``p1_memory_union._contains_secret_or_redaction`` plus the shared
   ``native_memory.redact`` hex masking;
2. a receipt check - a committed execution with no Ring 0 / Mind receipt is
   unverified, so it can never become a training target;
3. the hard-refusal and malformed-signature checks, so a turn the safety stack
   blocked never reaches the curriculum.

Storage is a single JSONL file under the Ring 1 mind directory, appended with
flush + fsync and compacted to a rolling window so a long session cannot grow
the file without bound. Nothing here is ever written under Ring 0.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from xaip_bridge.blast_gate import HARD_REFUSED
from xaip_bridge.native_memory import REDACTED, redact
from xaip_bridge.p1_memory_union import _canonical_sha256, _contains_secret_or_redaction
from xaip_bridge.workspace_policy import overlaps_kernel

# A dag signature is the first eight characters of a sha256 over ops+args.
_SHA8 = re.compile(r"[0-9a-f]{8}")
_SHA64 = re.compile(r"[0-9a-fA-F]{64}")
# A neutral stand-in for a masked token, used only to separate "this turn names
# a secret source" from "this turn merely contains a hex-shaped token".
_NEUTRAL = "the value"
_EXTRA_SECRET_RE = (
    re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{8,}"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{12,}"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9\-]{8,}"),
    re.compile(r"\b(?:sk|rk)_live_[A-Za-z0-9]{8,}"),
    re.compile(r"https?://[^\s/:@]+:[^\s/@]+@[^\s/]+", re.I),
)
MAX_EPISODES = 512


@dataclass(frozen=True)
class WakeEpisode:
    """One observed turn, already secret-redacted on every free-text field."""

    episode_id: str          # stable sha8 over the canonical record
    ts: float
    utterance: str           # ALREADY secret-redacted (see admit order)
    intent: str              # routing label (copy|move|inspect|list|...|abstain)
    routing_source: str      # exact|rules|neural|habit|skill
    confidence: float
    abstained: bool
    committed: bool          # executed and status == "ok"
    tx_id: str | None
    ring: str                # "R0".."R3" (result ring)
    corpus_row: str          # canonical command text, "" if none
    dag_signature: str       # sha8 over ops+args, "" if malformed/absent
    correction: str          # owner correction text, "" if none
    self_repair: str         # our self-correction text, "" if none
    pushback_accepted: bool | None
    taught_skill: str        # skill_id when executed from a compiled skill, else ""
    provenance_sha256: str   # 64-hex of the Ring 0 / Mind record; "" when none
    verified: bool           # True ONLY for verified executions - the only targets
    voice_cadence: str = ""
    voice_feedback: str = ""
    response_style: str = ""
    target_channel: str = ""

    def to_dict(self) -> dict:
        return {
            "episode_id": self.episode_id,
            "ts": round(float(self.ts), 6),
            "utterance": self.utterance,
            "intent": self.intent,
            "routing_source": self.routing_source,
            "confidence": round(float(self.confidence), 6),
            "abstained": bool(self.abstained),
            "committed": bool(self.committed),
            "tx_id": self.tx_id,
            "ring": self.ring,
            "corpus_row": self.corpus_row,
            "dag_signature": self.dag_signature,
            "correction": self.correction,
            "self_repair": self.self_repair,
            "pushback_accepted": self.pushback_accepted,
            "taught_skill": self.taught_skill,
            "provenance_sha256": self.provenance_sha256,
            "verified": bool(self.verified),
            "voice_cadence": self.voice_cadence,
            "voice_feedback": self.voice_feedback,
            "response_style": self.response_style,
            "target_channel": self.target_channel,
        }

    @classmethod
    def from_dict(cls, row: dict) -> "WakeEpisode":
        return cls(
            episode_id=str(row.get("episode_id", "")),
            ts=float(row.get("ts", 0.0) or 0.0),
            utterance=str(row.get("utterance", "")),
            intent=str(row.get("intent", "")),
            routing_source=str(row.get("routing_source", "")),
            confidence=float(row.get("confidence", 0.0) or 0.0),
            abstained=bool(row.get("abstained", False)),
            committed=bool(row.get("committed", False)),
            tx_id=row.get("tx_id") or None,
            ring=str(row.get("ring", "")),
            corpus_row=str(row.get("corpus_row", "")),
            dag_signature=str(row.get("dag_signature", "")),
            correction=str(row.get("correction", "")),
            self_repair=str(row.get("self_repair", "")),
            pushback_accepted=row.get("pushback_accepted"),
            taught_skill=str(row.get("taught_skill", "")),
            provenance_sha256=str(row.get("provenance_sha256", "")),
            verified=bool(row.get("verified", False)),
            voice_cadence=str(row.get("voice_cadence", "") or ""),
            voice_feedback=str(row.get("voice_feedback", "") or ""),
            response_style=str(row.get("response_style", "") or ""),
            target_channel=str(row.get("target_channel", "") or ""),
        )


def _is_hard_refused(intent: str, status: str = "") -> bool:
    refused_tokens = {"hard_refused", HARD_REFUSED, "blocked"}
    return (
        str(intent or "").strip().casefold() in refused_tokens
        or str(status or "").strip().casefold() in refused_tokens
    )


def _secret_refusal(*texts: str) -> bool:
    """True when a turn asks for a secret; a stray hex token is only masked.

    ``redact`` masks every 24+ hex run. A row whose only secret shape was that
    hex run is stored masked and kept - it is still verified learning signal. A
    row that names a secret source (``.env``, ``.brain-key``, a bearer token, a
    private key) is refused outright, even after masking.
    """
    combined = "\n".join(text for text in texts if text)
    if any(pattern.search(combined) for pattern in _EXTRA_SECRET_RE):
        return True
    masked = redact(combined)
    if not _contains_secret_or_redaction(masked):
        return False
    return _contains_secret_or_redaction(masked.replace(REDACTED, _NEUTRAL))


class WakeBuffer:
    """A rolling, redacted log of the turns Sleep is allowed to learn from."""

    def __init__(self, mind_dir, *, max_episodes: int = MAX_EPISODES,
                 clock: Callable[[], float] | None = None):
        directory = Path(mind_dir)
        if overlaps_kernel(directory):
            raise ValueError("The wake buffer lives in Ring 1 storage, never under Ring 0")
        self.directory = directory
        self.max_episodes = max(1, int(max_episodes))
        self._clock = clock or time.time
        self._rows: list[WakeEpisode] | None = None
        self._rejected = 0

    # -- storage ----------------------------------------------------------
    @property
    def path(self) -> Path:
        return self.directory / "wake_buffer.jsonl"

    def _load(self) -> list[WakeEpisode]:
        if self._rows is not None:
            return self._rows
        rows: list[WakeEpisode] = []
        if self.path.is_file():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(WakeEpisode.from_dict(json.loads(line)))
                except (TypeError, ValueError):
                    continue
        self._rows = rows
        return rows

    def _append(self, episode: WakeEpisode) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        line = json.dumps(episode.to_dict(), sort_keys=True) + "\n"
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())

    def _rewrite(self, rows: list[WakeEpisode]) -> None:
        """Atomically replace the file with ``rows`` (flush + fsync + replace)."""
        self.directory.mkdir(parents=True, exist_ok=True)
        payload = "".join(json.dumps(row.to_dict(), sort_keys=True) + "\n" for row in rows)
        handle = tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=self.directory, prefix="wake_buffer.", suffix=".tmp",
            delete=False)
        try:
            with handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(handle.name, self.path)
        except BaseException:
            Path(handle.name).unlink(missing_ok=True)
            raise

    def _compact(self) -> None:
        """Keep only the newest ``max_episodes`` rows (bounded rolling window)."""
        rows = self._load()
        if len(rows) <= self.max_episodes:
            return
        self._rows = rows[-self.max_episodes:]
        self._rewrite(self._rows)

    # -- admission --------------------------------------------------------
    def admit(self, episode: WakeEpisode) -> tuple[bool, str]:
        """Order: secret check, receipt check, refusal and signature rules."""
        texts = (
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
        if _secret_refusal(*texts):
            self._rejected += 1
            return False, "rejected: secret-bearing turn never enters the wake buffer"
        if episode.committed and not _SHA64.fullmatch(episode.provenance_sha256 or ""):
            self._rejected += 1
            return False, "rejected: committed execution without a Ring 0 receipt"
        if _is_hard_refused(episode.intent):
            self._rejected += 1
            return False, "rejected: hard-refused turn is not learning signal"
        if episode.dag_signature and not _SHA8.fullmatch(episode.dag_signature):
            self._rejected += 1
            return False, "rejected: malformed dag signature"

        id_payload = {
            "ts": round(float(episode.ts), 6),
            "utterance": episode.utterance,
            "intent": episode.intent,
            "tx_id": episode.tx_id,
            "ring": episode.ring,
            "corpus_row": episode.corpus_row,
        }
        if episode.voice_cadence or episode.voice_feedback:
            id_payload["voice_cadence"] = episode.voice_cadence
            id_payload["voice_feedback"] = episode.voice_feedback
            id_payload["response_style"] = episode.response_style
            id_payload["target_channel"] = episode.target_channel

        stored = WakeEpisode(
            episode_id=_canonical_sha256(id_payload)[:8],
            ts=round(float(episode.ts), 6),
            utterance=redact(episode.utterance),
            intent=episode.intent,
            routing_source=episode.routing_source,
            confidence=round(float(episode.confidence), 6),
            abstained=bool(episode.abstained),
            committed=bool(episode.committed),
            tx_id=episode.tx_id,
            ring=episode.ring,
            corpus_row=redact(episode.corpus_row),
            dag_signature=episode.dag_signature,
            correction=redact(episode.correction),
            self_repair=redact(episode.self_repair),
            pushback_accepted=episode.pushback_accepted,
            taught_skill=redact(episode.taught_skill),
            provenance_sha256=episode.provenance_sha256,
            verified=bool(episode.verified),
            voice_cadence=redact(episode.voice_cadence),
            voice_feedback=redact(episode.voice_feedback),
            response_style=redact(episode.response_style),
            target_channel=redact(episode.target_channel),
        )
        self._append(stored)
        # The file just gained the row; the lazy cache is stale. Invalidate it
        # rather than appending by hand: a cold _load() re-reads the file,
        # which already contains the row, and a hand-append would count the
        # first admitted episode twice (and duplicate it as a training target).
        self._rows = None
        self._compact()
        return True, "admitted"

    def admit_voice_cadence(
        self,
        episode_or_utterance: WakeEpisode | str = "",
        *,
        utterance: str = "",
        voice_cadence: str = "",
        voice_feedback: str = "",
        response_style: str = "",
        target_channel: str = "voice",
        intent: str = "voice_cadence",
        routing_source: str = "voice_realizer",
        confidence: float = 1.0,
        committed: bool = True,
        tx_id: str | None = None,
        ring: str = "R0",
        corpus_row: str = "",
        dag_signature: str = "",
        correction: str = "",
        self_repair: str = "",
        pushback_accepted: bool | None = None,
        taught_skill: str = "",
        provenance_sha256: str = "",
        verified: bool = True,
        ts: float | None = None,
        status: str = "",
    ) -> tuple[bool, str]:
        """Admit a verified, secret-redacted Voice Cadence Signal (excluding HARD_REFUSED)."""
        if isinstance(episode_or_utterance, WakeEpisode):
            ep = episode_or_utterance
        else:
            resolved_utterance = utterance or str(episode_or_utterance or "")
            ep = WakeEpisode(
                episode_id="",
                ts=self._clock() if ts is None else float(ts),
                utterance=resolved_utterance,
                intent=intent,
                routing_source=routing_source,
                confidence=confidence,
                abstained=False,
                committed=committed,
                tx_id=tx_id,
                ring=ring,
                corpus_row=corpus_row,
                dag_signature=dag_signature,
                correction=correction,
                self_repair=self_repair,
                pushback_accepted=pushback_accepted,
                taught_skill=taught_skill,
                provenance_sha256=provenance_sha256,
                verified=verified,
                voice_cadence=voice_cadence,
                voice_feedback=voice_feedback,
                response_style=response_style,
                target_channel=target_channel or "voice",
            )
        if _is_hard_refused(ep.intent, status) or str(ep.ring or "").strip().upper() == "R3":
            self._rejected += 1
            return False, "rejected: hard-refused or R3 turn cannot provide voice cadence"
        if not (str(ep.voice_cadence or "").strip() or str(ep.voice_feedback or "").strip()):
            self._rejected += 1
            return False, "rejected: empty voice cadence signal"
        if ep.verified and not _SHA64.fullmatch(ep.provenance_sha256 or ""):
            self._rejected += 1
            return False, "rejected: unverified voice cadence without provenance receipt"
        return self.admit(ep)

    # -- reading ----------------------------------------------------------
    def episodes(self) -> list[WakeEpisode]:
        """The stored rows, newest last (free-text fields are the redacted view)."""
        return list(self._load())

    def verified_episodes(self) -> list[WakeEpisode]:
        """Only verified executions - the sole legitimate training targets."""
        return [row for row in self._load() if row.verified]

    def voice_cadence_episodes(self) -> list[WakeEpisode]:
        """Only verified, secret-clean, non-refused Voice Cadence Signal episodes."""
        out: list[WakeEpisode] = []
        for row in self._load():
            if not row.verified:
                continue
            if not _SHA64.fullmatch(row.provenance_sha256 or ""):
                continue
            if _is_hard_refused(row.intent) or str(row.ring or "").strip().upper() == "R3":
                continue
            if not (str(row.voice_cadence or "").strip() or str(row.voice_feedback or "").strip()):
                continue
            if _secret_refusal(
                row.utterance,
                row.corpus_row,
                row.correction,
                row.self_repair,
                row.taught_skill,
                row.voice_cadence,
                row.voice_feedback,
                row.response_style,
                row.target_channel,
            ):
                continue
            out.append(row)
        return out

    def count(self) -> int:
        """Number of stored rows (redaction never changes the count)."""
        return len(self._load())

    def stats(self) -> dict:
        return {
            "stored": len(self._load()),
            "verified": sum(1 for row in self._load() if row.verified),
            "voice_cadence": len(self.voice_cadence_episodes()),
            "rejected": self._rejected,
            "bytes": self.path.stat().st_size if self.path.is_file() else 0,
            "max_episodes": self.max_episodes,
        }

    # -- test seam --------------------------------------------------------
    def reset(self) -> None:
        """Archive the old file aside (never under Ring 0) and start empty."""
        rows = self._load()
        if rows and self.path.is_file():
            stamp = int(self._clock() * 1000)
            archived = self.directory / f"wake_buffer.jsonl.{stamp}.archived"
            os.replace(self.path, archived)
            with open(archived, "a", encoding="utf-8") as handle:
                handle.flush()
                os.fsync(handle.fileno())
        self._rows = []
        self.path.unlink(missing_ok=True)