"""Human-grade temporal phrasing and context-aware brevity for Ring 1 speech.

``world_model`` and ``p1_memory_union`` still render ``%Y-%m-%dT%H:%M:%SZ``
stamps straight into their summaries (see ``world_model._iso_utc`` and
``VerifiedMemoryHit.iso_date``). Reading that aloud is not speech, so this
module holds the deterministic phrasing helpers the reply surfaces use:

* :func:`format_relative_time` - one timestamp as natural English.
* :func:`format_continuity_summary` - one thread as a grammatical sentence,
  repairing the whole ``ContinuityRecall.summary`` sentence.
* :func:`strip_raw_iso_for_voice` - the last-line sanitizer: after it runs,
  zero raw stamps survive, whatever the upstream surface produced.
* :func:`resolve_brevity_profile` - CRISP vs STANDARD from foreground window
  plus channel, so voice and coding contexts get the short clause set.

Everything is pure stdlib and takes its clock as an argument: no wall clock is
read here, so every phrase is byte-exact under test. ``world_model`` and
``p1_memory_union`` are deliberately NOT edited; sanitization happens at the
reply surface.
"""
from __future__ import annotations

import math
import re
from datetime import datetime, timezone
from typing import Any, Sequence

__all__ = [
    "CODING_PROCESSES",
    "cap_voice_words",
    "format_absolute_date",
    "format_causal_chain_line",
    "format_continuity_summary",
    "format_relative_time",
    "format_session_brief_lines",
    "has_raw_iso",
    "parse_instant",
    "resolve_brevity_profile",
    "strip_raw_iso_for_voice",
]

JUST_NOW_SECONDS = 60.0
SECONDS_PER_MINUTE = 60.0
SECONDS_PER_HOUR = 3600.0
SECONDS_PER_DAY = 86400.0
YESTERDAY_DAYS = 1
SHORT_WEEK_DAYS = 6        # 2..6 days  -> "3 days ago"
SHORT_DATE_AFTER_DAYS = 14 # 7..13 days -> "last Friday"; older -> "Nov 18"

WEEKDAYS = (
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
)
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun",
          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")

UNKNOWN_TIME = "unknown time"
UNKNOWN_DATE = "an unknown date"
EARLIER_TODAY = "earlier today"
NO_THREAD_TEXT = "I haven't logged any project or goal threads yet."
DEFAULT_REPO_NAME = "the repo"

#: Foreground process names that select the CRISP (shortest clause) profile.
CODING_PROCESSES = frozenset({
    "code", "devenv", "pycharm64", "windowsterminal", "powershell", "cmd",
})

# Any ISO-8601 instant shape, so a near-miss (fraction, offset, lower case)
# cannot survive as a raw stamp either.
_INSTANT = re.compile(
    r"\d{4}-\d{2}-\d{2}[Tt]\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:[Zz]|[+-]\d{2}:?\d{2})?"
)
_CANONICAL_INSTANT = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z")
# "just now" / "4 minutes ago" / "about 2 hours ago" / "yesterday evening" /
# "last Tuesday" / "Nov 18" - the phrases relative phrasing can produce.
_TIME_PHRASE = re.compile(
    r"^(?:just now|\d+ minutes? ago|about \d+ hours? ago|\d+ days? ago"
    r"|yesterday (?:morning|afternoon|evening)"
    r"|last (?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday))\.?$"
)
_RELATIVE_HINT = re.compile(r"(?:^|\s)(?:just now|yesterday|last)\b|\bago$")
_TRAILING_CONNECTOR = re.compile(r"(?:at|on|as of|from)[ \t]*$")
_LEADING_PARENTHETICAL = re.compile(r"^[ \t]*\([ \t]*([^()]*?)[ \t]*\)")

# Bare verbs become gerunds when the standard profile reports a recent event
# ("You last worked on notes.md just now, copying notes.md into backup.").
_GERUNDS = {
    "add": "adding",
    "build": "building",
    "check": "checking",
    "commit": "committing",
    "copy": "copying",
    "create": "creating",
    "delete": "deleting",
    "edit": "editing",
    "fetch": "fetching",
    "find": "finding",
    "inspect": "inspecting",
    "install": "installing",
    "list": "listing",
    "log": "logging",
    "make": "making",
    "merge": "merging",
    "move": "moving",
    "open": "opening",
    "pull": "pulling",
    "push": "pushing",
    "read": "reading",
    "rebuild": "rebuilding",
    "remove": "removing",
    "rename": "renaming",
    "restore": "restoring",
    "run": "running",
    "search": "searching",
    "see": "seeing",
    "show": "showing",
    "stage": "staging",
    "sync": "syncing",
    "teach": "teaching",
    "test": "testing",
    "update": "updating",
    "write": "writing",
}

# Gerunds are the natural form of a stored event ("copying sample.txt into
# backup"); the concise profile wants the past form ("copied ...").
_PARTICIPLES = {
    "copying": "copied",
    "committing": "committed",
    "creating": "created",
    "deleting": "deleted",
    "editing": "edited",
    "fetching": "fetched",
    "merging": "merged",
    "moving": "moved",
    "rebuilding": "rebuilt",
    "renaming": "renamed",
    "restoring": "restored",
    "running": "ran",
    "seeing": "saw",
    "staging": "staged",
    "syncing": "synced",
    "writing": "wrote",
}

# Attribute spellings accepted for a thread. ``world_model.EntityThread`` uses
# ``label``/``last_verified_state``/``entity_type``; the Sprint 10 contract
# shape uses ``name``/``last_event``/``last_seen_ts``.
_NAME_FIELDS = ("name", "label", "title")
_EVENT_FIELDS = ("last_event", "last_verified_state", "summary")
_STATE_FIELDS = ("state", "repo_state", "git_state", "clean_state")
_TS_FIELDS = ("last_seen_ts", "seen_ts", "timestamp", "last_seen")
_KIND_FIELDS = ("entity_type", "kind", "thread_type")


# --------------------------------------------------------------------- parsing


def parse_instant(value: Any) -> tuple[float, bool]:
    """Return ``(epoch_seconds, ok)`` for an epoch number or an ISO-8601 string.

    ``"2026-12-03T14:23:01Z"`` is always UTC; a bare epoch is already seconds.
    Anything unparseable returns ``(0.0, False)`` so callers degrade instead of
    raising.
    """
    if isinstance(value, bool) or value is None:
        return 0.0, False
    if isinstance(value, (int, float)):
        number = float(value)
        return (number, True) if math.isfinite(number) else (0.0, False)
    text = str(value).strip()
    if not text:
        return 0.0, False
    try:
        number = float(text)
    except ValueError:
        return _parse_iso_text(text)
    return (number, True) if math.isfinite(number) else (0.0, False)


def _parse_iso_text(text: str) -> tuple[float, bool]:
    cleaned = text.strip()
    if cleaned[-1:] in ("Z", "z"):
        cleaned = cleaned[:-1] + "+00:00"
    for candidate in (cleaned, cleaned.replace(" ", "T", 1)):
        try:
            moment = datetime.fromisoformat(candidate)
        except ValueError:
            continue
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        return moment.timestamp(), True
    for pattern in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M:%S.%f",
                    "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            moment = datetime.strptime(cleaned, pattern)
        except ValueError:
            continue
        return moment.replace(tzinfo=timezone.utc).timestamp(), True
    return 0.0, False


def _as_utc(moment: datetime) -> datetime:
    if not isinstance(moment, datetime):
        raise TypeError("now_dt must be a datetime")
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def _reference_epoch(now_dt: datetime, now_ts: float | None) -> float:
    """The epoch everything is measured against.

    ``now_ts`` wins when the caller already holds an epoch snapshot (for
    instance ``WorldModel._now(now)``); otherwise it is derived from ``now_dt``.
    A naive ``now_dt`` is read as UTC, matching the kernel's own convention.
    """
    anchor = _as_utc(now_dt)
    if now_ts is not None:
        try:
            number = float(now_ts)
        except (TypeError, ValueError):
            raise TypeError("now_ts must be a number") from None
        if math.isfinite(number):
            return number
    return anchor.timestamp()


def _calendar_day_gap(moment: float, reference: float) -> int:
    then = datetime.fromtimestamp(moment, tz=timezone.utc).date()
    today = datetime.fromtimestamp(reference, tz=timezone.utc).date()
    return (today - then).days


# ------------------------------------------------------------------ phrasing


def format_absolute_date(value: Any, now_dt: datetime | None = None) -> str:
    """``"Nov 18"``, or ``"Nov 18, 2025"`` when the year differs from ``now_dt``."""
    moment, ok = parse_instant(value)
    if not ok:
        return UNKNOWN_DATE
    stamp = datetime.fromtimestamp(moment, tz=timezone.utc)
    text = f"{MONTHS[stamp.month - 1]} {stamp.day}"
    if now_dt is not None:
        if _as_utc(now_dt).year != stamp.year:
            text = f"{text}, {stamp.year}"
    elif stamp.year < 1990:
        text = f"{text}, {stamp.year}"
    return text


def _part_of_day(moment: datetime) -> str:
    """The three parts of day the temporal contract names."""
    if moment.hour < 12:
        return "morning"
    if moment.hour < 17:
        return "afternoon"
    return "evening"


def _is_relative(phrase: str) -> bool:
    return bool(_RELATIVE_HINT.search(phrase))


def format_relative_time(
    ts: float | str,
    now_dt: datetime,
    *,
    now_ts: float | None = None,
) -> str:
    """One timestamp as natural English, never a raw stamp.

    ``just now`` (<= 60 s) -> ``4 minutes ago`` -> ``about 2 hours ago`` ->
    ``yesterday afternoon`` -> ``3 days ago`` -> ``last Tuesday`` -> ``Nov 18``.
    Calendar gaps (not raw deltas) drive the day-and-older buckets, so a
    timestamp captured late yesterday reads "yesterday evening" rather than
    "about 23 hours ago". ``ts`` accepts an epoch or an ISO string; ``now_ts``
    overrides the epoch derived from ``now_dt`` when the caller holds one.
    """
    reference = _reference_epoch(now_dt, now_ts)
    moment, ok = parse_instant(ts)
    if not ok:
        return UNKNOWN_TIME
    if moment > reference:
        if moment - reference <= JUST_NOW_SECONDS:
            return "just now"
        return format_absolute_date(moment, now_dt)
    elapsed = max(0.0, reference - moment)
    day_gap = _calendar_day_gap(moment, reference)
    if day_gap >= 1:
        return _calendar_phrase(moment, day_gap, now_dt)
    if elapsed <= JUST_NOW_SECONDS:
        return "just now"
    if elapsed < SECONDS_PER_HOUR:
        minutes = max(1, int(elapsed // SECONDS_PER_MINUTE))
        return f"{minutes} minute{'s' if minutes != 1 else ''} ago"
    if elapsed < SECONDS_PER_DAY:
        hours = max(1, int(elapsed // SECONDS_PER_HOUR))
        return f"about {hours} hour{'s' if hours != 1 else ''} ago"
    return format_absolute_date(moment, now_dt)


def _calendar_phrase(moment: float, day_gap: int, now_dt: datetime) -> str:
    if day_gap == YESTERDAY_DAYS:
        stamp = datetime.fromtimestamp(moment, tz=timezone.utc)
        return f"yesterday {_part_of_day(stamp)}"
    if day_gap <= SHORT_WEEK_DAYS:
        return f"{day_gap} days ago"
    if day_gap < SHORT_DATE_AFTER_DAYS:
        weekday = datetime.fromtimestamp(moment, tz=timezone.utc).weekday()
        return f"last {WEEKDAYS[weekday]}"
    return format_absolute_date(moment, now_dt)


# ------------------------------------------------------------ continuity text


def _resolve_thread(thread: Any) -> Any:
    """Accept the contract shape, a ``ScoredThread`` wrapper, or ``None``."""
    for _ in range(2):
        if thread is None:
            return None
        if any(hasattr(thread, name) for name in _NAME_FIELDS + _TS_FIELDS):
            return thread
        inner = getattr(thread, "thread", None)
        if inner is None or inner is thread:
            return thread
        thread = inner
    return thread


def _first_text(thread: Any, names: tuple[str, ...]) -> str:
    for name in names:
        value = getattr(thread, name, None)
        if value is None or isinstance(value, bool):
            continue
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            continue
        text = str(value).strip()
        if text:
            return text
    return ""


def _first_stamp(thread: Any) -> Any:
    for name in _TS_FIELDS:
        value = getattr(thread, name, None)
        if value is None or isinstance(value, bool):
            continue
        if isinstance(value, (int, float, str)):
            _, ok = parse_instant(value)
            if ok:
                return value
    return None


def _clean_clause(text: str) -> str:
    return " ".join((text or "").split()).strip().rstrip(".,;").strip()


def _past_participle(event: str) -> str:
    """``copying sample.txt into backup`` -> ``copied sample.txt into backup``."""
    words = event.split()
    if not words:
        return event
    head, tail = words[0], words[1:]
    if len(head) > 4 and head.endswith("ing"):
        mapped = _PARTICIPLES.get(head.casefold())
        if mapped is None:
            base = head[:-3]
            mapped = base + ("ed" if not base.endswith("e") else "d")
        if head[:1].isupper():
            mapped = mapped.capitalize()
        return " ".join([mapped, *tail])
    return event


def _gerund_phrase(event: str) -> str:
    """``copy notes.md into backup`` -> ``copying notes.md into backup``.

    Only a known bare verb is rewritten; an event that already reads as a
    gerund (``copying ...``), a past form (``copied ...``), or a full clause
    (``all 384 tests passed``) is returned untouched, so stored summaries that
    were already grammatical never get double-conjugated.
    """
    words = event.split()
    if not words:
        return event
    head, tail = words[0], words[1:]
    folded = head.casefold()
    mapped = _GERUNDS.get(folded)
    if mapped is None:
        return event
    if head[:1].isupper():
        mapped = mapped.capitalize()
    return " ".join([mapped, *tail])


def _work_sentence(name: str, event: str, moment: str, concise: bool) -> str:
    if concise:
        body = ""
        if event and moment:
            body = f"{moment} - {_past_participle(event)}"
        elif event:
            body = _past_participle(event)
        elif moment:
            body = moment
        return f"{name}: {body}" if name else body
    if name:
        parts = [f"You last worked on {name}"]
        if moment:
            parts.append(moment)
        if event:
            parts.append(f", {_gerund_phrase(event)}")
        return " ".join(parts)
    parts = [f"You were {event}" if event else "You were working"]
    if moment:
        parts.append(moment)
    return " ".join(parts)


def _repo_sentence(name: str, state: str, moment: str, event: str, concise: bool) -> str:
    label = name or DEFAULT_REPO_NAME
    if concise:
        head = f"{label}: {state}" if state else label
        if event and moment:
            body = f"{moment} - {event}"
        elif event:
            body = f"- {event}"
        else:
            body = moment
        if not body:
            return head
        return f"{head}, {body}" if state else f"{head}: {body}"
    parts = [f"You left {label}"]
    if state:
        parts.append(state)
    if moment:
        parts.append(moment)
    if event:
        parts.append(f"after {event}")
    return " ".join(parts)


def format_continuity_summary(thread: Any, now_dt: datetime, *, concise: bool = False) -> str:
    """One thread as a grammatical sentence, free of raw timestamps.

    Standard profile: ``"You last worked on replay_ws just now, copying
    sample.txt into backup."`` / ``"You left ProjectX_Bridge clean yesterday
    evening after all 384 tests passed."``. Concise profile: ``"replay_ws: just
    now - copied sample.txt into backup."``. Repo threads are recognised by
    ``entity_type``/``kind``; ``state`` carries cleanliness while ``status``
    keeps its lifecycle meaning, so a ``blocked`` status never becomes prose.
    The result always runs through :func:`strip_raw_iso_for_voice`, so a leaky
    stored event cannot smuggle a stamp into speech.
    """
    target = _resolve_thread(thread)
    if target is None:
        return NO_THREAD_TEXT
    name = _first_text(target, _NAME_FIELDS)
    event = _clean_clause(_first_text(target, _EVENT_FIELDS))
    state = _clean_clause(_first_text(target, _STATE_FIELDS))
    kind = _first_text(target, _KIND_FIELDS).casefold()
    stamp = _first_stamp(target)
    moment = format_relative_time(stamp, now_dt) if stamp is not None else ""
    if not (name or event or state or moment):
        return NO_THREAD_TEXT
    if kind == "repo":
        text = _repo_sentence(name, state, moment, event, concise)
    else:
        text = _work_sentence(name, event, moment, concise)
    return _tidy(strip_raw_iso_for_voice(f"{text.strip()}.", now_dt))


# ------------------------------------------------------------- voice cleaning


def _spoken_instant(token: str, now_dt: datetime | None) -> str | None:
    """The spoken replacement for one raw stamp, or ``None`` to drop it."""
    moment, ok = parse_instant(token)
    if ok:
        if now_dt is not None:
            return format_relative_time(moment, now_dt)
        return format_absolute_date(moment)
    return EARLIER_TODAY if now_dt is not None else None


def _seam(prefix: str, phrase: str) -> tuple[str, str]:
    """Drop a now-meaningless connector, keeping exactly one copy of the phrase.

    ``world_model`` writes both the age and the stamp ("2 days ago at
    2026-12-02T09:00:00Z"), so replacing the stamp would say it twice; the age
    already in the sentence is the one that stays.
    """
    if not phrase or not _is_relative(phrase):
        return prefix, phrase
    body = prefix.rstrip(" \t")
    connector = _TRAILING_CONNECTOR.search(body)
    if connector is not None:
        head = body[: connector.start()].rstrip(" \t")
        if head.endswith(phrase):
            return head, ""
        return f"{head} " if head else "", phrase
    if body.endswith(phrase):
        return body[: -len(phrase)].rstrip(), ""
    return prefix, phrase


def _drop_echoed_parenthetical(suffix: str) -> str:
    """Remove a ``(2 days ago)`` sitting right where the stamp used to be."""
    match = _LEADING_PARENTHETICAL.match(suffix)
    if match is not None and _TIME_PHRASE.match(match.group(1)):
        return suffix[match.end():]
    return suffix


def _tidy(text: str) -> str:
    cleaned = re.sub(r"[ \t]{2,}", " ", text)
    cleaned = re.sub(r"\(\s*\)", "", cleaned)
    cleaned = re.sub(r"[ \t]+([,.;:!?)])", r"\1", cleaned)
    cleaned = re.sub(r"([(\[])[ \t]+", r"\1", cleaned)
    cleaned = re.sub(r",\s*\)", ")", cleaned)
    return cleaned


def has_raw_iso(text: str) -> bool:
    """True when a canonical ``%Y-%m-%dT%H:%M:%SZ`` stamp is still present.

    A belt-and-braces check for the voice surface: after
    :func:`strip_raw_iso_for_voice` it must be false before anything reaches
    Piper TTS.
    """
    return bool(_CANONICAL_INSTANT.search(text or ""))


def strip_raw_iso_for_voice(text: str, now_dt: datetime | None = None) -> str:
    """Deterministic sanitizer: zero raw ``%Y-%m-%dT%H:%M:%SZ`` stamps survive.

    Each stamp becomes the relative phrase it already deserves ("2 days ago",
    "yesterday evening") when ``now_dt`` is known, and a short date ("Dec 3")
    when it is not. An instant that cannot be parsed degrades to
    ``"earlier today"`` with a clock and is dropped without one. Sentences that
    already stated the age keep it, and the surrounding punctuation is tidied,
    so ``format_threads`` and ``ContinuityRecall.summary`` text comes out as
    speakable English rather than a mangled duplicate.
    """
    if not isinstance(text, str) or not text:
        return text if isinstance(text, str) else ""
    out = text
    for match in reversed(list(_INSTANT.finditer(text))):
        prefix, suffix = out[: match.start()], out[match.end():]
        phrase = _spoken_instant(match.group(0), now_dt)
        if phrase is None:
            # Nothing knowable to say about it: drop the stamp, keep the seam.
            left, right = prefix.rstrip(" \t"), suffix.lstrip(" \t")
            seam = " " if left and right else ""
            if seam and (left.endswith("\n") or right.startswith("\n")):
                seam = ""
            out = left + seam + right
            continue
        prefix, phrase = _seam(prefix, phrase)
        suffix = _drop_echoed_parenthetical(suffix)
        out = prefix + phrase + suffix
    return _tidy(out)


# ------------------------------------------------------------------- brevity


def _window_process(window: Any) -> str:
    """The foreground process name, normalized for set membership.

    ``win32_context.foreground_window()`` returns ``(title, process_exe)``, so
    the process lives in slot ``[1]``; ``DesktopSnapshot`` / ``ForegroundSnapshot``
    objects and a bare process string are accepted too.
    """
    raw: Any = ""
    if isinstance(window, str):
        raw = window
    elif isinstance(window, (tuple, list)):
        raw = window[1] if len(window) >= 2 else (window[0] if window else "")
    elif isinstance(window, dict):
        raw = window.get("process") or window.get("foreground_process") or ""
    elif window is not None:
        raw = getattr(window, "process", None) or getattr(window, "foreground_process", None)
    name = str(raw or "").strip().replace("/", "\\")
    name = name.rsplit("\\", 1)[-1].strip()
    if name.casefold().endswith(".exe"):
        name = name[:-4]
    return name.strip().casefold()


def resolve_brevity_profile(window: tuple[str, str] | None, channel: str) -> str:
    """``"CRISP"`` for voice or a coding foreground window, else ``"STANDARD"``.

    SFG's VOICE channel caps at 30 words, so the voice channel is always CRISP;
    the coding set (VS Code, Visual Studio, PyCharm, Windows Terminal,
    PowerShell, cmd) selects it on any channel when it owns the foreground.
    """
    if str(channel or "").strip().casefold() == "voice":
        return "CRISP"
    if _window_process(window) in CODING_PROCESSES:
        return "CRISP"
    return "STANDARD"


# ------------------------------------------------ causal chains & session brief


def _field(obj: Any, name: str, default: Any = "") -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def cap_voice_words(
    text: str,
    max_words: int = 44,
    *,
    now_dt: datetime | None = None,
) -> str:
    """Clamp spoken output cleanly below ``max_words`` with zero raw ISO stamps."""
    cleaned = _tidy(strip_raw_iso_for_voice(str(text or ""), now_dt)).strip()
    if not cleaned:
        return ""
    limit = max(1, int(max_words))
    words = cleaned.split()
    if len(words) <= limit:
        return cleaned

    # Keep complete sentences up to the word budget first so voice stays natural.
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
    kept: list[str] = []
    used = 0
    for sentence in sentences:
        count = len(sentence.split())
        if kept and used + count > limit:
            break
        if not kept and count > limit:
            trimmed = " ".join(sentence.split()[:limit]).rstrip(" ,;:-")
            if not trimmed.endswith((".", "!", "?")):
                trimmed += "."
            return _tidy(trimmed)
        kept.append(sentence)
        used += count
    if kept:
        return _tidy(" ".join(kept))
    trimmed = " ".join(words[:limit]).rstrip(" ,;:-")
    if not trimmed.endswith((".", "!", "?")):
        trimmed += "."
    return _tidy(trimmed)


def format_causal_chain_line(
    edge: Any,
    now_dt: datetime,
    *,
    concise: bool = False,
) -> str:
    """Render one verified causal edge as natural speech/HUD English."""
    if edge is None:
        return ""
    src_kind = str(_field(edge, "source_kind", "") or "").strip().upper()
    tgt_kind = str(_field(edge, "target_kind", "") or "").strip().upper()
    relation = str(_field(edge, "relation", "") or "").strip().upper()
    topic = _clean_clause(str(_field(edge, "topic", "") or ""))
    summary = _clean_clause(str(_field(edge, "summary", "") or ""))
    src_id = _clean_clause(str(_field(edge, "source_event_id", "") or ""))
    tgt_id = _clean_clause(str(_field(edge, "target_event_id", "") or ""))

    stamp = _field(edge, "target_ts", None)
    if not stamp:
        stamp = _field(edge, "observed_ts", None) or _field(edge, "source_ts", None)
    _, stamp_ok = parse_instant(stamp)
    when = format_relative_time(stamp, now_dt) if stamp_ok else ""
    when_tail = f" {when}" if when else ""

    pair = (src_kind, tgt_kind)
    if pair == ("EDITED_FILE", "TEST_FAILED") or "EDITED_FILE" in relation and "TEST_FAILED" in relation:
        subject = topic or src_id.removeprefix("file:") or "a file"
        detail = f" ({summary})" if summary and not concise else ""
        if concise:
            line = f"Editing {subject}{when_tail} led to failing tests"
        else:
            line = f"Editing {subject}{when_tail} preceded a verified test failure{detail}"
    elif pair == ("ACTION_EXECUTED", "ACTION_REVERSED") or "ACTION_REVERSED" in relation:
        subject = topic or src_id or "an action"
        if concise:
            line = f"Running {subject}{when_tail} was reversed"
        else:
            detail = f" ({summary})" if summary else ""
            line = f"Executing {subject}{when_tail} was reversed shortly afterward{detail}"
    elif pair == ("TEST_FAILED", "FIX_VERIFIED") or "FIX_VERIFIED" in relation:
        subject = topic or "the failing tests"
        if concise:
            line = f"Fixing {subject}{when_tail} verified green"
        else:
            detail = f" ({summary})" if summary else ""
            line = f"Fixing {subject}{when_tail} passed verification{detail}"
    elif pair == ("ERROR_SEEN", "SKILL_APPLIED") or "SKILL_APPLIED" in relation:
        subject = topic or tgt_id or "a compiled skill"
        if concise:
            line = f"Applying {subject}{when_tail} addressed an error"
        else:
            detail = f" ({summary})" if summary else ""
            line = f"Applying {subject}{when_tail} resolved the observed error{detail}"
    elif pair == ("GOAL_STALLED", "FRICTION_REPEAT") or "FRICTION_REPEAT" in relation:
        subject = topic or src_id.removeprefix("goal:") or "an active goal"
        if concise:
            line = f"Stalling on {subject}{when_tail} triggered repeat friction"
        else:
            detail = f" ({summary})" if summary else ""
            line = f"Stalling on {subject}{when_tail} compounded into repeated friction{detail}"
    else:
        body = summary or topic or f"{src_id} to {tgt_id}".strip()
        line = f"{body}{when_tail}".strip()

    return _tidy(strip_raw_iso_for_voice(f"{line.rstrip('.')}.", now_dt))


def format_session_brief_lines(
    *,
    threads: Sequence[str] = (),
    repo_state: str = "",
    test_state: str = "",
    causal_chains: Sequence[str] = (),
    next_step: str = "",
    now_dt: datetime | None = None,
    concise: bool = False,
    max_voice_words: int = 44,
) -> tuple[str, str]:
    """Build structured HUD/text bullets and a <45-word spoken ``voice_text``."""
    clean_threads = [
        _tidy(strip_raw_iso_for_voice(str(t).strip(), now_dt))
        for t in (threads or ())
        if str(t).strip()
    ]
    clean_causes = [
        _tidy(strip_raw_iso_for_voice(str(c).strip(), now_dt))
        for c in (causal_chains or ())
        if str(c).strip()
    ]
    clean_repo = _tidy(strip_raw_iso_for_voice(str(repo_state or "").strip(), now_dt))
    clean_tests = _tidy(strip_raw_iso_for_voice(str(test_state or "").strip(), now_dt))
    clean_next = _tidy(strip_raw_iso_for_voice(str(next_step or "").strip(), now_dt))

    bullets: list[str] = []
    if clean_threads:
        if concise or len(clean_threads) == 1:
            bullets.append(f"- Active threads: {clean_threads[0]}")
        else:
            bullets.append("- Active threads:")
            for item in clean_threads[:3]:
                bullets.append(f"  * {item}")
    else:
        bullets.append("- Active threads: none logged yet.")

    workspace_parts = [p.rstrip(".") for p in (clean_repo, clean_tests) if p]
    if workspace_parts:
        bullets.append(f"- Workspace & tests: {'; '.join(workspace_parts)}.")
    else:
        bullets.append("- Workspace & tests: no verified repo or test state yet.")

    if clean_causes:
        if concise or len(clean_causes) == 1:
            bullets.append(f"- Causal friction: {clean_causes[0]}")
        else:
            bullets.append("- Causal friction:")
            for item in clean_causes[:3]:
                bullets.append(f"  * {item}")
    else:
        bullets.append("- Causal friction: none active.")

    if clean_next:
        bullets.append(f"- Next step: {clean_next.rstrip('.')}.")

    display_text = _tidy(strip_raw_iso_for_voice("\n".join(bullets), now_dt))

    # Voice text: natural prose without bullet/colon-label prefixes, < 45 words.
    spoken_parts: list[str] = []
    if clean_threads:
        spoken_parts.append(clean_threads[0])
    if clean_causes:
        spoken_parts.append(clean_causes[0])
    elif workspace_parts:
        spoken_parts.append(". ".join(workspace_parts) + ".")
    if clean_next:
        next_clause = clean_next.rstrip(".")
        if not next_clause.lower().startswith("next"):
            first = next_clause[0].lower() + next_clause[1:] if len(next_clause) > 1 else next_clause.lower()
            next_clause = f"Next, {first}"
        spoken_parts.append(f"{next_clause}.")
    if not spoken_parts:
        spoken_parts.append("No active threads or changes are logged yet.")

    voice_raw = " ".join(spoken_parts)
    voice_text = cap_voice_words(voice_raw, max_words=max_voice_words, now_dt=now_dt)
    # Preserve the calibrated next step even if the lead thread/workspace clause ran long.
    if clean_next and len(voice_raw.split()) > max_voice_words:
        next_sentence = spoken_parts[-1]
        head_budget = max(8, max_voice_words - len(next_sentence.split()))
        head_parts = spoken_parts[:-1]
        if head_parts:
            head_text = cap_voice_words(" ".join(head_parts), max_words=head_budget, now_dt=now_dt)
            candidate = f"{head_text} {next_sentence}".strip()
            if len(candidate.split()) <= max_voice_words:
                voice_text = candidate
    return display_text, voice_text