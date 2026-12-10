"""Deterministic clock, continuity, voice-sanitizer and brevity tests.

Everything here is pure stdlib: no sockets, no models, no wall clock. Every
"now" is injected, so the assertions are byte-exact and repeatable.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import pytest

from xaip_bridge.temporal_format import (
    format_absolute_date,
    format_continuity_summary,
    format_relative_time,
    has_raw_iso,
    resolve_brevity_profile,
    strip_raw_iso_for_voice,
)

UTC = timezone.utc
NOW = datetime(2026, 12, 4, 12, 0, 0, tzinfo=UTC)          # Friday
NOW_TS = NOW.timestamp()
RAW_ISO = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z")


def at(days: float = 0.0, hours: float = 0.0, minutes: float = 0.0) -> datetime:
    """A moment relative to the injected anchor, as an aware UTC datetime."""
    return NOW + timedelta(days=days, hours=hours, minutes=minutes)


def ago(**kwargs) -> datetime:
    return at(days=-kwargs.get("days", 0), hours=-kwargs.get("hours", 0),
              minutes=-kwargs.get("minutes", 0))


@dataclass(frozen=True)
class Thread:
    """The minimum thread shape the contract promises."""

    name: str
    last_event: str = ""
    last_seen_ts: float = NOW_TS


@dataclass(frozen=True)
class RepoThread:
    name: str
    last_event: str = ""
    last_seen_ts: float = NOW_TS
    state: str = ""
    entity_type: str = "REPO"


# ---------------------------------------------------------------- relative time


@pytest.mark.parametrize("seconds", [0.0, 0.001, 1.0, 30.0, 59.5, 60.0])
def test_up_to_a_minute_is_just_now(seconds):
    moment = NOW - timedelta(seconds=seconds)
    assert format_relative_time(moment.timestamp(), NOW) == "just now"


@pytest.mark.parametrize(
    "seconds, expected",
    [
        (61.0, "1 minute ago"),
        (119.0, "1 minute ago"),
        (120.0, "2 minutes ago"),
        (600.0, "10 minutes ago"),
        (3599.0, "59 minutes ago"),
    ],
)
def test_minutes_are_counted_and_grammatical(seconds, expected):
    moment = NOW - timedelta(seconds=seconds)
    assert format_relative_time(moment.timestamp(), NOW) == expected


@pytest.mark.parametrize(
    "hours, expected",
    [
        (1.0, "about 1 hour ago"),
        (2.0, "about 2 hours ago"),
        (2.75, "about 2 hours ago"),
        (5.0, "about 5 hours ago"),
    ],
)
def test_hours_are_approximate(hours, expected):
    moment = NOW - timedelta(hours=hours)
    assert format_relative_time(moment.timestamp(), NOW) == expected


def test_hours_inside_one_long_calendar_day():
    anchor = datetime(2026, 12, 4, 23, 30, 0, tzinfo=UTC)
    moment = datetime(2026, 12, 4, 0, 30, 0, tzinfo=UTC)
    assert format_relative_time(moment.timestamp(), anchor) == "about 23 hours ago"


@pytest.mark.parametrize(
    "hour, expected",
    [(7, "yesterday morning"), (11, "yesterday morning"),
     (12, "yesterday afternoon"), (16, "yesterday afternoon"),
     (17, "yesterday evening"), (23, "yesterday evening")],
)
def test_yesterday_is_qualified_by_part_of_day(hour, expected):
    moment = datetime(2026, 12, 3, hour, 0, 0, tzinfo=UTC)
    assert format_relative_time(moment.timestamp(), NOW) == expected


@pytest.mark.parametrize("days", [2, 3, 4, 5, 6])
def test_a_handful_of_days(days):
    moment = NOW - timedelta(days=days)
    assert format_relative_time(moment.timestamp(), NOW) == f"{days} days ago"


def test_one_week_is_last_weekday():
    moment = NOW - timedelta(days=7)
    assert format_relative_time(moment.timestamp(), NOW) == f"last {moment:%A}"


@pytest.mark.parametrize("days", [8, 9, 13])
def test_two_weeks_still_says_last_weekday(days):
    moment = NOW - timedelta(days=days)
    assert format_relative_time(moment.timestamp(), NOW) == f"last {moment:%A}"


def test_older_than_two_weeks_is_a_short_date():
    moment = NOW - timedelta(days=20)
    assert format_relative_time(moment.timestamp(), NOW) == "Nov 14"


def test_a_previous_year_keeps_the_year():
    moment = NOW - timedelta(days=400)
    assert format_relative_time(moment.timestamp(), NOW) == "Oct 30, 2025"


def test_epoch_stamp_is_not_a_raw_iso():
    assert format_relative_time(0.0, NOW) == "Jan 1, 1970"


def test_missing_event_timestamp_uses_the_unix_floor():
    assert format_relative_time("1970-01-01T00:00:00Z", NOW) == "Jan 1, 1970"


def test_iso_string_input_matches_epoch_input():
    for days in (0, 1, 2, 5, 9, 20, 400):
        for hour in (3, 9, 15, 21):
            moment = NOW - timedelta(days=days, hours=hour)
            from_float = format_relative_time(moment.timestamp(), NOW)
            from_text = format_relative_time(moment.strftime("%Y-%m-%dT%H:%M:%SZ"), NOW)
            assert from_text == from_float


def test_iso_string_with_explicit_offset_and_fraction_is_accepted():
    text = "2026-12-04T08:00:00.500+00:00"
    assert format_relative_time(text, NOW) == "about 3 hours ago"


def test_now_ts_overrides_the_epoch_derived_from_now_dt():
    """A caller holding an epoch snapshot may pass it instead of the datetime."""

    moment = NOW - timedelta(seconds=150)
    naive = datetime(2026, 12, 4, 12, 0, 0)      # naive == the same instant
    assert format_relative_time(moment.timestamp(), naive, now_ts=NOW_TS) == "2 minutes ago"
    assert format_relative_time(moment.timestamp(), NOW, now_ts=NOW_TS) == "2 minutes ago"
    # A stale snapshot is honoured verbatim rather than silently re-derived.
    stale = NOW_TS - 3600
    assert format_relative_time(NOW_TS - 5400, NOW, now_ts=stale) == "30 minutes ago"
    assert format_relative_time(NOW_TS - 5400, NOW) == "about 1 hour ago"


def test_now_dt_must_be_a_datetime():
    with pytest.raises(TypeError):
        format_relative_time(NOW_TS, 0.0)
    with pytest.raises(TypeError):
        format_relative_time(NOW_TS, NOW, now_ts="soon")


def test_a_few_seconds_in_the_future_is_still_just_now():
    moment = NOW + timedelta(seconds=30)
    assert format_relative_time(moment.timestamp(), NOW) == "just now"


def test_a_far_future_moment_falls_back_to_a_short_date():
    moment = NOW + timedelta(days=30)
    assert format_relative_time(moment.timestamp(), NOW) == "Jan 3, 2027"


def test_no_output_is_ever_a_raw_iso_timestamp():
    seen = set()
    for days in range(0, 420, 7):
        for hour in (0, 6, 13, 19):
            moment = NOW - timedelta(days=days, hours=hour)
            text = format_relative_time(moment.timestamp(), NOW)
            assert not RAW_ISO.search(text), text
            seen.add(text)
    for seconds in (0, 45, 90, 1800, 7200, 40000):
        text = format_relative_time(NOW_TS - seconds, NOW)
        assert not RAW_ISO.search(text), text
        seen.add(text)
    assert seen  # the sweep really produced text


def test_unparseable_input_is_safe_not_a_crash():
    assert format_relative_time("not a timestamp", NOW) == "unknown time"
    assert format_relative_time("2026-13-45T99:99:99Z", NOW) == "unknown time"
    assert format_relative_time(None, NOW) == "unknown time"


def test_absolute_date_helper_never_leaks_iso():
    assert format_absolute_date(NOW_TS - 86400, NOW) == "Dec 3"
    assert format_absolute_date("2026-12-03T14:23:01Z", NOW) == "Dec 3"
    assert format_absolute_date("2025-12-03T14:23:01Z", NOW) == "Dec 3, 2025"
    assert not RAW_ISO.search(format_absolute_date("2026-12-03T14:23:01Z", NOW))


# ------------------------------------------------------------ continuity summary


def test_continuity_summary_for_a_file_thread():
    text = format_continuity_summary(
        Thread("replay_ws", "copying sample.txt into backup", NOW_TS - 10), NOW
    )
    assert text == "You last worked on replay_ws just now, copying sample.txt into backup."


def test_continuity_summary_turns_a_bare_verb_into_a_gerund():
    """v31.1: the live world model stores "copy notes.md into backup" bare."""
    text = format_continuity_summary(
        Thread("notes.md", "copy notes.md into backup", NOW_TS - 10), NOW
    )
    assert text == "You last worked on notes.md just now, copying notes.md into backup."


def test_continuity_summary_never_double_conjugates_an_event():
    for event in (
        "copying sample.txt into backup",   # already a gerund
        "copied sample.txt into backup",    # already past
        "all 384 tests passed",             # a full clause
        "staged a draft commit",            # already past
    ):
        text = format_continuity_summary(Thread("replay_ws", event, NOW_TS - 10), NOW)
        assert text == f"You last worked on replay_ws just now, {event}."


def test_continuity_summary_capitalizes_a_leading_bare_verb():
    text = format_continuity_summary(
        Thread("notes.md", "Copy notes.md into backup", NOW_TS - 10), NOW
    )
    assert text == "You last worked on notes.md just now, Copying notes.md into backup."


def test_continuity_summary_bare_verb_still_cannot_leak_iso():
    thread = Thread("notes.md", "copy notes.md into backup at 2026-12-03T14:23:01Z",
                    NOW_TS - 10)
    standard = format_continuity_summary(thread, NOW)
    assert "copying notes.md into backup" in standard
    for concise in (False, True):
        text = format_continuity_summary(thread, NOW, concise=concise)
        assert not RAW_ISO.search(text), text


def test_continuity_summary_concise_variant_for_a_file_thread():
    text = format_continuity_summary(
        Thread("replay_ws", "copying sample.txt into backup", NOW_TS - 10), NOW, concise=True
    )
    assert text == "replay_ws: just now - copied sample.txt into backup."


def test_continuity_summary_for_a_repo_thread():
    text = format_continuity_summary(
        RepoThread("ProjectX_Bridge", "all 384 tests passed", NOW_TS - 17 * 3600, "clean"),
        NOW,
    )
    assert text == (
        "You left ProjectX_Bridge clean yesterday evening after all 384 tests passed."
    )


def test_continuity_summary_concise_variant_for_a_repo_thread():
    text = format_continuity_summary(
        RepoThread("ProjectX_Bridge", "all 384 tests passed", NOW_TS - 17 * 3600, "clean"),
        NOW,
        concise=True,
    )
    assert text == "ProjectX_Bridge: clean, yesterday evening - all 384 tests passed."


def test_continuity_summary_handles_a_repo_without_a_state_word():
    thread = RepoThread("ProjectX_Bridge", "staged a draft commit", NOW_TS - 4 * 86400, "")
    assert format_continuity_summary(thread, NOW) == (
        "You left ProjectX_Bridge 4 days ago after staged a draft commit."
    )
    assert format_continuity_summary(thread, NOW, concise=True) == (
        "ProjectX_Bridge: 4 days ago - staged a draft commit."
    )


def test_continuity_summary_handles_a_thread_without_an_event():
    thread = Thread("replay_ws", "", NOW_TS - 3 * 86400)
    assert format_continuity_summary(thread, NOW) == "You last worked on replay_ws 3 days ago."
    assert format_continuity_summary(thread, NOW, concise=True) == "replay_ws: 3 days ago."


def test_continuity_summary_handles_a_thread_without_a_name():
    thread = Thread("", "copying sample.txt into backup", NOW_TS - 10)
    assert format_continuity_summary(thread, NOW) == (
        "You were copying sample.txt into backup just now."
    )
    assert format_continuity_summary(thread, NOW, concise=True) == (
        "just now - copied sample.txt into backup."
    )


def test_continuity_summary_for_an_absent_thread():
    assert format_continuity_summary(None, NOW) == (
        "I haven't logged any project or goal threads yet."
    )


def test_continuity_summary_uses_the_state_field_not_the_lifecycle_status():
    """status carries lifecycle (active/blocked); only .state carries cleanliness."""

    @dataclass(frozen=True)
    class Lifecycle:
        name: str
        last_event: str
        last_seen_ts: float
        status: str = "active"
        entity_type: str = "REPO"

    thread = Lifecycle("ProjectX_Bridge", "all 384 tests passed", NOW_TS - 3 * 86400)
    text = format_continuity_summary(thread, NOW)
    assert "active" not in text
    assert text == "You left ProjectX_Bridge 3 days ago after all 384 tests passed."


def test_continuity_summary_never_emits_a_raw_iso_even_from_a_leaky_event():
    thread = Thread("replay_ws", "copying at 2026-12-03T14:23:01Z", NOW_TS - 10)
    for concise in (False, True):
        text = format_continuity_summary(thread, NOW, concise=concise)
        assert not RAW_ISO.search(text), text


def test_continuity_summary_accepts_the_real_world_model_thread_shape(tmp_path):
    from xaip_bridge.world_model import EntityThread, WorldModel

    moment = NOW_TS - 10
    model = WorldModel(tmp_path / "mind", now_fn=lambda: NOW_TS)
    model.ingest_event(
        {
            "ts": moment,
            "kind": "copy",
            "summary": "copying sample.txt into backup",
            "files": ["replay_ws"],
            "repo": "",
        },
        now=NOW_TS,
        persist=False,
    )
    recall = model.continuity_recall("", now=NOW_TS)
    top = recall.top_thread
    assert top is not None and isinstance(top.thread, EntityThread)
    assert RAW_ISO.search(recall.summary)          # the v30.0 sentence really leaks
    expected = "You last worked on replay_ws just now, copying sample.txt into backup."
    assert format_continuity_summary(top.thread, NOW) == expected
    assert format_continuity_summary(top, NOW) == expected


def test_continuity_summary_repairs_a_real_repo_thread(tmp_path):
    from xaip_bridge.world_model import WorldModel

    model = WorldModel(tmp_path / "mind", now_fn=lambda: NOW_TS)
    model.ingest_event(
        {
            "ts": NOW_TS - 17 * 3600,
            "kind": "run_tests",
            "summary": "all 384 tests passed",
            "repo": "ProjectX_Bridge",
            "is_clean": True,
            "dirty_count": 0,
        },
        now=NOW_TS,
        persist=False,
    )
    repo = model.get_thread("repo:projectx_bridge")
    assert repo is not None
    text = format_continuity_summary(repo, NOW)
    assert not RAW_ISO.search(text), text
    assert text.startswith("You left ProjectX_Bridge")


# ------------------------------------------------------------- voice sanitizer


def test_strip_replaces_a_canonical_iso_with_relative_phrasing():
    text = "You last worked on replay_ws on 2026-12-02T14:23:01Z (2 days ago), where clean."
    assert strip_raw_iso_for_voice(text, NOW) == (
        "You last worked on replay_ws 2 days ago, where clean."
    )


def test_strip_collapses_an_age_stated_right_before_the_stamp():
    text = (
        "1. [FILE] replay_ws (active, A=+1.23, 2 days ago at 2026-12-02T09:00:00Z) | copying"
    )
    assert strip_raw_iso_for_voice(text, NOW) == (
        "1. [FILE] replay_ws (active, A=+1.23, 2 days ago) | copying"
    )


def test_strip_without_now_uses_a_short_date():
    text = "Recall hit seen 2026-12-03T14:23:01Z"
    assert strip_raw_iso_for_voice(text) == "Recall hit seen Dec 3"


def test_strip_unknown_instant_degrades_to_earlier_today():
    text = "broken 2026-13-45T99:99:99Z entry"
    assert strip_raw_iso_for_voice(text, NOW) == "broken earlier today entry"
    assert strip_raw_iso_for_voice(text) == "broken entry"


def test_strip_leaves_text_without_iso_untouched():
    text = "ProjectX_Bridge is clean and all 384 core tests passed in 11.2 seconds."
    assert strip_raw_iso_for_voice(text, NOW) == text
    assert strip_raw_iso_for_voice("", NOW) == ""


def test_strip_accepts_fractional_seconds_and_offsets():
    # A relative phrase replaces the connector too: "at 2 days ago" is not speech.
    assert strip_raw_iso_for_voice("at 2026-12-02T14:23:01.250Z", NOW) == "2 days ago"
    assert strip_raw_iso_for_voice("at 2026-12-02T14:23:01+00:00", NOW) == "2 days ago"
    assert strip_raw_iso_for_voice("at 2026-12-02t14:23:01z", NOW) == "2 days ago"
    # Without a clock the connector stays useful: it is a real date, not a gap.
    assert strip_raw_iso_for_voice("at 2026-12-02T14:23:01.250Z") == "at Dec 2"


def test_strip_handles_every_raw_iso_shape_with_zero_survivors():
    moments = [NOW_TS - offset for offset in (5, 45, 61, 1800, 7200, 86400 * 3, 86400 * 30)]
    for offset in moments:
        stamp = datetime.fromtimestamp(offset, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        text = f"seen {stamp}, and also 2026-99-99T99:99:99Z later"
        cleaned = strip_raw_iso_for_voice(text, NOW)
        assert not RAW_ISO.search(cleaned), cleaned
        assert not re.search(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}", cleaned), cleaned


def test_strip_preserves_newlines_and_indentation():
    text = "1. replay_ws 2026-12-02T09:00:00Z\n2. notes 2026-12-01T09:00:00Z\n"
    cleaned = strip_raw_iso_for_voice(text, NOW)
    assert cleaned.count("\n") == 2
    assert cleaned.startswith("1. replay_ws 2 days ago\n2. notes 3 days ago\n")


def test_strip_is_deterministic_across_repeated_calls():
    text = "on 2026-12-03T14:23:01Z (2 days ago), where clean"
    assert strip_raw_iso_for_voice(text, NOW) == strip_raw_iso_for_voice(text, NOW)


def test_has_raw_iso_is_the_guard_the_voice_surface_needs():
    leaky = (
        "You last worked on replay_ws on 2026-12-02T14:23:01Z (2 days ago), where clean."
    )
    assert has_raw_iso(leaky)
    cleaned = strip_raw_iso_for_voice(leaky, NOW)
    assert not has_raw_iso(cleaned)
    assert not has_raw_iso("ProjectX_Bridge is clean and all 384 core tests passed.")
    assert not has_raw_iso("")
    assert not has_raw_iso(None)


def test_has_raw_iso_catches_every_leak_point_named_in_the_contract():
    """world_model summaries, format_threads lines and p1 memory hits."""
    surfaces = (
        "You last worked on replay_ws on 2026-12-02T14:23:01Z (2 days ago), where clean.",
        "1. [FILE] replay_ws (active, A=+1.23, 2 days ago at 2026-12-02T09:00:00Z)",
        "   sha=ab12cd34 | 2026-11-28T08:15:00Z | via=reason",
    )
    for surface in surfaces:
        assert has_raw_iso(surface)
        assert not has_raw_iso(strip_raw_iso_for_voice(surface, NOW))


# --------------------------------------------------------------- brevity profile


@pytest.mark.parametrize(
    "window",
    [
        None,
        ("Reading email - Google Chrome", "chrome.exe"),
        ("Discord", "Discord.exe"),
        ("Explorer", "explorer.exe"),
        ("Spotify Premium", "spotify.exe"),
        ("ChatGPT", "pwsh.exe"),
        ("Task Manager", ""),
    ],
)
def test_voice_channel_is_always_crisp(window):
    assert resolve_brevity_profile(window, "voice") == "CRISP"
    assert resolve_brevity_profile(window, "VOICE") == "CRISP"
    assert resolve_brevity_profile(window, " voice ") == "CRISP"


@pytest.mark.parametrize(
    "process",
    ["code", "code.exe", "Code", "Code.exe",
     "devenv", "devenv.exe", "DeVEnv.exe",
     "pycharm64", "pycharm64.exe", "PyCharm64.exe",
     "windowsterminal", "WindowsTerminal.exe",
     "powershell", "powershell.exe", "PowerShell.exe",
     "cmd", "cmd.exe",
     r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe"],
)
def test_coding_foreground_selects_crisp_on_any_channel(process):
    assert resolve_brevity_profile(("editing temporal_format.py", process), "chat") == "CRISP"


@pytest.mark.parametrize(
    "window",
    [None, ("Search results - Chrome", "chrome.exe"), ("Steam", "steam.exe"),
     ("Spotify", "spotify.exe"), ("File Explorer", "explorer.exe"),
     ("Windows PowerShell", "pwsh.exe")],
)
def test_non_coding_foreground_stays_standard_on_other_channels(window):
    assert resolve_brevity_profile(window, "chat") == "STANDARD"
    assert resolve_brevity_profile(window, "hud") == "STANDARD"


def test_brevity_reads_the_process_from_the_second_slot():
    """win32_context.foreground_window() returns (title, process_exe)."""
    assert resolve_brevity_profile(("temporal_format.py - Visual Studio Code", "Code.exe"),
                                   "chat") == "CRISP"
    assert resolve_brevity_profile(("temporal_format.py - Visual Studio Code", "chrome.exe"),
                                   "chat") == "STANDARD"


def test_brevity_accepts_a_snapshot_object():
    @dataclass(frozen=True)
    class Snapshot:
        hwnd: int = 0
        title: str = ""
        process: str = ""

    assert resolve_brevity_profile(Snapshot(1, "notes", "Code.exe"), "chat") == "CRISP"
    assert resolve_brevity_profile(Snapshot(1, "notes", "chrome.exe"), "chat") == "STANDARD"


def test_brevity_is_case_and_path_insensitive():
    assert resolve_brevity_profile(("x", "  POWERSHELL.EXE "), "chat") == "CRISP"
    assert resolve_brevity_profile(("x", "cmd.exe "), "chat") == "CRISP"


def test_result_is_one_of_the_two_locked_profiles():
    for window in (None, ("t", "code.exe"), ("t", "chrome.exe"), ("t", "")):
        for channel in ("voice", "chat", "hud", ""):
            assert resolve_brevity_profile(window, channel) in {"CRISP", "STANDARD"}


def test_recall_cli_surface_never_prints_raw_iso(capsys):
    """Sprint 11.1: ``/recall`` printed ``2026-12-09T12:29:34Z`` stamps live.

    The CLI surface must pass ``now=`` into the recall formatter and run the
    voice sanitizer, like every other reply surface.
    """
    from types import SimpleNamespace

    from xaip_bridge.live_chat import _handle_command

    class _StubP1:
        def refresh(self) -> None:
            return None

        def format_recall(self, query, *, limit=5, now=None):
            return (
                'Recall for "notes" (1 verified hit):\n'
                "1. [VERIFIED | world_thread] notes.md | 2026-12-09T12:29:34Z | via=bm25"
            )

    session = SimpleNamespace(
        p1=_StubP1(),
        memory=None,
        state=SimpleNamespace(
            pending_r3_action=None,
            pending_teach_utterance=None,
            pending_reflection_action=None,
            pending_micro_clarification=None,
        ),
    )
    handled = _handle_command("/recall notes", session, None, None, None, None)
    assert handled is True
    out = capsys.readouterr().out
    assert not RAW_ISO.search(out)
    assert "notes.md" in out