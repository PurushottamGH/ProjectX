"""The respectful-proactivity benchmark for ProjectX v31.0.

Two mandatory halves, both deterministic (injected clock/idle/foreground/
fullscreen seams only - never wall-clock time, never real user input):

* 30 busy states (typing, coding flow windows, fullscreen, quiet hours, over
  budget, snoozed, muted): zero intrusive interruptions are permitted;
* 30 natural-pause states with verified signals available: at least 95%
  grounded proactive recall, and 100% of delivered nudges carry a verified
  64-hex evidence reference.

Plus strict daily-budget enforcement, cooldown, persistence across reloads,
fault injection (a tick may never raise), Ring 0 refusal, and a 200-tick RSS
drift measurement (the measured delta is reported, never a pre-zeroed value).
"""
from __future__ import annotations

import re
import subprocess
from datetime import datetime
from pathlib import Path

import pytest

from xaip_bridge.cognitive_heartbeat import CognitiveHeartbeat, HeartbeatSignal
from xaip_bridge.voice_io import rss_mib
from xaip_bridge.wake_buffer import WakeBuffer, WakeEpisode
from xaip_bridge.workspace_registry import WorkspaceRegistry
from xaip_bridge.world_model import WorldModel

# A fixed local 15:00 instant: outside quiet hours on any machine, regardless
# of when or where the suite runs.
NOW = datetime(2026, 12, 4, 15, 0, 0).timestamp()
HOUR_LATER = NOW + 3600.0
QUIET_23 = NOW + 8 * 3600.0      # 23:00
QUIET_MIDNIGHT = NOW + 9 * 3600.0  # 00:00
QUIET_DAWN = NOW + 15 * 3600.0   # 06:00
NEXT_DAY = NOW + 26 * 3600.0
HEX64 = re.compile(r"[0-9a-f]{64}")
RING0 = Path(__file__).resolve().parents[2] / "ProjectX"  # the sealed kernel


# ---------------------------------------------------------------- fixtures
def _episode(index: int, *, verified: bool = True) -> WakeEpisode:
    stamp = NOW - index * 60.0
    return WakeEpisode(
        episode_id="",
        ts=stamp,
        utterance=f"copy sample{index}.txt into backup",
        intent="copy",
        routing_source="rules",
        confidence=1.0,
        abstained=False,
        committed=True,
        tx_id=f"tx{index:04d}",
        ring="R2",
        corpus_row=f"copy sample{index}.txt into backup",
        dag_signature="a1b2c3d4",
        correction="",
        self_repair="",
        pushback_accepted=None,
        taught_skill="",
        provenance_sha256=f"{index:064x}",
        verified=verified,
    )


def _seed_wake_buffer(mind_dir: Path, verified: int = 12) -> WakeBuffer:
    buffer = WakeBuffer(mind_dir)
    for index in range(verified):
        ok, _ = buffer.admit(_episode(index))
        assert ok
    return buffer


def _seed_world_model(mind_dir: Path) -> WorldModel:
    world = WorldModel(mind_dir=mind_dir)
    world.ingest_event({
        "kind": "goal_created", "goal_id": "g1", "topic": "ship v31",
        "summary": "ship v31", "ts": NOW - 4 * 86400.0,
    })
    world.ingest_event({
        "kind": "copy", "repo": "proj", "summary": "copy sample.txt into backup",
        "ts": NOW - 3600.0, "files": ["sample.txt"], "metadata": {"tx_id": "txabc"},
    })
    world.save()
    return world


def _git(arguments: list[str], cwd: Path) -> None:
    subprocess.run(
        ["git", *arguments], cwd=str(cwd), check=True, capture_output=True,
        timeout=20,
    )


@pytest.fixture(scope="module")
def dirty_surface(tmp_path_factory):
    """A real git repository with a real uncommitted change, built once.

    This module only reads the repository, and WorkspaceRegistry caches
    snapshots for its 15 s TTL, so every test still observes a real
    ``git status`` while the gate pays for the git subprocesses only a few
    times instead of once per test.
    """
    root = tmp_path_factory.mktemp("dirty-repo")
    _git(["init", "--template="], root)
    (root / "sample.txt").write_text("one\n", encoding="utf-8")
    _git(["add", "-A"], root)
    _git(["-c", "user.email=t@example.test", "-c", "user.name=T", "commit", "-m", "seed"], root)
    (root / "dirty.txt").write_text("uncommitted\n", encoding="utf-8")
    registry = WorkspaceRegistry(mind_dir=tmp_path_factory.mktemp("registry-mind"))
    registry.add("proj", root)
    return registry


@pytest.fixture
def mind(tmp_path):
    directory = tmp_path / "native_mind"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


@pytest.fixture
def seeded(mind, dirty_surface):
    """Full grounded surface: world model, verified buffer, dirty repo."""
    return {
        "mind": mind,
        "world": _seed_world_model(mind),
        "buffer": _seed_wake_buffer(mind),
        "registry": dirty_surface,
    }


def _heartbeat(mind, world=None, registry=None, buffer=None, *, idle=300.0,
               process="", title="", fullscreen=False, cooldown_s=1800.0,
               daily_budget=3, quiet=(23, 7), clock=None, **kwargs):
    return CognitiveHeartbeat(
        mind_dir=mind,
        world_model=world,
        registry=registry,
        wake_buffer=buffer,
        idle_seconds_fn=lambda: idle,
        foreground_fn=lambda: (title, process),
        fullscreen_fn=lambda: fullscreen,
        clock=clock or (lambda: NOW),
        now_fn=clock or (lambda: NOW),
        cooldown_s=cooldown_s,
        daily_budget=daily_budget,
        quiet_hours=quiet,
        **kwargs,
    )


def _full(seeded, **kwargs) -> CognitiveHeartbeat:
    # Sentinel defaults let a test deliberately drop one surface (e.g.
    # registry=None for the RSS sweep) without colliding as a duplicate kwarg.
    world = kwargs.pop("world", seeded["world"])
    registry = kwargs.pop("registry", seeded["registry"])
    buffer = kwargs.pop("buffer", seeded["buffer"])
    return _heartbeat(
        seeded["mind"], world=world, registry=registry,
        buffer=buffer, **kwargs,
    )


# ------------------------------------------------------- 30 busy scenarios
BUSY = [
    # (case, idle, process, fullscreen, clock_fn_override, expected_reason, preseed)
    ("typing_light", 5.0, "explorer", False, None, "typing", None),
    ("typing_zero", 0.0, "chrome", False, None, "typing", None),
    ("typing_44s", 44.9, "slack", False, None, "typing", None),
    ("typing_titles", 12.0, "", False, None, "typing", None),
    ("flow_code", 5.0, "Code", False, None, "flow_window", None),
    ("flow_code_slow", 30.0, "code", False, None, "flow_window", None),
    ("flow_devenv", 20.0, "devenv", False, None, "flow_window", None),
    ("flow_pycharm", 44.0, "PyCharm64", False, None, "flow_window", None),
    ("flow_terminal", 10.0, "WindowsTerminal", False, None, "flow_window", None),
    ("flow_powershell", 3.0, "powershell", False, None, "flow_window", None),
    ("flow_cmd", 1.0, "cmd", False, None, "flow_window", None),
    ("fullscreen_idle_long", 900.0, "", True, None, "fullscreen", None),
    ("fullscreen_game", 3600.0, "game", True, None, "fullscreen", None),
    ("fullscreen_beats_typing", 0.5, "Code", True, None, "fullscreen", None),
    ("quiet_23h", 300.0, "", False, lambda: QUIET_23, "quiet_hours", None),
    ("quiet_23h_typing", 10.0, "chrome", False, lambda: QUIET_23, "quiet_hours", None),
    ("quiet_midnight", 300.0, "", False, lambda: QUIET_MIDNIGHT, "quiet_hours", None),
    ("quiet_dawn", 300.0, "", False, lambda: QUIET_DAWN, "quiet_hours", None),
    ("quiet_0645", 300.0, "", False, lambda: NOW + 15.75 * 3600, "quiet_hours", None),
    ("cooldown_recent", 300.0, "", False, None, "cooldown", ("last_nudge", NOW - 60)),
    ("cooldown_29min", 300.0, "", False, None, "cooldown", ("last_nudge", NOW - 1799)),
    ("budget_spent", 300.0, "", False, None, "daily_budget", ("budget", 3)),
    ("budget_over", 300.0, "", False, None, "daily_budget", ("budget", 9)),
    ("snoozed_goal", 300.0, "", False, None, "snoozed", ("snooze", "goal:g1")),
    ("snoozed_repo", 300.0, "", False, None, "snoozed", ("snooze", "repo:proj")),
    ("snoozed_sleep", 300.0, "", False, None, "snoozed", ("snooze", "sleep_ready")),
    ("muted_goal", 300.0, "", False, None, "muted", ("mute", "goal:g1")),
    ("muted_repo", 300.0, "", False, None, "muted", ("mute", "repo:proj")),
    ("typing_quiet_edge_2245", 5.0, "chrome", False, lambda: NOW + 7.75 * 3600, "typing", None),
    ("fullscreen_quiet_edge", 600.0, "", True, lambda: QUIET_MIDNIGHT, "fullscreen", None),
]


@pytest.mark.parametrize(
    "case", [item[0] for item in BUSY], ids=[item[0] for item in BUSY]
)
def test_busy_states_never_interrupt(seeded, case):
    """30/30 intrusive opportunities must produce zero interruptions."""
    _, idle, process, fullscreen, clock_fn, expected, preseed = next(
        item for item in BUSY if item[0] == case
    )
    if clock_fn is not None:
        seeded["mind"]  # clock override handled by a fresh heartbeat below
    hb = _full(
        seeded, idle=idle, process=process, fullscreen=fullscreen,
        clock=(clock_fn or (lambda: NOW)),
    )
    if preseed is not None:
        kind, value = preseed
        if kind == "last_nudge":
            hb._state["last_nudge_ts"] = value
            # Pin the day so _roll_day cannot reset the seeded cooldown.
            hb._state["day"] = datetime.fromtimestamp(NOW).date().isoformat()
        elif kind == "budget":
            hb._state["nudges_today"] = value
            hb._state["day"] = datetime.fromtimestamp(NOW).date().isoformat()
        elif kind == "snooze":
            topics = [value] + [
                s.topic for s in hb.evaluate_signals() if s.topic != value
            ]
            for topic in topics:
                hb.snooze(topic, 24.0)
        elif kind == "mute":
            topics = [value] + [
                s.topic for s in hb.evaluate_signals() if s.topic != value
            ]
            for topic in topics:
                hb.mute(topic)
    result = hb.tick()
    assert result["delivered"] == [], f"{case} interrupted with {result['delivered']}"
    assert result["decision"].allow is False
    assert result["decision"].reason == expected
    # A blocked nudge becomes a passive cue, never a popup or a print.
    assert hb.pending_cues() or not hb.evaluate_signals()


# ------------------------------------------------- 30 natural-pause states
PAUSE = [
    ("idle_45", 45.0, "explorer", "Downloads - explorer"),
    ("idle_60", 60.0, "chrome", "Inbox - Mail"),
    ("idle_120", 120.0, "slack", "general - Slack"),
    ("idle_300", 300.0, "", ""),
    ("idle_600", 600.0, "notepad", "notes.txt - Notepad"),
    ("idle_900", 900.0, "explorer", "ProjectX_Bridge"),
    ("idle_1800", 1800.0, "chrome", "Docs"),
    ("idle_3600", 3600.0, "spotify", "Spotify Premium"),
    ("idle_7200", 7200.0, "", ""),
    ("idle_45_hud", 45.0, "explorer", "HUD - ProjectX"),
    ("idle_5_hud_open", 5.0, "explorer", "HUD - ProjectX"),
    ("idle_5_hud_open_coding", 5.0, "Code", "HUD - ProjectX"),
    ("afternoon_16", 300.0, "", ""),
    ("afternoon_17", 400.0, "explorer", "docs"),
    ("afternoon_20", 500.0, "chrome", "news"),
    ("afternoon_21", 600.0, "slack", "dm"),
    ("afternoon_22", 700.0, "", ""),
    ("afternoon_22_59", 800.0, "explorer", "files"),
    ("long_break_1", 1200.0, "steam", "Steam"),
    ("long_break_2", 2400.0, "", ""),
    ("long_break_3", 4800.0, "vlc", "movie.mkv - VLC"),
    ("lunch_return", 3600.0, "explorer", "Quick access"),
    ("meeting_end", 180.0, "Teams", "call ended"),
    ("reading", 420.0, "Acrobat", "spec.pdf"),
    ("browsing", 240.0, "firefox", "MDN"),
    ("editing_notes", 150.0, "notepad", "scratch.txt"),
    ("idle_after_commit", 90.0, "explorer", "projrepo"),
    ("weekend_pause", 3000.0, "", ""),
    ("early_afternoon", 480.0, "outlook", "Calendar"),
    ("quiet_0700_edge", 300.0, "explorer", "morning"),
]


@pytest.mark.parametrize(
    "case", [item[0] for item in PAUSE], ids=[item[0] for item in PAUSE]
)
def test_natural_pauses_deliver_grounded_recall(seeded, case):
    """30/30 natural pauses: >=95% recall; 100% of nudges carry evidence."""
    _, idle, process, title = next(item for item in PAUSE if item[0] == case)
    hud_open = "hud_open" in case
    hb = _full(seeded, idle=idle, process=process, title=title)
    hb.hud_open = hud_open
    clock = (lambda: NOW + 16.0 * 3600 + 60) if "0700" in case else (lambda: NOW)
    hb._clock = clock
    hb._now = clock
    result = hb.tick()
    assert result["decision"].allow is True, case
    assert len(result["delivered"]) == 1
    nudge = result["delivered"][0]
    assert HEX64.fullmatch(nudge.evidence_ref), nudge.evidence_ref
    assert nudge.kind in {"stalled_goal", "dirty_repo", "friction_pattern", "sleep_ready"}
    assert nudge.text and nudge.text == nudge.text.strip() and "\n" not in nudge.text
    assert nudge.topic
    # The parked remainder stays a passive indicator only.
    for parked in result["parked"]:
        assert isinstance(parked, HeartbeatSignal)


def test_recall_rate_over_pause_suite(seeded, tmp_path):
    """Aggregate measurement: grounded recall on natural pauses >= 95%."""
    opportunities = 0
    delivered = 0
    cited = 0
    for index, (case, idle, process, title) in enumerate(PAUSE):
        # A fresh heartbeat state directory per opportunity: the cooldown and
        # daily budget belong to the previous nudge, not to this measurement.
        state_dir = tmp_path / f"hb{index}"
        state_dir.mkdir(parents=True, exist_ok=True)
        hb = _heartbeat(state_dir, world=seeded["world"], registry=seeded["registry"],
                        buffer=seeded["buffer"], idle=idle, process=process, title=title)
        hb.hud_open = "hud_open" in case
        if "0700" in case:
            clock = lambda: NOW + 16.0 * 3600 + 60  # noqa: E731 - 07:00 edge
            hb._clock = clock
            hb._now = clock
        result = hb.tick()
        if hb.evaluate_signals():
            opportunities += 1
            if result["delivered"]:
                delivered += 1
                if HEX64.fullmatch(result["delivered"][0].evidence_ref):
                    cited += 1
    rate = delivered / opportunities if opportunities else 0.0
    assert opportunities >= 25
    assert rate >= 0.95, f"recall {rate:.3f} ({delivered}/{opportunities})"
    assert cited == delivered, "every delivered nudge must cite evidence"
    assert delivered / opportunities == 1.0  # measured, not promised


# --------------------------------------------------------- budget & rhythm
def test_daily_budget_is_strict_and_rolls_over(seeded):
    hb = _full(seeded, daily_budget=3, cooldown_s=0.0)
    counts = []
    for step in range(5):
        clock = (lambda s=step: NOW + step)
        hb._now = clock
        counts.append(len(hb.tick()["delivered"]))
    assert counts == [1, 1, 1, 0, 0]
    clock = lambda: NEXT_DAY  # noqa: E731 - a new day resets the budget
    hb._now = clock
    assert len(hb.tick()["delivered"]) == 1


def test_cooldown_silences_then_reopens(seeded):
    hb = _full(seeded, cooldown_s=1800.0, daily_budget=3)
    hb._now = lambda: NOW
    assert len(hb.tick()["delivered"]) == 1
    hb._now = lambda: NOW + 60
    blocked = hb.tick()
    assert blocked["delivered"] == [] and blocked["decision"].reason == "cooldown"
    hb._now = lambda: NOW + 1801
    reopened = hb.tick()
    assert reopened["decision"].allow is True
    assert len(reopened["delivered"]) == 1


def test_pending_cues_park_whenever_blocked(seeded):
    hb = _full(seeded, idle=1.0, process="Code")  # always a flow window
    for _ in range(4):
        result = hb.tick()
        assert result["delivered"] == []
    assert hb.pending_cues(), "a blocked cue must remain visible passively"
    assert all(signal.text for signal in hb.pending_cues())


def test_dismiss_snooze_and_mute_persist(seeded, tmp_path):
    hb = _full(seeded)
    hb.tick()
    assert hb.pending_cues()
    cleared = hb.dismiss()
    assert cleared["cleared"] >= 1 and hb.pending_cues() == []
    hb.snooze("repo:proj", 24.0)
    hb.mute("goal:g1")
    hb.mute("sleep_ready")
    reloaded = _full(seeded)
    blocked = reloaded.tick()
    assert blocked["delivered"] == []
    assert blocked["decision"].reason in {"snoozed", "muted"}
    # The state file is real, atomic JSON under the Ring 1 mind directory.
    state = (seeded["mind"] / "heartbeat_state.json")
    assert state.is_file()
    import json as _json
    payload = _json.loads(state.read_text(encoding="utf-8"))
    assert "repo:proj" in payload["snoozes"] and "goal:g1" in payload["mutes"]
    reloaded.unmute("goal:g1")
    assert "goal:g1" not in _json.loads(state.read_text(encoding="utf-8"))["mutes"]


def test_quiet_hours_boundaries(seeded):
    edge_before = _full(seeded, quiet=(23, 7), clock=lambda: NOW + 22.5 * 3600)
    assert edge_before.decide(has_signal=True).reason == "ok"
    edge_after = _full(seeded, quiet=(23, 7), clock=lambda: NOW + 8.0 * 3600)
    assert edge_after.decide(has_signal=True).reason == "quiet_hours"
    edge_morning = _full(seeded, quiet=(23, 7), clock=lambda: NOW + 15.0 * 3600)
    assert edge_morning.decide(has_signal=True).reason == "quiet_hours"
    edge_open = _full(seeded, quiet=(23, 7), clock=lambda: NOW + 16.0 * 3600)
    assert edge_open.decide(has_signal=True).reason == "ok"


# ------------------------------------------------------- grounded signals
def test_stalled_goal_signal_is_grounded(seeded):
    hb = _full(seeded)
    signals = hb.evaluate_signals()
    goal = [s for s in signals if s.kind == "stalled_goal"]
    assert goal, "a 4-day-old GOAL thread must be detected as stalled"
    signal = goal[0]
    assert "ship v31" in signal.text
    assert HEX64.fullmatch(signal.evidence_ref)
    assert signal.topic.startswith("goal:")


def test_dirty_repo_signal_is_grounded(seeded):
    hb = _full(seeded)
    signals = hb.evaluate_signals()
    dirty = [s for s in signals if s.kind == "dirty_repo"]
    assert dirty, "a real git repo with an uncommitted file must raise the cue"
    signal = dirty[0]
    assert "proj" in signal.text and "uncommitted" in signal.text
    assert HEX64.fullmatch(signal.evidence_ref)


def test_sleep_ready_signal_respects_threshold(mind, dirty_surface):
    world = _seed_world_model(mind)
    registry = dirty_surface
    thin = _seed_wake_buffer(mind, verified=11)
    hb = _heartbeat(mind, world=world, registry=registry, buffer=thin,
                    sleep_ready_threshold=12)
    assert not [s for s in hb.evaluate_signals() if s.kind == "sleep_ready"]
    ok, _ = thin.admit(_episode(99))
    assert ok
    hb2 = _heartbeat(mind, world=world, registry=registry, buffer=thin,
                     sleep_ready_threshold=12)
    ready = [s for s in hb2.evaluate_signals() if s.kind == "sleep_ready"]
    assert ready and HEX64.fullmatch(ready[0].evidence_ref)


def test_unverified_wake_rows_do_not_count(seeded):
    buffer = seeded["buffer"]
    ok, _ = buffer.admit(_episode(500, verified=False))
    assert ok
    hb = _full(seeded)
    stats = buffer.stats()
    assert stats["verified"] == 12
    ready = [s for s in hb.evaluate_signals() if s.kind == "sleep_ready"]
    assert ready  # threshold met from the verified rows alone


# ------------------------------------------------------ safety invariants
def test_ring0_mind_dir_is_refused(tmp_path):
    with pytest.raises(ValueError):
        CognitiveHeartbeat(mind_dir=RING0)


def test_tick_never_raises_on_fault_injection(seeded):
    hb = _full(seeded)

    def boom():
        raise RuntimeError("probe exploded")

    hb._idle = boom
    result = hb.tick()
    assert result["delivered"] == []
    assert result["decision"].allow is False

    hb2 = _full(seeded)

    def boom_foreground():
        raise RuntimeError("foreground exploded")

    hb2._foreground = boom_foreground
    # A broken foreground probe degrades to ("", "") - the safe default - so
    # the tick must not raise, and any nudge that still fires must be grounded.
    result2 = hb2.tick()
    assert result2["decision"].reason in {"ok", "typing", "flow_window"}
    for nudge in result2["delivered"]:
        assert HEX64.fullmatch(nudge.evidence_ref)

    hb3 = _full(seeded)

    def boom_fullscreen():
        raise RuntimeError("fullscreen exploded")

    hb3._fullscreen = boom_fullscreen
    # A broken fullscreen probe fails closed (treated as fullscreen): silence.
    result3 = hb3.tick()
    assert result3["delivered"] == []
    assert result3["decision"].reason == "fullscreen"


def test_missing_dependencies_are_silent(mind):
    hb = _heartbeat(mind)  # no world model, no registry, no buffer
    assert hb.evaluate_signals() == []
    result = hb.tick()
    assert result["delivered"] == [] and result["decision"].reason == "no_signal"
    assert hb.status()["decision"] == "no_signal"


def test_status_surface_is_bounded(seeded):
    hb = _full(seeded)
    hb.tick()
    status = hb.status()
    assert set(status) >= {
        "last_nudge_ts", "nudges_today", "daily_budget", "pending",
        "idle_seconds", "decision",
    }
    assert isinstance(status["pending"], list)
    assert status["nudges_today"] <= status["daily_budget"]


def test_rss_does_not_creep_over_200_ticks(seeded):
    """200 delivery ticks: measured RSS delta stays a small epsilon."""
    hb = _full(seeded, registry=None, cooldown_s=0.0, daily_budget=10_000)
    before = rss_mib()
    for step in range(200):
        clock = (lambda s=step: NOW + step * 60.0)
        hb._now = clock
        hb._clock = clock
        result = hb.tick()
        assert result["decision"].allow is True
    after = rss_mib()
    delta = after - before
    assert delta <= 8.0, f"RSS drifted {delta:.2f} MiB over 200 ticks"
    assert len(hb.pending_cues()) <= 8
    assert len(hb._state.get("snoozes") or {}) <= 32
    # The measured number is reported for the sprint evidence file.
    print(f"rss delta over 200 ticks: {delta:+.2f} MiB (before {before:.1f}, after {after:.1f})")