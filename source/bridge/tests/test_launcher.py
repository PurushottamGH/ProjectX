"""Sprint 6: one-command launcher ownership, readiness and /repos layout."""

from __future__ import annotations

import re
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from xaip_bridge.launcher import Launcher, LauncherError, kernel_reachable
from xaip_bridge.workspace_registry import format_repo_table


class FakeProc:
    def __init__(self, exit_code=None):
        self.returncode = None
        self.exit_code = exit_code
        self.terminated = False
        self.killed = False
        self.pid = 424242

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True
        self.returncode = 0

    def wait(self, timeout=None):
        return self.returncode if self.returncode is not None else 0

    def kill(self):
        self.killed = True
        self.returncode = -9


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        self.send_response(403)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"status":"unauthorized"}')


class MockKernel:
    def __init__(self):
        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(
            target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )
        self.stopped = False

    @property
    def url(self):
        return "http://127.0.0.1:%d" % self.server.server_address[1]

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stopped = True
        self.server.shutdown()
        self.thread.join(5)
        self.server.server_close()
        return False


def test_kernel_reachable_accepts_auth_challenge():
    with MockKernel() as kernel:
        assert kernel_reachable(kernel.url, timeout=1.0) is True
    assert kernel_reachable("http://127.0.0.1:1", timeout=0.2) is False


def test_external_kernel_is_never_adopted_or_killed():
    with MockKernel() as kernel:
        launcher = Launcher(kernel.url, brain_dir="unused", probe=kernel_reachable)
        handle = launcher.ensure()
        assert handle.owned_kernel_proc is None
        assert launcher.owned_kernel_proc is None
        launcher.stop()
        assert kernel_reachable(kernel.url, timeout=1.0) is True


def test_owned_child_is_started_polled_and_terminated():
    proc = FakeProc()
    calls = {"spawn": 0}

    def spawn():
        calls["spawn"] += 1
        return proc

    probe_results = iter([False, False, True])
    launcher = Launcher(
        "http://127.0.0.1:9",
        brain_dir="unused",
        probe=lambda url, timeout: next(probe_results, True),
        spawn=spawn,
        poll_interval=0.01,
        timeout=2.0,
    )
    handle = launcher.ensure()
    assert calls["spawn"] == 1
    assert handle.owned_kernel_proc is proc
    assert launcher.owned_kernel_proc is proc
    launcher.stop()
    assert proc.terminated is True
    assert launcher.owned_kernel_proc is None


def test_spawn_uses_lightweight_mock_ring0_without_blocking():
    probe = HTTPServer(("127.0.0.1", 0), Handler)
    port = probe.server_address[1]
    probe.server_close()
    holder = {}

    def spawn():
        server = HTTPServer(("127.0.0.1", port), Handler)
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )
        thread.start()
        holder["server"] = server
        holder["thread"] = thread
        return FakeProc()

    launcher = Launcher(
        "http://127.0.0.1:%d" % port,
        brain_dir="unused",
        probe=lambda url, timeout: kernel_reachable(url, timeout=0.1),
        spawn=spawn,
        poll_interval=0.01,
        timeout=2.0,
    )
    try:
        handle = launcher.ensure()
        assert handle.owned_kernel_proc is not None
        assert launcher.owned_kernel_proc is handle.owned_kernel_proc
    finally:
        launcher.stop()
        server = holder.get("server")
        if server is not None:
            server.shutdown()
            holder["thread"].join(5)
            server.server_close()


def test_early_child_exit_is_reported_and_cleaned():
    proc = FakeProc(exit_code=7)
    proc.returncode = 7
    launcher = Launcher(
        "http://127.0.0.1:9",
        brain_dir="unused",
        probe=lambda url, timeout: False,
        spawn=lambda: proc,
        poll_interval=0.01,
        timeout=1.0,
    )
    with pytest.raises(LauncherError):
        launcher.ensure()
    launcher.stop()


def test_no_spawn_mode_refuses_a_down_kernel():
    launcher = Launcher(
        "http://127.0.0.1:9",
        brain_dir="unused",
        probe=lambda url, timeout: False,
        spawn=lambda: pytest.fail("spawn must not be called"),
    )
    with pytest.raises(LauncherError):
        launcher.ensure(allow_spawn=False)


def test_repos_table_never_collides_on_long_branch_names():
    snapshots = [
        {
            "available": True,
            "kind": "git",
            "read_only": True,
            "name": "ProjectX",
            "branch": "feat/v25-living-workspace",
            "dirty_count": 12,
            "untracked_count": 6,
            "is_clean": False,
            "recent_commits": [{"hash": "c28c238", "date": "2026-11-20"}],
        },
        {
            "available": True,
            "kind": "git",
            "read_only": True,
            "name": "ProjectX_Bridge",
            "branch": "master",
            "dirty_count": 0,
            "untracked_count": 0,
            "is_clean": True,
            "recent_commits": [{"hash": "ebed59a", "date": "2026-11-22"}],
        },
    ]
    lines = format_repo_table(snapshots)
    assert len(lines) == 3
    row = lines[1]
    assert "feat/v25-living-workspace" in row
    assert "dirty 12 (6M/6U)" in row
    assert re.search(r"feat/v25-living-workspace\s{2,}dirty 12 \(6M/6U\)", row)
    assert row.index("dirty 12") > row.index("feat/v25-living-workspace")
    assert lines[0].startswith("  name")


def test_sprint8_voice_commands_and_fallback(tmp_path, capsys):
    from types import SimpleNamespace

    from xaip_bridge import live_chat
    from xaip_bridge.live_chat import BridgeSession
    from xaip_bridge.voice_lifecycle import VoiceLifecycleManager

    class _DummyVoice:
        def __init__(self):
            self.model_dir = "fake"
            self.voice_name = "fake"
            self._piper = None
            self._whisper = None

        def _load_piper(self):
            self._piper = object()
            return self._piper

        def _load_whisper(self):
            self._whisper = object()
            return self._whisper

        def unload(self):
            had = {"piper": self._piper is not None, "whisper": self._whisper is not None}
            self._piper = None
            self._whisper = None
            return had

    probe = lambda: {
        "avail_phys_mib": 2048.0,
        "avail_pagefile_mib": 4096.0,
        "memory_load_pct": 50.0,
        "total_phys_mib": 8192.0,
    }
    vm = VoiceLifecycleManager(_DummyVoice(), memory_probe=probe, trim_fn=lambda: True, start_watcher=False)
    client = SimpleNamespace(status=lambda: {}, close=lambda: None)
    session = BridgeSession(client=client, root=tmp_path, voice=vm)

    assert live_chat._handle_command("/voice status", session, client, None, None, None)
    out_cold = capsys.readouterr().out
    assert "state=COLD" in out_cold
    assert "commit_avail=4096 MiB" in out_cold

    assert live_chat._handle_command("/voice warm", session, client, None, None, None)
    out_warm = capsys.readouterr().out
    assert "Voice models warm." in out_warm
    assert "state=WARM" in out_warm

    assert live_chat._handle_command("/voice unload", session, client, None, None, None)
    out_unload = capsys.readouterr().out
    assert "unloaded" in out_unload
    assert "state=COLD" in out_unload

    session_none = BridgeSession(client=client, root=tmp_path, voice=None)
    assert live_chat._handle_command("/voice status", session_none, client, None, None, None)
    out_none = capsys.readouterr().out
    assert "state=COLD" in out_none
    assert "commit_avail=" in out_none


def test_sprint8_cortex_v29_three_layers_and_retrain_voice_realizer(tmp_path, capsys, monkeypatch):
    import json
    from types import SimpleNamespace

    from xaip_bridge import live_chat
    from xaip_bridge import voice_realizer_promotion as vr_promo
    from xaip_bridge.live_chat import BridgeSession
    from xaip_bridge.native_memory import NativeMemory
    from xaip_bridge.plan_ir import Op, PlanNode
    from xaip_bridge.sfg_realizer import SFGRealizer

    mind = NativeMemory(tmp_path / "mind")
    c2_sha = "4b3f9090" + ("a" * 56)
    vr_sha = "72bb8b9f" + ("b" * 56)
    (mind.mind_dir / "last_retrain_cortex_v2.json").write_text(
        json.dumps(
            {
                "weights_sha256": c2_sha,
                "gates": [
                    {"gate": i, "passed": True, "measured": {"weights_sha256": c2_sha} if i == 6 else {}}
                    for i in range(1, 7)
                ],
            }
        ),
        encoding="utf-8",
    )
    (mind.mind_dir / "last_retrain_voice_realizer.json").write_text(
        json.dumps(
            {
                "weights_sha256": vr_sha,
                "p95_ms": 22.5,
                "heldout": {"n": 400, "bijection_rate": 0.995, "distinct_2": 0.30, "sfg_distinct_2": 0.18},
                "gates": [
                    {"gate": i, "passed": True, "measured": {"weights_sha256": vr_sha} if i == 6 else {}}
                    for i in range(1, 7)
                ],
            }
        ),
        encoding="utf-8",
    )

    client = SimpleNamespace(status=lambda: {}, close=lambda: None)
    fake_vr = SimpleNamespace(active=True, meta={"weights_sha256": vr_sha}, error="", realize=lambda *_a, **_k: None)
    fake_c2 = SimpleNamespace(active=True, meta={"weights_sha256": c2_sha}, error="")
    fake_micro = SimpleNamespace(active=False, status=lambda: {"active": False, "error": "none", "path": ""})
    session = BridgeSession(client=client, root=tmp_path, memory=mind, micro=fake_micro, voice_realizer=fake_vr)
    session.cortex_v2 = fake_c2
    assert isinstance(session._realizer, SFGRealizer)
    session._realizer.neural_fallback_count = 2

    assert live_chat._handle_command("/cortex", session, client, None, None, None)
    out = capsys.readouterr().out
    assert "cortex   : inactive" in out
    assert "torch imported: False" in out
    assert "Cortex-v2: active (ProjectX v32.1.1)" in out
    assert c2_sha in out
    assert "VoiceRealizer-v1: active (ProjectX v32.1.1)" in out
    assert vr_sha in out
    assert "neural_fallback_count: 2" in out
    assert "Gate 6: PASS" in out

    new_vr = SimpleNamespace(active=True, meta={"weights_sha256": "deadbeef" * 8}, error="", realize=lambda *_a, **_k: None)

    def fake_retrain(mind_dir, *, cpu=False, reload=None, epochs=26):
        assert mind_dir == mind.mind_dir
        assert cpu is True
        assert epochs == 5
        if reload is not None:
            reload(new_vr)
        return {"promoted": True, "gates": [{"gate": 6, "passed": True, "measured": {"ok": True}}]}

    monkeypatch.setattr(vr_promo, "retrain", fake_retrain)
    assert live_chat._handle_command("/retrain --model voice_realizer --cpu --epochs 5", session, client, None, None, None)
    retrain_out = capsys.readouterr().out
    assert "Gate 6: PASS" in retrain_out
    assert session.voice_realizer is new_vr
    assert session._realizer.neural_realizer is new_vr

    # _native_step populates grounded keys for goal/note/focus/desktop_context
    fake_mind = SimpleNamespace(
        _micro_execute_label=lambda label, text, state: SimpleNamespace(
            status="ok", executed=True, tx_id=None, reply=f"reply:{label}:{text}"
        ),
        _micro_goal_body=lambda t: t,
        _micro_completion_body=lambda t: t,
        _micro_note_body=lambda t: t,
    )
    session.mind = fake_mind
    monkeypatch.setattr(live_chat, "foreground_window", lambda: ("main.py - VS Code", "Code.exe"))
    goal_data, _ = session._native_step(PlanNode("$1", Op.ADD_GOAL, {"text": "ship v29"}, "R1"), {"text": "ship v29"}, session.state)
    note_data, _ = session._native_step(PlanNode("$2", Op.ADD_NOTE, {"text": "dark mode"}, "R1"), {"text": "dark mode"}, session.state)
    focus_data, _ = session._native_step(PlanNode("$3", Op.FOCUS_ADVICE, {}, "R0", raw_clause="focus"), {}, session.state)
    desk_data, _ = session._native_step(PlanNode("$4", Op.DESKTOP_CONTEXT, {}, "R0", raw_clause="what app"), {}, session.state)
    assert goal_data["goal"] == "ship v29" and goal_data["executed"] is True
    assert note_data["note"] == "dark mode"
    assert focus_data["focus"].startswith("reply:FOCUS_ADVICE:")
    assert desk_data["app"] == "Code.exe" and desk_data["win"] == "main.py - VS Code"


def test_sprint8_launcher_tray_args_and_cleanup(tmp_path, monkeypatch):
    from xaip_bridge import hud_app, launcher as launcher_mod, live_chat

    calls = {"ensure": [], "stop": 0, "hud": None, "live": None}

    def fake_ensure(self, *, allow_spawn=True):
        calls["ensure"].append(allow_spawn)
        return launcher_mod.KernelHandle(self.url, None, self.log_path)

    def fake_stop(self):
        calls["stop"] += 1

    monkeypatch.setattr(launcher_mod.Launcher, "ensure", fake_ensure)
    monkeypatch.setattr(launcher_mod.Launcher, "stop", fake_stop)
    monkeypatch.setattr(
        hud_app,
        "main",
        lambda argv=None: calls.__setitem__("hud", list(argv or [])) or 0,
    )
    monkeypatch.setattr(
        live_chat,
        "main",
        lambda argv=None: calls.__setitem__("live", list(argv or [])) or 0,
    )

    rc = launcher_mod.run(
        [
            "--root",
            str(tmp_path),
            "--tray",
            "--foreground-tray",
            "--hotkey",
            "Ctrl+Alt+Shift+H",
            "--voice-idle-seconds",
            "45",
            "--allow-clipboard",
            "--smoke-exit-after",
            "0.2",
            "--voice",
            "--speak",
            "--no-spawn",
        ]
    )
    assert rc == 0
    assert calls["ensure"] == [False]
    assert calls["stop"] == 1
    assert calls["live"] is None
    assert calls["hud"] is not None
    assert "--foreground" in calls["hud"]
    assert "--no-spawn" in calls["hud"]
    assert "--allow-clipboard" in calls["hud"]
    assert "--voice" in calls["hud"] and "--speak" in calls["hud"]
    assert calls["hud"][calls["hud"].index("--hotkey") + 1] == "Ctrl+Alt+Shift+H"
    assert calls["hud"][calls["hud"].index("--voice-idle-seconds") + 1] == "45.0"
    assert calls["hud"][calls["hud"].index("--smoke-exit-after") + 1] == "0.2"

    # Error inside hud_app.main still stops owned Ring 0 cleanly
    def boom_hud(_argv=None):
        raise SystemExit(7)

    monkeypatch.setattr(hud_app, "main", boom_hud)
    assert launcher_mod.run(["--root", str(tmp_path), "--tray"]) == 7
    assert calls["stop"] == 2

    # Non-tray forwards --voice-idle-seconds to live_chat
    assert launcher_mod.run(["--root", str(tmp_path), "--voice-idle-seconds", "60", "--once", "hi"]) == 0
    assert calls["live"] is not None
    assert calls["live"][calls["live"].index("--voice-idle-seconds") + 1] == "60.0"
    assert calls["stop"] == 3


def test_sprint8_hud_diagnostics_and_voice_realizer_loader(tmp_path):
    from types import SimpleNamespace

    from xaip_bridge.hud_app import HudController, _load_optional_voice_realizer
    from xaip_bridge.sfg_realizer import SFGRealizer

    vr_missing = _load_optional_voice_realizer(tmp_path)
    assert vr_missing is not None and vr_missing.active is False

    c2_sha = "4b3f9090" + ("c" * 56)
    vr_sha = "72bb8b9f" + ("d" * 56)
    vr = SimpleNamespace(active=True, meta={"weights_sha256": vr_sha}, error="", realize=lambda *_a, **_k: None)
    realizer = SFGRealizer(neural_realizer=vr)
    realizer.neural_fallback_count = 3
    session = SimpleNamespace(
        cortex_v2=SimpleNamespace(active=True, meta={"weights_sha256": c2_sha}, error=""),
        voice_realizer=vr,
        _realizer=realizer,
        micro=SimpleNamespace(active=False),
    )
    controller = HudController(session, start_worker=True)
    try:
        assert "Cortex-v2 + VR1 active" in controller.tooltip_text()
        assert "VoiceRealizer-v1" in controller.status_bar_text()
        assert controller.run_diagnostics() is True
        assert controller.wait_idle(1.0) is True
        diag = [e for e in controller.drain_events() if e.kind == "diagnostics"][-1]
        assert "Cortex-v2: active" in diag.message
        assert c2_sha in diag.message
        assert "VoiceRealizer-v1: active" in diag.message
        assert vr_sha in diag.message
        assert "fallbacks=3" in diag.message
    finally:
        controller.close()
