"""Zero-dependency Win32 desktop awareness and the stale-manifest diagnostic."""

from __future__ import annotations

import time

import pytest

from xaip_bridge.live_chat import BridgeSession
from xaip_bridge.win32_context import (
    DesktopContext,
    DesktopSnapshot,
    context_kind,
)
from xaip_bridge.xaip_client import XAIPClient


@pytest.fixture
def desktop(workspace):
    return DesktopContext(workspace)


def test_snapshot_shape(desktop):
    snap = desktop.snapshot()
    assert isinstance(snap, DesktopSnapshot)
    assert isinstance(snap.foreground_title, str)
    assert isinstance(snap.foreground_process, str)
    assert snap.workspace_root.endswith("workspace") or snap.workspace_root
    assert snap.captured_ms >= 0


def test_snapshot_is_fast(desktop):
    desktop.snapshot()
    started = time.perf_counter()
    desktop.snapshot()
    elapsed_ms = (time.perf_counter() - started) * 1000
    assert elapsed_ms < 20.0


def test_index_is_bounded(desktop, workspace):
    for index in range(60):
        (workspace / f"f{index:03d}.txt").write_text("x", encoding="utf-8")
    snap = desktop.snapshot()
    listed = snap.files.get(str(workspace), [])
    assert len(listed) <= desktop.max_files


def test_clipboard_only_on_request(desktop):
    silent = desktop.snapshot(include_clipboard=False)
    assert silent.clipboard_preview is None


def test_context_kind_classifier():
    assert context_kind("what window am I in?") == "window"
    assert context_kind("which app is focused") == "window"
    assert context_kind("what's on my clipboard?") == "clipboard"
    assert context_kind("what did I copy") == "clipboard"
    assert context_kind("what's in this folder?") == "folder"
    assert context_kind("inspect sample.txt") is None


def test_describe_window(desktop):
    answer = desktop.describe("what window am I in?")
    assert answer
    assert "window" in answer.lower() or "running" in answer.lower()


def test_describe_clipboard_is_honest(desktop):
    answer = desktop.describe("what's on my clipboard?")
    assert answer
    assert "clipboard" in answer.lower()


def test_describe_folder_lists_real_files(desktop):
    answer = desktop.describe("what's in this folder?")
    assert "sample.txt" in answer


def test_headless_degrades_to_stub(workspace, monkeypatch):
    import xaip_bridge.win32_context as module

    monkeypatch.setattr(module, "IS_WINDOWS", False)
    headless = DesktopContext(workspace)
    snap = headless.snapshot(include_clipboard=True)
    assert snap.foreground_title == ""
    assert snap.foreground_process == ""
    assert snap.clipboard_preview is None
    assert headless.describe("what window am I in?")


def test_rss_footprint_is_small(workspace):
    from xaip_bridge.voice_io import rss_mib

    before = rss_mib()
    DesktopContext(workspace).snapshot()
    after = rss_mib()
    assert after - before < 2.0


# -- stale manifest --------------------------------------------------------
def test_stale_manifest_hint(workspace, ring0):
    (workspace / "STRUCTURE_MANIFEST.json").write_text(
        '{"schema": "projectx-structure-v1", "payload": {}}', encoding="utf-8"
    )
    ring0.set_protection_violation_once()
    with XAIPClient(ring0.url, retry_delay=0.01) as client:
        session = BridgeSession(client=client, root=workspace)
        result = session.handle("copy sample into VoiceCopies")

    assert result.status == "clarify"
    assert result.executed is False
    text = result.reply.lower()
    assert "manifest" in text
    assert "archive" in text or "clear" in text
    assert (workspace / "STRUCTURE_MANIFEST.json").exists(), "bridge deleted owner evidence"


def test_no_manifest_hint_when_absent(workspace, ring0):
    ring0.set_protection_violation_once()
    with XAIPClient(ring0.url, retry_delay=0.01) as client:
        session = BridgeSession(client=client, root=workspace)
        result = session.handle("copy sample into VoiceCopies")
    assert result.status == "clarify"
    assert "manifest" not in result.reply.lower()
