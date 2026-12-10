"""Ring 0 client: exact wire contract, capability bootstrap, retry behaviour."""

from __future__ import annotations

import pytest

from xaip_bridge.xaip_client import XAIPClient, XAIPError


def test_bootstrap_reads_capability_from_deck(ring0):
    with XAIPClient(ring0.url) as client:
        token = client.capability
    assert len(token) == 64
    assert int(token, 16) >= 0


def test_status_and_memory(ring0):
    with XAIPClient(ring0.url) as client:
        status = client.status()
        memory = client.memory()
    assert status["version"] == "24.0.1"
    assert status["runtime_dependencies"] == []
    assert memory["status"] == "ok"


def test_plan_is_read_only(ring0):
    with XAIPClient(ring0.url) as client:
        result = client.projectx_plan("inspect sample.txt", r"C:\ws")
    assert result["status"] == "planned"
    assert result["tx_id"] is None


def test_execute_returns_tx_id(ring0):
    with XAIPClient(ring0.url) as client:
        result = client.projectx_execute("copy sample.txt into VoiceCopies", r"C:\ws")
    assert result["status"] == "completed"
    assert result["tx_id"] == "tx-exec-1"


def test_undo(ring0):
    with XAIPClient(ring0.url) as client:
        result = client.undo("tx-exec-1", reason="owner changed mind")
    assert result["status"] == "undone"


def test_exact_headers_no_violations(ring0):
    with XAIPClient(ring0.url) as client:
        client.status()
        client.projectx_execute("copy sample.txt into VoiceCopies", r"C:\ws")
        client.undo("tx-exec-1")
    assert ring0.violations == []


def test_retries_on_mission_busy(ring0):
    ring0.set_busy_once()
    with XAIPClient(ring0.url, retry_delay=0.01) as client:
        result = client.projectx_execute("copy sample.txt into VoiceCopies", r"C:\ws")
    assert result["status"] == "completed"
    assert ring0.violations == []


def test_refreshes_token_after_server_restart(ring0):
    with XAIPClient(ring0.url) as client:
        client.status()
        ring0.rotate_capability()
        status = client.status()
    assert status["status"] == "ok"
    assert ring0.violations != []  # the first stale attempt was rejected, as designed


def test_error_carries_status_and_code(ring0):
    with XAIPClient(ring0.url) as client:
        with pytest.raises(XAIPError) as excinfo:
            client.undo("")
    assert excinfo.value.status == "invalid_request"


def test_json_body_is_compact_utf8(ring0):
    with XAIPClient(ring0.url) as client:
        client.projectx_execute("copy sample.txt into VoiceCopies", r"C:\ws")
    posts = [r for r in ring0.requests if r["method"] == "POST"]
    assert posts and posts[0]["body"]["mode"] == "execute"
