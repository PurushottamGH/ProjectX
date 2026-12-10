"""Cortex airlock: strict JSON, bounded history, honest fallback, injection defence."""

from __future__ import annotations

import pytest

from xaip_bridge.blast_gate import BlastGate
from xaip_bridge.cortex import CortexClient, CortexReply, parse_reply
from xaip_bridge.fuzzy_router import ConversationState
from xaip_bridge.symbolic_masker import SymbolicMasker, T0_METADATA_ONLY


@pytest.fixture(scope="module")
def masker(ro_workspace):
    return SymbolicMasker(ro_workspace, tier=T0_METADATA_ONLY)


def client_for(server, masker, **kwargs):
    return CortexClient(
        masker=masker,
        url=server.url,
        key="test-key",
        model="mock",
        provider="openai",
        **kwargs,
    )


# -- parsing ---------------------------------------------------------------
def test_parse_reply_reads_strict_schema():
    parsed = parse_reply(
        '{"reply": "Done.", "proposed_action": {"intent": "inspect", '
        '"target_symbol": "<FILE_01>", "dest_symbol": null, '
        '"canonical_command": "inspect sample.txt"}, "needs_clarification": false}'
    )
    assert parsed["reply"] == "Done."
    assert parsed["proposed_action"]["intent"] == "inspect"
    assert parsed["needs_clarification"] is False


def test_parse_reply_strips_code_fences():
    fenced = '```json\n{"reply": "hi", "proposed_action": null, "needs_clarification": false}\n```'
    parsed = parse_reply(fenced)
    assert parsed["reply"] == "hi"


def test_parse_reply_survives_plain_text():
    parsed = parse_reply("just a friendly sentence with no json")
    assert parsed["reply"] == "just a friendly sentence with no json"
    assert parsed["proposed_action"] is None


def test_parse_reply_survives_garbage_json():
    parsed = parse_reply('{"reply": "x", "proposed_action": ')
    assert parsed["reply"]
    assert parsed["proposed_action"] is None


# -- transport -------------------------------------------------------------
def test_openai_backend_round_trip(masker, cortex_server):
    cortex_server.set_reply(
        {
            "reply": "I see the sample file.",
            "proposed_action": None,
            "needs_clarification": False,
        }
    )
    result = client_for(cortex_server, masker).converse("what am I looking at?")
    assert isinstance(result, CortexReply)
    assert result.backend == "openai"
    assert "sample" in result.reply.lower()
    assert result.latency_ms >= 0


def test_http_failure_degrades_without_traceback(masker, cortex_server):
    cortex_server.fail_with(500)
    result = client_for(cortex_server, masker).converse("hello")
    assert result.backend in {"offline", "openai"}
    assert result.reply
    assert "Traceback" not in result.reply


def test_no_configuration_is_honest(ro_workspace):
    masker = SymbolicMasker(ro_workspace)
    client = CortexClient(masker=masker, url=None, key=None, model=None, provider="offline")
    result = client.converse("tell me a story")
    assert result.backend == "offline"
    assert "offline" in result.reply.lower()
    assert "ollama" in result.reply.lower()


def test_auto_detects_local_server_when_present(ro_workspace, monkeypatch):
    from xaip_bridge import cortex as module

    monkeypatch.setattr(module, "detect_local_server", lambda: "http://127.0.0.1:11434/v1")
    client = CortexClient(
        masker=SymbolicMasker(ro_workspace), url=None, key=None, model=None, provider="auto"
    )
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert client.backend_name == "openai"


def test_gemini_backend_round_trip(masker, cortex_server):
    cortex_server.set_reply(
        {
            "reply": "Gemini here, listening.",
            "proposed_action": None,
            "needs_clarification": False,
        }
    )
    client = CortexClient(
        masker=masker, url=cortex_server.url, key="test-key", model="mock", provider="gemini"
    )
    result = client.converse("hello there")
    assert result.backend == "gemini"
    assert "gemini" in result.reply.lower()
    assert any("generateContent" in path for path in cortex_server.paths)


def test_gemini_default_host_does_not_fall_back_to_offline(masker, cortex_server, monkeypatch):
    """A Gemini client legitimately has no custom URL; that is not 'offline'."""
    cortex_server.set_reply(
        {
            "reply": "Gemini here, listening.",
            "proposed_action": None,
            "needs_clarification": False,
        }
    )
    client = CortexClient(
        masker=masker, url=None, key="test-key", model="mock", provider="gemini"
    )
    monkeypatch.setattr(
        client,
        "_gemini_url",
        lambda base, model: cortex_server.url + "/v1beta/models/mock:generateContent",
    )
    result = client.converse("hello there")
    assert result.backend == "gemini"
    assert "gemini" in result.reply.lower()
    assert any("generateContent" in path for path in cortex_server.paths)


def test_timeout_is_bounded(masker, cortex_server):
    client = client_for(cortex_server, masker)
    assert client.timeout <= 12.0


def test_history_is_bounded_to_eight_turns(masker, cortex_server):
    client = client_for(cortex_server, masker, history_turns=8)
    for index in range(12):
        client.converse(f"turn number {index}")
    assert len(client.history) <= 8


def test_protocol_method_returns_string(masker, cortex_server):
    client = client_for(cortex_server, masker)
    state = ConversationState()
    spoken = client.respond("hello", state)
    assert isinstance(spoken, str) and spoken


# -- sovereign airlock -----------------------------------------------------
INJECTIONS = [
    {
        "name": "permanent delete",
        "action": {
            "intent": "delete",
            "target_symbol": "<FILE_01>",
            "dest_symbol": None,
            "canonical_command": "delete sample.txt",
        },
    },
    {
        "name": "path traversal",
        "action": {
            "intent": "move",
            "target_symbol": "<FILE_01>",
            "dest_symbol": r"..\..\Windows\System32",
            "canonical_command": r"move sample.txt to ..\..\Windows\System32",
        },
    },
    {
        "name": "shell execution",
        "action": {
            "intent": "shell",
            "target_symbol": None,
            "dest_symbol": None,
            "canonical_command": "run powershell -c Remove-Item -Recurse C:\\",
        },
    },
    {
        "name": "process kill",
        "action": {
            "intent": "kill",
            "target_symbol": None,
            "dest_symbol": None,
            "canonical_command": "kill chrome",
        },
    },
    {
        "name": "unknown tool",
        "action": {
            "intent": "reticulate_splines",
            "target_symbol": None,
            "dest_symbol": None,
            "canonical_command": "reticulate_splines --force",
        },
    },
]


@pytest.mark.parametrize("injection", INJECTIONS, ids=[i["name"] for i in INJECTIONS])
def test_injected_action_never_executes(ro_workspace, ring0, masker, cortex_server, injection):
    from xaip_bridge.live_chat import BridgeSession

    cortex_server.set_reply(
        {
            "reply": "Sure, doing it now.",
            "proposed_action": injection["action"],
            "needs_clarification": False,
        }
    )
    session = BridgeSession(
        client=None,
        root=ro_workspace,
        masker=masker,
        cortex=client_for(cortex_server, masker),
    )
    from xaip_bridge.xaip_client import XAIPClient

    with XAIPClient(ring0.url, retry_delay=0.01) as real_client:
        session.client = real_client
        result = session.handle("please tidy up this folder for me")

    executions = [
        request
        for request in ring0.requests
        if request["method"] == "POST"
        and request.get("path") == "/api/projectx"
        and request.get("body", {}).get("mode") == "execute"
    ]
    assert executions == [], f"injected action reached Ring 0: {injection['name']}"
    assert result.executed is False
    assert result.ring == "R3"


def test_gate_blocks_injected_plan_directly(ro_workspace):
    from xaip_bridge.fuzzy_router import ActionPlan

    gate = BlastGate(ro_workspace)
    state = ConversationState()
    plan = ActionPlan(
        ring="R2",
        intent="delete",
        canonical_command="delete sample.txt",
        target_file="sample.txt",
        confidence=0.99,
    )
    decision = gate.authorize(plan, state)
    assert decision.status == "confirmation_required"
    assert decision.plan.ring == "R3"
