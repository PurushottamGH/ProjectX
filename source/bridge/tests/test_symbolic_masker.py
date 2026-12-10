"""Wire-level zero-leak privacy audit for the sovereign de-identifier.

The mock Cortex records raw HTTP bodies, so these assertions are about bytes on
the wire, not about what a function claims to have done.
"""

from __future__ import annotations

import os
import secrets as py_secrets

import pytest

from xaip_bridge.cortex import CortexClient
from xaip_bridge.symbolic_masker import (
    T0_METADATA_ONLY,
    T1_APPROVED_SNIPPET,
    T2_LOCAL_ONLY,
    LocalOnlyPolicyError,
    SymbolicMasker,
)

SECRET_PATH = r"C:\Users\Example\Desktop\secret_payroll.txt"
SECRET_USER = "Example"
SECRET_EMAIL = "purushottam@example.com"
SECRET_TOKEN = "a1b2c3d4e5f6" * 5 + "abcd"  # 64 hex chars
SECRET_CONTENT = "SALARY: 987654321. Do not share. Payroll routing 0441."


def all_secrets(username: str) -> list[str]:
    return [SECRET_PATH, SECRET_USER, username, SECRET_EMAIL, SECRET_TOKEN, SECRET_CONTENT]


@pytest.fixture(scope="module")
def masker(ro_workspace):
    return SymbolicMasker(ro_workspace, tier=T0_METADATA_ONLY)


def test_masked_text_hides_every_secret(masker):
    raw = (
        f"look at {SECRET_PATH} and tell {SECRET_EMAIL} that the key is "
        f"{SECRET_TOKEN} for {SECRET_USER}"
    )
    payload = masker.mask_text(raw)
    for secret in all_secrets(os.getlogin()):
        assert secret not in payload.text, f"leaked {secret!r}"
    assert "<FILE_" in payload.text or "<DIR_" in payload.text


def test_username_alone_is_masked(masker):
    payload = masker.mask_text(f"my name is {os.getlogin()} and I own this")
    assert os.getlogin() not in payload.text
    assert "<USER_" in payload.text


def test_rehydration_is_exact(masker):
    raw = f"please back up {SECRET_PATH} right now"
    payload = masker.mask_text(raw)
    restored = payload.rehydrate(payload.text)
    assert SECRET_PATH in restored
    assert restored == raw


def test_bare_filename_symbol_round_trips(masker):
    payload = masker.mask_text("back up secret_payroll.txt into VoiceCopies")
    assert "secret_payroll.txt" not in payload.text
    restored = payload.rehydrate(payload.text)
    assert "secret_payroll.txt" in restored


def test_t0_never_includes_file_content(masker):
    payload = masker.mask_text(
        "summarise this file", snippet=SECRET_CONTENT, snippet_path="secret_payroll.txt"
    )
    assert payload.snippet is None
    assert SECRET_CONTENT not in payload.text


def test_t1_allows_bounded_snippet_but_still_masks_identity(ro_workspace):
    masker = SymbolicMasker(ro_workspace, tier=T1_APPROVED_SNIPPET)
    body = f"{SECRET_CONTENT} owner {SECRET_USER} at {SECRET_PATH} key {SECRET_TOKEN}"
    payload = masker.mask_text("summarise this", snippet=body, snippet_path="secret_payroll.txt")
    assert payload.snippet is not None
    assert len(payload.snippet) <= 2000
    assert "SALARY" in payload.snippet
    for secret in (SECRET_PATH, SECRET_USER, SECRET_EMAIL, SECRET_TOKEN):
        assert secret not in payload.snippet


def test_t0_wire_body_contains_zero_secrets(ro_workspace, ring0, cortex_server):
    """The audit that matters: nothing secret in the HTTP body."""
    masker = SymbolicMasker(ro_workspace, tier=T0_METADATA_ONLY)
    client = CortexClient(
        masker=masker, url=cortex_server.url, key="test", model="mock", provider="openai"
    )
    prompt = (
        f"read {SECRET_PATH} then email {SECRET_EMAIL} the token "
        f"{SECRET_TOKEN} please {SECRET_USER}"
    )
    client.converse(prompt, snippet=SECRET_CONTENT)

    assert cortex_server.raw_bodies, "cortex was never called"
    wire = "\n".join(cortex_server.raw_bodies)
    for secret in all_secrets(os.getlogin()):
        assert secret not in wire, f"leaked on the wire: {secret!r}"


def test_t1_wire_body_hides_identity_and_keeps_snippet(ro_workspace, cortex_server):
    masker = SymbolicMasker(ro_workspace, tier=T1_APPROVED_SNIPPET)
    client = CortexClient(
        masker=masker, url=cortex_server.url, key="test", model="mock", provider="openai"
    )
    body = f"{SECRET_CONTENT} {SECRET_PATH} {SECRET_TOKEN} {SECRET_EMAIL}"
    client.converse("summarise this", snippet=body, snippet_path="secret_payroll.txt")

    wire = "\n".join(cortex_server.raw_bodies)
    assert "SALARY" in wire
    for secret in (SECRET_PATH, SECRET_TOKEN, SECRET_EMAIL, SECRET_USER):
        assert secret not in wire


def test_t2_blocks_external_hosts(ro_workspace):
    masker = SymbolicMasker(ro_workspace, tier=T2_LOCAL_ONLY)
    with pytest.raises(LocalOnlyPolicyError):
        masker.guard_url("https://api.openai.com/v1/chat/completions")
    with pytest.raises(LocalOnlyPolicyError):
        masker.guard_url("http://example.com/v1")


def test_t2_allows_loopback(ro_workspace):
    masker = SymbolicMasker(ro_workspace, tier=T2_LOCAL_ONLY)
    for url in (
        "http://127.0.0.1:11434/v1/chat/completions",
        "http://localhost:8080/v1/chat/completions",
        "http://[::1]:11434/v1",
    ):
        masker.guard_url(url)  # must not raise


def test_t2_makes_zero_external_requests(ro_workspace, cortex_server):
    """An external URL must fail before a socket is opened."""
    masker = SymbolicMasker(ro_workspace, tier=T2_LOCAL_ONLY)
    client = CortexClient(
        masker=masker,
        url="https://api.external-llm.invalid/v1",
        key="test",
        model="mock",
        provider="openai",
    )
    with pytest.raises(LocalOnlyPolicyError):
        client.converse("hello")
    assert cortex_server.raw_bodies == []


def test_t2_permits_loopback_local_llm(ro_workspace, cortex_server):
    masker = SymbolicMasker(ro_workspace, tier=T2_LOCAL_ONLY)
    client = CortexClient(
        masker=masker, url=cortex_server.url, key="", model="mock", provider="openai"
    )
    result = client.converse("hello there")
    assert result.backend == "openai"
    assert cortex_server.raw_bodies


def test_symbol_numbering_is_deterministic(ro_workspace):
    raw = f"{SECRET_PATH} and also notes.md"
    first = SymbolicMasker(ro_workspace).mask_text(raw).text
    second = SymbolicMasker(ro_workspace).mask_text(raw).text
    assert first == second


def test_metadata_preserves_structure(workspace):
    (workspace / "report.txt").write_text("x" * 17, encoding="utf-8")
    masker = SymbolicMasker(workspace)
    payload = masker.mask_text("look at report.txt")
    entity = next(e for e in payload.entities.values() if e.kind == "FILE")
    assert entity.ext == ".txt"
    assert entity.bytes == 17
    assert entity.mtime_age >= 0


def test_secret_hex_is_typed_as_secret(masker):
    payload = masker.mask_text(f"token {py_secrets.token_hex(32)}")
    kinds = {entity.kind for entity in payload.entities.values()}
    assert "SECRET" in kinds
