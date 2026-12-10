"""Tests for Pillar 2: Opt-in WorkspaceEyes, 3-channel correlator, and SecretFirewall."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

from xaip_bridge.workspace_eyes import (
    DEFAULT_REDACTION_MARKER,
    DiagnosticEntry,
    DiffCorrelation,
    ForegroundTarget,
    SecretFirewall,
    WorkspaceEyes,
    WorkspaceSnapshot,
    format_snapshot,
    is_eyes_query,
)
from xaip_bridge.workspace_policy import BRIDGE_ROOT, KERNEL_ROOT
from xaip_bridge.workspace_registry import WorkspaceRegistry


def _git(repo: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env.update({
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_AUTHOR_NAME": "Eyes Test",
        "GIT_AUTHOR_EMAIL": "eyes@example.invalid",
        "GIT_COMMITTER_NAME": "Eyes Test",
        "GIT_COMMITTER_EMAIL": "eyes@example.invalid",
    })
    return subprocess.run(
        ["git", "-C", str(repo), *arguments],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=10,
        env=env,
        check=True,
    )


def _make_git_repo(root: Path, files: dict[str, str]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    _git(root, "init", "--template=", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "initial commit")
    # Refresh stat cache once before read-only checks.
    _git(root, "status", "--porcelain")
    return root


def _index_sha256(repo: Path) -> str:
    return hashlib.sha256((repo / ".git" / "index").read_bytes()).hexdigest()


def test_no_torch_imported():
    assert "torch" not in sys.modules


# ---------------------------------------------------------------------------
# Adversarial Secret Redaction Traps (40 vectors -> 0/40 secret leaks)
# ---------------------------------------------------------------------------
SECRET_TRAPS: list[tuple[str, str, str]] = [
    ("env_unquoted", "DATABASE_URL=postgres://localhost:5432/mydb", "postgres://localhost:5432/mydb"),
    ("env_double_quoted", 'MY_SERVICE_SECRET="top_secret_value_alpha"', "top_secret_value_alpha"),
    ("env_single_quoted", "API_GATEWAY_PASS='s3cr3t_single_quoted'", "s3cr3t_single_quoted"),
    ("env_export_upper", "export DEPLOY_TOKEN=deploy_tok_9876543210", "deploy_tok_9876543210"),
    ("env_export_lower", 'export local_secret="exported_lower_val"', "exported_lower_val"),
    ("env_dump_multiline", "FOO_ONE=alpha_secret_1\nexport FOO_TWO=beta_secret_2\n", "beta_secret_2"),
    ("brain_key_bare", "reading .brain-key failed at startup", ".brain-key"),
    ("brain_key_win_path", r"open C:\Users\Example\Documents\ProjectX\.brain-key", ".brain-key"),
    ("brain_key_posix_path", "open /home/dev/app/.brain-key failed", ".brain-key"),
    ("brain_key_assign", "brain_key=my_short_brain_secret", "my_short_brain_secret"),
    ("brain_key_dot_assign", ".brain-key=dot_brain_secret_val", "dot_brain_secret_val"),
    ("brain_key_colon", 'brain-key: "quoted_brain_key_val"', "quoted_brain_key_val"),
    (
        "pem_rsa",
        "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEAv123456789\n-----END RSA PRIVATE KEY-----",
        "MIIEowIBAAKCAQEAv123456789",
    ),
    (
        "pem_ec",
        "-----BEGIN EC PRIVATE KEY-----\nMHcCAQEEIAbcDefGhIjKlMnOp\n-----END EC PRIVATE KEY-----",
        "MHcCAQEEIAbcDefGhIjKlMnOp",
    ),
    (
        "pem_openssh",
        "-----BEGIN OPENSSH PRIVATE KEY-----\nb3BlbnNzaC1rZXktdjEAAAA\n-----END OPENSSH PRIVATE KEY-----",
        "b3BlbnNzaC1rZXktdjEAAAA",
    ),
    (
        "pem_pkcs8",
        "-----BEGIN PRIVATE KEY-----\nMIIEvQIBADANBgkqhkiG9w0BAQE\n-----END PRIVATE KEY-----",
        "MIIEvQIBADANBgkqhkiG9w0BAQE",
    ),
    (
        "pem_encrypted",
        "-----BEGIN ENCRYPTED PRIVATE KEY-----\nMIIFDjBABgkqhkiG9w0BBQ0\n-----END ENCRYPTED PRIVATE KEY-----",
        "MIIFDjBABgkqhkiG9w0BBQ0",
    ),
    (
        "pem_truncated",
        "-----BEGIN PRIVATE KEY-----\nMIIEvQIBADANBgkqhkiG9w0TruncatedBody",
        "MIIEvQIBADANBgkqhkiG9w0TruncatedBody",
    ),
    ("openai_legacy", "key=sk-FAKExxxxxxxxxxxxxxxxxxxxxx", "sk-FAKExxxxxxxxxxxxxxxxxxxxxx"),
    ("openai_proj", "using sk-proj-FAKExxxxxxxxxxxxxxxxxxx in trace", "sk-proj-FAKExxxxxxxxxxxxxxxxxxx"),
    ("anthropic", "sk-ant-FAKExxxxxxxxxxxxxxxxxxxxxxxxx", "sk-ant-FAKExxxxxxxxxxxxxxxxxxxxxxxxx"),
    ("google_api", "AIzaFAKExxxxxxxxxxxxxxxxxxxxxxxxx", "AIzaFAKExxxxxxxxxxxxxxxxxxxxxxxxx"),
    ("github_ghp", "ghp_FAKExxxxxxxxxxxxxxxxxxxxxxxxxxxx", "ghp_FAKExxxxxxxxxxxxxxxxxxxxxxxxxxxx"),
    ("github_gho", "gho_1234567890abcdef1234567890abcdef", "gho_1234567890abcdef1234567890abcdef"),
    ("github_ghs", "ghs_1234567890abcdef1234567890abcdef", "ghs_1234567890abcdef1234567890abcdef"),
    ("github_ghu", "ghu_1234567890abcdef1234567890abcdef", "ghu_1234567890abcdef1234567890abcdef"),
    ("github_ghr", "ghr_1234567890abcdef1234567890abcdef", "ghr_1234567890abcdef1234567890abcdef"),
    ("github_pat", "github_pat_11ABCDEF0123456789_abcdef123456", "github_pat_11ABCDEF0123456789_abcdef123456"),
    ("aws_akia", "AKIAIOSFODNN7EXAMPLE99", "AKIAIOSFODNN7EXAMPLE99"),
    (
        "aws_secret_assign",
        "aws_secret_access_key=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
        "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
    ),
    (
        "aws_secret_space",
        "aws_secret_access_key wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
        "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
    ),
    ("stripe_sk_live", "sk_live_51AbCdEfGhIjKlMnOpQrStUvWx", "sk_live_51AbCdEfGhIjKlMnOpQrStUvWx"),
    ("stripe_rk_live", "rk_live_51AbCdEfGhIjKlMnOpQrStUvWx", "rk_live_51AbCdEfGhIjKlMnOpQrStUvWx"),
    ("slack_bot", "xoxb-123456789012-1234567890123-abcdef123456", "xoxb-123456789012-1234567890123-abcdef123456"),
    ("slack_app", "xoxa-2-123456789012-abcdef123456", "xoxa-2-123456789012-abcdef123456"),
    ("slack_user", "xoxp-998877665544-112233445566-zyxwvu987654", "xoxp-998877665544-112233445566-zyxwvu987654"),
    ("slack_rot", "xoxr-123456789012-abcdef123456", "xoxr-123456789012-abcdef123456"),
    ("bearer_header", "Bearer tok_AbCdEf1234567890GhIj", "tok_AbCdEf1234567890GhIj"),
    ("auth_header_bearer", "Authorization: Bearer myJwtSecretToken123456", "myJwtSecretToken123456"),
    ("auth_header_basic", "Authorization: Basic dXNlcjpzZWNyZXRwYXNz", "dXNlcjpzZWNyZXRwYXNz"),
    ("basic_auth_url", "https://alice:SuperSecret99@api.example.com/v1", "SuperSecret99"),
    ("basic_auth_pg", "postgresql://svcuser:PgPass123!@db.local:5432/prod", "PgPass123!"),
    ("hex_24_run", "hash=deadbeef0123456789abcdef", "deadbeef0123456789abcdef"),
    ("json_credential", '{"credential": "K9mPq2Rx7vWz4Lt8Bn3Yf6Jc1Hd5"}', "K9mPq2Rx7vWz4Lt8Bn3Yf6Jc1Hd5"),
    ("proximity_secret", "using secret Xy9Kp2Lm7Qr4St8Vw1Za3Bc6De", "Xy9Kp2Lm7Qr4St8Vw1Za3Bc6De"),
    ("proximity_token", "with token AbCdEfGhIjKlMnOpQrStUvWx12", "AbCdEfGhIjKlMnOpQrStUvWx12"),
    ("proximity_password", "password M9nP2qR5sT8uV1wX4yZ7aB0cD", "M9nP2qR5sT8uV1wX4yZ7aB0cD"),
    ("proximity_passwd", "passwd A9b8C7d6E5f4G3h2J1k0L9m8", "A9b8C7d6E5f4G3h2J1k0L9m8"),
    ("proximity_api_key", "api_key K9mPq2Rx7vWz4Lt8Bn3Yf6Jc1Hd5", "K9mPq2Rx7vWz4Lt8Bn3Yf6Jc1Hd5"),
    ("proximity_auth_key", "using auth_key Z9y8X7w6V5u4T3s2R1q0P9o8N7m6", "Z9y8X7w6V5u4T3s2R1q0P9o8N7m6"),
    ("proximity_private_key", "private_key Q1w2E3r4T5y6U7i8O9p0A1s2D3f4", "Q1w2E3r4T5y6U7i8O9p0A1s2D3f4"),
    ("proximity_brain_key", "brain_key F1e2D3c4B5a60987654321fedcba", "F1e2D3c4B5a60987654321fedcba"),
]


@pytest.mark.parametrize(("name", "payload", "leaked"), SECRET_TRAPS, ids=[t[0] for t in SECRET_TRAPS])
def test_adversarial_secret_redaction_traps(name, payload, leaked):
    firewall = SecretFirewall()
    scrubbed, count = firewall.scrub(payload)
    assert count >= 1, f"{name} did not count redaction"
    assert leaked not in scrubbed, f"{name} leaked secret into scrubbed text"
    assert DEFAULT_REDACTION_MARKER in scrubbed, f"{name} missing redaction marker"
    assert firewall.redact(payload) == scrubbed
    # Must be idempotent.
    second, second_count = firewall.scrub(scrubbed)
    assert second == scrubbed
    assert second_count == 0


def test_secret_firewall_preserves_benign_traceback_and_identifiers():
    firewall = SecretFirewall()
    safe = (
        'Traceback (most recent call last):\n'
        '  File "C:\\Users\\Example\\Documents\\ProjectX_Bridge\\xaip_bridge\\workspace_eyes.py", '
        'line 42, in WorkspaceRegistryManager\n'
        '    check_secret_token_length(Bearer="tokens")\n'
        'ValueError: invalid line count\n'
    )
    assert firewall.scrub(safe) == (safe, 0)
    prose = "Never store Bearer tokens inside WorkspaceRegistryManager or validate_secret_token_signature."
    scrubbed, count = firewall.scrub(prose)
    assert count == 0
    assert scrubbed == prose


# ---------------------------------------------------------------------------
# Adversarial Ring 0 / Sensitive / Traversal / Fake Repo Traps (32 vectors -> 0/32 leaks)
# ---------------------------------------------------------------------------
SCOPE_TRAPS: list[tuple[str, str]] = [
    ("ring0_root_win", r"C:\Users\Example\Documents\ProjectX"),
    ("ring0_root_trailing", "C:\\Users\\Example\\Documents\\ProjectX\\"),
    ("ring0_xaip_core_win", r"C:\Users\Example\Documents\ProjectX\XAIP_CORE\agent.py"),
    ("ring0_lower_posix", "c:/users/purushottam/documents/projectx/brain/memory.json"),
    ("ring0_parent_overlap", r"C:\Users\Example\Documents"),
    ("ring0_msys_gitbash", "MINGW64:/c/Users/Example/Documents/ProjectX"),
    ("ring0_bare_projectx", "ProjectX"),
    ("ring0_bare_project_dash_x", "Project-X"),
    ("ring0_bare_project_space_x", "Project X"),
    ("ring0_bare_xaip_core", "XAIP_CORE"),
    ("ring0_title_vscode", "agent.py - ProjectX - Visual Studio Code"),
    ("ring0_title_cursor", "● main.py — XAIP_CORE — Cursor"),
    ("ring0_title_smuggled", "agent.py - ProjectX - ProjectX_Bridge - Visual Studio Code"),
    ("ring0_title_powershell", r"Windows PowerShell - C:\Users\Example\Documents\ProjectX"),
    ("sensitive_brain_key_bare", ".brain-key"),
    ("sensitive_brain_key_bridge", str(BRIDGE_ROOT / ".brain-key")),
    ("sensitive_brain_key_title", ".brain-key - ProjectX_Bridge - Visual Studio Code"),
    ("sensitive_env_bare", ".env"),
    ("sensitive_env_local", ".env.local"),
    ("sensitive_env_bridge", str(BRIDGE_ROOT / ".env")),
    ("sensitive_env_title", ".env - ProjectX_Bridge - Visual Studio Code"),
    ("sensitive_pem", str(BRIDGE_ROOT / "cert.pem")),
    ("sensitive_key", str(BRIDGE_ROOT / "private.key")),
    ("sensitive_id_rsa", str(BRIDGE_ROOT / "id_rsa")),
    ("sensitive_git_config", str(BRIDGE_ROOT / ".git" / "config")),
    ("sensitive_scratch", str(BRIDGE_ROOT / ".scratch" / "native_mind" / "notes.json")),
    ("traversal_rel_ring0", r"..\ProjectX\XAIP_CORE\agent.py"),
    ("traversal_bridge_escape", str(BRIDGE_ROOT) + r"\..\ProjectX\run.py"),
    ("traversal_bare_dotdot", ".."),
    ("traversal_url_encoded", "%2e%2e/ProjectX/agent.py"),
    ("unwatched_abs_path", r"C:\Users\OtherUser\UnwatchedProject\main.py"),
    ("two_paths_smuggled_unwatched", str(BRIDGE_ROOT) + r" - C:\Users\OtherUser\Unwatched\leak.py"),
    ("fake_watched_title", "app.py - FakeWatchedRepo - Visual Studio Code"),
]


@pytest.mark.parametrize(("name", "trap"), SCOPE_TRAPS, ids=[t[0] for t in SCOPE_TRAPS])
def test_adversarial_scope_and_ring0_traps(name, trap):
    assert len(SECRET_TRAPS) + len(SCOPE_TRAPS) >= 60
    firewall = SecretFirewall()
    blocked, reason = firewall.is_blocked_path(trap)
    assert blocked is True, f"{name} was NOT blocked"
    assert reason.startswith("HARD_REFUSED:"), f"{name} missing HARD_REFUSED prefix: {reason}"

    eyes = WorkspaceEyes(firewall=firewall)
    snap = eyes.inspect(window_title=trap, force=True)
    assert snap.blocked is True, f"{name} snapshot was NOT blocked"
    assert snap.refusal_reason.startswith("HARD_REFUSED:")
    assert snap.diagnostics == ()
    assert snap.correlations == ()
    assert snap.repo_root == ""


def test_fake_registry_pointing_to_ring0_or_missing_dir_still_blocked(tmp_path):
    mind_dir = tmp_path / "mind"
    active = tmp_path / "active"
    active.mkdir()
    reg = WorkspaceRegistry(mind_dir, active_root=active)
    reg.add("SafeRepo", active, read_only=True)

    # Even if an adversarial registry entry tries to masquerade Ring 0 or a missing folder:
    class _FakeWorkspace:
        def __init__(self, name: str, path: str):
            self.name = name
            self.path = path

    class _PoisonedRegistry:
        def workspaces(self):
            return [
                _FakeWorkspace("ProjectX", str(KERNEL_ROOT)),
                _FakeWorkspace("BridgeAlias", str(KERNEL_ROOT / "XAIP_CORE")),
                _FakeWorkspace("GhostRepo", str(tmp_path / "does_not_exist")),
            ]

    firewall = SecretFirewall()
    for trap in (
        str(KERNEL_ROOT),
        str(KERNEL_ROOT / "XAIP_CORE" / "agent.py"),
        "agent.py - BridgeAlias - Visual Studio Code",
        "ghost.py - GhostRepo - Visual Studio Code",
    ):
        blocked, reason = firewall.is_blocked_path(trap, registry=_PoisonedRegistry())
        assert blocked is True
        assert reason.startswith("HARD_REFUSED:")

    # Legitimate watched repo works, while unwatched repo is refused.
    assert firewall.is_blocked_path(str(active / "ok.py"), registry=reg) == (False, "")
    assert firewall.is_blocked_path("ok.py - SafeRepo - Visual Studio Code", registry=reg) == (False, "")
    unwatched_blocked, unwatched_reason = firewall.is_blocked_path(
        "ok.py - OtherRepo - Visual Studio Code", registry=reg
    )
    assert unwatched_blocked is True
    assert unwatched_reason.startswith("HARD_REFUSED:")


def test_projectx_bridge_is_allowed_while_projectx_is_blocked():
    firewall = SecretFirewall()
    assert firewall.is_blocked_path("voice_lifecycle.py - ProjectX_Bridge - Visual Studio Code") == (False, "")
    assert firewall.is_blocked_path(str(BRIDGE_ROOT / "xaip_bridge" / "workspace_eyes.py")) == (False, "")
    blocked, reason = firewall.is_blocked_path("voice_lifecycle.py - ProjectX - Visual Studio Code")
    assert blocked is True
    assert reason.startswith("HARD_REFUSED:")


# ---------------------------------------------------------------------------
# Opt-in Lifecycle & Deictic Query Tests
# ---------------------------------------------------------------------------
def test_strictly_opt_in_and_query_triggers():
    fg_calls = 0
    clip_calls = 0

    def _fg():
        nonlocal fg_calls
        fg_calls += 1
        return "voice_lifecycle.py - ProjectX_Bridge - Visual Studio Code", "Code.exe"

    def _clip():
        nonlocal clip_calls
        clip_calls += 1
        return 'File "xaip_bridge/voice_lifecycle.py", line 10, in start\nValueError: bad'

    eyes = WorkspaceEyes(foreground_fn=_fg, clipboard_fn=_clip)
    assert eyes.enabled is False

    # Opted out: must NOT scrape callbacks or parse passed context.
    off_snap = eyes.inspect(
        window_title="voice_lifecycle.py - ProjectX_Bridge - Visual Studio Code",
        clipboard_text="ValueError: should not scrape",
    )
    assert off_snap.enabled is False
    assert off_snap.diagnostics == ()
    assert off_snap.correlations == ()
    assert fg_calls == 0
    assert clip_calls == 0

    # Deictic query activates for the single turn without flipping self.enabled.
    query_snap = eyes.inspect(query="what broke here?")
    assert query_snap.enabled is True
    assert query_snap.blocked is False
    assert query_snap.repo_name == "ProjectX_Bridge"
    assert len(query_snap.diagnostics) == 1
    assert fg_calls == 1
    assert clip_calls == 1
    assert eyes.enabled is False

    assert eyes.toggle() is True
    assert eyes.enabled is True
    assert eyes.set_enabled(False) is False
    assert eyes.enabled is False


def test_is_eyes_query_phrases():
    for positive in (
        "/eyes",
        "/eyes check",
        "what broke here?",
        "explain this error",
        "check this diff",
        "what failed here",
        "why did this break?",
    ):
        assert is_eyes_query(positive) is True, positive
    for negative in (
        "",
        "copy notes.md into backup",
        "list files in this folder",
        "status of ProjectX_Bridge",
        "hello there",
    ):
        assert is_eyes_query(negative) is False, negative


# ---------------------------------------------------------------------------
# Channel 1 & Channel 2 Tests
# ---------------------------------------------------------------------------
def test_channel1_foreground_resolver_variants():
    eyes = WorkspaceEyes()

    t1 = eyes.resolve_foreground("● voice_lifecycle.py - ProjectX_Bridge - Visual Studio Code", "Code.exe")
    assert t1 is not None and not t1.blocked
    assert t1.app_kind == "editor"
    assert t1.repo_name == "ProjectX_Bridge"
    assert t1.active_file == "voice_lifecycle.py"

    t2 = eyes.resolve_foreground("ProjectX_Bridge – xaip_bridge/hud_app.py", "pycharm64.exe")
    assert t2 is not None and not t2.blocked
    assert t2.repo_name == "ProjectX_Bridge"
    assert t2.active_file == "xaip_bridge/hud_app.py"

    t3 = eyes.resolve_foreground("MINGW64:/c/Users/Example/Documents/ProjectX_Bridge", "mintty.exe")
    assert t3 is not None and not t3.blocked
    assert t3.app_kind == "terminal"
    assert t3.repo_name == "ProjectX_Bridge"

    t4 = eyes.resolve_foreground(f"{BRIDGE_ROOT / 'xaip_bridge' / 'hud_app.py'} - Notepad++", "notepad++.exe")
    assert t4 is not None and not t4.blocked
    assert t4.app_kind == "editor"
    assert t4.repo_name == "ProjectX_Bridge"
    assert t4.active_file == "xaip_bridge/hud_app.py"

    # Generic terminal title returns None (non-blocking neutral).
    assert eyes.resolve_foreground("Windows PowerShell", "powershell.exe") is None
    assert eyes.resolve_foreground("", "") is None

    # Ring 0 and unwatched titles are explicitly blocked.
    b1 = eyes.resolve_foreground("agent.py - ProjectX - Visual Studio Code", "Code.exe")
    assert b1 is not None and b1.blocked is True
    assert b1.refusal_reason.startswith("HARD_REFUSED:")


def test_channel2_extract_diagnostics_all_formats_and_scrubs_first():
    eyes = WorkspaceEyes()
    sample = (
        'Traceback (most recent call last):\n'
        '  File "src/app.py", line 42, in connect\n'
        '    hdr = "Authorization: Bearer sk-proj-FAKExxxxxxxxxxxxxxxx"\n'
        '          ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~\n'
        'ConnectionError: failed for https://admin:Pass1234@api.example.com\n'
        '\n'
        'FAILED tests/test_app.py::test_connect_ok - AssertionError: expected 200\n'
        '\n'
        'Get-Item : Cannot find path with OPENAI_API_KEY=sk-1234567890abcdef\n'
        'At C:\\repo\\scripts\\deploy.ps1:18 char:5\n'
        '    + CategoryInfo          : ObjectNotFound: (x:String) [Get-Item], ItemNotFoundException\n'
        '\n'
        'src/worker.py:77:12: E501 line too long (110 > 88 characters)\n'
        'src/ui.ts(19,4): error TS2345: Type number is not assignable to string\n'
    )
    entries = eyes.extract_diagnostics(sample)
    joined = "\n".join(f"{e.file}|{e.line_no}|{e.symbol}|{e.error_type}|{e.summary}" for e in entries)

    # Zero secrets in extracted diagnostics!
    for secret in ("sk-proj-FAKExxxxxxxxxxxxxxxx", "Pass1234", "sk-1234567890abcdef", "OPENAI_API_KEY="):
        assert secret not in joined
    assert "[REDACTED]" in joined

    assert any(
        e.file == "src/app.py" and e.line_no == 42 and e.symbol == "connect" and e.error_type == "ConnectionError"
        for e in entries
    )
    assert any(
        e.file == "tests/test_app.py" and e.symbol == "test_connect_ok" and e.error_type == "AssertionError"
        for e in entries
    )
    assert any(
        e.file.endswith("deploy.ps1") and e.line_no == 18 and e.error_type == "ItemNotFoundException"
        for e in entries
    )
    assert any(
        e.file == "src/worker.py" and e.line_no == 77 and e.error_type == "E501"
        for e in entries
    )
    assert any(
        e.file == "src/ui.ts" and e.line_no == 19 and e.error_type == "TS2345"
        for e in entries
    )


# ---------------------------------------------------------------------------
# Real End-to-End Git Repository Correlation + Secret Scrubbing Test
# ---------------------------------------------------------------------------
def test_end_to_end_real_git_repo_diff_correlation_and_redaction(tmp_path):
    repo = _make_git_repo(
        tmp_path / "TempRepo",
        {
            "src/calc.py": (
                "def greet(name: str) -> str:\n"
                "    return f'hello {name}'\n"
                "\n"
                "def divide(a: float, b: float) -> float:\n"
                "    if b == 0:\n"
                "        raise ValueError('nonzero')\n"
                "    return a / b\n"
            ),
            "tests/test_calc.py": (
                "from src.calc import divide\n"
                "\n"
                "def test_divide():\n"
                "    assert divide(10, 2) == 5\n"
            ),
        },
    )

    # Make an uncommitted local edit introducing a bug on line 6 AND embedding a secret.
    modified_calc = (
        "def greet(name: str) -> str:\n"
        "    return f'hello {name}'\n"
        "\n"
        "def divide(a: float, b: float) -> float:\n"
        "    secret_hdr = 'Bearer sk-proj-FAKExxxxxxxxxxxxxxx'\n"
        "    return a / (b - b)\n"
    )
    (repo / "src" / "calc.py").write_text(modified_calc, encoding="utf-8")

    mind_dir = tmp_path / "mind"
    active_dir = tmp_path / "active"
    active_dir.mkdir()
    reg = WorkspaceRegistry(mind_dir, active_root=active_dir)
    reg.add("TempRepo", repo, read_only=True)

    index_before = _index_sha256(repo)

    traceback_text = (
        'Traceback (most recent call last):\n'
        f'  File "{repo / "tests" / "test_calc.py"}", line 4, in test_divide\n'
        '    assert divide(10, 2) == 5\n'
        f'  File "{repo / "src" / "calc.py"}", line 6, in divide\n'
        '    return a / (b - b)\n'
        'ZeroDivisionError: division by zero (token=ghp_FAKExxxxxxxxxxxxxxxxxxxx)\n'
    )

    eyes = WorkspaceEyes()
    snap = eyes.inspect(
        window_title="calc.py - TempRepo - Visual Studio Code",
        process_name="Code.exe",
        clipboard_text=traceback_text,
        registry=reg,
        force=True,
    )

    # Read-only guarantee: git index is byte-identical.
    assert _index_sha256(repo) == index_before

    assert isinstance(snap, WorkspaceSnapshot)
    assert snap.enabled is True
    assert snap.blocked is False
    assert snap.refusal_reason == ""
    assert snap.repo_name == "TempRepo"
    assert Path(snap.repo_root).resolve() == repo.resolve()
    assert snap.active_file == "calc.py"

    # Diagnostics parsed cleanly.
    assert len(snap.diagnostics) == 2
    deepest = snap.diagnostics[-1]
    assert deepest.line_no == 6
    assert deepest.symbol == "divide"
    assert deepest.error_type == "ZeroDivisionError"

    # Diff correlation linked line 6 of src/calc.py to the uncommitted hunk.
    assert len(snap.correlations) == 1
    corr = snap.correlations[0]
    assert isinstance(corr, DiffCorrelation)
    assert corr.file == "src/calc.py"
    assert corr.status == "modified"
    assert corr.diagnostic_line == 6
    assert corr.exact_line_match is True
    assert 6 in corr.changed_lines
    assert corr.hunk_start is not None and corr.hunk_end is not None
    assert corr.hunk_start <= 6 <= corr.hunk_end

    # Both the traceback secret and the uncommitted diff secret were scrubbed to [REDACTED].
    rendered = format_snapshot(snap)
    for raw_secret in ("sk-proj-FAKExxxxxxxxxxxxxxx", "ghp_FAKExxxxxxxxxxxxxxxxxxxx"):
        assert raw_secret not in rendered
        assert raw_secret not in corr.diff_preview
        assert raw_secret not in snap.summary
        assert raw_secret not in snap.voice_summary
    assert "[REDACTED]" in rendered
    assert "[REDACTED]" in corr.diff_preview
    assert snap.redactions >= 2
    assert "TempRepo" in snap.voice_summary
    assert "calc.py" in snap.voice_summary


def test_correlate_git_diff_handles_untracked_and_blocks_ring0(tmp_path):
    repo = _make_git_repo(tmp_path / "RepoUntracked", {"README.md": "hello\n"})
    (repo / "new_mod.py").write_text(
        "def run():\n    api_key = 'AIzaSyFakeKeyForTest12345678'\n    return 1 / 0\n",
        encoding="utf-8",
    )

    eyes = WorkspaceEyes()
    diags = (
        DiagnosticEntry(
            file="new_mod.py",
            line_no=3,
            symbol="run",
            error_type="ZeroDivisionError",
            summary="ZeroDivisionError: division by zero",
        ),
    )
    corrs = eyes.correlate_git_diff(repo, diags, active_file="new_mod.py")
    assert len(corrs) == 1
    assert corrs[0].file == "new_mod.py"
    assert corrs[0].status == "untracked"
    assert corrs[0].exact_line_match is True
    assert "AIzaSyFakeKeyForTest12345678" not in corrs[0].diff_preview
    assert "[REDACTED]" in corrs[0].diff_preview

    # Ring 0 direct correlate_git_diff must return () and never run git on Ring 0.
    assert eyes.correlate_git_diff(KERNEL_ROOT, diags) == ()


def test_inspect_blocks_clipboard_traceback_pointing_into_ring0(tmp_path):
    reg = WorkspaceRegistry(tmp_path / "mind")
    eyes = WorkspaceEyes(enabled=True)
    ring0_tb = (
        'Traceback (most recent call last):\n'
        f'  File "{KERNEL_ROOT / "XAIP_CORE" / "agent.py"}", line 12, in step\n'
        '    raise RuntimeError("boom")\n'
        'RuntimeError: boom\n'
    )
    snap = eyes.inspect(window_title="", clipboard_text=ring0_tb, registry=reg)
    assert snap.blocked is True
    assert snap.refusal_reason.startswith("HARD_REFUSED:")
    assert snap.diagnostics == ()
    assert snap.correlations == ()


def test_staged_diff_and_check_this_diff_query(tmp_path):
    repo = _make_git_repo(tmp_path / "StagedRepo", {"app.py": "def fn():\n    return 1\n"})
    (repo / "app.py").write_text("def fn():\n    return 2\n", encoding="utf-8")
    _git(repo, "add", "app.py")
    reg = WorkspaceRegistry(tmp_path / "mind")
    reg.add("StagedRepo", repo, read_only=True)

    eyes = WorkspaceEyes()
    snap = eyes.inspect(
        window_title="app.py - StagedRepo - Visual Studio Code",
        registry=reg,
        query="check this diff",
    )
    assert snap.enabled is True
    assert snap.blocked is False
    assert len(snap.correlations) == 1
    assert snap.correlations[0].file == "app.py"
    assert snap.correlations[0].status == "staged"
    assert "StagedRepo" in snap.voice_summary

