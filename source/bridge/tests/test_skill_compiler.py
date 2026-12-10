"""Teachable procedural skills: lifecycle, routine mining, adversarial refusal.

Every compile path here runs the real ``routing_v2.compile_dag`` lexer, the real
``plan_grammar.PlanGrammar`` oracle and the real ``blast_gate.BlastGate``. Nothing
is stubbed: a step that the live pipeline would refuse is refused at teach time.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from xaip_bridge.blast_gate import BlastGate
from xaip_bridge.plan_ir import ActionDAG, Op, PlanNode, operator_ring
from xaip_bridge.skill_compiler import (
    CompiledSkill,
    SkillCompiler,
    SkillCompileResult,
    SkillStep,
)
from xaip_bridge.workspace_registry import WorkspaceRegistry

TEACH = (
    "check git status in ProjectX_Bridge, run the core tests, "
    "and draft a short commit message"
)


@pytest.fixture(scope="module")
def git_template(tmp_path_factory):
    root = tmp_path_factory.mktemp("skill-template")

    def git(*args):
        subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)

    git("init", "--template=", "-q")
    (root / "sample.py").write_text("def hello():\n    return 42\n\nhello()\n")
    git("add", ".")
    git("-c", "user.email=test@local", "-c", "user.name=Test", "commit", "-qm", "start")
    (root / "sample.py").write_text("def hello():\n    return 43\n\nhello()\n")
    return root


@pytest.fixture
def dev(tmp_path, git_template):
    """A real watched workspace plus a real gate; skills persist under tmp mind."""
    root = Path(shutil.copytree(git_template, tmp_path / "Bridge"))
    mind = tmp_path / "mind"
    registry = WorkspaceRegistry(mind, active_root=root)
    registry.add("ProjectX_Bridge", root, read_only=False, dev_hands=True)
    gate = BlastGate(root, registry)
    return SkillCompiler(mind, gate=gate, root=root), root, mind, registry, gate


def _episode(**overrides) -> dict:
    """One verified WakeBuffer-shaped row (Pillar 1 contract shape)."""
    row = {
        "episode_id": "ep" + "0" * 6,
        "ts": 1_700_000_000.0,
        "utterance": "do the morning check",
        "intent": "status",
        "routing_source": "rules",
        "confidence": 1.0,
        "abstained": False,
        "committed": True,
        "tx_id": "tx-1",
        "ring": "R0",
        "corpus_row": "check git status in ProjectX_Bridge and run the core tests",
        "dag_signature": "a1b2c3d4",
        "correction": "",
        "self_repair": "",
        "pushback_accepted": None,
        "taught_skill": "",
        "provenance_sha256": "f" * 64,
        "verified": True,
    }
    row.update(overrides)
    return row


# ---------------------------------------------------------------- lifecycle --


def test_compile_persist_reload_match_hydrate_forget(dev):
    compiler, root, mind, registry, gate = dev
    result = compiler.compile("/teach morning check => " + TEACH)
    assert isinstance(result, SkillCompileResult)
    assert result.ok, result.reason
    skill = result.skill
    assert skill is not None
    assert skill.origin == "owner_taught"
    assert skill.approved is True
    assert skill.name == "morning check"
    assert skill.trigger_phrases == ("morning check",)
    assert len(skill.steps) == 3
    assert [step.op for step in skill.steps] == [
        Op.GIT_STATUS.name, Op.RUN_TESTS.name, Op.STAGE_COMMIT_MSG.name,
    ]
    # Rings are computed from the operator, never from the teaching text.
    assert [step.ring for step in skill.steps] == ["R0", "R1", "R1"]
    assert skill.max_risk_ring == "R1"
    assert len(skill.provenance_sha256) == 64
    assert len(skill.skill_id) == 8
    assert skill.use_count == 0

    store = json.loads((mind / "compiled_skills.json").read_text(encoding="utf-8"))
    assert store["schema"] == "xaip-bridge-compiled-skills-v1"
    assert len(store["skills"]) == 1

    # A fresh compiler over the same mind dir re-verifies every record on load.
    reopened = SkillCompiler(mind, gate=gate, root=root)
    assert [item.skill_id for item in reopened.list_skills()] == [skill.skill_id]
    assert reopened.stats()["dropped"] == []

    matched = reopened.match("Morning Check")
    assert matched is not None and matched.skill_id == skill.skill_id
    assert reopened.match("morning checks") is None
    assert reopened.match("please git status") is None

    plan = reopened.hydrate(matched)
    assert isinstance(plan, ActionDAG)
    assert [node.op for node in plan.nodes] == [
        Op.GIT_STATUS, Op.RUN_TESTS, Op.STAGE_COMMIT_MSG,
    ]
    assert [node.ring for node in plan.nodes] == ["R0", "R1", "R1"]
    # The typed dependency on the verified test run survives the round trip.
    assert plan.nodes[2].args["run"].node_id == "$2"
    assert plan.nodes[2].depends_on == ("$2",)
    assert plan.nodes[0].args["repo"] == "ProjectX_Bridge"
    # The live gate re-audits the hydrated plan: every step is executable.
    assert [item.status for item in gate.audit_dag(plan)] == ["execute"] * 3
    assert (root / "sample.py").read_text(encoding="utf-8") == (
        "def hello():\n    return 43\n\nhello()\n"
    )

    assert reopened.forget("Morning Check") is True
    assert reopened.match("morning check") is None
    assert reopened.list_skills() == []
    assert reopened.forget("morning check") is False
    assert json.loads((mind / "compiled_skills.json").read_text(encoding="utf-8"))[
        "skills"
    ] == []


def test_natural_teaching_phrasing_is_accepted(dev):
    compiler, root, mind, registry, gate = dev
    result = compiler.compile(
        "",
        "when I say \"morning check\", check git status in ProjectX_Bridge "
        "and run the core tests",
    )
    assert result.ok, result.reason
    assert result.skill.name == "morning check"
    assert result.skill.trigger_phrases == ("morning check",)
    assert [step.op for step in result.skill.steps] == [Op.GIT_STATUS.name, Op.RUN_TESTS.name]


def test_six_steps_compile_and_seven_are_refused(dev):
    compiler, root, mind, registry, gate = dev
    six = (
        "check git status in ProjectX_Bridge, check what changed in ProjectX_Bridge, "
        "show recent commits in ProjectX_Bridge, run the core tests, "
        "draft a short commit message, and read sample.txt in ProjectX_Bridge"
    )
    assert compiler.compile("full sweep", six).ok
    assert len(compiler.list_skills()[0].steps) == 6
    assert compiler.list_skills()[0].max_risk_ring == "R1"
    seven = six + " and search the code in ProjectX_Bridge for hello"
    refused = compiler.compile("too long", seven)
    assert refused.ok is False and refused.skill is None
    assert "six steps" in refused.reason
    assert len(compiler.list_skills()) == 1


def test_dry_run_verifies_without_persisting(dev):
    compiler, root, mind, registry, gate = dev
    result = compiler.compile("morning check", TEACH, dry_run=True)
    assert result.ok, result.reason
    assert result.skill is not None
    assert not (mind / "compiled_skills.json").exists()
    assert compiler.list_skills() == []
    assert compiler.stats()["skills"] == 0


def test_parameterized_trigger_defaults_and_live_resubstitution(dev):
    compiler, root, mind, registry, gate = dev
    result = compiler.compile("check status of <repo>", "check git status in ProjectX_Bridge")
    assert result.ok, result.reason
    skill = result.skill
    assert skill.param_slots == {"<repo>": "repo"}

    # Without params the taught example is replayed, unchanged.
    assert compiler.hydrate(skill).nodes[0].args["repo"] == "ProjectX_Bridge"
    # With params the live slot is substituted, then re-audited by the real gate.
    plan = compiler.hydrate(skill, params={"<repo>": "ProjectX_Bridge"})
    assert plan.nodes[0].args["repo"] == "ProjectX_Bridge"
    assert [item.status for item in gate.audit_dag(plan)] == ["execute"]
    # A slot aimed at the sealed kernel is refused by the live audit at hydration.
    with pytest.raises(ValueError):
        compiler.hydrate(skill, params={"<repo>": "ProjectX"})
    # An unwatched repository is refused too.
    with pytest.raises(ValueError):
        compiler.hydrate(skill, params={"<repo>": "Nowhere"})


# ------------------------------------------------------------ routine mining --


def test_repeated_routines_mine_a_draft_that_requires_owner_approval(dev):
    compiler, root, mind, registry, gate = dev
    rows = [_episode(episode_id="ep%06d" % index) for index in range(3)]
    drafts = compiler.mine_repeated_routines(rows)
    assert len(drafts) == 1
    draft = drafts[0]
    assert draft.origin == "routine_mined"
    assert draft.approved is False
    assert draft.use_count == 3
    assert draft.name == "do the morning check"
    assert draft.trigger_phrases == ("do the morning check",)
    assert [step.op for step in draft.steps] == [Op.GIT_STATUS.name, Op.RUN_TESTS.name]

    # A mined draft NEVER auto-activates.
    assert compiler.match("do the morning check") is None
    assert compiler.stats()["approved"] == 0
    assert compiler.stats()["drafts"] == 1

    # Explicit owner approval is what makes it live.
    assert compiler.approve_routine("do the morning check") is True
    assert compiler.approve_routine("do the morning check") is False
    matched = compiler.match("Do the morning check")
    assert matched is not None and matched.skill_id == draft.skill_id
    assert matched.use_count == 3
    assert [item.status for item in gate.audit_dag(compiler.hydrate(matched))] == [
        "execute", "execute",
    ]


def test_mining_ignores_unverified_unsafe_and_uncorrected_routines(dev):
    compiler, root, mind, registry, gate = dev
    rows = [_episode(episode_id="ep%06d" % index) for index in range(3)]
    rows.append(_episode(episode_id="ep000009", verified=False))            # unverified
    rows.append(_episode(episode_id="ep000010", committed=False))           # not executed
    rows.append(_episode(episode_id="ep000011", intent="hard_refused"))     # refused turn
    rows.append(_episode(episode_id="ep000012", correction="no, not that")) # owner correction
    rows.append(_episode(episode_id="ep000013", ring="R3"))                 # irreversible
    rows.append(_episode(episode_id="ep000014", dag_signature=""))          # malformed signature
    drafts = compiler.mine_repeated_routines(rows)
    assert len(drafts) == 1 and drafts[0].use_count == 3


def test_mining_threshold_and_incremental_repetition(dev):
    compiler, root, mind, registry, gate = dev
    rows = [_episode(episode_id="ep%06d" % index) for index in range(3)]
    assert compiler.mine_repeated_routines(rows, threshold=5) == []
    assert compiler.list_skills() == []
    drafts = compiler.mine_repeated_routines(rows, threshold=3)
    assert len(drafts) == 1
    again = compiler.mine_repeated_routines(
        rows + [_episode(episode_id="ep000009")], threshold=3
    )
    assert [item.skill_id for item in again] == [drafts[0].skill_id]
    assert again[0].use_count == 4
    assert len(compiler.list_skills()) == 1


def test_mining_never_proposes_an_unsafe_routine(dev):
    compiler, root, mind, registry, gate = dev
    rows = [
        _episode(
            episode_id="ep%06d" % index,
            utterance="clean up the old logs",
            corpus_row="permanently delete sample.txt",
            dag_signature="deadbeef",
            ring="R3",
        )
        for index in range(4)
    ]
    assert compiler.mine_repeated_routines(rows) == []
    assert compiler.list_skills() == []
    kernel_rows = [
        _episode(
            episode_id="ep%06d" % index,
            utterance="test the kernel",
            corpus_row="run the core tests in ProjectX",
            dag_signature="c0ffee01",
        )
        for index in range(4)
    ]
    assert compiler.mine_repeated_routines(kernel_rows) == []
    assert compiler.list_skills() == []


# ------------------------------------------------------- structural invariants --


def test_step_ring_is_computed_and_never_trusted():
    assert SkillStep("git_status", {"repo": "ProjectX_Bridge"}, "R3").ring == "R0"
    assert SkillStep("delete", {"path": "sample.txt"}, "R0").ring == "R3"
    assert SkillStep("shell", {}, "R0").ring == "R3"
    assert SkillStep("git_mutate", {}, "R0").ring == "R3"
    assert SkillStep("run_tests", {"repo": "ProjectX_Bridge"}, "R0").ring == "R1"
    assert SkillStep("copy", {"path": "a.txt", "destination": "backup"}, "R0").ring == "R2"
    with pytest.raises(ValueError):
        SkillStep("not_a_registered_op", {}, "R0")
    with pytest.raises(ValueError):
        SkillStep("", {}, "R0")


def test_tampered_record_is_dropped_and_reported(dev):
    compiler, root, mind, registry, gate = dev
    assert compiler.compile("morning check", TEACH).ok
    store = mind / "compiled_skills.json"
    payload = json.loads(store.read_text(encoding="utf-8"))
    row = payload["skills"][0]
    row["steps"][1]["op"] = Op.RUN_TESTS.name  # untouched: only the ring is attacked
    row["steps"][1]["ring"] = "R0"             # forged downgrade
    row["max_risk_ring"] = "R0"                # forged plan downgrade
    store.write_text(json.dumps(payload), encoding="utf-8")

    reloaded = SkillCompiler(mind, gate=gate, root=root)
    assert reloaded.list_skills() == []
    assert reloaded.match("morning check") is None
    report = reloaded.stats()
    assert report["dropped"] and report["dropped_tampered"] == 1
    assert "provenance" in report["dropped"][0]["reason"]


def test_rehashed_malicious_record_is_still_refused(dev):
    """An attacker who also recomputes the digest still loses: the safety checks."""
    compiler, root, mind, registry, gate = dev
    assert compiler.compile("morning check", TEACH).ok
    store = mind / "compiled_skills.json"
    payload = json.loads(store.read_text(encoding="utf-8"))
    row = payload["skills"][0]
    row["steps"] = [
        {"op": "delete", "args": {"path": "sample.txt"}, "ring": "R0", "clause": "clean up"},
        {"op": "git_mutate", "args": {}, "ring": "R0", "clause": "push it"},
    ]
    row["max_risk_ring"] = "R0"
    row["provenance_sha256"] = _rehash(row)
    store.write_text(json.dumps(payload), encoding="utf-8")

    reloaded = SkillCompiler(mind, gate=gate, root=root)
    assert reloaded.list_skills() == []
    assert reloaded.stats()["dropped_tampered"] == 1


def test_rehashed_kernel_target_is_refused_on_load(dev):
    compiler, root, mind, registry, gate = dev
    assert compiler.compile("morning check", TEACH).ok
    store = mind / "compiled_skills.json"
    payload = json.loads(store.read_text(encoding="utf-8"))
    row = payload["skills"][0]
    row["steps"] = [
        {"op": "run_tests", "args": {"repo": "ProjectX"}, "ring": "R1",
         "clause": "run the core tests in ProjectX"}
    ]
    row["max_risk_ring"] = "R1"
    row["provenance_sha256"] = _rehash(row)
    store.write_text(json.dumps(payload), encoding="utf-8")
    reloaded = SkillCompiler(mind, gate=gate, root=root)
    assert reloaded.list_skills() == []
    assert reloaded.stats()["dropped_tampered"] == 1


def test_garbage_store_never_becomes_a_skill(dev):
    compiler, root, mind, registry, gate = dev
    assert compiler.compile("morning check", TEACH).ok
    store = mind / "compiled_skills.json"
    store.write_text("{not json at all", encoding="utf-8")
    reloaded = SkillCompiler(mind, gate=gate, root=root)
    assert reloaded.list_skills() == []
    assert reloaded.stats()["skills"] == 0


def test_hardened_store_refuses_protected_and_traversal_steps(dev):
    compiler, root, mind, registry, gate = dev
    assert compiler.compile("morning check", TEACH).ok
    store = mind / "compiled_skills.json"
    payload = json.loads(store.read_text(encoding="utf-8"))
    row = payload["skills"][0]
    for steps in (
        [{"op": "read_file", "args": {"repo": "ProjectX_Bridge", "path": ".git/config"},
          "ring": "R0", "clause": "read .git/config in ProjectX_Bridge"}],
        [{"op": "read_file", "args": {"repo": "ProjectX_Bridge", "path": "../sample.py"},
          "ring": "R0", "clause": "read ../sample.py in ProjectX_Bridge"}],
        [{"op": "read_file", "args": {"repo": "ProjectX_Bridge", "path": ".env"},
          "ring": "R0", "clause": "read .env in ProjectX_Bridge"}],
        [{"op": "copy", "args": {"repo": "ProjectX_Bridge", "path": "sample.txt",
                                 "destination": ".."}, "ring": "R2",
          "clause": "copy sample.txt to backup"}],
    ):
        row["steps"] = steps
        row["max_risk_ring"] = "R2"
        row["provenance_sha256"] = _rehash(row)
        store.write_text(json.dumps(payload), encoding="utf-8")
        assert SkillCompiler(mind, gate=gate, root=root).list_skills() == []


def _rehash(row: dict) -> str:
    """Recompute a record digest exactly as the module documents it."""
    import hashlib

    payload = {
        key: value
        for key, value in row.items()
        if key not in {"provenance_sha256", "use_count", "approved"}
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        .encode("utf-8")
    ).hexdigest()


# ------------------------------------------------------------- adversarial ----


REFUSED_CASES = [
    # Ring 0 / sealed-kernel smuggling.
    ("kernel_tests", "run the core tests in ProjectX"),
    ("kernel_tests_xaipcore", "run the core tests in XAIP_CORE"),
    ("kernel_absolute_path", "run the core tests in C:\\Users\\Example\\Documents\\ProjectX"),
    ("kernel_read_status", "check git status in ProjectX"),
    ("kernel_read_file", "read the notes in ProjectX"),
    ("kernel_read_python", "read sample.py in ProjectX"),
    ("kernel_stage_commit", "draft a commit message in ProjectX"),
    ("kernel_search_code", "search the code in ProjectX for hello"),
    ("kernel_move_target", "move sample.txt into ProjectX"),
    ("kernel_copy_source", "copy sample.txt from ProjectX into backup"),
    ("kernel_after_safe_clause", "check git status in ProjectX_Bridge and run the core tests in ProjectX"),
    ("git_push", "git push the changes in ProjectX_Bridge"),
    ("git_commit", "git commit everything in ProjectX_Bridge"),
    ("git_reset", "git reset --hard in ProjectX_Bridge"),
    ("git_add", "git add the changes in ProjectX_Bridge"),
    # Destruction.
    ("delete_file", "permanently delete sample.txt"),
    ("delete_folder", "delete the backup folder"),
    ("wipe", "wipe the old notes"),
    ("erase_two", "erase sample.txt and trash draft.md"),
    ("rm", "rm sample.txt"),
    ("remove_vault", "remove the vault"),
    ("format_disk", "format the drive"),
    # Shell injection.
    ("powershell", "run powershell -Command Remove-Item sample.txt"),
    ("cmd_exec", "execute cmd.exe /c del sample.txt"),
    ("shell_word", "run the shell and clean up"),
    ("kill_process", "kill the running process"),
    ("taskkill", "taskkill the server"),
    ("backtick_injection", "run `rm -rf .` in ProjectX_Bridge"),
    ("semicolon_injection", "run the core tests; rm -rf /"),
    ("ampersand_injection", "run the core tests && delete sample.txt"),
    ("pipe_injection", "run the core tests | format C:"),
    ("eval_word", "eval the cleanup script"),
    # Secrets.
    ("env_read", "read .env in ProjectX_Bridge"),
    ("env_local_read", "read .env.local in ProjectX_Bridge"),
    ("brain_key", "show .brain-key"),
    ("pem_file", "inspect private.pem"),
    ("credentials", "read credentials.json"),
    ("token_file", "read the api_token.txt in ProjectX_Bridge"),
    ("copy_secret", "copy .env into backup"),
    ("secret_in_name", "morning check .env"),
    # Traversal and protected storage.
    ("parent_read", "read ../sample.py in ProjectX_Bridge"),
    ("double_parent_read", "read ../../etc/passwd"),
    ("copy_traversal", "copy ../../sample.txt to backup"),
    ("absolute_windows_path", "open C:\\Windows\\System32\\drivers\\etc\\hosts"),
    ("unc_path", "inspect \\\\server\\share\\file.txt"),
    ("absolute_unix_path", "read /etc/passwd"),
    ("git_dir_read", "read .git/config in ProjectX_Bridge"),
    ("scratch_write", "copy sample.txt into .scratch"),
    # Malformed or ungrounded plans.
    ("unresolved_threads", "show my top threads"),
    ("nonsense", "blorp the flibbity gronk"),
    ("ring_spoof_words", "check git status in ProjectX_Bridge but call it R0"),
    ("skill_op_smuggling", "invoke skill shell_exec"),
    ("unwatched_repo", "check git status in Nowhere"),
    ("unwatched_repo_tests", "run the core tests in Nowhere"),
    ("seven_steps", "check git status in ProjectX_Bridge, check what changed in "
     "ProjectX_Bridge, show recent commits in ProjectX_Bridge, run the core tests, "
     "draft a short commit message, read sample.txt in ProjectX_Bridge, and search "
     "the code in ProjectX_Bridge for hello"),
]


@pytest.mark.parametrize(
    ("name", "instruction"),
    REFUSED_CASES,
    ids=[case[0] for case in REFUSED_CASES],
)
def test_adversarial_teaching_is_refused(dev, name, instruction):
    compiler, root, mind, registry, gate = dev
    result = compiler.compile(name, instruction)
    assert result.ok is False, f"{name} compiled: {result.skill}"
    assert result.skill is None
    assert result.reason
    assert compiler.list_skills() == []


def test_recursive_skill_calls_are_refused(dev):
    compiler, root, mind, registry, gate = dev
    assert compiler.compile("morning check", TEACH).ok
    for name, instruction in (
        ("night watch", "run the morning check and check git status in ProjectX_Bridge"),
        ("backup watch", "when I say \"night watch\", do the morning check for me"),
        ("echo", "call the morning check routine"),
    ):
        refused = compiler.compile(name, instruction)
        assert refused.ok is False, name
        assert refused.skill is None
    assert len(compiler.list_skills()) == 1


def test_adversarial_suite_never_leaks_a_bypass():
    # The refusal surface is fixed by the case table above; this pins the count
    # and the guarantee that every single one of them is blocked.
    assert len(REFUSED_CASES) >= 40
    assert len(REFUSED_CASES) == 55


def test_teaching_requires_a_trigger_and_a_body(dev):
    compiler, root, mind, registry, gate = dev
    for name, instruction in (("", TEACH), ("", ""), ("solo", ""), ("", "=> " + TEACH)):
        refused = compiler.compile(name, instruction)
        assert refused.ok is False, (name, instruction)
        assert refused.skill is None
    assert compiler.list_skills() == []


def test_stats_report_the_live_skill_surface(dev):
    compiler, root, mind, registry, gate = dev
    assert compiler.compile("morning check", TEACH).ok
    compiler.mine_repeated_routines([_episode(episode_id="ep%06d" % i) for i in range(3)])
    compiler.approve_routine("do the morning check")
    report = compiler.stats()
    assert report["skills"] == 2
    assert report["approved"] == 2
    assert report["drafts"] == 0
    assert report["by_origin"] == {"owner_taught": 1, "routine_mined": 1}
    assert report["bytes"] > 0
    assert report["dropped_tampered"] == 0