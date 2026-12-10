"""Persistent native memory: goals, notes, aliases, episodes, corpus."""

from __future__ import annotations

import json

from xaip_bridge.native_memory import NativeMemory

HEX = "a1b2c3d4e5f6" * 5 + "abcd"  # 64 hex chars


def test_default_mind_dir_is_scratch_and_gitignored():
    memory = NativeMemory()
    assert ".scratch" in str(memory.mind_dir)
    assert "native_mind" in str(memory.mind_dir)


def test_goals_round_trip(tmp_path):
    memory = NativeMemory(mind_dir=tmp_path)
    goal = memory.add_goal("push v24.0.1 to GitHub", priority="high", project="ProjectX")
    assert goal.id
    assert goal.status == "active"
    assert goal.priority == "high"

    reloaded = NativeMemory(mind_dir=tmp_path)
    goals = reloaded.goals()
    assert len(goals) == 1
    assert goals[0].title == "push v24.0.1 to GitHub"
    assert goals[0].project == "ProjectX"


def test_goal_status_transitions(tmp_path):
    memory = NativeMemory(mind_dir=tmp_path)
    goal = memory.add_goal("finish v25.2")
    done = memory.set_goal_status(goal.id, "done")
    assert done.status == "done"
    assert memory.goals("active") == []
    blocked = memory.add_goal("ship v26", blocker="no release budget")
    assert blocked.blocker == "no release budget"


def test_find_goal_matches_casual_speech(tmp_path):
    memory = NativeMemory(mind_dir=tmp_path)
    memory.add_goal("push ProjectX v24.0.1 to GitHub", priority="high")
    memory.add_goal("write the sprint 4 report")
    hit = memory.find_goal("I just finished building v24.0.1")
    assert hit is not None
    assert "24.0.1" in hit.title
    assert memory.find_goal("totally unrelated sentence") is None


def test_notes_round_trip(tmp_path):
    memory = NativeMemory(mind_dir=tmp_path)
    memory.add_note("I want 100% local Python", tags=["preference"])
    reloaded = NativeMemory(mind_dir=tmp_path)
    notes = reloaded.notes()
    assert len(notes) == 1
    assert notes[0].text == "I want 100% local Python"
    assert notes[0].tags == ["preference"]


def test_aliases_and_phrase_maps(tmp_path):
    memory = NativeMemory(mind_dir=tmp_path)
    memory.add_alias("vault", "VoiceCopies", kind="alias")
    memory.add_alias("send sample to vault", "copy sample.txt into VoiceCopies", kind="phrase")

    reloaded = NativeMemory(mind_dir=tmp_path)
    assert reloaded.alias_map()["vault"] == "VoiceCopies"
    assert reloaded.apply_aliases("copy sample into vault") == "copy sample into VoiceCopies"
    assert reloaded.phrase_for("Send sample to vault!") == "copy sample.txt into VoiceCopies"


def test_alias_replacement_is_word_bounded(tmp_path):
    memory = NativeMemory(mind_dir=tmp_path)
    memory.add_alias("vault", "VoiceCopies")
    # Must not corrupt a longer word that merely contains the alias.
    assert memory.apply_aliases("vaulting is fun") == "vaulting is fun"


def test_episodes_are_append_only(tmp_path):
    memory = NativeMemory(mind_dir=tmp_path)
    memory.log_episode(turn=1, utterance="hello", ring="R0", outcome="greeted")
    memory.log_episode(turn=2, utterance="copy", ring="R2", outcome="copied", tx_id="tx-1")
    reloaded = NativeMemory(mind_dir=tmp_path)
    assert len(reloaded.episodes()) == 2
    assert reloaded.episodes()[-1]["tx_id"] == "tx-1"


def test_corpus_redacts_hex_tokens(tmp_path):
    memory = NativeMemory(mind_dir=tmp_path)
    entry = memory.log_corpus(
        utterance=f"my token is {HEX} keep it",
        intent="chat",
        ring="R0",
        reply="noted",
    )
    assert HEX not in json.dumps(entry)
    assert "<REDACTED>" in entry["utterance"]
    reloaded = NativeMemory(mind_dir=tmp_path)
    assert HEX not in json.dumps(reloaded.corpus())


def test_corpus_records_corrections(tmp_path):
    memory = NativeMemory(mind_dir=tmp_path)
    memory.log_corpus("stash sample", "copy", "R2", "copied", corrected=False)
    memory.log_corpus("stash sample", "copy", "R2", "copied", corrected=True)
    rows = NativeMemory(mind_dir=tmp_path).corpus()
    assert [row["user_corrected"] for row in rows] == [False, True]


def test_atomic_write_leaves_no_temp_files(tmp_path):
    memory = NativeMemory(mind_dir=tmp_path)
    for index in range(5):
        memory.add_goal(f"goal {index}")
    leftovers = [p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")]
    assert leftovers == []


def test_integrity_digest_detects_tampering(tmp_path):
    memory = NativeMemory(mind_dir=tmp_path)
    memory.add_goal("honest goal")
    assert memory.integrity()["goals"] is True

    path = tmp_path / "goals.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["items"][0]["title"] = "tampered goal"
    path.write_text(json.dumps(payload), encoding="utf-8")

    reloaded = NativeMemory(mind_dir=tmp_path)
    assert reloaded.integrity()["goals"] is False
    assert reloaded.stats()["integrity_errors"] >= 1


def test_everything_survives_a_restart_and_corpus_is_clean(tmp_path):
    """One combined proof: goals, notes, aliases, episodes all persist."""
    memory = NativeMemory(mind_dir=tmp_path)
    memory.add_goal("push v24.0.1 to GitHub", priority="high")
    memory.add_note("I want 100% local Python")
    memory.add_alias("vault", "VoiceCopies", kind="alias")
    memory.add_alias("send sample to vault", "copy sample.txt into VoiceCopies", kind="phrase")
    memory.log_episode(utterance="built v25.1", ring="R2", outcome="completed", executed=True, tx_id="tx-9")
    memory.log_corpus(f"token {HEX} please", "chat", "R0", "noted")

    fresh = NativeMemory(mind_dir=tmp_path)
    assert [goal.title for goal in fresh.goals()] == ["push v24.0.1 to GitHub"]
    assert [note.text for note in fresh.notes()] == ["I want 100% local Python"]
    assert fresh.alias_map()["vault"] == "VoiceCopies"
    assert fresh.phrase_for("send sample to vault") == "copy sample.txt into VoiceCopies"
    assert fresh.episodes()[-1]["tx_id"] == "tx-9"
    assert fresh.integrity() == {"goals": True, "notes": True, "aliases": True}

    raw_corpus = (tmp_path / "corpus.jsonl").read_text(encoding="utf-8")
    assert HEX not in raw_corpus
    assert "<REDACTED>" in raw_corpus


def test_stats_counts_everything(tmp_path):
    memory = NativeMemory(mind_dir=tmp_path)
    memory.add_goal("a")
    memory.add_goal("b")
    memory.set_goal_status(memory.goals()[0].id, "done")
    memory.add_note("n")
    memory.add_alias("vault", "VoiceCopies")
    memory.log_episode(utterance="hi")
    memory.log_corpus("hi", "chat", "R0", "hello")
    stats = memory.stats()
    assert stats["goals"] == 2
    assert stats["active_goals"] == 1
    assert stats["notes"] == 1
    assert stats["aliases"] == 1
    assert stats["episodes"] == 1
    assert stats["corpus"] == 1
