"""Self-built hybrid retrieval: BM25 + char n-grams + recency, no weights."""

from __future__ import annotations

import statistics
import time

import pytest

from xaip_bridge.local_retriever import LocalRetriever, RetrievedItem
from xaip_bridge.native_memory import NativeMemory


@pytest.fixture
def memory(tmp_path):
    store = NativeMemory(mind_dir=tmp_path / "mind")
    store.add_goal("push ProjectX v24.0.1 to GitHub", priority="high")
    store.add_goal("focus on shipping v25.2 this week", priority="normal")
    store.add_goal("write the sprint 4 report", priority="low")
    store.add_note("I want 100% local Python with no cloud APIs", tags=["preference"])
    store.add_note("The owner prefers terse answers before coffee", tags=["preference"])
    store.log_episode(utterance="built v25.1", outcome="completed", ring="R2")
    return store


@pytest.fixture
def retriever(memory, workspace):
    (workspace / "VoiceCopies" / "clip.md").write_text(
        "voice copies scratch note\n", encoding="utf-8"
    )
    engine = LocalRetriever(memory, workspace)
    engine.refresh()
    return engine


def test_returns_typed_items(retriever):
    results = retriever.search("github")
    assert results
    item = results[0]
    assert isinstance(item, RetrievedItem)
    assert item.source_type in {"goal", "note", "episode", "file"}
    assert item.source_ref
    assert item.snippet
    assert item.score > 0


def test_exact_term_finds_goal(retriever):
    results = retriever.search("push v24.0.1 to GitHub")
    assert results[0].source_type == "goal"
    assert "24.0.1" in results[0].snippet


def test_note_is_found_by_content(retriever):
    results = retriever.search("cloud apis")
    assert any(item.source_type == "note" for item in results[:3])
    assert any("cloud" in item.snippet.lower() for item in results[:3])


def test_typo_query_still_finds_the_goal(retriever):
    """'wat shud i focus on' must survive the missing letters."""
    results = retriever.search("wat shud i focus on")
    assert results
    assert any("focus" in item.snippet.lower() for item in results[:3]), [
        item.snippet for item in results
    ]


def test_partial_word_finds_file(retriever):
    results = retriever.search("sampl")
    assert any("sample.txt" in item.source_ref for item in results[:3])


def test_spaced_typo_finds_folder_file(retriever):
    results = retriever.search("voic copis")
    assert any("VoiceCopies" in item.source_ref for item in results[:3]), [
        item.source_ref for item in results
    ]


def test_recency_break_ties(memory, workspace):
    """A fresh note should outrank an old one with the same words."""
    import os

    old = memory.add_note("release checklist reminder")
    new = memory.add_note("release checklist reminder")
    engine = LocalRetriever(memory, workspace)
    engine.refresh()
    # Age the first note on disk by rewriting with an older timestamp.
    source = memory.notes()
    for note in source:
        if note.id == old.id:
            note.created_at = time.time() - 60 * 60 * 24 * 30
    memory._save_notes()
    engine.refresh()
    results = engine.search("release checklist reminder")
    assert results[0].source_ref in {new.id, old.id}
    assert results[0].source_ref == new.id


def test_search_is_fast(retriever):
    queries = [
        "wat shud i focus on",
        "sampl",
        "voic copis",
        "github",
        "cloud apis",
        "sprint 4 report",
    ]
    retriever.search("warm up")  # warm caches
    timings = []
    for _ in range(20):
        for query in queries:
            started = time.perf_counter()
            retriever.search(query)
            timings.append((time.perf_counter() - started) * 1000)
    median = statistics.median(timings)
    assert median < 30.0, f"median retrieval {median:.1f} ms"


def test_index_skips_noise_and_big_files(memory, workspace):
    (workspace / ".git").mkdir(exist_ok=True)
    (workspace / ".git" / "config").write_text("secret git config\n", encoding="utf-8")
    (workspace / ".scratch").mkdir(exist_ok=True)
    (workspace / ".scratch" / "junk.txt").write_text("scratch junk\n", encoding="utf-8")
    (workspace / "__pycache__").mkdir(exist_ok=True)
    (workspace / "__pycache__" / "x.py").write_text("cache\n", encoding="utf-8")
    (workspace / "huge.txt").write_text("x" * (70 * 1024), encoding="utf-8")
    (workspace / "image.bin").write_bytes(b"\x00\x01\x02")

    engine = LocalRetriever(memory, workspace)
    count = engine.refresh()
    refs = {item["ref"] for item in engine.documents()}
    assert not any(".git" in ref for ref in refs)
    assert not any(".scratch" in ref for ref in refs)
    assert not any("__pycache__" in ref for ref in refs)
    assert not any("huge.txt" in ref for ref in refs)
    assert not any("image.bin" in ref for ref in refs)
    assert count > 0


def test_bounds_are_configurable(memory, workspace):
    for index in range(40):
        (workspace / f"note{index:02d}.txt").write_text("bulk\n", encoding="utf-8")
    engine = LocalRetriever(memory, workspace, max_files=10)
    engine.refresh()
    files = [doc for doc in engine.documents() if doc["type"] == "file"]
    assert len(files) <= 10
