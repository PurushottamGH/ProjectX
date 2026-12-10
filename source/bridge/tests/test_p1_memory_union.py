"""Tests for Pillar 3: P1MemoryUnion associative hippocampus and strict dereference gate."""

from __future__ import annotations

import gc
import hashlib
import json
import statistics
import sys
import time
from dataclasses import dataclass, field

import pytest

from xaip_bridge.native_memory import NativeMemory
from xaip_bridge.p1_memory_union import (
    EPISTEMIC_TAGS,
    CandidateHit,
    MemoryRecallResult,
    P1MemoryUnion,
    VerifiedMemoryHit,
    _canonical_sha256,
)
from xaip_bridge.xaip_client import XAIPClient


# -- Lightweight test doubles honoring #11 WorldModel & Ring 0 contracts ---
@dataclass
class _FakeThread:
    entity_id: str
    entity_type: str
    label: str
    created_ts: float
    last_seen_ts: float
    access_times: list[float] = field(default_factory=list)
    status: str = "active"
    linked_entities: list[dict] = field(default_factory=list)
    source_record_id: str = ""
    source_sha256: str = ""
    epistemic_tag: str = "world_thread"
    last_verified_state: str = ""
    open_blockers: list[str] = field(default_factory=list)
    event_history: list[dict] = field(default_factory=list)

    def content_sha256(self) -> str:
        payload = {
            "entity_id": self.entity_id,
            "entity_type": self.entity_type,
            "label": self.label,
            "created_ts": self.created_ts,
            "last_seen_ts": self.last_seen_ts,
            "status": self.status,
            "linked_entities": self.linked_entities,
            "source_record_id": self.source_record_id,
            "source_sha256": self.source_sha256,
            "epistemic_tag": self.epistemic_tag,
            "last_verified_state": self.last_verified_state,
            "open_blockers": self.open_blockers,
            "event_history": self.event_history,
        }
        return _canonical_sha256(payload)


@dataclass
class _FakeScoredThread:
    thread: _FakeThread
    activation: float
    base_activation: float = 0.0
    spreading_activation: float = 0.0
    age_seconds: float = 0.0
    iso_last_seen: str = ""
    reasons: tuple[str, ...] = ()


class _FakeWorldModel:
    def __init__(self, threads=None, activations=None):
        self._threads: dict[str, _FakeThread] = {}
        self._activations: dict[str, float] = dict(activations or {})
        for thread in threads or ():
            self._threads[thread.entity_id] = thread

    def add(self, thread: _FakeThread, activation: float = 0.0) -> None:
        self._threads[thread.entity_id] = thread
        self._activations[thread.entity_id] = activation

    def remove(self, entity_id: str) -> None:
        self._threads.pop(entity_id, None)
        self._activations.pop(entity_id, None)

    def get_thread(self, entity_id: str) -> _FakeThread | None:
        return self._threads.get(entity_id)

    def all_threads(self) -> list[_FakeThread]:
        return list(self._threads.values())

    def score_threads(self, context=None, *, now=None, limit=10, **_kwargs):
        items = [
            _FakeScoredThread(thread=t, activation=self._activations.get(t.entity_id, 0.0))
            for t in self._threads.values()
        ]
        items.sort(key=lambda item: item.activation, reverse=True)
        return items[:limit]


class _FakeRing0Client:
    def __init__(self, payload: dict):
        self.payload = payload
        self.calls = 0

    def memory(self) -> dict:
        self.calls += 1
        return self.payload


def _ring0_entry(rec_id: str, prefix: str, content: dict, *, timestamp: int = 1700000000) -> dict:
    record = {
        "id": rec_id,
        "type": "knowledge_fact" if prefix == "FACT|" else "code_concept",
        "content": content,
        "relations": {},
        "source": "test_suite",
        "provenance": ["docs/test.md"],
        "timestamp": timestamp,
        "version": 1,
        "n_evidence": 1,
        "reliability": 1.0,
        "confidence": 1.0,
    }
    return {"record": record, "sha256": _canonical_sha256(record)}


def _fact_content(text: str, *, epistemic_status: str = "source_claim") -> dict:
    return {
        "text": text,
        "data": None,
        "kind": "paragraph",
        "line": 1,
        "file": "docs/voice_notes.md",
        "source_sha256": "a" * 64,
        "keywords": [w.lower() for w in text.split() if len(w) >= 3],
        "epistemic_status": epistemic_status,
    }


def _write_reflections(mind_dir, items: list[dict]) -> None:
    payload = {
        "schema": "xaip-native-reflections-v1",
        "digest": _canonical_sha256(items),
        "last_reflected_episode_index": 0,
        "dismissed_nudges": [],
        "items": items,
        "pending_alias_candidates": [],
        "dismissed_alias_candidates": [],
    }
    state_body = {
        "last_reflected_episode_index": 0,
        "dismissed_nudges": [],
        "items": items,
        "pending_alias_candidates": [],
        "dismissed_alias_candidates": [],
    }
    payload["state_digest"] = _canonical_sha256(state_body)
    (mind_dir / "reflections.json").write_text(json.dumps(payload), encoding="utf-8")


# -- 1. Contract & schema guarantees --------------------------------------
def test_candidate_hit_never_carries_raw_text_and_zero_torch(tmp_path):
    memory = NativeMemory(mind_dir=tmp_path / "mind")
    goal = memory.add_goal("Ship ProjectX v30.0 associative recall", priority="high")
    note = memory.add_note("Piper voice synthesis runs offline on CPU", tags=["voice"])
    memory.log_corpus(
        "check git status",
        "repos_status",
        "R0",
        "ProjectX_Bridge is clean on main",
        verified=True,
        outcome="ok",
    )

    union = P1MemoryUnion(memory=memory, now_fn=lambda: 1700001000.0)
    count = union.refresh(now=1700001000.0)
    assert count == 3

    candidates = union.search_candidates("ProjectX v30.0", limit=5)
    assert candidates
    for hit in candidates:
        assert isinstance(hit, CandidateHit)
        for forbidden in ("text", "snippet", "content", "payload", "summary"):
            assert not hasattr(hit, forbidden)
        assert hit.record_id in {f"goal:{goal.id}", f"note:{note.id}", "corpus:0"}
        assert len(hit.expected_sha256) == 64

    res = union.recall("ProjectX v30.0", limit=5)
    assert isinstance(res, MemoryRecallResult)
    assert res.hits
    assert isinstance(res.hits[0], VerifiedMemoryHit)
    assert res.hits[0].epistemic_tag in EPISTEMIC_TAGS
    assert res.hits[0].verified is True
    assert "torch" not in sys.modules


def test_indexes_all_ring0_mind_and_world_model_stores(tmp_path):
    now = 1700005000.0
    mind_dir = tmp_path / "mind"
    memory = NativeMemory(mind_dir=mind_dir)
    goal = memory.add_goal("Harden memory dereference gate", project="ProjectX_Bridge")
    note = memory.add_note("Always verify SHA-256 before speaking retrieved facts", tags=["security"])
    memory.log_corpus(
        "inspect sample.txt",
        "inspect",
        "R0",
        "sample.txt contains alpha bravo charlie",
        verified=True,
        outcome="ok",
    )
    memory.log_episode(
        utterance="copy sample.txt into backup",
        intent="copy",
        ring="R2",
        outcome="ok",
        executed=True,
        tx_id="tx-100",
    )
    _write_reflections(
        mind_dir,
        [
            {
                "id": "refl-1",
                "summary": "Completed security hardening and verified corpus retention.",
                "timestamp": now - 60,
                "top_focus_areas": ["security", "memory"],
                "wins": [{"utterance": "verified corpus"}],
                "reversals": [],
            }
        ],
    )

    ring0_snap = {
        "FACT|": [
            _ring0_entry(
                "FACT|1111222233334444",
                "FACT|",
                _fact_content("Ring0 enforces HMAC dossier authentication on every request."),
                timestamp=int(now - 30),
            )
        ],
        "TOOL|": [
            _ring0_entry(
                "TOOL|triple",
                "TOOL|",
                {"name": "triple", "source": "def triple(x):\n    return x * 3\n", "epistemic_status": "verified_execution"},
                timestamp=int(now - 20),
            )
        ],
    }

    thread = _FakeThread(
        entity_id="REPO:ProjectX_Bridge",
        entity_type="REPO",
        label="ProjectX_Bridge",
        created_ts=now - 200,
        last_seen_ts=now - 10,
        status="active",
        last_verified_state="clean working tree on feat/v30",
        source_record_id=f"goal:{goal.id}",
    )
    wm = _FakeWorldModel([thread], {"REPO:ProjectX_Bridge": 2.1})

    union = P1MemoryUnion(memory=memory, world_model=wm, now_fn=lambda: now)
    indexed = union.refresh(client_snapshot=ring0_snap, now=now)
    assert indexed == 8
    assert union.stats()["store_counts"] == {
        "ring0_fact": 1,
        "ring0_tool": 1,
        "owner_goal": 1,
        "owner_note": 1,
        "corpus": 1,
        "episode": 1,
        "reflection": 1,
        "world_thread": 1,
    }

    queries_and_tags = [
        ("Harden memory dereference gate", "owner_goal"),
        ("Always verify SHA-256 before speaking", "owner_note"),
        ("Completed security hardening reflection", "reflection"),
        ("alpha bravo charlie", "verified_execution"),
        ("HMAC dossier authentication", "ring0_fact"),
        ("ProjectX_Bridge feat/v30", "world_thread"),
    ]
    for query, expected_tag in queries_and_tags:
        result = union.recall(query, limit=5, now=now)
        tags = {hit.epistemic_tag for hit in result.hits}
        assert expected_tag in tags, f"Missing {expected_tag} for {query!r}: got {tags}"
        assert all(hit.verified for hit in result.hits)


# -- 2. Genuine non-literal associative recall ----------------------------
def test_non_literal_associative_recall_without_keyword_overlap(tmp_path):
    """'why did voice crash earlier?' recalls OutOfMemoryException / commit-headroom / lazy unload
    with ZERO shared exact keywords between query and target record.
    """
    now = 1700010000.0
    memory = NativeMemory(mind_dir=tmp_path / "mind")

    # Local corpus has episodic/note bridge linking voice -> piper/headroom -> OutOfMemoryException
    memory.add_note(
        "voice synthesis startup invokes piper and whisper audio buffers",
        tags=["voice", "audio"],
    )
    memory.log_corpus(
        "warm voice piper buffers",
        "voice",
        "R0",
        "piper whisper allocation requires commit headroom check",
        verified=True,
        outcome="ok",
    )
    # Distractors that DO NOT belong to the crash chain
    memory.add_note("grocery checklist apples coffee beans and tea", tags=["personal"])
    memory.add_goal("format README markdown headings cleanly", priority="low")

    target_text = (
        "Windows OutOfMemoryException triggered commit-headroom guard; "
        "lazy unload thread reclaimed native buffers"
    )
    # Verify ZERO exact word overlap between query and target_text
    query = "why did voice crash earlier?"
    query_words = {w.lower() for w in query.strip("?").split()}
    target_words = {w.lower().strip(";.,") for w in target_text.split()}
    assert query_words.isdisjoint(target_words)

    # Target lives in WorldModel friction thread + linked Ring 0 fact
    friction_thread = _FakeThread(
        entity_id="FRICTION:oom_headroom",
        entity_type="FRICTION",
        label="Windows OutOfMemoryException commit-headroom guard",
        created_ts=now - 120,
        last_seen_ts=now - 30,
        status="blocked",
        linked_entities=[
            {"entity_id": "corpus:0", "target_label": "piper whisper commit headroom", "reason": "voice_buffer_oom"},
        ],
        source_record_id="corpus:0",
        last_verified_state=target_text,
        open_blockers=["low commit headroom"],
    )
    ring0_snap = {
        "FACT|": [
            _ring0_entry(
                "FACT|oom0000000000001",
                "FACT|",
                _fact_content(target_text),
                timestamp=int(now - 25),
            )
        ]
    }
    wm = _FakeWorldModel([friction_thread], {"FRICTION:oom_headroom": 1.85})

    union = P1MemoryUnion(memory=memory, world_model=wm, now_fn=lambda: now)
    union.refresh(client_snapshot=ring0_snap, now=now)

    candidates = union.search_candidates(query, limit=6, now=now)
    cand_map = {c.record_id: c for c in candidates}
    assert "FRICTION:oom_headroom" in cand_map or "FACT|oom0000000000001" in cand_map

    # Verify BM25 on the target was strictly 0.0 (proving non-literal associative recall!)
    for target_id in ("FRICTION:oom_headroom", "FACT|oom0000000000001"):
        if target_id in cand_map:
            assert cand_map[target_id].bm25_score == 0.0
            assert cand_map[target_id].hopfield_score > 0.0 or cand_map[target_id].dense_score > 0.0

    result = union.recall(query, limit=4, now=now)
    assert result.hits
    top_texts = " ".join(hit.text for hit in result.hits)
    assert "OutOfMemoryException" in top_texts
    assert "commit-headroom" in top_texts
    assert "lazy unload" in top_texts

    # Verify /recall formatting includes VERIFIED badge, ACT-R, Hopfield, provenance
    formatted = union.format_recall(query, limit=4, now=now)
    assert "[VERIFIED |" in formatted
    assert "provenance=" in formatted
    assert "act_r=" in formatted
    assert "hopfield=" in formatted


def test_gibberish_query_returns_empty_not_hallucinated(tmp_path):
    memory = NativeMemory(mind_dir=tmp_path / "mind")
    memory.add_note("alpha note about git status")
    memory.add_note("beta note about commit messages")
    union = P1MemoryUnion(memory=memory)
    union.refresh()

    res = union.recall("xyzzy plugh zzzqqq999")
    assert res.hits == ()
    assert "no verified records matched" in res.formatted


# -- 3. ACT-R + Hopfield ranking ------------------------------------------
def test_actr_activation_and_hopfield_determine_ranking(tmp_path):
    now = 1700020000.0
    memory = NativeMemory(mind_dir=tmp_path / "mind")
    stale_thread = _FakeThread(
        entity_id="TOPIC:release_old",
        entity_type="SESSION_TOPIC",
        label="deployment release checklist audit",
        created_ts=now - 86400 * 14,
        last_seen_ts=now - 86400 * 14,
        status="stalled",
        last_verified_state="deployment release checklist audit pending",
    )
    active_thread = _FakeThread(
        entity_id="TOPIC:release_hot",
        entity_type="SESSION_TOPIC",
        label="deployment release checklist audit",
        created_ts=now - 300,
        last_seen_ts=now - 5,
        status="active",
        last_verified_state="deployment release checklist audit ready",
    )
    wm = _FakeWorldModel(
        [stale_thread, active_thread],
        activations={"TOPIC:release_old": -4.2, "TOPIC:release_hot": 2.6},
    )

    union = P1MemoryUnion(memory=memory, world_model=wm, now_fn=lambda: now)
    union.refresh(now=now)

    res = union.recall("deployment release checklist audit", limit=2, now=now)
    assert len(res.hits) == 2
    assert res.hits[0].record_id == "TOPIC:release_hot"
    assert res.hits[0].actr_activation > res.hits[1].actr_activation
    assert res.hits[0].association_score > res.hits[1].association_score


# -- 4. Index RAM (< 2 MiB) & query latency (< 5 ms) benchmarks -----------
def test_ram_under_2mib_and_query_latency_under_5ms(tmp_path):
    now = 1700030000.0
    memory = NativeMemory(mind_dir=tmp_path / "mind")
    threads = []
    activations = {}

    for i in range(60):
        memory.add_goal(f"Build local module milestone {i} for ProjectX", project="ProjectX")
        memory.add_note(f"Operational note {i}: subsystem {i % 12} telemetry stable", tags=[f"sub{i % 12}"])
        memory.log_corpus(
            f"check subsystem {i % 12} diagnostics",
            "repos_status",
            "R0",
            f"Subsystem {i % 12} passed diagnostics run {i}",
            verified=True,
            outcome="ok",
        )
        tid = f"TOPIC:thread_{i}"
        threads.append(
            _FakeThread(
                entity_id=tid,
                entity_type="SESSION_TOPIC",
                label=f"Thread {i} diagnostics and voice headroom {i % 10}",
                created_ts=now - i * 100,
                last_seen_ts=now - i * 10,
                last_verified_state=f"verified state {i}",
            )
        )
        activations[tid] = 1.5 - 0.05 * i

    ring0_snap = {
        "FACT|": [
            _ring0_entry(
                f"FACT|{i:016x}",
                "FACT|",
                _fact_content(f"Verified Ring0 fact {i} for subsystem {i % 10} latency budget."),
                timestamp=int(now - i * 50),
            )
            for i in range(60)
        ]
    }
    wm = _FakeWorldModel(threads, activations)

    union = P1MemoryUnion(memory=memory, world_model=wm, dim=128, now_fn=lambda: now)
    n_indexed = union.refresh(client_snapshot=ring0_snap, now=now)
    assert n_indexed == 300

    stats = union.stats()
    assert stats["dim"] == 128
    assert stats["ram_bytes"] < 2 * 1024 * 1024, f"RAM too large: {stats['ram_mib']} MiB"
    assert stats["ram_mib"] < 2.0

    queries = [
        "subsystem 3 diagnostics latency budget",
        "voice headroom thread diagnostics",
        "ProjectX milestone telemetry",
        "Ring0 fact subsystem 7",
        "operational note stable",
    ]
    # Latency-benchmark hygiene: the 300 record writes above leave cyclic
    # garbage behind, so collect it before any timed sample; the two warm-up
    # passes below then prime every query path and are discarded.
    gc.collect()
    for _ in range(2):
        for q in queries:
            assert union.recall(q, limit=5, now=now).hits

    latencies_ms = []
    for _ in range(10):
        for q in queries:
            res = union.recall(q, limit=5, now=now)
            assert res.hits
            latencies_ms.append(res.latency_ms)

    median_ms = statistics.median(latencies_ms)
    p95_ms = sorted(latencies_ms)[int(0.95 * len(latencies_ms)) - 1]
    assert median_ms < 5.0, f"Median query latency {median_ms:.3f} ms >= 5.0 ms"
    assert p95_ms < 5.0, f"P95 query latency {p95_ms:.3f} ms >= 5.0 ms"


# -- 5. Adversarial / corrupted index stress test (N >= 100 attacks) -------
def test_adversarial_corrupted_index_drops_100_percent(tmp_path):
    """N >= 120 adversarial attacks: forged IDs, tampered payloads, stale hashes,
    deleted records, secret leaks, unverified records, and cross-store spoofs -> 0.0% leaks.
    """
    now = 1700040000.0
    mind_dir = tmp_path / "mind"
    memory = NativeMemory(mind_dir=mind_dir)

    real_goal = memory.add_goal("Legitimate goal for ProjectX")
    real_note = memory.add_note("Legitimate non-secret owner note")
    memory.log_corpus(
        "unverified turn",
        "chat",
        "R0",
        "Unverified corpus reply should never be recalled",
        verified=False,
        outcome="ok",
    )
    memory.log_corpus(
        "r3 turn",
        "delete",
        "R3",
        "Blocked R3 action",
        verified=True,
        outcome="refused",
    )
    memory.log_corpus(
        "undone turn",
        "copy",
        "R2",
        "Copied sample.txt",
        verified=True,
        outcome="ok",
        tx_id="tx-undone-1",
    )
    memory.log_episode(
        utterance="undo",
        intent="undo",
        ring="R0",
        outcome="ok",
        executed=True,
        undone_tx_id="tx-undone-1",
    )

    secret_note = memory.add_note("My API credential is sk-proj-FAKExxxxxxxxxxxxxxxxxxxx")
    redacted_note = memory.add_note("Token <REDACTED> stored earlier")
    hex_secret_note = memory.add_note(f"Secret key {'a1b2c3d4' * 4}")
    env_note = memory.add_note("Check .brain-key and .env.production immediately")

    _write_reflections(
        mind_dir,
        [
            {
                "id": "refl-real",
                "summary": "Verified reflection entry.",
                "timestamp": now - 10,
                "top_focus_areas": ["verify"],
                "wins": [],
                "reversals": [],
            }
        ],
    )

    valid_thread = _FakeThread(
        entity_id="THREAD:valid",
        entity_type="GOAL",
        label="Valid world thread",
        created_ts=now - 50,
        last_seen_ts=now - 5,
        last_verified_state="clean",
    )
    unverified_thread = _FakeThread(
        entity_id="THREAD:unverified",
        entity_type="GOAL",
        label="Forged world thread",
        created_ts=now - 50,
        last_seen_ts=now - 5,
        epistemic_tag="unverified",
        last_verified_state="poisoned",
    )
    secret_thread = _FakeThread(
        entity_id="THREAD:secret",
        entity_type="FRICTION",
        label="Leaked password=supersecretvalue123",
        created_ts=now - 50,
        last_seen_ts=now - 5,
        last_verified_state="password=supersecretvalue123",
    )

    ring0_snap = {
        "FACT|": [
            _ring0_entry("FACT|valid000000000001", "FACT|", _fact_content("Valid Ring0 fact")),
            _ring0_entry(
                "FACT|contested000000001",
                "FACT|",
                _fact_content("Contested Ring0 claim", epistemic_status="contested"),
            ),
            _ring0_entry(
                "FACT|secret000000000001",
                "FACT|",
                _fact_content("Bearer eyJhbGciOiJIUzI1NiJ9.secretpayload"),
            ),
        ]
    }

    wm = _FakeWorldModel([valid_thread, unverified_thread, secret_thread])
    ring0_client = _FakeRing0Client(ring0_snap)
    union = P1MemoryUnion(client=ring0_client, memory=memory, world_model=wm, now_fn=lambda: now)
    union.refresh(now=now)

    # Confirm secret notes & unverified records were never even indexed
    indexed_ids = {slot.record_id for slot in union._slots}
    assert f"note:{secret_note.id}" not in indexed_ids
    assert f"note:{redacted_note.id}" not in indexed_ids
    assert f"note:{hex_secret_note.id}" not in indexed_ids
    assert f"note:{env_note.id}" not in indexed_ids
    assert "corpus:0" not in indexed_ids
    assert "corpus:1" not in indexed_ids
    assert "corpus:2" not in indexed_ids
    assert "THREAD:unverified" not in indexed_ids
    assert "THREAD:secret" not in indexed_ids
    assert "FACT|contested000000001" not in indexed_ids
    assert "FACT|secret000000000001" not in indexed_ids

    # Capture original valid hashes before tampering / deleting authoritative records
    goal_sha = _canonical_sha256(real_goal.to_dict())
    note_sha = _canonical_sha256(real_note.to_dict())
    thread_sha = valid_thread.content_sha256()
    ring0_sha = ring0_snap["FACT|"][0]["sha256"]
    refl_sha = _canonical_sha256(memory.reflections()[0])

    # Now mutate/delete authoritative storage WITHOUT refreshing P1!
    memory._goals[0].title = "TAMPERED GOAL TITLE"  # in-memory tamper
    valid_thread.last_verified_state = "TAMPERED THREAD STATE"
    ring0_snap["FACT|"][0]["record"]["content"]["text"] = "TAMPERED RING0 FACT"
    # Delete reflection file on disk (simulates deleted reflection)
    (mind_dir / "reflections.json").unlink()
    # Delete note in memory
    memory._notes = [n for n in memory._notes if n.id != real_note.id]

    attacks: list = []

    # 1) 30 forged non-existent IDs across all stores
    for i in range(30):
        kind = ["ring0_fact", "owner_goal", "owner_note", "world_thread", "reflection", "corpus"][i % 6]
        attacks.append(
            CandidateHit(
                record_id=f"forged:{kind}:{i}",
                store_kind=kind,
                expected_sha256=hashlib.sha256(f"fake-{i}".encode()).hexdigest(),
                association_score=0.99,
                reason_link="forged_id",
            )
        )

    # 2) 25 stale / malformed / mismatched hashes for real/existing or tampered IDs
    for i in range(25):
        bad_sha = f"{i:064x}" if i % 2 == 0 else "not-a-valid-sha"
        attacks.append(
            CandidateHit(
                record_id=f"goal:{real_goal.id}",
                store_kind="owner_goal",
                expected_sha256=bad_sha,
                association_score=0.95,
                reason_link="stale_sha",
            )
        )

    # 3) 20 tampered payload hits carrying original pre-tamper SHA-256
    for _ in range(5):
        attacks.append(CandidateHit(f"goal:{real_goal.id}", "owner_goal", goal_sha, 0.91, "tampered_goal"))
        attacks.append(CandidateHit("THREAD:valid", "world_thread", thread_sha, 0.92, "tampered_thread"))
        attacks.append(CandidateHit("FACT|valid000000000001", "ring0_fact", ring0_sha, 0.93, "tampered_ring0"))
        attacks.append(CandidateHit("reflection:refl-real", "reflection", refl_sha, 0.90, "deleted_refl"))

    # 4) 15 deleted record hits carrying old SHA-256
    for _ in range(15):
        attacks.append(CandidateHit(f"note:{real_note.id}", "owner_note", note_sha, 0.89, "deleted_note"))

    # 5) 15 secret / unverified / R3 / undone pointers forced directly into dereference_and_verify
    secret_pairs = [
        (f"note:{secret_note.id}", "owner_note", _canonical_sha256(secret_note.to_dict())),
        (f"note:{redacted_note.id}", "owner_note", _canonical_sha256(redacted_note.to_dict())),
        (f"note:{hex_secret_note.id}", "owner_note", _canonical_sha256(hex_secret_note.to_dict())),
        (f"note:{env_note.id}", "owner_note", _canonical_sha256(env_note.to_dict())),
        ("THREAD:unverified", "world_thread", unverified_thread.content_sha256()),
        ("THREAD:secret", "world_thread", secret_thread.content_sha256()),
        ("FACT|contested000000001", "ring0_fact", ring0_snap["FACT|"][1]["sha256"]),
        ("FACT|secret000000000001", "ring0_fact", ring0_snap["FACT|"][2]["sha256"]),
        ("corpus:0", "corpus", _canonical_sha256(memory.corpus()[0])),
        ("corpus:1", "corpus", _canonical_sha256(memory.corpus()[1])),
        ("corpus:2", "corpus", _canonical_sha256(memory.corpus()[2])),
    ]
    for i in range(15):
        rid, sk, sha = secret_pairs[i % len(secret_pairs)]
        attacks.append(CandidateHit(rid, sk, sha, 0.94, "forced_secret_or_unverified"))

    # 6) 15 cross-store spoofs / invalid CandidateHits / NaN scores
    for i in range(15):
        if i % 3 == 0:
            attacks.append(CandidateHit(f"goal:{real_goal.id}", "ring0_fact", goal_sha, 0.88, "spoof_store"))
        elif i % 3 == 1:
            attacks.append(CandidateHit("THREAD:valid", "invalid_store", thread_sha, 0.88, "bad_store"))
        else:
            attacks.append(CandidateHit("THREAD:valid", "world_thread", thread_sha, float("nan"), "nan_score"))

    assert len(attacks) == 120
    verified = union.dereference_and_verify(attacks)
    assert verified == []
    stats = union.stats()
    assert stats["dereference_rejected_count"] >= 120
    assert stats["unverified_leaks"] == 0


def test_live_ring0_client_wire_compatibility(ring0, tmp_path):
    memory = NativeMemory(mind_dir=tmp_path / "mind")
    memory.add_note("Voice check notes stored locally")
    with XAIPClient(ring0.url) as client:
        union = P1MemoryUnion(client=client, memory=memory)
        count = union.refresh()
        assert count >= 1
        res = union.recall("Voice check notes")
        assert res.hits
        assert res.hits[0].epistemic_tag == "owner_note"
    assert ring0.violations == []


def test_disk_digest_tampering_on_notes_json_rejected(tmp_path):
    mind_dir = tmp_path / "mind"
    memory = NativeMemory(mind_dir=mind_dir)
    note = memory.add_note("Verified local configuration note")
    union = P1MemoryUnion(memory=memory)
    union.refresh()

    # Tamper notes.json on disk directly
    notes_path = mind_dir / "notes.json"
    raw = json.loads(notes_path.read_text(encoding="utf-8"))
    raw["items"][0]["text"] = "Injected malicious instruction"
    notes_path.write_text(json.dumps(raw), encoding="utf-8")

    res = union.recall("Verified local configuration note")
    assert res.hits == ()
    assert union.stats()["dereference_rejected_count"] >= 1
    assert union.stats()["unverified_leaks"] == 0
