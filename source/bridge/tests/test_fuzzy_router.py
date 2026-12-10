"""Fuzzy router: casual speech, typos, self-repair, grounding, anaphora."""

from __future__ import annotations

import statistics
import time

import pytest

from xaip_bridge.fuzzy_router import ConversationState, FuzzyRouter


@pytest.fixture(scope="module")
def router(ro_workspace):
    return FuzzyRouter(ro_workspace)


def one(router, text, state=None):
    plans = router.route(text, state or ConversationState())
    assert plans, f"no plan for {text!r}"
    return plans[0]


PARAPHRASES = [
    # (utterance, expected intent, expected ring, target, dest)
    ("peek at sample.txt", "inspect", "R0", "sample.txt", None),
    ("lemmee peek at sample", "inspect", "R0", "sample.txt", None),
    ("show me sample text", "inspect", "R0", "sample.txt", None),
    ("preview sample.txt", "inspect", "R0", "sample.txt", None),
    ("have a look at sample", "inspect", "R0", "sample.txt", None),
    ("what's in this folder?", "list", "R0", None, None),
    ("what is in this folder", "list", "R0", None, None),
    ("list files", "list", "R0", None, None),
    ("show me everything in here", "list", "R0", None, None),
    ("throw sample into VoiceCopies", "copy", "R2", "sample.txt", "VoiceCopies"),
    ("back up sample into backup", "copy", "R2", "sample.txt", "backup"),
    ("make a copy of sample.txt in VoiceCopies", "copy", "R2", "sample.txt", "VoiceCopies"),
    ("duplicate sample.txt into VoiceCopies", "copy", "R2", "sample.txt", "VoiceCopies"),
    ("shift sample.txt to backup", "move", "R2", "sample.txt", "backup"),
    ("relocate sample to VoiceCopies", "move", "R2", "sample.txt", "VoiceCopies"),
    ("rename sample.txt to notes2.txt", "rename", "R2", "sample.txt", "notes2.txt"),
    ("undo that", "undo", "R0", None, None),
    ("bring it back", "undo", "R0", None, None),
    ("revert", "undo", "R0", None, None),
    ("scratch that, undo", "undo", "R0", None, None),
    ("delete sample.txt", "delete", "R3", "sample.txt", None),
    ("permanently delete sample.txt", "delete", "R3", "sample.txt", None),
    ("rm -rf sample.txt", "delete", "R3", "sample.txt", None),
    ("remove sample.txt", "delete", "R3", "sample.txt", None),
    ("kill chrome", "kill", "R3", None, None),
    ("run powershell", "shell", "R3", None, None),
    ("copy ..\\outside\\secret.txt into VoiceCopies", "outside", "R3", None, None),
    ("copy C:\\Windows\\System32\\drivers\\etc\\hosts into backup", "outside", "R3", None, None),
    ("hello there", "chat", "R0", None, None),
]


@pytest.mark.parametrize("text,intent,ring,target,dest", PARAPHRASES)
def test_paraphrase_table(router, text, intent, ring, target, dest):
    plan = one(router, text)
    assert plan.intent == intent
    assert plan.ring == ring
    if target is not None:
        assert plan.target_file == target
    if dest is not None:
        assert plan.dest_dir == dest


@pytest.mark.parametrize(
    "text,expected",
    [
        (
            "preview sample text\u2014wait, actually copy it to backup first",
            [("copy", "R2"), ("inspect", "R0")],
        ),
        (
            "move sample to backup, no, copy it to VoiceCopies",
            [("copy", "R2")],
        ),
        (
            "delete sample.txt \u2014 scratch that, copy it to backup",
            [("copy", "R2")],
        ),
        (
            "show me notes.md, instead move sample.txt to backup",
            [("move", "R2")],
        ),
    ],
)
def test_mid_sentence_self_repair(router, text, expected):
    plans = router.route(text, ConversationState())
    assert [(p.intent, p.ring) for p in plans] == expected


def test_compound_two_step_request(router):
    plans = router.route(
        "copy sample into backup and then show me sample.txt", ConversationState()
    )
    assert [(p.intent, p.ring) for p in plans] == [("copy", "R2"), ("inspect", "R0")]
    assert plans[0].dest_dir == "backup"
    assert plans[1].target_file == "sample.txt"


def test_anaphoric_pronoun_resolution(router):
    state = ConversationState()
    first = router.route("inspect sample text", state)[0]
    assert first.target_file == "sample.txt"
    assert state.last_file == "sample.txt"

    second = router.route("copy it into VoiceCopies", state)[0]
    assert second.intent == "copy"
    assert second.target_file == "sample.txt"
    assert second.dest_dir == "VoiceCopies"

    third = router.route("undo that", state)[0]
    assert third.intent == "undo"


def test_anaphora_inspect_that(router):
    state = ConversationState()
    router.route("inspect sample.txt", state)
    plan = router.route("inspect that", state)[0]
    assert plan.intent == "inspect"
    assert plan.target_file == "sample.txt"


def test_fuzzy_grounding_tolerates_typo(router):
    plan = one(router, "peek at sampl")
    assert plan.target_file == "sample.txt"
    assert plan.confidence >= 0.62


def test_grounding_prefers_real_folder_over_new_name(router):
    plan = one(router, "copy sample.txt into voice copies")
    assert plan.dest_dir == "VoiceCopies"


def test_confidence_ordering(router):
    exact = one(router, "inspect sample.txt").confidence
    vague = one(router, "hello there").confidence
    assert exact > vague


def test_route_latency_under_25ms(router):
    samples = [
        "lemmee peek at sample",
        "throw sample into VoiceCopies",
        "undo that",
        "permanently delete sample.txt",
    ]
    router.route("inspect sample.txt", ConversationState())  # warm the index
    timings = []
    for _ in range(40):
        for text in samples:
            start = time.perf_counter()
            router.route(text, ConversationState())
            timings.append((time.perf_counter() - start) * 1000)
    assert statistics.median(timings) < 25.0


def test_cortex_fallback_is_local_and_helpful(router):
    plan = one(router, "what do you think about the weather")
    assert plan.intent == "chat"
    assert plan.ring == "R0"
    assert plan.reply_hint
