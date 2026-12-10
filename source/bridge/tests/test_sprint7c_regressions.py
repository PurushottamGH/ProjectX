"""Sprint 7C regressions: resampling, gold grounding, pointer round-trip, ASR rows."""
from __future__ import annotations

import json
import re
import time

import numpy as np
import pytest

from scripts.asr_roundtrip import TARGET_RATE, groundable, resample, restore_entities
from xaip_bridge.cortex_v2_vocab import Vocabulary
from xaip_bridge.data_scfg import Example, build_dataset, canonical, context_prefix, frozen_hash
from xaip_bridge.plan_grammar import PlanGrammar, SYMBOLS, target_tokens

RATE = 22050
# The trainer builds the 1536-merge vocabulary. A smaller one tokenizes identifiers
# into more pieces, which is the stricter case for the 128-token source budget; 960
# is the smallest measured limit under which every authored row fits (896 leaves one
# long note chain over budget).
LIMIT = 960


@pytest.fixture(scope="module")
def vocab(dataset):
    # Every third training row saturates the same 522 merges as the full corpus
    # (measured), so the fixture samples it to save ~0.4 s of the 15 s core budget;
    # every authored row is still encoded and checked against the 128-token budget.
    texts = (context_prefix(row.context) + " " + row.utterance
             for row in dataset["train"][::3])
    return Vocabulary.train(texts, SYMBOLS, limit=LIMIT)


def _tone(hz: float, amplitude: float = 0.5) -> np.ndarray:
    times = np.arange(RATE) / RATE
    return (amplitude * np.sin(2 * np.pi * hz * times) * 32767).astype(np.int16)


def test_resampler_meets_latency_and_keeps_a_passband_tone():
    pcm = _tone(440.0)
    timings = []
    for _ in range(5):
        started = time.perf_counter()
        audio = resample(pcm, RATE)
        timings.append(time.perf_counter() - started)
    timings.sort()
    assert len(audio) == TARGET_RATE
    measured = float(np.sqrt(np.mean(audio ** 2)))
    assert 0.97 < measured / (0.5 / np.sqrt(2)) < 1.03
    assert timings[len(timings) // 2] < 0.05


def test_resampler_suppresses_content_above_the_new_nyquist():
    audio = resample(_tone(10000.0), RATE)
    ratio = float(np.sqrt(np.mean(audio ** 2))) / (0.5 / np.sqrt(2))
    assert ratio < 0.01


def test_oracle_grammar_accepts_every_gold_transition(dataset, vocab):
    accepted = rejected = 0
    for rows in dataset.values():
        for row in rows:
            # A source-budget overflow must fail the test, not masquerade as an
            # ungrounded target, so encode outside the handler.
            source = vocab.source(row.utterance, context_prefix(row.context))
            try:
                target_tokens(row, source)
                accepted += 1
            except ValueError:
                rejected += 1
    assert rejected == 0
    assert accepted > 2000


def test_pointer_targets_round_trip_and_copy_the_authored_text(dataset, vocab):
    rows = (dataset["unseen_entity_copy"][:8] + dataset["compositional_depth"][:8]
            + [row for row in dataset["train"] if len(row.actions) >= 3][:8])
    copied = 0
    for row in rows:
        source = vocab.source(row.utterance, context_prefix(row.context))
        grammar = PlanGrammar(source, row.context)
        for token, pointer in target_tokens(row, source):
            assert token in grammar.legal(), (row.utterance, token, grammar.phase)
            grammar.accept(token, pointer)
        plan = grammar.result()
        assert canonical(plan) == canonical(row.dag())
        for node, (_, args) in zip(plan.nodes, row.actions):
            for slot, value in args.items():
                if slot in {"repo", "path", "destination", "query", "text"} and slot in node.args:
                    assert str(node.args[slot]).casefold() == str(value).casefold()
                    copied += 1
    assert copied >= 20


def test_curriculum_has_no_layout_or_entity_index_shortcuts(dataset):
    """Sprint 7C's B/C collapse came from deterministic counter coupling.

    Layout was ``i % 2`` while the entity flag was ``i % 5 >= 3``, so every
    numbered single-op row fell in one residue class and became a single
    operation; the decoder learned the index pattern instead of the words.
    """
    from collections import Counter, defaultdict

    from xaip_bridge.data_scfg import HELD_CHAINS

    numbered = re.compile(
        r"(?:Tamarind|dropbox_|my_weird_script_|verify_auburn_|review parcel |Sequoia)(\d+)")
    entity_single, shapes, residues = Counter(), defaultdict(set), defaultdict(Counter)
    transitions = set()
    sequences = set()
    for row in dataset["train"]:
        names = tuple(name for name, _ in row.actions)
        if not names:
            continue
        sequences.add(tuple(names))
        transitions.update(zip(names, names[1:]))
        bare = not row.utterance.startswith(("please", "could you", "kindly"))
        if len(names) == 1:
            id_match = numbered.search(row.utterance)
            if id_match:
                entity_single[names[0]] += 1
                shapes[names[0]].add("bare" if bare else "prefixed")
                residues[names[0]][int(id_match.group(1)) % 5] += 1

    # All five copy-bearing operations must occur as bare numbered single requests,
    # in both surface shapes, with ids spread over every residue class.
    assert len(entity_single) == 5, entity_single
    assert min(entity_single.values()) >= 50, entity_single
    assert all(shapes[op] == {"bare", "prefixed"} for op in entity_single), dict(shapes)
    for op, counts in residues.items():
        assert len(counts) == 5, (op, dict(counts))
        assert max(counts.values()) <= 0.45 * sum(counts.values()), (op, dict(counts))

    # No whole held-out composition may be trained. Longer held-out chains must be
    # built only from transitions that are trained, so Split C measures new sequences
    # of known transitions; the held-out 2-node chains are the unseen-transition test.
    held_names = {tuple(op.name for op in chain) for chain in HELD_CHAINS}
    assert not sequences & held_names
    for chain in HELD_CHAINS:
        if len(chain) < 3:
            continue
        names = [op.name for op in chain]
        assert all(bigram in transitions for bigram in zip(names, names[1:]))


def test_entity_restoration_grounds_the_plan_without_rewriting_the_transcript():
    actions = (("MOVE_FILE", {"path": "my_weird_script_750.py", "destination": "dropbox_750"}),)
    raw = "Hey Project X transfer my weird script 750.py over to Dropbox 750."
    repaired = restore_entities(raw, actions)
    assert repaired == "Hey Project X transfer my_weird_script_750.py over to dropbox_750."
    assert groundable(repaired, actions) and not groundable(raw, actions)
    assert raw == "Hey Project X transfer my weird script 750.py over to Dropbox 750."


def test_dataset_build_is_deterministic_and_freezes_the_same_benchmark(dataset):
    first, second = dataset, build_dataset()
    assert frozen_hash(first) == frozen_hash(second)
    assert [row.to_dict() for row in first["train"][:40]] == [
        row.to_dict() for row in second["train"][:40]]


def test_training_entity_bank_stays_multi_token_and_clear_of_split_b(dataset, vocab):
    """The 7C root cause was single-token entity ids: COPY_START and COPY_END
    collapsed onto one position, so multi-token span copying was unlearnable."""
    from xaip_bridge.data_scfg import ENTITY_IX

    bank = ENTITY_IX
    assert len(bank) == len(set(bank)) == 940
    assert 60 in bank and 1499 in bank
    assert not set(bank) & set(range(1000, 1096)), "Split B's 1000-1095 must stay unseen"
    widths = [len(vocab.source(f"my_weird_script_{ix}.py").ids) - 2 for ix in bank[::7]]
    assert min(widths) >= 2, min(widths)
    numbered = re.compile(
        r"(?:Tamarind|dropbox_|my_weird_script_|verify_auburn_|review parcel |Sequoia)(\d+)")
    hits = [row for row in dataset["train"] if numbered.search(row.utterance)]
    assert len(hits) >= len(dataset["train"]) * 0.3
    used = {int(match.group(1)) for row in hits for match in numbered.finditer(row.utterance)}
    assert used <= set(bank)


def test_ungroundable_asr_rows_never_enter_the_training_split(tmp_path):
    mind = tmp_path / "mind"
    mind.mkdir()
    row = Example("paraphrase_acoustic", "speech.good", "copy my_weird_script_7.py to vault",
                  {"WIN": "terminal"},
                  (("COPY_FILE", {"path": "my_weird_script_7.py", "destination": "vault"}),))
    lines = [{"example": row.to_dict(), "groundable": flag} for flag in (True, False)]
    (mind / "asr_holdout.jsonl").write_text(
        "".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    utterances = [item.utterance for item in build_dataset(mind)["paraphrase_acoustic"]]
    assert utterances.count(row.utterance) == 1
