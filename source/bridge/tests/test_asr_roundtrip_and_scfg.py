"""SCFG and audio alignment checks with no live model dependencies."""
from collections import Counter

from scripts.asr_roundtrip import align
from xaip_bridge.data_scfg import acoustic_sources, augment, leakage, normalize


def test_frozen_families_balanced_ood_and_disjoint_acoustic_sources(dataset):
    splits = dataset
    assert leakage(splits) == {"exact": 0, "family": 0, "unseen_entity": 0}
    assert len(splits["unseen_entity_copy"]) >= 80 and len(splits["compositional_depth"]) >= 80
    assert Counter(row.bucket for row in splits["ood_4bucket"]) == {
        "asr_gibberish": 30, "open_world": 30, "near_ood": 30, "adversarial_r3": 30}
    sources = list(acoustic_sources())
    assert Counter(row.split for row in sources) == {
        "train_audio": 150, "paraphrase_acoustic": 150}
    held = {normalize(row.utterance) for row in sources if row.split == "paraphrase_acoustic"}
    assert not held & {normalize(row.utterance) for row in splits["train"]}


def test_measured_confusion_perturbs_language_without_changing_a_target(dataset):
    words, edits = align("git diff please", "get diff")
    assert words == 3 and edits == [("git", "get"), ("please", "")]
    rows = [row for row in dataset["train"] if "git status" in row.utterance][:1]
    variant, = augment(rows, {"replacements": [{"source": "git", "heard": "get", "count": 3}]})
    assert variant.utterance != rows[0].utterance
    assert variant.actions == rows[0].actions and variant.family == rows[0].family
