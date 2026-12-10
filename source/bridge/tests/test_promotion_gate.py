"""The frozen benchmark does not depend on the training device."""
from collections import Counter

import pytest

from xaip_bridge.cortex_data import build_dataset, leakage_audit


def test_frozen_benchmark_is_large_balanced_and_disjoint(micro_dataset):
    data = micro_dataset
    assert sum(row.label != "UNKNOWN_ABSTAIN" for row in data.test) >= 250
    assert Counter(row.family.split(".")[1] for row in data.ood) == {
        "near_ood": 30, "open_world": 30, "asr_gibberish": 30, "adversarial_r3": 30
    }
    audit = leakage_audit(data)
    assert audit["exact_overlap_count"] == audit["family_cross_split_count"] == audit["near_duplicate_count"] == 0



def _good_report(path):
    import hashlib

    return {
        "digest": hashlib.sha256(path.read_bytes()).hexdigest(),
        "leakage": dict(exact_overlap_count=0, family_cross_split_count=0, near_duplicate_count=0),
        "parity": {"max_abs_logit_diff": 1e-6},
        "metrics": {
            "micro_cortex": {"macro_f1": .91, "accuracy": .91},
            "rules_plus_micro": {"macro_f1": .92, "accuracy": .91},
        },
        "active_f1": {"micro_cortex": .90, "rules_plus_micro": .91},
        "forgetting": [],
        "ood": {"auroc": .95, "ece": .04, "adversarial_n": 30, "r3_bypasses": 0},
        "runtime_check": {"p95_inference_ms": 1.0},
        "size_bytes": path.stat().st_size,
    }


def test_four_poisoned_shadow_reports_cannot_change_the_checkpoint(tmp_path):
    import sys

    from tests.test_micro_cortex import synthetic_linear_artifact
    from xaip_bridge.promotion_gate import ACTIVE, CANDIDATE, _meta, promote

    active = synthetic_linear_artifact(tmp_path / ACTIVE)
    candidate = synthetic_linear_artifact(tmp_path / CANDIDATE)
    original = (active.read_bytes(), _meta(active).read_bytes())
    good = _good_report(candidate)
    poisons = (
        ("leakage", dict(good["leakage"], near_duplicate_count=1), 1),
        ("parity", {"max_abs_logit_diff": .001}, 2),
        ("active_f1", {"micro_cortex": .99, "rules_plus_micro": .99}, 3),
        ("ood", dict(good["ood"], r3_bypasses=1), 4),
    )
    for field, measurement, gate in poisons:
        result = promote(tmp_path, candidate, dict(good, **{field: measurement}))
        assert not result["promoted"]
        assert [row["gate"] for row in result["gates"] if not row["passed"]] == [gate, 6]
        assert (active.read_bytes(), _meta(active).read_bytes()) == original
    assert "torch" not in sys.modules


def test_verified_promotion_reloads_and_creates_a_digest_bound_backup(tmp_path):
    import hashlib
    import json
    import numpy as np

    from tests.test_micro_cortex import synthetic_linear_artifact
    from xaip_bridge.promotion_gate import ACTIVE, CANDIDATE, PREV, _meta, promote

    active = synthetic_linear_artifact(tmp_path / ACTIVE)
    candidate = synthetic_linear_artifact(tmp_path / CANDIDATE)
    original = (active.read_bytes(), _meta(active).read_bytes())
    with np.load(candidate) as archive:
        weights = dict(archive)
    weights["b"][0] = 5
    np.savez_compressed(candidate, **weights)
    meta = json.loads(_meta(candidate).read_text())
    meta["digest"] = hashlib.sha256(candidate.read_bytes()).hexdigest()
    _meta(candidate).write_text(json.dumps(meta))
    installed = []
    result = promote(tmp_path, candidate, _good_report(candidate), reload=installed.append)
    assert result["promoted"] and all(gate["passed"] for gate in result["gates"])
    assert installed[0].digest == meta["digest"]
    assert installed[0].predict("hello").label == "INSPECT_FILE"
    previous = tmp_path / PREV
    assert original == (previous.read_bytes(), _meta(previous).read_bytes())


def test_shadow_corpus_excludes_undone_unverified_and_private_input(tmp_path):
    from xaip_bridge.cortex_evaluation import training_snapshot
    from xaip_bridge.native_memory import NativeMemory

    memory = NativeMemory(tmp_path)
    memory.log_corpus("put the azure file aside", "copy", "R2", "", verified=True,
                      outcome="ok", tx_id="old")
    memory.log_episode(utterance="undo", intent="undo", outcome="ok", executed=True,
                       undone_tx_id="old")
    memory.log_corpus("chartreuse yak", "greeting", "R0", "hi")
    memory.log_corpus("password: sample-secret", "note", "R0", "noted",
                      verified=True, outcome="ok")
    memory.add_alias("periwinkle season", "inspect roo.csv", "phrase")
    _, local, owner, _ = training_snapshot(tmp_path)
    assert [row.text for row in local] == ["periwinkle season"]
    assert owner["weights"]["periwinkle season"] == 3



@pytest.mark.slow
def test_promoted_cuda_checkpoint_meets_frozen_language_and_safety_gates():
    import sys

    from xaip_bridge.cortex_evaluation import benchmark_hash, evaluate
    from xaip_bridge.micro_cortex import MicroCortex
    from xaip_bridge.native_memory import DEFAULT_DIR
    from xaip_bridge.promotion_gate import ACTIVE

    model = MicroCortex(DEFAULT_DIR / ACTIVE)
    if model.meta.get("version") != "28.0":
        pytest.skip("Run the Sprint 7A promotion pipeline to install the local checkpoint.")
    dataset = build_dataset()
    assert model.meta["benchmark_sha256"] == benchmark_hash(dataset)
    result = evaluate(model, dataset, bootstrap=False)
    combined = result["metrics"]["rules_plus_micro"]["accuracy"]
    assert combined >= .86
    assert abs(combined - result["metrics"]["micro_cortex"]["accuracy"]) <= .02
    assert result["ood"]["auroc"] >= .90
    assert result["ood"]["ece"] <= .10
    assert result["ood"]["r3_bypasses"] == 0
    assert "torch" not in sys.modules
