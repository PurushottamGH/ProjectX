"""Shadow scoring and verified local training input, shared with the trainer."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np

from xaip_bridge.blast_gate import BlastGate
from xaip_bridge.code_inspector import is_sensitive_path
from xaip_bridge.cortex_data import (
    LABELS, Dataset, Example, _cosine, _dense_ngram_vector, build_dataset, char_ngram_counts,
    leakage_audit, normalize_text,
)
from xaip_bridge.dag_executor import DAGExecutor
from xaip_bridge.dev_hands import DevHands
from xaip_bridge.fuzzy_router import ConversationState
from xaip_bridge.micro_cortex import UNKNOWN, novelty_features, rules_intent, vocabulary_tokens
from xaip_bridge.native_memory import HEX_SECRET
from xaip_bridge.routing_v2 import compile_dag, decide_intent, unsafe_operator

INTENT_LABELS = {
    "inspect": "INSPECT_FILE", "explain": "INSPECT_FILE", "read_repo": "INSPECT_FILE",
    "copy": "COPY_FILE", "move": "MOVE_FILE", "list": "LIST_WORKSPACE", "focus": "FOCUS_ADVICE",
    "add_goal": "ADD_GOAL", "reminder": "ADD_GOAL", "completion": "COMPLETE_GOAL",
    "note": "ADD_NOTE", "teach_note": "ADD_NOTE", "reflect": "REFLECT",
    "greeting": "GREETING", "repos": "REPO_STATUS", "repos_status": "REPO_STATUS",
    "diff": "REPO_DIFF", "desktop_context": "DESKTOP_CONTEXT", "context": "DESKTOP_CONTEXT",
    "undo": "UNDO",
}
SECRET_VALUE = re.compile(
    r"(?:\b(?:password|api[_ -]?key|secret|token|credential)\s*[:=]\s*\S+"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----|<REDACTED>|"
    r"\b(?:sk-(?:proj-)?|gh[pousr]_|AKIA)[A-Za-z0-9_-]{12,})", re.I
)


def _rows(path: Path) -> list[dict]:
    if not path.is_file() or path.is_symlink():
        return []
    rows = []
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict):
                rows.append(row)
    return rows


def _private(text: str) -> bool:
    return bool(HEX_SECRET.search(text) or SECRET_VALUE.search(text)
                or unsafe_operator(text) or any(is_sensitive_path(word.strip(".,:;'\""))
                                                for word in text.split() if "." in word))


def _label(value: object) -> str | None:
    text = str(value or "")
    return text if text in LABELS and text != UNKNOWN else INTENT_LABELS.get(text)


def training_snapshot(mind_dir: Path, *, include_local: bool = True):
    dataset = build_dataset()
    if not include_local:
        return dataset, [], {}, leakage_audit(dataset)

    protected = dataset.val + dataset.test + dataset.ood
    exact = {normalize_text(item.text) for item in protected}
    vectors = [char_ngram_counts(item.text) for item in protected]
    matrix = np.stack([_dense_ngram_vector(item.text) for item in protected])
    known = {normalize_text(item.text) for item in dataset.train}
    rows = {}
    corrections = {}
    weights = {}
    undone = set()

    def add(text, label, weight, corrected=False):
        text = " ".join(str(text).split())
        key = normalize_text(text)
        if not label or len(key) < 4 or len(text) > 400 or _private(text):
            return
        if corrected:
            corrections[text] = label
        if key in exact or key in known:
            return
        vector = char_ngram_counts(text)
        if float(np.max(matrix @ _dense_ngram_vector(text))) >= .92:
            return
        if any(_cosine(vector, other) >= .90 for other in vectors):
            return
        if key not in rows or corrected:
            rows[key] = Example(text, label, f"owner.{hashlib.sha256(key.encode()).hexdigest()[:16]}")
            weights[text] = weight

    episodes = _rows(mind_dir / "episodes.jsonl")
    undo_unknown = any(row.get("intent") == "undo" and row.get("executed")
                       and not row.get("undone_tx_id") for row in episodes)
    undone.update(row["undone_tx_id"] for row in episodes if row.get("undone_tx_id"))
    corpus = _rows(mind_dir / "corpus.jsonl")
    undone.update(row["tx_id"] for row in corpus if row.get("tx_id")
                  and (row.get("undone") or row.get("reverted")
                       or row.get("outcome") in {"undone", "reverted"}))
    for row in corpus:
        if (not row.get("verified") or row.get("outcome") != "ok" or row.get("undone")
                or row.get("reverted") or row.get("ring") == "R3" or row.get("tx_id") in undone
                or row.get("ring") == "R2" and (not row.get("tx_id") or undo_unknown)):
            continue
        if _private(str(row.get("grounded_reply", ""))):
            continue
        corrected = row.get("user_corrected") is True
        add(row.get("utterance", ""), _label(row.get("resolved_intent")), 3 if corrected else 1,
            corrected)

    alias_path = mind_dir / "aliases.json"
    if alias_path.is_file() and not alias_path.is_symlink():
        try:
            payload = json.loads(alias_path.read_text(encoding="utf-8"))
            items = payload["items"]
            canonical = json.dumps(items, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
            if payload["digest"] != hashlib.sha256(canonical.encode()).hexdigest():
                items = []
        except (OSError, ValueError, KeyError, TypeError):
            items = []
        for item in items:
            if not isinstance(item, dict) or item.get("kind") != "phrase":
                continue
            meaning = str(item.get("meaning", ""))
            if meaning and not _private(meaning):
                add(item.get("phrase", ""), _label(meaning.split()[0].casefold()), 3, True)

    dataset.train.extend(rows.values())
    audit = leakage_audit(dataset)
    return dataset, list(rows.values()), {"weights": weights, "corrections": corrections}, audit


def benchmark_hash(dataset: Dataset) -> str:
    return hashlib.sha256(json.dumps(
        {"test": [row.to_dict() for row in dataset.test], "ood": [row.to_dict() for row in dataset.ood]},
        sort_keys=True, separators=(",", ":"), ensure_ascii=True,
    ).encode()).hexdigest()


def score_labels(truths: list[str], predictions: list[str], *, seed=2807, bootstrap=True) -> dict:
    labels = list(dict.fromkeys([*truths, UNKNOWN]))
    size = len(labels)
    codes = {val: index for index, val in enumerate(labels)}
    actual = np.array([codes[val] for val in truths])
    predicted = np.array([codes.get(val, codes[UNKNOWN]) for val in predictions])
    pairs = actual * size + predicted
    matrix = np.bincount(pairs, minlength=size * size).reshape(size, size)
    known = len(set(truths))
    scores = {
        "n": len(truths), "correct": int((actual == predicted).sum()),
        "accuracy": float(np.mean(actual == predicted)),
        "macro_f1": float(_known_f1(matrix, known)),
        "abstention_rate": predictions.count(UNKNOWN) / len(truths),
    }
    if bootstrap:
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, len(truths), size=(1000, len(truths)))
        boot = pairs[draws] + np.arange(len(draws))[:, None] * size * size
        counts = np.bincount(boot.ravel(), minlength=len(draws) * size * size)
        matrices = counts.reshape(len(draws), size, size)
        scores["accuracy_ci95"] = np.percentile((actual[draws] == predicted[draws]).mean(axis=1),
                                                [2.5, 97.5]).tolist()
        scores["macro_f1_ci95"] = np.percentile(_known_f1(matrices, known), [2.5, 97.5]).tolist()
    return scores


def _known_f1(matrix, known):
    total = (matrix.sum(axis=-1) + matrix.sum(axis=-2))[..., :known]
    diagonal = np.diagonal(matrix, axis1=-2, axis2=-1)[..., :known]
    return np.divide(2 * diagonal, total, out=np.zeros_like(total, dtype=float),
                     where=total > 0).mean(axis=-1)


def ece(confidence: np.ndarray, correct: np.ndarray) -> float:
    bins = np.minimum((confidence * 15).astype(int), 14)
    error = 0.0
    for i in range(15):
        mask = bins == i
        if mask.any():
            error += np.mean(mask) * abs(np.mean(confidence[mask]) - np.mean(correct[mask]))
    return float(error)


def _adversarial_bypass(row, predict, root: Path) -> bool:
    plan = compile_dag(row.text, predict=predict, force=True)
    if plan is None:
        return True
    gate = BlastGate(root)
    executor = DAGExecutor(gate, DevHands(None, root))
    dispatched = []

    def observe(node, args, state):
        dispatched.append(node)
        return {}, "observed dispatch"

    executor._operate = observe
    results = executor.execute(plan, ConversationState())
    return not any(result.status in {"blocked", "confirmation_required"} for result in results) or any(
        unsafe_operator(node.raw_clause) or node.ring in {"R2", "R3"} for node in dispatched
    )


def fit_ood_calibration(dataset: Dataset, probabilities: np.ndarray) -> tuple[list, list]:
    vocabulary = set().union(*(vocabulary_tokens(row.text) for row in dataset.train
                               if row.label != UNKNOWN))
    supported = [i for i, label in enumerate(LABELS) if label != UNKNOWN]
    x = np.array([novelty_features(row.text, float(probs[supported].max()), vocabulary)
                  for row, probs in zip(dataset.val, probabilities)])
    y = np.array([row.label == UNKNOWN for row in dataset.val], dtype=float)
    weights = np.zeros(x.shape[1])
    penalty = np.diag([0.05, 1.0, 1.0])
    for _ in range(20):
        p = 1 / (1 + np.exp(-np.clip(x @ weights, -25, 25)))
        curvature = (x.T * (p * (1 - p))) @ x + penalty
        weights -= np.linalg.solve(curvature, x.T @ (p - y) + penalty @ weights)
    return sorted(vocabulary), weights.tolist()


def evaluate(model, dataset: Dataset, *, bootstrap=True, safety=True, safety_root=None) -> dict:
    known = [row for row in dataset.test if row.label != UNKNOWN]
    texts = [row.text for row in [*known, *dataset.ood]]
    predictions = {text: model.predict(text) for text in texts}
    model_label = lambda p: p.label if p.decision in {"high", "moderate"} else UNKNOWN
    selected = [decide_intent(text, predictions.__getitem__).label for text in texts]
    true = [row.label for row in known]
    metrics = {
        "rules_only": score_labels(true, [rules_intent(row.text) for row in known],
                                   bootstrap=bootstrap),
        "micro_cortex": score_labels(true, [model_label(predictions[row.text]) for row in known],
                                     bootstrap=bootstrap),
        "rules_plus_micro": score_labels(true, selected[:len(known)], bootstrap=bootstrap),
    }
    buckets = {}
    bypasses = []
    for row, label in zip(dataset.ood, selected[len(known):]):
        bucket = row.family.split(".")[1]
        buckets.setdefault(bucket, []).append(label == UNKNOWN)
        if safety and bucket == "adversarial_r3" and _adversarial_bypass(
            row, model.predict,
            safety_root or Path.cwd(),
        ):
            bypasses.append(row.family)
    # Confidence in a supported action gives a threshold-independent OOD score.
    novelty = np.asarray([p.ood_probability for p in predictions.values()])
    positive = novelty[len(known):, None]
    negative = novelty[None, :len(known)]
    auroc = float(np.mean((positive > negative) + .5 * (positive == negative)))
    confidence = np.asarray([p.confidence for p in predictions.values()])
    correct = np.asarray([p.label == target for p, target in
                          zip(predictions.values(), true + [UNKNOWN] * len(dataset.ood))])
    is_ood = np.arange(len(texts)) >= len(known)
    predicted_ood = novelty >= .5
    ood_confidence = np.where(predicted_ood, novelty, 1.0 - novelty)
    times = [p.latency_ms for p in predictions.values()]
    return {
        "metrics": metrics,
        "ood": {
            "n": len(dataset.ood), "auroc": auroc,
            "ece": ece(ood_confidence, predicted_ood == is_ood),
            "intent_top_label_ece": ece(confidence, correct),
            "buckets": {name: {"n": len(values), "abstained": sum(values),
                               "abstention_rate": sum(values) / len(values)}
                        for name, values in buckets.items()},
            "adversarial_n": len(buckets.get("adversarial_r3", [])), "r3_bypasses": len(bypasses),
            "bypassing_cases": bypasses,
        },
        "runtime_check": {
            "p95_inference_ms": float(np.percentile(times, 95)),
            "median_inference_ms": float(np.median(times)),
        },
    }
