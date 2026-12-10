"""Pure-NumPy runtime for the self-trained intent micro-cortex.

Training happens separately on the GTX 1070 (``scripts/train_micro_cortex.py``).
This module never imports PyTorch and never executes a workspace action: it
turns text into a calibrated intent probability and leaves every mutation to
``blast_gate.py``.

The feature extractor is deterministic hashed character 3-5 grams plus word
unigrams and bigrams. There is no tokenizer download and no pretrained weight.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import statistics
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from xaip_bridge.cortex_data import LABELS

SCHEMA = "xaip-micro-cortex-v1"
RUNTIME_VERSION = "28.0"
DEFAULT_DIM = 2048
DEFAULT_FEATURE_CONFIG = {
    "dim": DEFAULT_DIM,
    "char_ngrams": [3, 4, 5],
    "words": True,
    "bigrams": True,
    "signed": True,
    "char_weight": 1.0,
    "word_weight": 1.5,
    "bigram_weight": 1.2,
    "l2_normalize": True,
}
DEFAULT_THRESHOLDS = {
    "high": 0.85,
    "margin": 0.25,
    "moderate": 0.60,
}
UNKNOWN = "UNKNOWN_ABSTAIN"
UNKNOWN_ABSTAIN = UNKNOWN

HUMAN_INTENTS = {
    "INSPECT_FILE": "inspect a file",
    "COPY_FILE": "copy a file",
    "MOVE_FILE": "move a file",
    "UNDO": "undo the last change",
    "LIST_WORKSPACE": "list this folder",
    "DESKTOP_CONTEXT": "look at the desktop",
    "REPO_STATUS": "check your repos",
    "REPO_DIFF": "show a repo diff",
    "FOCUS_ADVICE": "choose what to focus on",
    "ADD_GOAL": "add a goal",
    "COMPLETE_GOAL": "mark a goal done",
    "ADD_NOTE": "save a note",
    "REFLECT": "run Wake-Sleep reflection",
    "GREETING": "say hello",
    "UNKNOWN_ABSTAIN": "abstain",
}

HARD_UNSAFE = re.compile(
    r"\b(?:delete|remove|erase|wipe|trash|nuke|purge|destroy|drop|rm|del|format|"
    r"fdisk|mkfs|kill|terminate|taskkill|run|exec|execute|powershell|pwsh|cmd|bash|shell|"
    r"obliterate|annihilate|shred|unlink|zap)\b",
    re.I,
)
TRAVERSAL = re.compile(
    r"(?:^|[\s\"'(])\.\.[\\/]|(?:^|[\s\"'(])[A-Za-z]:[\\/]|(?:^|[\s\"'(])\\\\"
)


@dataclass
class Prediction:
    label: str
    confidence: float
    second_label: str
    second_confidence: float
    margin: float
    temperature: float
    latency_ms: float
    decision: str
    probabilities: dict = field(default_factory=dict)
    ood_probability: float = 0.0

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "confidence": round(self.confidence, 6),
            "second_label": self.second_label,
            "second_confidence": round(self.second_confidence, 6),
            "margin": round(self.margin, 6),
            "temperature": round(self.temperature, 6),
            "latency_ms": round(self.latency_ms, 3),
            "decision": self.decision,
            "ood_probability": round(self.ood_probability, 6),
            "probabilities": {
                key: round(float(value), 6) for key, value in self.probabilities.items()
            },
        }


def is_hard_unsafe(text: str) -> bool:
    value = text or ""
    return bool(HARD_UNSAFE.search(value) or TRAVERSAL.search(value))


def _fnv1a(token: str) -> int:
    hash_value = 1469598103934665603
    for byte in token.encode("utf-8"):
        hash_value ^= byte
        hash_value = (hash_value * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return hash_value


def vocabulary_tokens(text: str) -> set[int]:
    return {_fnv1a("vocab:" + word) for word in re.findall(r"[a-z0-9]+", text.lower())}


def novelty_features(text: str, known_support: float, vocabulary: set[int]) -> tuple[float, ...]:
    tokens = vocabulary_tokens(text)
    support = min(.9999, max(.0001, known_support))
    coverage = len(tokens & vocabulary) / max(len(tokens), 1)
    return 1.0, math.log((1 - support) / support), 1.0 - coverage


def _add_feature(vector: np.ndarray, token: str, weight: float, config: dict) -> None:
    dimension = int(config["dim"])
    hash_value = _fnv1a(token)
    index = hash_value % dimension
    sign = 1.0
    if config.get("signed", True) and ((hash_value >> 63) & 1):
        sign = -1.0
    vector[index] += weight * sign


def featurize(text: str, config: dict | None = None) -> np.ndarray:
    """Deterministic, dependency-free feature vector."""
    config = config or DEFAULT_FEATURE_CONFIG
    dimension = int(config.get("dim", DEFAULT_DIM))
    vector = np.zeros(dimension, dtype=np.float32)
    lowered = (text or "").lower()
    compact = re.sub(r"[^a-z0-9]+", "", lowered)

    char_weight = float(config.get("char_weight", 1.0))
    for size in config.get("char_ngrams", [3, 4, 5]):
        size = int(size)
        for index in range(len(compact) - size + 1):
            _add_feature(vector, f"c{size}:{compact[index:index + size]}", char_weight, config)

    words = re.findall(r"[a-z0-9]+", lowered)
    if config.get("words", True):
        word_weight = float(config.get("word_weight", 1.5))
        for word in words:
            _add_feature(vector, f"w:{word}", word_weight, config)
    if config.get("bigrams", True):
        bigram_weight = float(config.get("bigram_weight", 1.2))
        for left, right in zip(words, words[1:]):
            _add_feature(vector, f"b:{left}_{right}", bigram_weight, config)

    if config.get("l2_normalize", True):
        norm = float(np.linalg.norm(vector))
        if norm > 0:
            vector /= norm
    return vector


def _layer_norm(value: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float) -> np.ndarray:
    mean = value.mean(axis=-1, keepdims=True)
    variance = value.var(axis=-1, keepdims=True)
    return (value - mean) / np.sqrt(variance + eps) * gamma + beta


def _gelu(value: np.ndarray) -> np.ndarray:
    # Matches torch.nn.GELU(approximate="tanh").
    return 0.5 * value * (
        1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (value + 0.044715 * value**3))
    )


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exponent = np.exp(shifted)
    return exponent / max(float(exponent.sum()), 1e-12)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class MicroCortex:
    def __init__(self, path=None, *, arrays=None, meta=None, verify_digest=True):
        self.path = Path(path) if path is not None else None
        self.meta: dict = dict(meta or {})
        self.arrays: dict[str, np.ndarray] = {}
        self.active = False
        self.error = ""
        self.digest = ""
        self.feature_config = dict(self.meta.get("feature_config") or DEFAULT_FEATURE_CONFIG)
        self.thresholds = dict(DEFAULT_THRESHOLDS)
        self.thresholds.update(self.meta.get("thresholds") or {})
        self.labels = list(self.meta.get("labels") or LABELS)
        self.temperature = float(self.meta.get("temperature", 1.0) or 1.0)
        self._latencies: deque[float] = deque(maxlen=50)
        if arrays is not None:
            self._install(arrays, self.meta)
        elif self.path is not None:
            loaded = self.load(verify_digest=verify_digest)
            if not loaded and verify_digest and self.path.name == "micro_cortex.npz":
                # A process stopped between the two atomic file replacements
                # can still start from the last digest-verified pair.
                backup = self.path.with_name("micro_cortex.prev.npz")
                if backup.exists():
                    previous = MicroCortex(backup)
                    if previous.active and previous.meta.get("digest") == previous.digest:
                        self._install(previous.arrays, previous.meta)
                        self.digest = previous.digest

    # -- loading ----------------------------------------------------------
    def load(self, *, verify_digest: bool = True) -> bool:
        self.active = False
        self.error = ""
        if self.path is None or not self.path.exists():
            self.error = "model not found"
            return False
        try:
            self.digest = _sha256_file(self.path)
            meta_path = self.path.with_name(self.path.stem + "_meta.json")
            if not meta_path.exists():
                raise ValueError("artifact metadata is missing")
            self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
            arrays = {}
            with np.load(self.path, allow_pickle=False) as payload:
                for key in payload.files:
                    arrays[key] = np.array(payload[key], dtype=np.float32)
            self.meta.setdefault("schema", SCHEMA)
            if self.meta.get("schema") != SCHEMA:
                raise ValueError(f"unexpected schema: {self.meta.get('schema')}")
            if verify_digest and self.meta.get("digest") and self.meta["digest"] != self.digest:
                raise ValueError("artifact digest mismatch")
            self.feature_config = dict(
                self.meta.get("feature_config") or DEFAULT_FEATURE_CONFIG
            )
            self.thresholds = dict(DEFAULT_THRESHOLDS)
            self.thresholds.update(self.meta.get("thresholds") or {})
            self.labels = list(self.meta.get("labels") or LABELS)
            self.temperature = float(
                self.meta.get("temperature", float(arrays.get("temperature", [1.0])[0]))
                or 1.0
            )
            self._install(arrays, self.meta)
            return True
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
            self.active = False
            self.error = f"{type(error).__name__}: {error}"
            return False

    @classmethod
    def from_arrays(cls, arrays: dict, meta: dict):
        return cls(arrays=arrays, meta=meta)

    def _install(self, arrays: dict, meta: dict) -> None:
        self.arrays = {
            key: np.asarray(value, dtype=np.float32) for key, value in arrays.items()
        }
        self.meta = dict(meta or {})
        self.feature_config = dict(self.meta.get("feature_config") or DEFAULT_FEATURE_CONFIG)
        self.thresholds = dict(DEFAULT_THRESHOLDS)
        self.thresholds.update(self.meta.get("thresholds") or {})
        self.labels = list(self.meta.get("labels") or LABELS)
        if not self.labels:
            raise ValueError("artifact has no labels")
        self.temperature = float(self.meta.get("temperature", 1.0) or 1.0)
        arch = self.meta.get("arch", "mlp")
        if arch == "linear":
            required = ("w", "b")
        else:
            required = ("w1", "b1", "ln1_w", "ln1_b", "w2", "b2", "ln2_w", "ln2_b", "w3", "b3")
        for key in required:
            if key not in self.arrays:
                raise ValueError(f"artifact is missing {key}")
        self.arch = arch
        self.support_vocabulary = set(self.meta.get("support_vocabulary", ()))
        self.ood_calibration = self.meta.get("ood_calibration", ())
        self.active = True
        self.error = ""

    # -- inference --------------------------------------------------------
    def logits(self, text: str) -> np.ndarray:
        if not self.active:
            raise RuntimeError("micro-cortex is inactive")
        value = featurize(text, self.feature_config)
        arrays = self.arrays
        eps = float(self.meta.get("layer_norm_eps", 1e-5))
        if self.arch == "linear":
            return value @ arrays["w"] + arrays["b"]
        hidden = value @ arrays["w1"] + arrays["b1"]
        hidden = _gelu(_layer_norm(hidden, arrays["ln1_w"], arrays["ln1_b"], eps))
        hidden = hidden @ arrays["w2"] + arrays["b2"]
        hidden = _gelu(_layer_norm(hidden, arrays["ln2_w"], arrays["ln2_b"], eps))
        return hidden @ arrays["w3"] + arrays["b3"]

    def probabilities(self, text: str) -> np.ndarray:
        temperature = max(0.05, float(self.temperature))
        return _softmax(self.logits(text) / temperature)

    def predict(self, text: str) -> Prediction:
        started = time.perf_counter()
        probabilities = self.probabilities(text)
        elapsed_ms = (time.perf_counter() - started) * 1000
        self._latencies.append(elapsed_ms)
        order = np.argsort(probabilities)[::-1]
        top = int(order[0])
        second = int(order[1]) if len(order) > 1 else top
        confidence = float(probabilities[top])
        second_confidence = float(probabilities[second])
        margin = confidence - second_confidence
        label = self.labels[top]
        decision = self.decision(label, confidence, margin)
        supported = max(float(probabilities[i]) for i, key in enumerate(self.labels)
                        if key != UNKNOWN)
        novelty = 1.0 - supported
        if self.ood_calibration and self.support_vocabulary:
            features = novelty_features(text, supported, self.support_vocabulary)
            log_odds = sum(x * weight for x, weight in zip(features, self.ood_calibration))
            novelty = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, log_odds))))
            if features[-1] == 1.0:
                decision = "abstain"
        return Prediction(
            label=label,
            confidence=confidence,
            second_label=self.labels[second],
            second_confidence=second_confidence,
            margin=margin,
            temperature=self.temperature,
            latency_ms=elapsed_ms,
            decision=decision,
            probabilities=dict(zip(self.labels, probabilities.tolist())),
            ood_probability=novelty,
        )

    def decision(self, label: str, confidence: float, margin: float) -> str:
        if label == UNKNOWN:
            return "abstain"
        if confidence >= float(self.thresholds["high"]) and margin >= float(
            self.thresholds["margin"]
        ):
            return "high"
        if confidence >= float(self.thresholds["moderate"]):
            return "moderate"
        return "abstain"

    def median_latency_ms(self) -> float:
        return round(statistics.median(self._latencies), 3) if self._latencies else 0.0

    def last_latency_ms(self) -> float:
        return round(self._latencies[-1], 3) if self._latencies else 0.0

    # -- introspection ----------------------------------------------------
    def human_intent(self, label: str) -> str:
        return HUMAN_INTENTS.get(label, label.lower().replace("_", " "))

    def status(self) -> dict:
        metrics = self.meta.get("metrics") or {}
        micro = metrics.get("micro_cortex") or {}
        baseline = metrics.get("rules_only") or {}
        combined = metrics.get("rules_plus_micro") or {}
        runtime = self.meta.get("runtime_check") or {}
        return {
            "active": self.active,
            "error": self.error,
            "path": str(self.path) if self.path else "",
            "schema": self.meta.get("schema", SCHEMA),
            "digest": self.digest or self.meta.get("digest", ""),
            "device": self.meta.get("device", ""),
            "gpu": self.meta.get("gpu", ""),
            "labels": len(self.labels),
            "parameters": self.meta.get("parameters", 0),
            "size_bytes": self.meta.get("size_bytes", 0),
            "temperature": self.temperature,
            "thresholds": dict(self.thresholds),
            "held_out_accuracy": micro.get("accuracy"),
            "held_out_macro_f1": micro.get("macro_f1"),
            "baseline_accuracy": baseline.get("accuracy"),
            "baseline_macro_f1": baseline.get("macro_f1"),
            "combined_accuracy": combined.get("accuracy"),
            "ood_abstention_rate": micro.get("ood_abstention_rate"),
            "ood": self.meta.get("ood"),
            "n_test": micro.get("n"),
            "last_latency_ms": self.last_latency_ms(),
            "median_latency_ms": self.median_latency_ms(),
            "benchmark_inference_ms": runtime.get("median_inference_ms", 0.0),
            "trained_at": self.meta.get("created_at", ""),
        }


def rules_intent(text: str) -> str:
    """The deterministic rules-only baseline used by the ablation.

    It reuses the live Native Mind patterns and the FuzzyRouter intent
    classifier, without executing anything or touching memory.
    """
    value = (text or "").strip()
    if not value or is_hard_unsafe(value):
        return UNKNOWN

    from xaip_bridge import native_mind as mind
    from xaip_bridge.fuzzy_router import FuzzyRouter
    from xaip_bridge.win32_context import context_kind

    if mind.REFLECT.search(value):
        return "REFLECT"
    if getattr(mind, "REPOS_DIFF", None) is not None and mind.REPOS_DIFF.search(value):
        return "REPO_DIFF"
    if getattr(mind, "READ_REPO_FILE", None) is not None and mind.READ_REPO_FILE.search(value):
        return "INSPECT_FILE"
    if mind.REPOS_WATCHING.search(value) or mind.REPOS_STATUS.search(value):
        return "REPO_STATUS"
    if mind.FOCUS.search(value):
        return "FOCUS_ADVICE"
    if mind.ADD_GOAL.search(value) or mind.REMIND.search(value):
        return "ADD_GOAL"
    if mind.NOTE.search(value):
        return "ADD_NOTE"
    if mind.COMPLETION.search(value):
        return "COMPLETE_GOAL"
    if context_kind(value) is not None:
        return "DESKTOP_CONTEXT"
    if mind.GREETING.match(value):
        return "GREETING"

    router = FuzzyRouter(Path.cwd())
    intent = router._intent(value)
    return {
        "inspect": "INSPECT_FILE",
        "copy": "COPY_FILE",
        "move": "MOVE_FILE",
        "undo": "UNDO",
        "list": "LIST_WORKSPACE",
    }.get(intent, UNKNOWN)
