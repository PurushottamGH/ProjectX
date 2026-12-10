"""Bounded native pairwise rankers. Scores express preference, never authority.

Both architectures consume the same stable sparse feature projection. Parameters
are learned from explicitly supplied preferences; this module reads no files,
downloads no weights, and does not execute tasks or promote skills.
"""
import copy
import hashlib
import math
import random
import time


_DIMENSIONS = 512
_HIDDEN = 32
_SCHEMA = "projectx-pairwise-ranker-v1"


def _number(value, *, bound=1e6):
    if type(value) not in (int, float) or abs(value) > bound or not math.isfinite(value):
        raise ValueError("ranker values must be bounded finite numbers")
    return float(value)


def hash_features(features):
    """Signed SHA256 feature hashing and L2 normalization, stable across processes."""
    return _project_features(features)


class _TrainingDeadline(Exception):
    pass


def _project_features(features, deadline=None):
    if not isinstance(features, dict) or len(features) > 512:
        raise ValueError("ranker expects at most 512 named sparse features")
    projected = {}
    # Sorting also fixes summation order when multiple names share one bucket.
    if any(not isinstance(k, str) or not k or len(k) > 256 for k in features):
        raise ValueError("invalid ranker feature name")
    for name in sorted(features):
        if deadline is not None and time.perf_counter() >= deadline:
            raise _TrainingDeadline
        value = _number(features[name])
        if not value:
            continue
        digest = hashlib.sha256(b"projectx-feature-v1\0" + name.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "big") % _DIMENSIONS
        sign = 1 if digest[4] & 1 else -1
        projected[index] = projected.get(index, 0.0) + sign * value
    norm = math.sqrt(sum(v * v for v in projected.values()))
    return {k: v / norm for k, v in sorted(projected.items()) if v} if norm else {}


def _dot(weights, sparse):
    return sum(weights[k] * v for k, v in sparse.items())


def _python_hash_and_score_candidates(feature_rows, weights, bias=0.0):
    """Pure reference path, also available when an airlock denies native imports."""
    if not isinstance(feature_rows, (list, tuple)) or len(feature_rows) > 4096:
        raise ValueError("ranker batch requires at most 4096 feature maps")
    if not isinstance(weights, (list, tuple)) or len(weights) != _DIMENSIONS:
        raise ValueError("ranker weights require 512 bounded numbers")
    weights, bias = tuple(_number(value) for value in weights), _number(bias)
    return [bias + _dot(weights, hash_features(row)) for row in feature_rows]


def _logistic_gradient(margin):
    # Stable d(-log sigmoid(margin))/d(-margin).
    if margin >= 0:
        value = math.exp(-margin)
        return value / (1 + value)
    return 1 / (1 + math.exp(margin))


class NativeRanker:
    """Serializable linear, historical tanh, or ReLU preference model."""

    def __init__(self, kind="linear", seed=0):
        if kind not in ("linear", "neural", "relu"):
            raise ValueError("unknown native ranker architecture")
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("ranker seed must be an unsigned 32-bit integer")
        self.kind, self.seed, self.updates = kind, seed, 0
        if kind == "linear":
            self.weights = [0.0] * _DIMENSIONS
            self.input_weights, self.hidden_bias = [], []
        else:
            rng = random.Random(seed)
            scale = math.sqrt(6 / (_DIMENSIONS + _HIDDEN))
            self.input_weights = [[rng.uniform(-scale, scale) for _ in range(_DIMENSIONS)]
                                  for _ in range(_HIDDEN)]
            self.hidden_bias = [0.0] * _HIDDEN
            self.weights = [rng.uniform(-0.2, 0.2) for _ in range(_HIDDEN)]

    def _forward(self, sparse):
        if self.kind == "linear":
            return _dot(self.weights, sparse), None
        activation = math.tanh if self.kind == "neural" else lambda x: max(0.0, x)
        hidden = [activation(bias + _dot(row, sparse))
                  for row, bias in zip(self.input_weights, self.hidden_bias)]
        return sum(w * h for w, h in zip(self.weights, hidden)), hidden

    def score(self, features):
        return self._forward(hash_features(features))[0]

    def score_batch(self, feature_rows, *, use_native=True):
        """Score bounded rows through the approved accelerator facade.

        The old tanh architecture deliberately retains its historical forward
        pass. The accelerator's MLP contract uses ReLU and applies only to the
        explicitly selected new architecture.
        """
        if not isinstance(feature_rows, (list, tuple)) or len(feature_rows) > 4096:
            raise ValueError("ranker batch requires at most 4096 feature maps")
        if type(use_native) is not bool:
            raise ValueError("use_native must be Boolean")
        if self.kind == "linear":
            from xaip.python_tools import hash_and_score_candidates
            return hash_and_score_candidates(feature_rows, self.weights, use_native=use_native)
        rows = [hash_features(features) for features in feature_rows]
        if self.kind == "relu":
            from xaip.python_tools import rank_mlp_batch
            return rank_mlp_batch(rows, self.input_weights, self.hidden_bias,
                                  self.weights, use_native=use_native)
        return [self._forward(row)[0] for row in rows]

    def train(self, pairs, *, max_updates=1000, max_seconds=300.0, learning_rate=0.08):
        """Train preferred-vs-other pairs with deterministic bounded SGD.

        Preference data must be supplied by the caller from allowed training
        evidence. A timeout can stop between updates. No background work continues.
        """
        started = time.perf_counter()
        if type(max_updates) is not int or not 0 <= max_updates <= 100000:
            raise ValueError("training update budget must be between 0 and 100000")
        seconds = _number(max_seconds, bound=300)
        rate = _number(learning_rate, bound=1)
        if seconds < 0 or rate <= 0:
            raise ValueError("invalid training time or learning rate")
        if not isinstance(pairs, (list, tuple)) or len(pairs) > 10000:
            raise ValueError("training requires at most 10000 preference pairs")
        deadline = started + seconds

        def receipt(completed, prepared, exhausted):
            return {"architecture": self.kind, "pairs": len(pairs), "prepared_pairs": prepared,
                    "updates": completed, "total_updates": self.updates,
                    "elapsed_seconds": time.perf_counter() - started, "exhausted": exhausted}

        if not max_updates or not pairs:
            return receipt(0, 0, False)
        encoded = []
        try:
            for pair in pairs:
                if time.perf_counter() >= deadline:
                    raise _TrainingDeadline
                if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                    raise ValueError("each training preference must contain two feature maps")
                encoded.append((_project_features(pair[0], deadline), _project_features(pair[1], deadline)))
        except _TrainingDeadline:
            return receipt(0, len(encoded), True)
        order = list(range(len(encoded)))
        random.Random(self.seed).shuffle(order)
        completed = 0
        while encoded and completed < max_updates and time.perf_counter() - started < seconds:
            preferred, other = encoded[order[self.updates % len(order)]]
            p_score, p_hidden = self._forward(preferred)
            n_score, n_hidden = self._forward(other)
            gradient = rate * _logistic_gradient(p_score - n_score)
            if self.kind == "linear":
                for k in preferred.keys() | other.keys():
                    self.weights[k] += gradient * (preferred.get(k, 0) - other.get(k, 0))
            else:
                for j in range(_HIDDEN):
                    output_weight = self.weights[j]
                    p_derivative = (1 - p_hidden[j]**2) if self.kind == "neural" else float(p_hidden[j] > 0)
                    n_derivative = (1 - n_hidden[j]**2) if self.kind == "neural" else float(n_hidden[j] > 0)
                    p_delta = gradient * output_weight * p_derivative
                    n_delta = gradient * output_weight * n_derivative
                    self.weights[j] += gradient * (p_hidden[j] - n_hidden[j])
                    self.hidden_bias[j] += p_delta - n_delta
                    row = self.input_weights[j]
                    for k in preferred.keys() | other.keys():
                        row[k] += p_delta * preferred.get(k, 0) - n_delta * other.get(k, 0)
            self.updates += 1
            completed += 1
        return receipt(completed, len(encoded),
                       bool(completed < max_updates and time.perf_counter() >= deadline))

    def state_dict(self):
        return {"schema": _SCHEMA, "architecture": self.kind, "dimensions": _DIMENSIONS,
                "hidden_units": _HIDDEN if self.kind != "linear" else 0,
                "seed": self.seed, "updates": self.updates,
                "weights": list(self.weights), "input_weights": copy.deepcopy(self.input_weights),
                "hidden_bias": list(self.hidden_bias)}


def make_ranker(kind="linear", seed=0):
    return NativeRanker(kind, seed)


def ranker_from_state(state):
    if not isinstance(state, dict) or set(state) != {
        "schema", "architecture", "dimensions", "hidden_units", "seed", "updates",
        "weights", "input_weights", "hidden_bias"
    } or state.get("schema") != _SCHEMA:
        raise ValueError("invalid native ranker state")
    model = make_ranker(state["architecture"], state["seed"])
    hidden = _HIDDEN if model.kind != "linear" else 0
    if state["dimensions"] != _DIMENSIONS or state["hidden_units"] != hidden:
        raise ValueError("invalid native ranker dimensions")
    if type(state["updates"]) is not int or not 0 <= state["updates"] < 2**63:
        raise ValueError("invalid native ranker update count")

    def vector(value, length):
        if not isinstance(value, list) or len(value) != length:
            raise ValueError("invalid native ranker parameter shape")
        return [_number(v) for v in value]

    model.weights = vector(state["weights"], hidden or _DIMENSIONS)
    model.hidden_bias = vector(state["hidden_bias"], hidden)
    rows = state["input_weights"]
    if not isinstance(rows, list) or len(rows) != hidden:
        raise ValueError("invalid native ranker matrix shape")
    model.input_weights = [vector(row, _DIMENSIONS) for row in rows]
    model.updates = state["updates"]
    return model


def select_architecture(linear, neural):
    """Apply the predeclared development gate; a tie selects the simpler model."""
    for result in (linear, neural):
        if not isinstance(result, dict):
            raise ValueError("development measurements are required")
        cases = result.get("cases")
        if type(cases) is not int or cases <= 0:
            raise ValueError("development case count must be positive")
        for key in ("successes", "wrong_actions"):
            if type(result.get(key)) is not int or not 0 <= result[key] <= cases:
                raise ValueError("invalid development outcome count")
        if _number(result.get("median_ms"), bound=1e12) < 0:
            raise ValueError("invalid development timing")
    if linear["cases"] != neural["cases"]:
        raise ValueError("ranker selection requires identical development cases")
    return "neural" if (neural["successes"] > linear["successes"] and
                        neural["wrong_actions"] <= linear["wrong_actions"] and
                        neural["median_ms"] <= linear["median_ms"]) else "linear"
