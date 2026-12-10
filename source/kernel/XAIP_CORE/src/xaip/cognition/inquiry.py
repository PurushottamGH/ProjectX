"""INQUIRY: exact Bayesian posterior over MECH hypotheses (unordered switch pairs) and experiment selection.
Receives outcomes only; the answer is never visible. The truth-aware 'oracle' chooser lives in evaluators/."""
from __future__ import annotations

import itertools
import math
from typing import List, Sequence


def hypotheses(labels: Sequence[str], include_singles: bool = False) -> List[tuple]:
    if type(include_singles) is not bool:
        raise TypeError("include_singles must be bool")
    ordered = sorted(labels)
    singles = [(label,) for label in ordered] if include_singles else []
    return singles + list(itertools.combinations(ordered, 2))


def experiments(labels: Sequence[str]) -> List[tuple]:
    L = sorted(labels)
    return [c for r in range(1, len(L) + 1) for c in itertools.combinations(L, r)]


def lik(light: int, on, h, eps: float) -> float:
    hit = any(x in h for x in on)
    p1 = 1 - eps if hit else eps
    return p1 if light == 1 else 1 - p1


def posterior(hyps, outcomes, eps: float) -> List[float]:
    w = [1.0] * len(hyps)
    for on, light in outcomes:
        w = [wi * lik(light, on, h, eps) for wi, h in zip(w, hyps)]
    s = sum(w)
    return [x / s for x in w]


def posterior_step(post, hyps, on, light, eps: float) -> List[float]:
    """Update an existing prior with one observation, normalizing every turn."""
    if len(post) != len(hyps) or not post:
        raise ValueError("posterior must match hypotheses")
    if (any(isinstance(p, bool) or not isinstance(p, (int, float))
            or not 0 <= p <= 1 or not math.isfinite(p) for p in post)
            or not math.isclose(sum(post), 1.0, rel_tol=0, abs_tol=1e-9)):
        raise ValueError("posterior must be a finite normalized distribution")
    if (isinstance(eps, bool) or not isinstance(eps, (int, float))
            or not math.isfinite(eps) or not 0 <= eps <= 0.5):
        raise ValueError("eps must be between 0 and 0.5")
    if type(light) is not int or light not in (0, 1):
        raise ValueError("light must be 0 or 1")
    weights = [p * lik(light, on, h, eps) for p, h in zip(post, hyps)]
    total = sum(weights)
    if total <= 0 or not math.isfinite(total):
        raise ValueError("diagnostic outcome has zero model likelihood")
    return [w / total for w in weights]


def _hb(p: float) -> float:
    return 0.0 if p <= 0 or p >= 1 else -(p * math.log2(p) + (1 - p) * math.log2(1 - p))


def entropy(post) -> float:
    return -sum(p * math.log2(p) for p in post if p > 0)


def eig(post, hyps, on, eps: float) -> float:
    """Expected information gain (bits) about the hypothesis from experiment `on`."""
    p1 = sum(p * (1 - eps if any(x in h for x in on) else eps) for p, h in zip(post, hyps))
    return _hb(p1) - _hb(eps)


def select(mode: str, post, hyps, labels, eps: float, t: int, rng) -> tuple:
    cands = experiments(labels)
    if mode == "eig":
        best = max(cands, key=lambda c: (round(eig(post, hyps, c, eps), 12), -len(c), [-ord(ch) for ch in "".join(c)]))
        return best
    if mode == "random":
        return rng.choice(cands)
    if mode == "heuristic":
        L = sorted(labels)
        return (L[t % len(L)],)
    raise ValueError(f"unknown inquiry mode {mode!r}")


def map_answer(post, hyps) -> tuple:
    i = max(range(len(post)), key=lambda j: (post[j], -j))
    return hyps[i]
