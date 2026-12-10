"""XWorld: the controlled environment (NAV graph worlds and MECH hidden-mechanism problems).

Agent-facing API: Observation, reset/step (NAV), observe/experiment/attempt (MECH).
Evaluator-only API: every method prefixed `truth_` (ground truth). Agent packages must never call them
(static check in tests/test_contracts.py).
"""
from __future__ import annotations

import hashlib
import itertools
import random
from collections import deque
from dataclasses import dataclass
from typing import Optional, Tuple

LABEL_POOL = [a + b for a in "bcdfghjklmnpqrstvwxz" for b in "aeiou"]  # 100 two-letter action labels
SWITCH_POOL = [f"sw{a}{b}" for a in "abcdefgh" for b in "xyz"]         # 24 switch labels


def _rng(seed: int, name: str) -> random.Random:
    return random.Random(int(hashlib.sha256(f"{seed}|world|{name}".encode()).hexdigest()[:16], 16))


@dataclass(frozen=True)
class Observation:
    kind: str                       # "nav" | "mech"
    node: Optional[str] = None      # NAV: current node surface id
    actions: Tuple[str, ...] = ()   # NAV: available action labels
    goal: Optional[str] = None      # NAV: goal node surface id (None while exploring)
    reward: float = 0.0
    done: bool = False
    switches: Tuple[str, ...] = ()  # MECH: switch labels
    light: Optional[int] = None     # MECH: experiment outcome


class NavWorld:
    """Directed graph with 4 actions per node; slip p: the action fails and the agent stays put."""

    def __init__(self, seed: int, family: str = "torus", w: int = 5, h: int = 5, n: int = 25,
                 slip: float = 0.1, exclude_ids=(), exclude_labels=()):
        self.seed, self.family, self.slip = seed, family, slip
        g = _rng(seed, f"graph|{family}")
        if family == "torus":
            if w < 3 or h < 3:
                raise ValueError("torus needs w,h >= 3 (distinct inverse actions)")
            N = w * h
            dirs = [(1, 0), (-1, 0), (0, 1), (0, -1)]
            self._succ = [[((i % w + dx) % w) + w * (((i // w) + dy) % h) for dx, dy in dirs] for i in range(N)]
        elif family == "random":
            N = n
            for _ in range(1000):
                succ = [[g.choice([j for j in range(N) if j != i]) for _ in range(4)] for i in range(N)]
                if self._strongly_connected(succ):
                    break
            else:
                raise RuntimeError("could not sample strongly connected graph")
            self._succ = succ
        else:
            raise ValueError(family)
        self.N = N
        s = _rng(seed, f"surface|{family}")
        ex = set(exclude_ids)
        pool = [f"n{v:05d}" for v in range(10000, 100000) if f"n{v:05d}" not in ex]
        self._ids = s.sample(pool, N)
        self._index = {nid: i for i, nid in enumerate(self._ids)}
        labs = [x for x in LABEL_POOL if x not in set(exclude_labels)]
        self._labels = s.sample(labs, 4)               # label k -> internal action perm[k]
        self._perm = s.sample(range(4), 4)
        self._lab_idx = {lab: self._perm[k] for k, lab in enumerate(self._labels)}
        self._slip_rng = _rng(seed, f"slip|{family}")
        self.pos = 0
        self.goal: Optional[int] = None

    @staticmethod
    def _strongly_connected(succ):
        N = len(succ)
        pred = [[] for _ in range(N)]
        for i, row in enumerate(succ):
            for j in row:
                pred[j].append(i)
        for adj in (succ, pred):
            seen, q = {0}, deque([0])
            while q:
                u = q.popleft()
                for v in adj[u]:
                    if v not in seen:
                        seen.add(v)
                        q.append(v)
            if len(seen) != N:
                return False
        return True

    def _obs(self, reward=0.0, done=False) -> Observation:
        return Observation("nav", self._ids[self.pos], tuple(sorted(self._labels)),
                           self._ids[self.goal] if self.goal is not None else None, reward, done)

    # ------------------------------------------------------------------ agent-facing
    def reset(self, start: Optional[str] = None, goal: Optional[str] = None) -> Observation:
        if start is not None:
            self.pos = self._index[start]
        self.goal = self._index[goal] if goal is not None else None
        return self._obs(0.0, self.goal is not None and self.pos == self.goal)

    def step(self, label: str) -> Observation:
        if label not in self._lab_idx:
            raise ValueError(f"unknown action label {label!r}")
        if self._slip_rng.random() >= self.slip:
            self.pos = self._succ[self.pos][self._lab_idx[label]]
        at_goal = self.goal is not None and self.pos == self.goal
        return self._obs(1.0 if at_goal else 0.0, at_goal)

    # ------------------------------------------------------------------ evaluator-only
    def truth_nodes(self):
        return list(self._ids)

    def truth_labels(self):
        return sorted(self._labels)

    def truth_next(self, node: str, label: str) -> str:
        return self._ids[self._succ[self._index[node]][self._lab_idx[label]]]

    def truth_dist(self, u: str, v: str) -> int:
        a, b = self._index[u], self._index[v]
        dist = {a: 0}
        q = deque([a])
        while q:
            x = q.popleft()
            if x == b:
                return dist[x]
            for y in self._succ[x]:
                if y not in dist:
                    dist[y] = dist[x] + 1
                    q.append(y)
        return -1


class MechWorld:
    """6 switches; hidden active pair S. experiment(C) -> light = [|C∩S| >= 1], flipped w.p. eps.
    attempt(pair) succeeds iff pair == S."""

    def __init__(self, seed: int, problem: int, n_switch: int = 6, eps: float = 0.1):
        r = _rng(seed, f"mech|{problem}")
        self.labels = tuple(sorted(r.sample(SWITCH_POOL, n_switch)))
        self._S = tuple(sorted(r.sample(self.labels, 2)))
        self.eps = eps
        self._noise = _rng(seed, f"mechnoise|{problem}")
        self.n_experiments = 0

    def observe(self) -> Observation:
        return Observation("mech", switches=self.labels)

    def experiment(self, on) -> Observation:
        on = tuple(sorted(on))
        if not on or any(x not in self.labels for x in on) or len(set(on)) != len(on):
            raise ValueError("experiment must be a non-empty subset of switch labels")
        self.n_experiments += 1
        hit = int(any(x in self._S for x in on))
        if self._noise.random() < self.eps:
            hit = 1 - hit
        return Observation("mech", switches=self.labels, light=hit)

    def attempt(self, pair) -> Observation:
        ok = tuple(sorted(pair)) == self._S
        return Observation("mech", switches=self.labels, reward=1.0 if ok else 0.0, done=True)

    # evaluator-only
    def truth_pair(self):
        return self._S

    @staticmethod
    def hypotheses(labels):
        return [tuple(p) for p in itertools.combinations(sorted(labels), 2)]
