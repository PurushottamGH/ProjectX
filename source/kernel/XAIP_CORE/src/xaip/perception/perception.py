"""PERCEPTION: validate an Observation and produce a percept dict (fail-closed; no hidden fields pass through)."""
from __future__ import annotations

from xaip.environment.xworld import Observation

ALLOWED = {"nav": ("node", "actions", "goal", "reward", "done"),
           "mech": ("switches", "light", "reward", "done")}


def perceive(obs) -> dict:
    if not isinstance(obs, Observation):
        raise TypeError("perception accepts only environment.xworld.Observation")
    if obs.kind not in ALLOWED:
        raise ValueError(f"unknown observation kind {obs.kind!r}")
    if obs.kind == "nav":
        if not isinstance(obs.node, str) or not obs.actions or not all(isinstance(a, str) for a in obs.actions):
            raise ValueError("malformed nav observation")
        if obs.goal is not None and not isinstance(obs.goal, str):
            raise ValueError("malformed goal")
    else:
        if not obs.switches or (obs.light is not None and obs.light not in (0, 1)):
            raise ValueError("malformed mech observation")
    p = {"kind": obs.kind}
    for f in ALLOWED[obs.kind]:
        v = getattr(obs, f)
        p[f] = list(v) if isinstance(v, tuple) else v
    return p
