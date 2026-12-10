"""Contract tests: registry == code permissions; evaluator/agent separation (static); observation schema."""
import ast
import re
import dataclasses
import json
from pathlib import Path

import pytest
import xaip
from importlib.resources import files

from xaip.environment.xworld import MechWorld, NavWorld, Observation
from xaip.kernel.permissions import WRITERS

MASTER = Path(xaip.__file__).resolve().parent
AGENT_PKGS = ("action", "cognition", "kernel", "language", "learning", "memory", "perception", "planning",
              "self_model", "world_model")


def test_registry_matches_permissions():
    reg = json.loads(files("xaip.kernel").joinpath("COMPONENT_REGISTRY.json").read_text(encoding="utf-8"))
    writers = {}
    for c in reg["components"]:
        for ns in c["write"]:
            writers[ns] = c["id"]
    assert writers == WRITERS


def _imports(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                yield a.name, None
        elif isinstance(n, ast.ImportFrom):
            yield n.module or "", [a.name for a in n.names]


def test_agent_code_never_imports_evaluator_or_ground_truth():
    for pkg in AGENT_PKGS:
        for f in (MASTER / pkg).rglob("*.py"):
            src = f.read_text(encoding="utf-8")
            assert "truth_" not in src, f"{f} references ground truth"
            assert not re.search(r"\._succ\b|\._lab_idx\b|\._S\b|\._index\b|\._ids\b", src), f"{f} reads world internals"
            for mod, names in _imports(f):
                assert not mod.startswith(("evaluators", "xaip.evaluators")), f"{f} imports {mod}"
                if mod.startswith("xaip.environment"):
                    assert names == ["Observation"], f"{f} imports {names} from environment"


def test_observation_has_no_hidden_fields():
    fields = {f.name for f in dataclasses.fields(Observation)}
    assert fields == {"kind", "node", "actions", "goal", "reward", "done", "switches", "light"}
    w = NavWorld(1, "torus", 4, 4)
    o = w.reset()
    assert o.goal is None and len(o.actions) == 4 and o.node.startswith("n")


def test_agent_runs_with_ground_truth_disabled():
    """Adversarial: make every truth_ method raise; the agent's own loop must never touch them."""
    from xaip.cognition.agent import XAIP
    w = NavWorld(5, "torus", 5, 5)
    m = MechWorld(5, 0)
    for obj in (w, m):
        for name in dir(obj):
            if name.startswith("truth_"):
                setattr(obj, name, lambda *a, **k: (_ for _ in ()).throw(AssertionError("ground truth read")))
    ag = XAIP(5)
    ag.start()
    ag.observe(w.reset())
    for _ in range(60):
        ag.step()
        ag.learn(w.step(ag.act()))
    nodes = sorted(ag.wm.known_nodes())
    ag.observe(w.reset(start=nodes[0], goal=nodes[-1]))
    ag.begin_episode("adaptive")
    for _ in range(10):
        if ag._ep is None:
            break
        ag.step()
        o = w.step(ag.act())
        ag.learn(o)
        if o.done:
            break
    if ag._ep is not None:
        ag.end_episode(False)
    ag.mech_solve(m, "p", 4)


def test_world_surface_disjointness_supported():
    a = NavWorld(1, "torus", 6, 6)
    b = NavWorld(2, "torus", 5, 7, exclude_ids=a.truth_nodes(), exclude_labels=a.truth_labels())
    assert not set(a.truth_nodes()) & set(b.truth_nodes())
    assert not set(a.truth_labels()) & set(b.truth_labels())


def test_torus_structure_and_random_graph():
    w = NavWorld(3, "torus", 5, 6, slip=0.0)
    labs = w.truth_labels()
    for s in w.truth_nodes():
        for a in labs:
            t = w.truth_next(s, a)
            assert t != s and any(w.truth_next(t, b) == s for b in labs)
    r = NavWorld(3, "random", n=25)
    assert r.N == 25
    with pytest.raises(ValueError):
        w.step("zz")
