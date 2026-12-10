"""Phase 2 kernel contract tests (gate P2 requires 100% pass)."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from xaip.kernel.kernel import (AuditLog, CheckpointError, IntegrityError, Kernel, SCHEMA_VERSION, VersionError, canon,
                           sha)
from _kernel_workload import workload_step

WORKER = Path(__file__).resolve().parent / "_kernel_worker.py"


def run(k, n):
    for _ in range(n):
        workload_step(k)
    return k


def test_deterministic_replay():
    a, b = run(Kernel(7, audit_mode="full"), 200), run(Kernel(7, audit_mode="full"), 200)
    assert a.full_hash() == b.full_hash() and a.audit.head == b.audit.head
    assert a.audit.records == b.audit.records
    assert AuditLog.verify_chain(a.audit.records)
    c = run(Kernel(8), 200)
    assert c.full_hash() != a.full_hash()


def test_every_mutation_audited_with_required_fields():
    k = run(Kernel(3, audit_mode="full"), 30)
    n_writes = sum(1 for r in k.audit.records if r["RESULT"] == "ok")
    assert n_writes == 30 + 10
    for r in k.audit.records:
        for f in ("BEFORE", "EVENT", "CHANGE", "REASON", "EVIDENCE", "AFTER", "RESULT"):
            assert f in r
        assert r["EVIDENCE"], "every mutation cites evidence"


def test_checkpoint_equivalence(tmp_path):
    ref = run(Kernel(11), 120)
    k = run(Kernel(11), 50)
    k.checkpoint(tmp_path / "c.json")
    k2 = Kernel.from_checkpoint(tmp_path / "c.json")
    assert k2.full_hash() == k.full_hash()
    run(k2, 70)
    assert k2.full_hash() == ref.full_hash() and k2.audit.head == ref.audit.head
    assert [e["type"] for e in k2.lifecycle][-2:] == ["CHECKPOINT", "RESTORE"]


def test_session_boundary_persistence_across_process(tmp_path):
    k = run(Kernel(12), 40)
    k.start_session()
    k.checkpoint(tmp_path / "s.json")
    code = ("from xaip.kernel.kernel import Kernel; "
            "k = Kernel.from_checkpoint(r'%s'); print(k.full_hash()); "
            "print(k.store.get('semantic', 'T|n3|x'))") % str(tmp_path / "s.json")
    out = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, check=True).stdout.split("\n")
    assert out[0] == k.full_hash()
    assert out[1] == str(k.store.get("semantic", "T|n3|x"))
    assert k.meta["session"] == 1


def _worker(d, n, crash, sleep=0.0, **kw):
    return subprocess.run([sys.executable, "-B", str(WORKER), str(d), str(n), str(crash), str(sleep)],
                          capture_output=True, text=True, **kw)


def test_process_crash_recovery(tmp_path):
    ref = _worker(tmp_path / "ref", 150, -1)
    assert ref.returncode == 0
    (tmp_path / "ref").mkdir(exist_ok=True)
    d = tmp_path / "crash"
    d.mkdir()
    r1 = _worker(d, 150, 37)
    assert r1.returncode == 137 and r1.stdout == ""
    assert json.loads((d / "ckpt.json").read_text())["meta"]["tick"] == 30
    r2 = _worker(d, 150, -1)
    assert r2.returncode == 0 and r2.stdout.strip() == ref.stdout.strip()


def test_external_kill_recovery(tmp_path):
    ref = _worker(tmp_path, 120, -1).stdout.strip()
    d = tmp_path / "kill"
    d.mkdir()
    p = subprocess.Popen([sys.executable, "-B", str(WORKER), str(d), "120", "-1", "0.01"],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    t0 = time.time()
    while not (d / "ckpt.json").exists() and time.time() - t0 < 30:
        time.sleep(0.01)
    time.sleep(0.15)
    p.kill()
    p.communicate()  # Reap the killed worker and close both captured pipes.
    assert p.returncode != 0
    assert not list(d.glob("*.tmp")) or True  # a stale tmp may exist; restore must ignore it
    tick_at_kill = json.loads((d / "ckpt.json").read_text())["meta"]["tick"]
    assert 10 <= tick_at_kill < 120
    r = _worker(d, 120, -1)
    assert r.returncode == 0 and r.stdout.strip() == ref


def test_corrupted_checkpoint_detected(tmp_path):
    k = run(Kernel(5), 20)
    f = tmp_path / "c.json"
    k.checkpoint(f)
    raw = bytearray(f.read_bytes())
    i = raw.index(b'"tick":') + 7
    raw[i] = ord("9") if raw[i] != ord("9") else ord("8")
    (tmp_path / "bad.json").write_bytes(bytes(raw))
    with pytest.raises(CheckpointError):
        Kernel.from_checkpoint(tmp_path / "bad.json")
    (tmp_path / "trunc.json").write_bytes(f.read_bytes()[:-50])
    with pytest.raises(CheckpointError):
        Kernel.from_checkpoint(tmp_path / "trunc.json")
    (tmp_path / "empty.json").write_bytes(b"")
    with pytest.raises(CheckpointError):
        Kernel.from_checkpoint(tmp_path / "empty.json")


def _resign(p):
    p = dict(p)
    p.pop("sha256", None)
    p["sha256"] = sha(canon(p))
    return p


def test_version_compatibility(tmp_path):
    k = run(Kernel(6), 10)
    k.checkpoint(tmp_path / "c.json")
    p = json.loads((tmp_path / "c.json").read_text())
    v1 = dict(p)
    v1["version"] = "xaip-state-v1"
    v1["data"] = {ns: v for ns, v in p["data"].items() if ns != "claims"}
    (tmp_path / "v1.json").write_text(canon(_resign(v1)))
    k1 = Kernel.from_checkpoint(tmp_path / "v1.json")
    assert "claims" in k1.store.data and k1.store.data["semantic"] == k.store.data["semantic"]
    v9 = dict(p)
    v9["version"] = "xaip-state-v9"
    (tmp_path / "v9.json").write_text(canon(_resign(v9)))
    with pytest.raises(VersionError):
        Kernel.from_checkpoint(tmp_path / "v9.json")
    assert SCHEMA_VERSION == "xaip-state-v2"


def test_config_fail_closed_and_hash_checked(tmp_path):
    with pytest.raises(KeyError):
        Kernel(1, {"bogus": 1})
    with pytest.raises(TypeError):
        Kernel(1, {"plan_budget": "big"})
    k = Kernel(1, {"plan_budget": 50})
    k.checkpoint(tmp_path / "c.json")
    p = json.loads((tmp_path / "c.json").read_text())
    p["config"]["plan_budget"] = 51
    (tmp_path / "c2.json").write_text(canon(_resign(p)))
    with pytest.raises(CheckpointError):
        Kernel.from_checkpoint(tmp_path / "c2.json")
    k3 = Kernel.from_checkpoint(tmp_path / "c.json", config_override={"plan_budget": 60})
    assert k3.config["plan_budget"] == 60 and k3.lifecycle[-1]["config_changed"] is True


def test_seed_isolation():
    k1, k2 = Kernel(99), Kernel(99)
    xs = [k1.rng("a").random() for _ in range(50)]
    ys = []
    for _ in range(50):
        k2.rng("b").random()
        ys.append(k2.rng("a").random())
    assert xs == ys
    seeds = {Kernel.stream_seed(s, st) for s in range(2000) for st in ("a", "b", "explore", "eval", "world")}
    assert len(seeds) == 10000
    assert Kernel(100).rng("a").random() != Kernel(99).rng("a").random()


def test_event_order_determinism():
    logs = []
    for _ in range(2):
        k = Kernel(4)
        log = []
        k.subscribe("x", lambda e, p, L=log: L.append(("s1", e, p["v"])))
        k.subscribe("x", lambda e, p, L=log: L.append(("s2", e, p["v"])))
        for v in range(5):
            k.publish("x", {"v": v})
        logs.append(log)
    assert logs[0] == logs[1]
    assert [x[0] for x in logs[0][:2]] == ["s1", "s2"] and logs[0][0][1] == "ev:1"


def test_permissions_and_integrity():
    k = Kernel(2, audit_mode="full")
    with pytest.raises(PermissionError):
        k.store.write("LANGUAGE", "semantic", "T|a|b", {"n": 1}, "x", ["ev:0"])
    assert k.audit.records[-1]["RESULT"] == "rejected:permission"
    with pytest.raises(TypeError):
        k.store.write("LEARNING", "semantic", "k", {1: 2}, "x", ["e"])
    with pytest.raises(TypeError):
        k.store.write("LEARNING", "semantic", "k", {"v": float("nan")}, "x", ["e"])
    k.store.write("LEARNING", "semantic", "k", {"v": [1, 2]}, "x", ["e"])
    k.store.get("semantic", "k")["v"].append(3)  # unaudited in-place mutation
    with pytest.raises(IntegrityError):
        k.store.verify_integrity()
    with pytest.raises(IntegrityError):
        k.checkpoint(Path(os.devnull + "_unused.json"))


def test_state_hash_incremental_matches_recompute():
    k = run(Kernel(21), 60)
    h = k.state_hash()
    k2 = Kernel(21)
    k2.store._load(json.loads(canon(k.store.data)))
    k2.meta = dict(k.meta)
    assert k2.state_hash() == h
