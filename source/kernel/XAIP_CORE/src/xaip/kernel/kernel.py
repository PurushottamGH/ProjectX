"""X-AIP kernel: identity, logical clock, named RNG streams, event bus, session, config, versioning/migrations,
hash-chained audit log, permissioned state store, atomic checkpoint/restore. Stdlib only.

Design notes
- Every store mutation goes through StateStore.write and emits one audit record
  {BEFORE, EVENT, CHANGE, REASON, EVIDENCE, AFTER, RESULT}; rejected writes are audited, then raise.
- Clock/counters (tick, id counters) are kernel clock state: hashed and checkpointed, not audited per increment
  (every audit record carries the tick).
- Lifecycle events (START/CHECKPOINT/RESTORE/SESSION) go to `lifecycle`, excluded from full_hash, so a restored run
  continues with a mutation chain identical to the uninterrupted run (checkpoint equivalence).
- RNG streams: Random(int(sha256(f"{seed}|{stream}")[:16], 16)); no XOR salts, no hash().
"""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import random
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .permissions import NAMESPACES, WRITERS

SCHEMA_VERSION = "xaip-state-v2"
CHECKPOINT_SCHEMA = "xaip-checkpoint"
MOD = 1 << 256

CONFIG_SCHEMA: Dict[str, tuple] = {
    # key: (type, default)
    "learning_enabled": (bool, True),
    "structural_learning": (bool, False),
    "search_priors": (bool, False),
    "active_inquiry": (bool, False),
    "controlled_synthesis": (bool, False),
    "ranking_enabled": (bool, False),
    "composition_enabled": (bool, False),
    "use_rules": (bool, True),
    "use_inferred_in_planning": (bool, True),
    "use_self_model": (bool, True),
    "controller": (str, "adaptive"),
    "c_fail": (float, 0.5),
    "plan_budget": (int, 1000),
    "nav_policy": (str, "planner"),
    "step_limit": (int, 30),
    "inquiry_mode": (str, "eig"),
    "mech_eps": (float, 0.1),
    "rule_usable_mean": (float, 0.8),
    "rule_usable_n": (int, 6),
    "working_capacity": (int, 16),
    "epistemic_explore": (bool, False),
    "realtime_revision_checks": (bool, False),
    "drift_streak_limit": (int, 0),
    "relational_skills": (bool, False),
    "slip_resilient_model": (bool, False),
}


class CheckpointError(Exception):
    pass


class VersionError(Exception):
    pass


class IntegrityError(Exception):
    pass


def canon(o: Any) -> str:
    return json.dumps(o, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def normalize_auth_key(auth_key):
    """Validate caller-owned keys without persisting key material."""
    if auth_key is None:
        return None
    if isinstance(auth_key, str):
        auth_key = auth_key.encode("utf-8")
    if not isinstance(auth_key, bytes):
        raise TypeError("auth_key must be str, bytes or None")
    if not auth_key:
        raise ValueError("auth_key must be nonempty")
    return auth_key


def _check_json(v: Any, path="value"):
    if v is None or isinstance(v, (bool, int, str)):
        return
    if isinstance(v, float):
        if not math.isfinite(v):
            raise TypeError(f"{path}: non-finite float")
        return
    if isinstance(v, list):
        for i, x in enumerate(v):
            _check_json(x, f"{path}[{i}]")
        return
    if isinstance(v, dict):
        for k, x in v.items():
            if not isinstance(k, str):
                raise TypeError(f"{path}: non-string key {k!r}")
            _check_json(x, f"{path}.{k}")
        return
    raise TypeError(f"{path}: non-JSON type {type(v).__name__}")


def validate_config(cfg: Optional[dict]) -> dict:
    out = {k: d for k, (t, d) in CONFIG_SCHEMA.items()}
    for k, v in (cfg or {}).items():
        if k not in CONFIG_SCHEMA:
            raise KeyError(f"unknown config key {k!r}")
        t = CONFIG_SCHEMA[k][0]
        if t is float and isinstance(v, int) and not isinstance(v, bool):
            v = float(v)
        if not isinstance(v, t) or (t is int and isinstance(v, bool)):
            raise TypeError(f"config {k!r} must be {t.__name__}")
        out[k] = v
    if not math.isfinite(out["c_fail"]) or out["c_fail"] < 0:
        raise ValueError("c_fail must be finite and nonnegative")
    if out["drift_streak_limit"] < 0:
        raise ValueError("drift_streak_limit must be nonnegative")
    return out


def persisted_config(config: dict) -> dict:
    """Omit disabled opt-in revision/exploration flags to retain legacy hashes.

    True is explicitly persisted and hashed; absent legacy keys restore False.
    """
    return {k: v for k, v in config.items()
            if k not in ("epistemic_explore", "realtime_revision_checks", "drift_streak_limit", "relational_skills",
                         "slip_resilient_model", "structural_learning", "search_priors", "active_inquiry", "controlled_synthesis",
                         "ranking_enabled", "composition_enabled") or v}


class AuditLog:
    GENESIS = "0" * 64

    def __init__(self, mode: str = "chain"):
        if mode not in ("chain", "full"):
            raise ValueError(mode)
        self.mode = mode
        self.head = self.GENESIS
        self.n = 0
        self.records: List[dict] = []

    def append(self, rec: dict) -> str:
        rec = dict(rec, i=self.n, prev=self.head)
        self.head = sha(self.head + canon(rec))
        self.n += 1
        if self.mode == "full":
            self.records.append(rec)
        return self.head

    @staticmethod
    def verify_chain(records: List[dict]) -> bool:
        h = AuditLog.GENESIS
        for i, r in enumerate(records):
            if r.get("i") != i or r.get("prev") != h:
                return False
            h = sha(h + canon(r))
        return True


class StateStore:
    def __init__(self, kernel: "Kernel"):
        self.k = kernel
        self.data: Dict[str, Dict[str, Any]] = {ns: {} for ns in NAMESPACES}
        self._rh: Dict[tuple, int] = {}
        self._sum = 0
        self.ver = {ns: 0 for ns in NAMESPACES}  # derived write counters (not hashed)
        self._write_order = {}  # derived last successful audit index per record

    @staticmethod
    def _rec_hash(ns, key, value) -> int:
        return int(hashlib.sha256(f"{ns}\x00{key}\x00{canon(value)}".encode()).hexdigest(), 16)

    def get(self, ns: str, key: str, default=None):
        """Returns the stored object (read-only by contract; in-place mutation is detected by verify_integrity)."""
        return self.data[ns].get(key, default)

    def keys(self, ns: str, prefix: str = ""):
        return sorted(k for k in self.data[ns] if k.startswith(prefix))

    def write(self, owner: str, ns: str, key: str, value: Any, reason: str, evidence: list,
              change: Optional[dict] = None, event: Optional[str] = None) -> str:
        if ns not in self.data:
            raise KeyError(f"unknown namespace {ns!r}")
        if not isinstance(key, str) or not isinstance(reason, str) or not reason:
            raise TypeError("key and non-empty reason must be str")
        if not isinstance(evidence, list) or not all(isinstance(e, str) for e in evidence):
            raise TypeError("evidence must be a list of ids")
        old = self.data[ns].get(key)
        before = sha(canon(old)) if old is not None else None
        if WRITERS[ns] != owner:
            self.k.audit.append({"tick": self.k.meta["tick"], "EVENT": event, "owner": owner, "ns": ns, "key": key,
                                 "BEFORE": before, "CHANGE": change, "REASON": reason, "EVIDENCE": evidence,
                                 "AFTER": before, "RESULT": "rejected:permission"})
            raise PermissionError(f"{owner} may not write {ns}")
        _check_json(value)
        value = json.loads(canon(value))  # private copy
        after = sha(canon(value))
        hk = (ns, key)
        if hk in self._rh:
            self._sum = (self._sum - self._rh[hk]) % MOD
        h = self._rec_hash(ns, key, value)
        self._rh[hk] = h
        self._sum = (self._sum + h) % MOD
        self.data[ns][key] = value
        self.ver[ns] += 1
        head = self.k.audit.append({"tick": self.k.meta["tick"], "EVENT": event, "owner": owner, "ns": ns,
                                    "key": key, "BEFORE": before, "CHANGE": change or {"op": "set"},
                                    "REASON": reason, "EVIDENCE": evidence, "AFTER": after, "RESULT": "ok"})
        self._write_order[hk] = self.k.audit.n
        return head

    def verify_integrity(self):
        """Detect in-place (unaudited) mutation of stored objects. Raises IntegrityError."""
        s = 0
        for ns, d in self.data.items():
            for k, v in d.items():
                h = self._rec_hash(ns, k, v)
                if self._rh.get((ns, k)) != h:
                    raise IntegrityError(f"unaudited mutation of {ns}/{k}")
                s = (s + h) % MOD
        if s != self._sum:
            raise IntegrityError("hash sum mismatch")

    def _load(self, data: dict):
        self.data = {ns: dict(data.get(ns, {})) for ns in NAMESPACES}
        extra = set(data) - set(NAMESPACES)
        if extra:
            raise VersionError(f"unknown namespaces {sorted(extra)}")
        self._rh, self._sum = {}, 0
        self.ver = {ns: 1 for ns in NAMESPACES}
        # Older checkpoints lack write ordering. Their typed timestamps remain
        # the available fallback; new audit queries opt into exact persistence.
        self._write_order = {(ns, key): value.get("timestamp", 0)
                             if isinstance(value, dict) and type(value.get("timestamp")) is int else 0
                             for ns, records in self.data.items() for key, value in records.items()}
        for ns, d in self.data.items():
            for k, v in d.items():
                h = self._rec_hash(ns, k, v)
                self._rh[(ns, k)] = h
                self._sum = (self._sum + h) % MOD


def _migrate_v1(p: dict) -> dict:
    """xaip-state-v1 had no 'claims' namespace and no 'lifecycle'."""
    p = json.loads(canon(p))
    p["data"].setdefault("claims", {})
    p["version"] = "xaip-state-v2"
    return p


MIGRATIONS: Dict[str, Callable[[dict], dict]] = {"xaip-state-v1": _migrate_v1}


class Kernel:
    def __init__(self, seed: int, config: Optional[dict] = None, audit_mode: str = "chain"):
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise TypeError("seed must be int")
        self.seed = seed
        self.config = validate_config(config)
        self.config_sha256 = sha(canon(persisted_config(self.config)))
        self.identity = {"system": "X-AIP", "instance_id": sha(f"{seed}|{self.config_sha256}")[:16],
                         "schema": SCHEMA_VERSION}
        self.audit = AuditLog(audit_mode)
        self.meta = {"tick": 0, "counters": {}, "session": 0}
        self._rngs: Dict[str, random.Random] = {}
        self._subs: Dict[str, List[Callable]] = {}
        self.lifecycle: List[dict] = []
        self.store = StateStore(self)
        self._audit_status_requested = False
        self.lifecycle.append({"type": "START", "tick": 0, "instance": self.identity["instance_id"]})

    # ---------------------------------------------------------------- clock / ids / rng
    @property
    def clock(self) -> int:
        """Current logical clock value without advancing it."""
        return self.meta["tick"]

    def tick(self) -> int:
        self.meta["tick"] += 1
        return self.meta["tick"]

    def new_id(self, prefix: str) -> str:
        c = self.meta["counters"]
        c[prefix] = c.get(prefix, 0) + 1
        return f"{prefix}:{c[prefix]}"

    @staticmethod
    def stream_seed(seed: int, stream: str) -> int:
        return int(sha(f"{seed}|{stream}")[:16], 16)

    def rng(self, stream: str) -> random.Random:
        r = self._rngs.get(stream)
        if r is None:
            r = random.Random(self.stream_seed(self.seed, stream))
            self._rngs[stream] = r
        return r

    # ---------------------------------------------------------------- event bus / session
    def subscribe(self, topic: str, fn: Callable[[str, dict], None]):
        self._subs.setdefault(topic, []).append(fn)

    def publish(self, topic: str, payload: dict) -> str:
        eid = self.new_id("ev")
        for fn in list(self._subs.get(topic, [])):
            fn(eid, payload)
        return eid

    def start_session(self) -> int:
        self.meta["session"] += 1
        self.lifecycle.append({"type": "SESSION", "tick": self.meta["tick"], "session": self.meta["session"]})
        return self.meta["session"]

    # ---------------------------------------------------------------- hashes
    def state_hash(self) -> str:
        return sha(f"{self.store._sum:064x}|{self.meta['tick']}")

    def _rng_states(self) -> dict:
        out = {}
        for k in sorted(self._rngs):
            v, internal, g = self._rngs[k].getstate()
            out[k] = [v, list(internal), g]
        return out

    def _payload(self) -> dict:
        return {"schema": CHECKPOINT_SCHEMA, "version": SCHEMA_VERSION, "identity": self.identity,
                "seed": self.seed, "config": persisted_config(self.config), "config_sha256": self.config_sha256,
                "data": self.store.data, "meta": self.meta, "rng": self._rng_states(),
                "audit": {"head": self.audit.head, "n": self.audit.n}}

    def full_hash(self) -> str:
        return sha(canon(self._payload()))

    # ---------------------------------------------------------------- checkpoint / restore
    def checkpoint(self, path, extra: Optional[dict] = None, auth_key=None) -> str:
        key = normalize_auth_key(auth_key)
        self.store.verify_integrity()
        p = self._payload()
        p["lifecycle"] = self.lifecycle + [{"type": "CHECKPOINT", "tick": self.meta["tick"]}]
        audit_fallback = ("current" not in self.store.data["working"] and any(
            namespace in ("working", "kernel") or isinstance(value, dict) and "type" in value
            for namespace, records in self.store.data.items() for value in records.values()))
        if self._audit_status_requested or self.store.keys("working", "zone_epoch|") or audit_fallback:
            p["lifecycle"] = [entry for entry in p["lifecycle"] if entry.get("type") != "STORE_WRITE_ORDER"]
            p["lifecycle"].append({"type": "STORE_WRITE_ORDER",
                "records": [[ns, key, index] for (ns, key), index in sorted(self.store._write_order.items())]})
        p["extra"] = extra
        body = canon(p)
        p["sha256"] = sha(body)
        if key is not None:
            p["hmac_sha256"] = hmac.new(key, body.encode(), hashlib.sha256).hexdigest()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(canon(p))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        self.lifecycle.append({"type": "CHECKPOINT", "tick": self.meta["tick"], "sha256": p["sha256"]})
        return p["sha256"]

    @staticmethod
    def read_checkpoint(path, auth_key=None) -> dict:
        key = normalize_auth_key(auth_key)
        try:
            p = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError, UnicodeDecodeError) as e:
            raise CheckpointError(f"unreadable checkpoint: {e}") from e
        if not isinstance(p, dict) or p.get("schema") != CHECKPOINT_SCHEMA or "sha256" not in p:
            raise CheckpointError("not an x-aip checkpoint")
        s = p.pop("sha256")
        signed = "hmac_sha256" in p
        signature = p.pop("hmac_sha256", None)
        if key is not None or signed:
            try:
                expected = hmac.new(key, canon(p).encode(), hashlib.sha256).hexdigest() if key else None
            except (TypeError, ValueError) as exc:
                raise CheckpointError("checkpoint HMAC mismatch (tampered or wrong key)") from exc
            if (expected is None or not isinstance(signature, str) or not signature.isascii()
                    or not hmac.compare_digest(signature, expected)):
                raise CheckpointError("checkpoint HMAC mismatch (tampered or wrong key)")
        if sha(canon(p)) != s:
            raise CheckpointError("checkpoint hash mismatch (corrupted)")
        v = p.get("version")
        seen = set()
        while v != SCHEMA_VERSION:
            if v not in MIGRATIONS or v in seen:
                raise VersionError(f"unsupported checkpoint version {v!r}")
            seen.add(v)
            p = MIGRATIONS[v](p)
            v = p.get("version")
        p["sha256"] = s
        return p

    @classmethod
    def from_checkpoint(cls, path, audit_mode: str = "chain", config_override: Optional[dict] = None,
                        auth_key=None) -> "Kernel":
        p = cls.read_checkpoint(path, auth_key=auth_key)
        cfg = p["config"] if config_override is None else validate_config(config_override)
        k = cls(p["seed"], cfg, audit_mode)
        if config_override is None and sha(canon(p["config"])) != p["config_sha256"]:
            raise CheckpointError("config hash mismatch")
        # Validate the stored original config hash before introducing new defaults.
        # Legacy v2 checkpoints restore c_fail=0.5; future checkpoints include it.
        k.identity = p["identity"]
        k.store._load(p["data"])
        k.meta = json.loads(canon(p["meta"]))
        k._rngs = {}
        for name, (v, internal, g) in p["rng"].items():
            r = random.Random()
            r.setstate((v, tuple(internal), g))
            k._rngs[name] = r
        k.audit.head, k.audit.n = p["audit"]["head"], p["audit"]["n"]
        k.lifecycle = list(p.get("lifecycle") or []) + [
            {"type": "RESTORE", "tick": k.meta["tick"], "from_sha256": p["sha256"],
             "config_changed": config_override is not None}]
        context = next((entry for entry in reversed(k.lifecycle)
                        if entry.get("type") == "STORE_WRITE_ORDER"), None)
        if context is not None:
            records = context.get("records")
            if (not isinstance(records, list) or any(
                    not isinstance(row, list) or len(row) != 3
                    or not isinstance(row[0], str) or row[0] not in k.store.data
                    or not isinstance(row[1], str) or row[1] not in k.store.data[row[0]]
                    or type(row[2]) is not int or row[2] < 0 for row in records)):
                raise CheckpointError("invalid store write ordering")
            ordering = {(ns, key): index for ns, key, index in records}
            if len(ordering) != len(records) or ordering.keys() != k.store._write_order.keys():
                raise CheckpointError("invalid store write ordering")
            k.store._write_order = ordering
            k._audit_status_requested = True
        k.restored_extra = p.get("extra")
        return k
