"""SELF_MODEL: evidence-derived capability estimates. Owns self_history (H:<n>) and self_model (C|...).
No hard-coded claims: every estimate is Beta(1,1)-smoothed counts over own recorded outcomes, and every claim lists
the self_history ids that support it."""
from __future__ import annotations

from typing import List

from xaip.kernel.kernel import canon, sha

OWNER = "SELF_MODEL"
EVID_CAP = 64
PROJECTX_SCOPE_CAP = 128
PROJECTX_VERIFIED_SOURCES = frozenset(("verified_task", "verified_failure", "owner_correction"))


def _projectx_scope(features: dict) -> dict:
    """Normalize evidence dimensions, without observing or authorizing anything."""
    family = features.get("task_family", "unknown")
    if not isinstance(family, str) or not family.strip() or len(family) > 64:
        family = "unknown"
    combination = features.get("combination", "unknown")
    if combination not in ("familiar", "novel", "unknown"):
        combination = "unknown"
    freshness = features.get("source_freshness", "unknown")
    if freshness not in ("fresh", "stale", "missing", "unknown"):
        freshness = "unknown"
    return {"domain": "projectx", "task_family": family.strip().lower(),
            "combination": combination, "source_freshness": freshness,
            "corrected_failure": features.get("corrected_failure") is True}


def _scope_bin(scope: dict) -> str:
    return "projectx|scope|" + sha(canon(scope))


def nav_bin(f: dict) -> str:
    if not f.get("goal_known"):
        return "nav|unk"
    if not f.get("plan_found"):
        return "nav|known_noplan"
    L = f["plan_len"]
    lb = "L1" if L <= 3 else ("L2" if L <= 6 else "L3")
    return f"nav|plan|{lb}|inf{int(f.get('n_inferred', 0) > 0)}"


class SelfModel:
    def __init__(self, kernel, memory):
        self.k, self.mem = kernel, memory
        self._outcome_cache = {}

    def _cache_outcome(self, token, hid):
        """Derived, bounded lookup; authoritative evidence remains in the store."""
        if len(self._outcome_cache) >= PROJECTX_SCOPE_CAP and token not in self._outcome_cache:
            self._outcome_cache.pop(next(iter(self._outcome_cache)))
        self._outcome_cache[token] = hid

    def _est(self, key: str) -> dict:
        rec = self.k.store.get("self_model", f"C|{key}")
        if rec is None:
            return {"p": 0.5, "n": 0, "succ": 0, "evidence": [], "key": key}
        c = rec["content"]
        return {"p": (c["succ"] + 1) / (c["n"] + 2), "n": c["n"], "succ": c["succ"],
                "evidence": list(rec["provenance"][-8:]), "key": key}

    def predict_success(self, features: dict, domain: str = "nav") -> dict:
        scope = _projectx_scope(features) if domain == "projectx" else None
        b = _scope_bin(scope) if scope is not None else (nav_bin(features) if domain == "nav" else f"{domain}|all")
        e = self._est(b)
        if domain == "nav":
            pf_key = f"nav|pf|{int(bool(features.get('plan_found')))}"
            pf_rec = self.k.store.get("self_model", f"C|{pf_key}")
            if pf_rec is not None:
                c = pf_rec["content"]
                p_macro = (c["succ"] + 1) / (c["n"] + 2)
                tau = 16.0
                e["p"] = (e["succ"] + tau * p_macro) / (e["n"] + tau)
                e["evidence"] = list(dict.fromkeys(e["evidence"] + pf_rec["provenance"][-8:]))
        e["bin"] = b
        if scope is not None:
            # The posterior belongs to this scope alone. A domain control is never
            # substituted for missing observations, including on older brains.
            n, successes = e["n"], e["succ"]
            posterior = (successes + 1) / (n + 2)
            variance = ((successes + 1) * (n - successes + 1)) / ((n + 2) ** 2 * (n + 3))
            # Fixed epistemic reliability, independent of evaluation outcomes.
            # Mix the exact-scope Beta posterior with its uniform prior when a
            # composition or observation is less dependable. No other scope's
            # evidence enters either the mean or the mixture variance.
            combination = {"familiar": 1.0, "novel": .75, "unknown": .5}[scope["combination"]]
            freshness = {"fresh": 1.0, "stale": .5, "missing": .25, "unknown": .5}[scope["source_freshness"]]
            count_reliability = (n / (n + 4) if scope['combination'] != 'familiar'
                                 or scope['source_freshness'] != 'fresh' else 1.0)
            reliability = combination * freshness * count_reliability
            e["p"] = .5 + reliability * (posterior - .5)
            e.update(scope=scope, observations=n, supported=bool(n),
                     scope_status="observed" if n else "unseen",
                     posterior_p=posterior, posterior_uncertainty=variance ** .5,
                     shrinkage=reliability, count_reliability=count_reliability,
                     uncertainty=(reliability * variance + (1 - reliability) / 12
                                  + reliability * (1 - reliability) * (posterior - .5) ** 2) ** .5)
        return e

    def control_estimate(self, domain: str = "nav") -> dict:
        """Base-rate control: global success rate, no features."""
        return self._est(f"{domain}|all")

    def record_outcome(self, features: dict, predicted: float, control: float, success: bool, attempted: bool,
                       evidence: List[str], domain: str = "nav", extra: dict = None, source: str = "own_episode") -> str:
        if not evidence:
            raise ValueError("outcome records need evidence ids")
        if domain == "projectx":
            return self._record_projectx(features, predicted, control, success, attempted, evidence, extra, source)
        hid = self.mem.store(OWNER, "self_history", "outcome",
                             {"domain": domain, "features": features, "predicted": predicted, "control": control,
                              "attempted": attempted, "success": bool(success), **(extra or {})},
                             source=source, provenance=evidence, reason="self_outcome")
        if attempted:
            b = nav_bin(features) if domain == "nav" else f"{domain}|all"
            keys = {b, f"{domain}|all"}
            if domain == "nav":
                keys.add(f"nav|pf|{int(bool(features.get('plan_found')))}")
            for key in keys:
                self._bump(key, success, hid)
        return hid

    def _record_projectx(self, features, predicted, control, success, attempted, evidence, extra, source):
        """Credit verified facade outcomes once; corrections remain distinct evidence."""
        extra = dict(extra or {})
        for name in ("task_id", "tx_id"):
            if extra.get(name) is None:
                extra.pop(name, None)
            if name in extra and (not isinstance(extra[name], str) or len(extra[name]) > 128):
                raise ValueError("invalid bounded outcome identity")
        if not isinstance(evidence, list) or not all(isinstance(item, str) and 0 < len(item) <= 1024 for item in evidence):
            raise ValueError("invalid bounded outcome evidence")
        if not isinstance(source, str) or not source or len(source) > 64:
            raise ValueError("invalid bounded outcome source")
        scope = _projectx_scope(features)
        if source == "owner_correction":
            scope["corrected_failure"] = True
            success = False
        credited = bool(attempted) and source in PROJECTX_VERIFIED_SOURCES
        # A task is the primary identity even when recovery attaches its transaction
        # later. Without a task, use the transaction or the exact cited evidence.
        identity = ("task", extra["task_id"]) if extra.get("task_id") else (
            ("transaction", extra["tx_id"]) if extra.get("tx_id") else ("evidence", sorted(set(evidence))))
        event_class = "correction" if source == "owner_correction" else ("verified" if credited else source)
        token = sha(canon([identity, event_class, bool(success), bool(attempted)]))
        cached = self._outcome_cache.get(token)
        record = self.k.store.get("self_history", cached) if cached is not None else None
        if record is not None and record.get("content", {}).get("outcome_identity") == token:
            return cached
        # Keep numeric H ids compatible with Memory.replay. The durable identity
        # lives in the record rather than a separate, unbounded deduplication store.
        # Reconcile older records by provenance; no legacy history is rewritten.
        for key in self.k.store.keys("self_history", "H:"):
            record = self.k.store.get("self_history", key)
            content = record["content"]
            if content.get("domain") != "projectx":
                continue
            if content.get("outcome_identity") == token:
                self._cache_outcome(token, key)
                return key
            if "outcome_identity" in content:
                continue
            old_source = record.get("source")
            old_credited = bool(content.get("attempted")) and old_source in PROJECTX_VERIFIED_SOURCES
            old_class = "correction" if old_source == "owner_correction" else ("verified" if old_credited else old_source)
            old_identity = ("task", content["task_id"]) if content.get("task_id") else (
                ("transaction", content["tx_id"]) if content.get("tx_id") else ("evidence", sorted(set(record["provenance"]))))
            if (old_identity == identity and old_class == event_class
                    and bool(content.get("success")) == bool(success) and bool(content.get("attempted")) == bool(attempted)):
                return key
        bounded_features = {name: value for name, value in scope.items() if name != "domain"}
        for name in ("action_count", "condition_count", "plan_found"):
            value = features.get(name)
            if type(value) in (bool, int) and (type(value) is bool or 0 <= value <= 1000000):
                bounded_features[name] = value
        bounded_extra = {name: extra[name] for name in ("task_id", "tx_id") if name in extra}
        if type(extra.get("verified_success")) is bool:
            # A successful recovery does not turn the corrected original task
            # into a success. Preserve both facts without double credit.
            bounded_extra["verified_success"] = extra["verified_success"]
        if isinstance(extra.get("reason"), str):
            bounded_extra["reason"] = extra["reason"][:4096]
        hid = self.mem.store(OWNER, "self_history", "outcome",
                       {"domain": "projectx", "features": bounded_features, "scope": scope,
                        "predicted": predicted, "control": control, "attempted": bool(attempted),
                        "success": bool(success), "credit_eligible": credited,
                        "outcome_identity": token, **bounded_extra},
                       source=source, provenance=list(dict.fromkeys(evidence))[-EVID_CAP:],
                       reason="self_outcome")
        self._cache_outcome(token, hid)
        if credited:
            b = _scope_bin(scope)
            # Memory is append-only: cap scope allocation, retaining existing
            # observations and reporting an unseen posterior when saturated.
            if (self.k.store.get("self_model", "C|" + b) is not None or
                    len(self.k.store.keys("self_model", "C|projectx|scope|")) < PROJECTX_SCOPE_CAP):
                self._bump(b, success, hid, scope=scope)
            self._bump("projectx|all", success, hid)
        return hid

    def _bump(self, key, success, hid, scope=None):
        rec = self.k.store.get("self_model", f"C|{key}")
        if rec is None:
            content = {"claim": f"success rate of {key}", "succ": int(success), "n": 1}
            if scope is not None:
                content["scope"] = scope
            self.mem.store(OWNER, "self_model", "capability", content, source="self_history", provenance=[hid],
                           reason="self_claim_new", key=f"C|{key}", confidence=1 / 3 if not success else 2 / 3)
        else:
            c = dict(rec["content"])
            c["succ"] += int(success)
            c["n"] += 1
            self.mem.update(OWNER, "self_model", f"C|{key}", c, reason="self_claim_update", evidence=[hid],
                            confidence=(c["succ"] + 1) / (c["n"] + 2))

    def assert_claim(self, name: str, value: float, evidence_ids: List[str]) -> str:
        """Validate a probability against cited outcomes or their current capability estimate."""
        if not evidence_ids:
            raise ValueError("unsupported self-claim: no evidence")
        recs = []
        missing = []
        for e in evidence_ids:
            rec = self.k.store.get("self_history", e)
            if rec is None:
                missing.append(e)
            else:
                if (rec["content"].get("domain") == "projectx" and
                        (rec.get("source") not in PROJECTX_VERIFIED_SOURCES or
                         rec["content"].get("attempted") is not True)):
                    raise ValueError("unsupported self-claim: unverified outcome")
                recs.append(rec["content"])
        if missing:
            raise ValueError(f"unsupported self-claim: unknown evidence {missing}")
        try:
            value = float(value)
        except (TypeError, ValueError, OverflowError):
            raise ValueError("invalid claim value") from None
        if not 0.0 <= value <= 1.0:
            raise ValueError("invalid claim value")
        n_cited = len(recs)
        s_cited = sum(bool(rec.get("success", False)) for rec in recs)
        p_cited = (s_cited + 1) / (n_cited + 2)
        slack = (p_cited * (1 - p_cited) / (n_cited + 2)) ** 0.5 + 1e-6
        features, domain = recs[0].get("features", {}), recs[0].get("domain", "nav")
        scope = _projectx_scope(features) if domain == "projectx" else None
        if any(rec.get("domain") == "projectx" for rec in recs):
            if scope is None or any(rec.get("domain") != "projectx" or
                                    _projectx_scope(rec.get("features", {})) != scope for rec in recs):
                raise ValueError("unsupported self-claim: mixed evidence scopes")
        p_cap = self.predict_success(features, domain)["p"]
        matches = abs(value - p_cited) <= slack or abs(value - p_cap) <= 1e-6
        if domain == "nav":
            matches = matches or abs(value - self._est(nav_bin(features))["p"]) <= 1e-6
        if not matches:
            raise ValueError("claim value contradicts cited evidence")
        key = f"C|claim|{name}"
        content = {"claim": name, "value": value}
        if scope is not None:
            content["scope"] = scope
        if self.k.store.get("self_model", key) is None:
            return self.mem.store(OWNER, "self_model", "claim", content,
                                  source="self_assessment", provenance=list(evidence_ids), reason="self_claim_assert",
                                  key=key, confidence=value)
        return self.mem.update(OWNER, "self_model", key, content, reason="self_claim_revise",
                               evidence=list(evidence_ids), confidence=value)
