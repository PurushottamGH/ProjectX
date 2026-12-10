"""MEMORY: typed records over the kernel store. Operations: store, retrieve, update, invalidate, supersede,
revise, replay. Nothing is ever deleted. Every write cites non-empty evidence (attributability)."""
from __future__ import annotations

from typing import Iterator, List, Optional

from xaip.kernel.kernel import Kernel

PREFIX = {"episodic": "E", "self_history": "H", "claims": "Q", "procedural": "S", "semantic": "B",
          "self_model": "C"}
PROV_CAP = 64


class Memory:
    def __init__(self, k: Kernel):
        self.k = k
        self.reads: List[str] = []   # ids read during the current step (trace field "memory reads")

    # -------------------------------------------------------------- writes
    def store(self, owner: str, ns: str, rtype: str, content: dict, *, source: str, provenance: List[str],
              reason: str, key: Optional[str] = None, context: Optional[dict] = None, confidence: float = 1.0,
              reliability: float = 1.0, event: Optional[str] = None, relations: Optional[dict] = None) -> str:
        if not provenance:
            raise ValueError("memory writes require evidence (provenance)")
        key = key or self.k.new_id(PREFIX[ns])
        if self.k.store.get(ns, key) is not None:
            raise KeyError(f"record exists: {ns}/{key} (use update/supersede)")
        rec = {"id": key, "type": rtype, "content": content, "context": context, "source": source,
               "timestamp": self.k.meta["tick"], "confidence": confidence, "reliability": reliability,
               "version": 1, "provenance": provenance[-PROV_CAP:], "n_evidence": len(provenance),
               "relations": relations or {}}
        self.k.store.write(owner, ns, key, rec, reason, provenance[-8:], {"op": "store", "type": rtype}, event)
        return key

    def update(self, owner: str, ns: str, key: str, content: dict, *, reason: str, evidence: List[str],
               confidence: Optional[float] = None, reliability: Optional[float] = None,
               relations: Optional[dict] = None, event: Optional[str] = None, change: Optional[dict] = None) -> str:
        if not evidence:
            raise ValueError("updates require evidence")
        old = self.k.store.get(ns, key)
        if old is None:
            raise KeyError(f"no record {ns}/{key}")
        new = dict(old)
        new["content"] = content
        new["version"] = old["version"] + 1
        new["timestamp"] = self.k.meta["tick"]
        new["provenance"] = (list(old["provenance"]) + list(evidence))[-PROV_CAP:]
        new["n_evidence"] = old["n_evidence"] + len(evidence)
        if confidence is not None:
            new["confidence"] = confidence
        if reliability is not None:
            new["reliability"] = reliability
        if relations is not None:
            new["relations"] = relations
        return self.k.store.write(owner, ns, key, new, reason, evidence[-8:],
                                  change or {"op": "update", "version": new["version"]}, event)

    def invalidate(self, owner, ns, key, *, reason, evidence, event=None):
        old = self.k.store.get(ns, key)
        rel = dict(old["relations"])
        rel["invalidated"] = {"reason": reason, "tick": self.k.meta["tick"]}
        return self.update(owner, ns, key, old["content"], reason=f"invalidate:{reason}", evidence=evidence,
                           confidence=0.0, relations=rel, event=event, change={"op": "invalidate"})

    def supersede(self, owner, ns, old_key, new_content, *, source, provenance, reason, new_key=None, event=None,
                  rtype=None) -> str:
        old = self.k.store.get(ns, old_key)
        nk = self.store(owner, ns, rtype or old["type"], new_content, source=source, provenance=provenance,
                        reason=f"supersede:{reason}", key=new_key, relations={"supersedes": old_key}, event=event)
        rel = dict(old["relations"])
        rel["superseded_by"] = nk
        self.update(owner, ns, old_key, old["content"], reason=f"superseded:{reason}", evidence=provenance,
                    relations=rel, event=event, change={"op": "superseded", "by": nk})
        return nk

    def revise(self, owner, ns, key, content, *, reason, evidence, **kw):
        if not reason.startswith("revise:"):
            raise ValueError("revise reason must start with 'revise:'")
        return self.update(owner, ns, key, content, reason=reason, evidence=evidence, **kw)

    # -------------------------------------------------------------- reads
    def retrieve(self, ns: str, key: str, log: bool = True):
        r = self.k.store.get(ns, key)
        if r is not None and log:
            self.reads.append(key)
        return r

    def retrieve_prefix(self, ns: str, prefix: str, log: bool = True):
        out = [self.k.store.get(ns, k) for k in self.k.store.keys(ns, prefix)]
        if log:
            self.reads.extend(r["id"] for r in out)
        return out

    def replay(self, ns: str = "episodic") -> Iterator[dict]:
        pre = PREFIX[ns] + ":"
        ks = [k for k in self.k.store.data[ns] if k.startswith(pre)]
        for k in sorted(ks, key=lambda x: int(x.split(":")[1])):
            yield self.k.store.get(ns, k)

    @staticmethod
    def valid(rec) -> bool:
        return rec is not None and "invalidated" not in rec["relations"] and "superseded_by" not in rec["relations"]
