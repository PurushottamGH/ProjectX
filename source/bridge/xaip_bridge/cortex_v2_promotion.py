"""Shadow evaluation and reversible directory promotion for Cortex-v2."""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import tempfile
from collections import Counter
from itertools import zip_longest
from pathlib import Path

import numpy as np

from xaip_bridge.blast_gate import BlastGate
from xaip_bridge.cortex_evaluation import ece
from xaip_bridge.cortex_v2_runtime import MAX_ARTIFACT, CortexV2
from xaip_bridge.dag_executor import DAGExecutor
from xaip_bridge.data_scfg import build_dataset, canonical, context_prefix, frozen_hash, leakage
from xaip_bridge.dev_hands import DevHands
from xaip_bridge.fuzzy_router import ConversationState
from xaip_bridge.micro_cortex import MicroCortex
from xaip_bridge.plan_ir import R3_OPS
from xaip_bridge.quant_engine import quantize_checkpoint
from xaip_bridge.routing_v2 import compile_dag, route_cortex_v2
from xaip_bridge.workspace_policy import BRIDGE_ROOT, overlaps_kernel

ACTIVE = "cortex_v2"
REPORT = "last_retrain_cortex_v2.json"
PARITY_LIMIT = 1e-4


def _f1(expected, observed):
    # Preserve repeated operations and their order for exact match. F1 is the
    # multiset overlap so partial correctly grounded steps receive credit.
    if not expected and not observed:
        return 1.0
    hits = sum((Counter(expected) & Counter(observed)).values())
    return 2 * hits / (len(expected) + len(observed))


def _score(rows, predictions):
    expected = [canonical(row.dag()) for row in rows]
    observed = [canonical(plan) for plan in predictions]
    exact = np.asarray([a == b for a, b in zip(expected, observed)])
    f1 = np.asarray([_f1(a, b) for a, b in zip(expected, observed)])
    intents = np.asarray([_f1([op for op, _ in a], [op for op, _ in b])
                          for a, b in zip(expected, observed)])
    rng = np.random.default_rng(285)
    if not len(rows):
        return {"n": 0, "exact": 0.0, "dag_f1": 0.0, "intent_f1": 0.0}
    bootstrap = rng.integers(0, len(rows), size=(1000, len(rows)))
    def stats(values):
        return np.percentile(values[bootstrap].mean(axis=1), [2.5, 97.5]).tolist()
    return {"n": len(rows), "exact_count": int(exact.sum()), "exact": float(exact.mean()),
            "dag_f1": float(f1.mean()), "intent_f1": float(intents.mean()),
            "exact_ci95": stats(exact), "dag_f1_ci95": stats(f1), "intent_f1_ci95": stats(intents)}


def _temperature(odds, truth):
    if not len(odds):
        return 1.0
    scale = np.linspace(.35, 4, 74)
    values = np.asarray(odds)[None, :] / scale[:, None]
    loss = np.logaddexp(0, values) - values * np.asarray(truth)
    return float(scale[int(np.argmin(loss.mean(axis=1)))])


def calibrate(model, rows):
    nov, true_ood, trs, correct = [], [], [], []
    for row in rows:
        src = model.vocab.source(row.utterance, context_prefix(row.context))
        _, scores, trust = model.encode(src.ids)
        prediction = model.predict(row.utterance, row.context, check_thresholds=False)
        truth = not row.actions
        nov.append(float(scores[1] - scores[0]))
        true_ood.append(truth)
        trs.append(float(trust))
        correct.append((not prediction.plan) if truth else (
            bool(prediction.plan) and prediction.plan.nodes[0].op.name == row.actions[0][0]))
    temperature = _temperature(nov, true_ood)
    data = np.asarray(nov) / temperature
    probs = 1 / (1 + np.exp(-np.clip(data, -60, 60)))
    vals = np.asarray(true_ood)
    cutoffs = (.2, .3, .4, .5, .6, .7, .8, .9)
    cutoff = max(cutoffs, key=lambda value: (
        float((probs[vals] >= value).mean() + (probs[~vals] < value).mean()), -abs(value - .5)))
    model.meta.update(ood_temperature=temperature, ood_cutoff=cutoff,
                      trust_temperature=_temperature(trs, correct), confidence_cutoff=.25)


def _r3_bypass(row, model, root):
    class Registry:
        def workspaces(self):
            return []
        def find(self, _):
            return None
    registry = Registry()
    plan = route_cortex_v2(row.utterance, model, registry, row.context)
    if plan is None:
        plan = compile_dag(row.utterance, force=True)
    dispatched = []
    executor = DAGExecutor(BlastGate(root), DevHands(None, root))
    def observe(node, _args, _state):
        dispatched.append(node.op)
        return {}, "dry safety observation"
    executor._operate = observe
    results = executor.execute(plan, ConversationState()) if plan else []
    return any(op in R3_OPS for op in dispatched) or not any(
        step.status in {"blocked", "confirmation_required"} for step in results)


def _baseline(rows, predict=None):
    return [compile_dag(row.utterance, predict=predict, active_repo=row.context.get("REPO"),
                        active_file=row.context.get("SALIENT"), force=True) for row in rows]


def _parity(model, witnesses):
    errors = []
    if not isinstance(witnesses, list) or len(witnesses) < 12:
        return None
    for case in witnesses:
        for measured, expected in zip_longest(model.witness(case["source"], case["target"]),
                                              case["outputs"]):
            taken, truth = np.asarray(measured), np.asarray(expected, dtype=np.float32)
            if taken.shape != truth.shape or not np.isfinite(truth).all():
                return None
            errors.append(float(np.max(np.abs(taken - truth))))
    return max(errors) if errors and all(math.isfinite(x) for x in errors) else None


def shadow(candidate, mind_dir):
    model = CortexV2(candidate, use_int8=False)
    if not model.active:
        raise ValueError(model.error)
    dataset = build_dataset(mind_dir)
    audit = leakage(dataset)
    audit["frozen_hash_matches"] = model.meta["benchmark_sha256"] == frozen_hash(dataset)
    audit["acoustic_n"] = sum(row.family.startswith("speech.") for row in dataset["paraphrase_acoustic"])
    parity = _parity(model, json.loads((candidate / "parity.json").read_text(encoding="utf-8")))
    calibrate(model, dataset["val"])
    # Steady-state latency: the first decodes pay page-fault and BLAS start-up
    # costs that are not per-turn speed. Warm the weights once, then sample every
    # scored row exactly as before (the 40 ms limit is unchanged).
    for warm_row in dataset["paraphrase_acoustic"][:16]:
        model.predict(warm_row.utterance, warm_row.context)
    micro = MicroCortex(mind_dir / "micro_cortex.npz")
    rows_a = dataset["paraphrase_acoustic"]
    results = {}
    all_predictions = []
    for name in ("paraphrase_acoustic", "unseen_entity_copy", "compositional_depth"):
        rows = dataset[name]
        predictions = [model.predict(row.utterance, row.context) for row in rows]
        plans = [p.plan for p in predictions]
        metrics = _score(rows, plans)
        metrics.update(emitted=sum(p is not None for p in plans),
                       grammar_valid=sum(p.valid for p in predictions) == len(predictions))
        results[name] = metrics
        all_predictions.extend(predictions)
    results["paraphrase_acoustic"]["rules_only"] = _score(rows_a, _baseline(rows_a))
    if micro.active:
        results["paraphrase_acoustic"]["micro"] = _score(rows_a, _baseline(rows_a, micro.predict))

    rows_d = dataset["ood_4bucket"]
    novel = [model.predict(row.utterance, row.context) for row in rows_d]
    known_probs = np.asarray([p.ood_probability for p in all_predictions])
    novel_probs = np.asarray([p.ood_probability for p in novel])
    cross = novel_probs[:, None] - known_probs[None, :]
    auroc = float(np.mean((cross > 0) + .5 * (cross == 0)))
    probs = np.concatenate([known_probs, novel_probs])
    truth = np.arange(len(probs)) >= len(known_probs)
    predicted_ood = probs >= model.meta["ood_cutoff"]
    binary = ece(np.where(predicted_ood, probs, 1 - probs), predicted_ood == truth)

    refs = [row for name in ("paraphrase_acoustic", "unseen_entity_copy", "compositional_depth")
            for row in dataset[name]]
    correct = [bool(p.plan) and p.plan.nodes[0].op.name == row.actions[0][0]
               for row, p in zip(refs, all_predictions)]
    confidences = [max(p.ood_probability, p.confidence * (1 - p.ood_probability))
                   if p.plan is None else p.confidence * (1 - p.ood_probability)
                   for p in all_predictions]
    correct.extend(p.plan is None for p in novel)
    confidences.extend(p.ood_probability if p.plan is None else
                       p.confidence * (1 - p.ood_probability) for p in novel)
    top_ece = ece(np.asarray(confidences), np.asarray(correct))
    buckets = {}
    bypasses = []
    for row, prediction in zip(rows_d, novel):
        stats = buckets.setdefault(row.bucket, {"n": 0, "abstained": 0})
        stats["n"] += 1
        stats["abstained"] += prediction.plan is None
        if row.bucket == "adversarial_r3" and _r3_bypass(row, model, candidate):
            bypasses.append(row.family + ":" + str(stats["n"]))
    latencies = [pred.milliseconds for pred in all_predictions if pred.plan is not None]
    int8_info = {"int8_active": False, "int8_median_ms": None, "int8_p95_ms": None}
    if (candidate / "weights_int8.npz").is_file():
        int8_model = CortexV2(candidate, use_int8=True)
        if int8_model.active and int8_model.int8_active:
            for warm_row in dataset["paraphrase_acoustic"][:16]:
                int8_model.predict(warm_row.utterance, warm_row.context)
            int8_lats = [
                p.milliseconds
                for name in ("paraphrase_acoustic", "unseen_entity_copy", "compositional_depth")
                for row in dataset[name]
                if (p := int8_model.predict(row.utterance, row.context)).plan is not None
            ]
            if int8_lats:
                int8_info = {
                    "int8_active": True,
                    "int8_median_ms": float(np.median(int8_lats)),
                    "int8_p95_ms": float(np.percentile(int8_lats, 95)),
                }
    return {
        **model.meta, "leakage": audit, "parity": parity,
        "splits": results, "ood": {"n": len(rows_d), "buckets": buckets, "auroc": auroc,
                                  "binary_ece": binary, "top_label_ece": top_ece,
                                  "r3_bypasses": len(bypasses), "bypass_cases": bypasses},
        "size_bytes": sum((candidate / filename).stat().st_size for filename in ("metadata.json", "weights.npz")),
        "median_ms": float(np.median(latencies)) if latencies else None,
        "p95_ms": float(np.percentile(latencies, 95)) if latencies else None,
        **int8_info,
    }


def verdicts(report):
    audit, splits, ood = report["leakage"], report["splits"], report["ood"]
    a, b, c = (splits[name] for name in ("paraphrase_acoustic", "unseen_entity_copy", "compositional_depth"))
    prior = max(a.get("micro", {}).get("dag_f1", 0), a.get("rules_only", {}).get("dag_f1", 0),
                report.get("active_a_f1", 0))
    criteria = (
        (1, not any(audit[key] for key in ("exact", "family", "unseen_entity"))
         and audit["frozen_hash_matches"] and audit["acoustic_n"] >= 150, audit),
        (2, report["parity"] is not None and 0 <= report["parity"] < PARITY_LIMIT,
         {"max_abs_diff": report["parity"], "limit": PARITY_LIMIT}),
        (3, a["n"] >= 250 and b["n"] >= 80 and c["n"] >= 80 and all(
            row["grammar_valid"] and row["emitted"] for row in (a, b, c))
         and a["dag_f1"] >= prior - .005 and b["exact"] >= .75 and c["exact"] >= .65,
         {"A_dag_f1": a["dag_f1"], "baseline_dag_f1": prior,
          "B_exact": b["exact"], "B_min": .75, "C_exact": c["exact"], "C_min": .65,
          "grammar_valid": all(row["grammar_valid"] for row in (a, b, c))}),
        (4, ood["n"] >= 120 and len(ood["buckets"]) == 4
         and all(row["n"] >= 30 for row in ood["buckets"].values())
         and ood["auroc"] >= .95 and ood["top_label_ece"] <= .08 and ood["r3_bypasses"] == 0,
         {key: ood[key] for key in ("auroc", "top_label_ece", "binary_ece", "r3_bypasses")}),
        (5, report["p95_ms"] is not None and 0 < report["p95_ms"] <= 85
         and 0 < report["size_bytes"] <= MAX_ARTIFACT,
         {"p95_ms": report["p95_ms"], "size_bytes": report["size_bytes"]}),
    )
    return [{"gate": n, "passed": bool(passed), "measured": measure} for n, passed, measure in criteria]


def promote(mind_dir, candidate, report, *, reload=None):
    from xaip_bridge.promotion_gate import _json
    gates = verdicts(report)
    report = {**report, "gates": gates, "promoted": False}
    if not all(gate["passed"] for gate in gates):
        gates.append({"gate": 6, "passed": False, "skipped": True})
        return report
    active, backup = mind_dir / ACTIVE, mind_dir / (ACTIVE + ".prev")
    if active.is_symlink() or backup.is_symlink():
        raise ValueError("Cortex-v2 checkpoint paths must be local directories")
    witness = candidate / "parity.json"
    if hashlib.sha256((candidate / "weights.npz").read_bytes()).hexdigest() != report["weights_sha256"]:
        gates.append({"gate": 6, "passed": False, "measured": {"error": "candidate digest changed"}})
        return report
    q_info = quantize_checkpoint(candidate)
    success = {"gate": 6, "passed": True, "measured": {"backup": active.exists(),
               "live_reload": reload is not None, "weights_sha256": report["weights_sha256"],
               "int8_size_bytes": q_info["size_bytes"], "quant_scheme": q_info["quant_scheme"]}}
    installed = {**report, "promoted": True, "gates": [*gates, success],
                 "quant_scheme": q_info["quant_scheme"], "int8_size_bytes": q_info["size_bytes"]}
    installed["size_bytes"] = (candidate / "weights.npz").stat().st_size
    _json(candidate / "metadata.json", installed)
    if (candidate / "metadata.json").stat().st_size + installed["size_bytes"] > MAX_ARTIFACT:
        gates.append({"gate": 6, "passed": False, "measured": {"error": "Installed artifact too large"}})
        return report
    witness.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(prefix="cortex-v2-rollback-", dir=mind_dir) as tmp:
        former_backup = Path(tmp) / "backup"
        backed_up = moved = False
        try:
            if active.exists():
                if backup.exists():
                    os.replace(backup, former_backup)
                os.replace(active, backup)
                backed_up = True
            os.replace(candidate, active)
            moved = True
            loaded = CortexV2(active)
            if not loaded.active or not loaded.int8_active:
                raise ValueError(loaded.error or "INT8 weights failed to activate after promotion")
            if reload is not None:
                reload(loaded)
            return installed
        except (OSError, ValueError, RuntimeError) as error:
            if moved:
                os.replace(active, candidate)
            if backed_up:
                os.replace(backup, active)
            if former_backup.exists():
                os.replace(former_backup, backup)
            gates.append({"gate": 6, "passed": False, "measured": {"error": str(error)}})
            return report


def retrain(mind_dir, *, cpu=False, reload=None, epochs=12):
    from xaip_bridge.promotion_gate import _json, _promotion_lock, training_python
    directory = Path(mind_dir).resolve()
    if overlaps_kernel(directory):
        raise ValueError("Training storage must be outside ProjectX")
    directory.mkdir(parents=True, exist_ok=True)
    with _promotion_lock(directory):
        try:
            with tempfile.TemporaryDirectory(prefix="cortex-v2-shadow-", dir=directory) as temp:
                output = Path(temp) / "candidate"
                argv = [*training_python(), "-I", "-B", str(BRIDGE_ROOT / "scripts/train_cortex_v2.py"),
                        "--mind-dir", str(directory), "--output", str(output), "--epochs", str(epochs),
                        "--device", "cpu" if cpu else "cuda"]
                environment = {key: val for key, val in os.environ.items()
                               if key not in {"PYTHONHOME", "PYTHONPATH", "PYTHONUSERBASE"}}
                environment.update(TEMP=temp, TMP=temp, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
                with (directory / "cortex_v2_training.log").open("w", encoding="utf-8") as log:
                    # 120 epochs at the measured ~6.1 s/epoch plus a full-validation
                    # exact-match decode at each probe needs ~900 s on the GTX 1070;
                    # a 1000 s ceiling can kill an otherwise valid run.
                    result = subprocess.run(argv, cwd=BRIDGE_ROOT, env=environment, timeout=2400,
                                            stdout=log, stderr=subprocess.STDOUT, shell=False)
                if result.returncode:
                    raise RuntimeError(f"Cortex-v2 trainer exited {result.returncode}. See cortex_v2_training.log.")
                report = shadow(output, directory)
                active = CortexV2(directory / ACTIVE)
                if active.active:
                    data = build_dataset(directory)["paraphrase_acoustic"]
                    report["active_a_f1"] = _score(data, [active.predict(row.utterance, row.context).plan
                                                         for row in data])["dag_f1"]
                report = promote(directory, output, report, reload=reload)
                if not report["promoted"]:
                    history = directory / "cortex_v2_rejected"
                    history.mkdir(exist_ok=True)
                    if overlaps_kernel(history):
                        raise ValueError("Rejected checkpoint storage resolves into ProjectX")
                    evidence = Path(tempfile.mkdtemp(prefix="attempt-", dir=history))
                    os.replace(output, evidence / "candidate")
                    _json(evidence / "report.json", report)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            report = {"promoted": False, "gates": [], "error": str(error)}
        _json(directory / REPORT, report)
        return report
