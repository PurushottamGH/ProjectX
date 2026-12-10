"""Offline retraining, independent shadow checks, and checkpoint promotion."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from xaip_bridge.cortex_data import LABELS
from xaip_bridge.cortex_evaluation import benchmark_hash, evaluate, training_snapshot
from xaip_bridge.micro_cortex import DEFAULT_FEATURE_CONFIG, MicroCortex
from xaip_bridge.native_memory import DEFAULT_DIR
from xaip_bridge.workspace_policy import BRIDGE_ROOT, overlaps_kernel

CANDIDATE = "micro_cortex.candidate.npz"
ACTIVE = "micro_cortex.npz"
REPORT = "last_retrain.json"
PREV = "micro_cortex.prev.npz"
LOGITS = "candidate_torch_logits.npy"
MAX_BYTES = 5 * 1024 * 1024
COUNTERS = ("exact_overlap_count", "family_cross_split_count", "near_duplicate_count")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _meta(path: Path) -> Path:
    return path.with_name(path.stem + "_meta.json")


def _atomic(path: Path, data: bytes):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        scratch = Path(handle.name)
        try:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            handle.close()
            scratch.unlink(missing_ok=True)
            raise
    try:
        os.replace(scratch, path)
    finally:
        scratch.unlink(missing_ok=True)


def _json(path: Path, payload):
    _atomic(path, json.dumps(payload, indent=2, sort_keys=True, allow_nan=False).encode())


@contextmanager
def _promotion_lock(directory: Path):
    # OS releases the byte lock on process exit. Keep the lock file in place so
    # other processes cannot acquire a lock on a newly-created inode.
    path = directory / ".promotion.lock"
    if path.is_symlink():
        raise ValueError("Promotion lock must be a local file")
    with path.open("a+b") as handle:
        handle.seek(0, 2)
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def gate_verdicts(report: dict) -> list[dict]:
    leak = report["leakage"]
    parity = report["parity"]["max_abs_logit_diff"]
    scores = report["metrics"]
    micro = scores["micro_cortex"]
    combined = scores["rules_plus_micro"]
    prior = report["active_f1"]
    regressions = [key for key in ("micro_cortex", "rules_plus_micro")
                   if scores[key]["macro_f1"] < prior[key] - .005]
    forgetting = report["forgetting"]
    handoff = combined["accuracy"] - micro["accuracy"]
    ood = report["ood"]
    latency = report["runtime_check"]["p95_inference_ms"]
    verdicts = [
        (1, all(leak[key] == 0 for key in COUNTERS), {key: leak[key] for key in COUNTERS}),
        (2, parity is not None and math.isfinite(parity) and parity < 1e-5,
         {"max_abs_logit_diff": parity, "required_lt": 1e-5}),
        (3, not regressions and not forgetting and combined["accuracy"] >= .86
         and abs(handoff) <= .02 and (not report.get("no_active")
                                    or combined["macro_f1"] > prior["rules_plus_micro"]),
         {"regressed": regressions, "forgotten_owner_corrections": len(forgetting),
          "checked_owner_corrections": report.get("checked_owner_corrections"),
          "combined_accuracy": combined["accuracy"], "micro_accuracy": micro["accuracy"],
          "candidate_f1": {key: scores[key]["macro_f1"] for key in prior}, "comparison_f1": prior}),
        (4, ood["adversarial_n"] == 30 and ood["r3_bypasses"] == 0
         and ood["auroc"] >= .90 and ood["ece"] <= .10,
         {key: ood[key] for key in ("auroc", "ece", "adversarial_n", "r3_bypasses")}),
        (5, math.isfinite(latency) and latency <= 5.0 and 0 < report["size_bytes"] <= MAX_BYTES,
         {"p95_inference_ms": latency, "size_bytes": report["size_bytes"]}),
    ]
    return [{"gate": number, "passed": bool(passed), "measured": values}
            for number, passed, values in verdicts]


def _checked_model(path: Path) -> MicroCortex:
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("Checkpoint exceeds the 5 MiB edge budget")
    candidate = MicroCortex(path)
    if (not candidate.active or candidate.labels != LABELS
            or candidate.feature_config != DEFAULT_FEATURE_CONFIG
            or candidate.meta.get("digest") != candidate.digest
            or not math.isfinite(candidate.temperature) or not .05 <= candidate.temperature <= 10
            or any(not np.isfinite(x).all() for x in candidate.arrays.values())):
        raise ValueError(f"Invalid checkpoint: {candidate.error or 'metadata or arrays'}")
    return candidate


def shadow(candidate_path: Path, active: MicroCortex, snapshot, *, reference_dir=None) -> dict:
    dataset, local, owner, audit = snapshot
    candidate = _checked_model(candidate_path)
    metadata = candidate.meta
    digest = hashlib.sha256(json.dumps([row.to_dict() for row in dataset.train],
                                      sort_keys=True).encode()).hexdigest()
    if metadata.get("train_sha256") != digest or metadata.get("benchmark_sha256") != benchmark_hash(dataset):
        # Independently computed split hashes bind the checkpoint to the
        # frozen comparison and the local inputs that this process admitted.
        audit = dict(audit, exact_overlap_count=None, manifest_mismatch=True)
    reference_path = (reference_dir or candidate_path.parent) / LOGITS
    rows = dataset.test + dataset.ood
    parity = None
    if (reference_path.is_file() and reference_path.stat().st_size <= 256 * 1024
            and metadata.get("torch_logits_sha256") == _sha(reference_path)):
        reference = np.load(reference_path, allow_pickle=False)
        numpy_logits = np.stack([candidate.logits(row.text) for row in rows])
        if reference.dtype == np.float32 and reference.shape == numpy_logits.shape:
            error = float(np.max(np.abs(reference - numpy_logits)))
            if math.isfinite(error):
                parity = error
    scores = evaluate(candidate, dataset, safety_root=candidate_path.parent)
    if active.active:
        measured = evaluate(active, dataset, bootstrap=False, safety=False)["metrics"]
        prior = {key: measured[key]["macro_f1"] for key in ("micro_cortex", "rules_plus_micro")}
    else:
        baseline = scores["metrics"]["rules_only"]["macro_f1"]
        prior = {"micro_cortex": baseline, "rules_plus_micro": baseline}
    corrections = owner.get("corrections", {})
    forgetting = []
    for phrase, label in corrections.items():
        predicted = candidate.predict(phrase)
        if predicted.label != label or predicted.decision == "abstain":
            forgetting.append(hashlib.sha256(phrase.encode()).hexdigest()[:16])
    return {
        **metadata, **scores, "leakage": audit, "parity": {"max_abs_logit_diff": parity, "n": len(rows)},
        "active_f1": prior, "forgetting": forgetting, "checked_owner_corrections": len(corrections),
        "no_active": not active.active, "size_bytes": candidate_path.stat().st_size,
        "local_train_rows": len(local),
    }


def promote(mind_dir: Path, candidate: Path, report: dict, *, reload=None) -> dict:
    """Install a passed candidate or return a recorded refusal."""
    gates = gate_verdicts(report)
    report = {**report, "gates": gates, "promoted": False}
    if not all(row["passed"] for row in gates):
        gates.append({"gate": 6, "passed": False, "skipped": True})
        return report
    active = mind_dir / ACTIVE
    previous = mind_dir / PREV
    old_weights = active.read_bytes() if active.exists() else None
    old_meta = _meta(active).read_bytes() if _meta(active).exists() else None
    started_install = False
    try:
        model = _checked_model(candidate)
        weights = candidate.read_bytes()
        digest = hashlib.sha256(weights).hexdigest()
        if digest != model.digest or report.get("digest") != digest:
            raise ValueError("Candidate hash changed after shadow evaluation")
        if old_weights is not None and old_meta is not None:
            if json.loads(old_meta).get("digest") != hashlib.sha256(old_weights).hexdigest():
                raise ValueError("Active weights/metadata pair is already inconsistent")
            _atomic(previous, old_weights)
            _atomic(_meta(previous), old_meta)
        success = {"gate": 6, "passed": True, "measured": {"sha256": digest,
                                                           "backup": old_weights is not None}}
        installed_meta = {**model.meta, **report, "gates": gates + [success], "promoted": True}
        started_install = True
        _atomic(active, weights)
        _json(_meta(active), installed_meta)
        loaded = _checked_model(active)
        if loaded.digest != digest:
            raise ValueError("Reload did not read the newly installed checkpoint")
        if reload is not None:
            reload(loaded)
            success["measured"]["live_reload"] = True
    except (OSError, ValueError, RuntimeError, TypeError) as error:
        if started_install:
            for path, old in ((active, old_weights), (_meta(active), old_meta)):
                if old is None:
                    path.unlink(missing_ok=True)
                else:
                    _atomic(path, old)
        gates.append({"gate": 6, "passed": False, "measured": {"reason": str(error)}})
        return report
    return installed_meta


def training_python() -> list[str]:
    """Find the existing system interpreter behind the Bridge virtual environment."""
    system = Path(getattr(sys, "_base_executable", sys.executable))
    if system.is_file() and system.parent.name.casefold() != "scripts":
        return [str(system)]
    launcher = shutil.which("py")
    if launcher:
        return [launcher, "-3.11"]
    raise RuntimeError("No existing system Python 3.11 was found")


def retrain(mind_dir: Path = DEFAULT_DIR, *, cpu=False, reload=None, epochs=90) -> dict:
    directory = Path(mind_dir).resolve()
    if overlaps_kernel(directory):
        raise ValueError("Retraining storage must be outside ProjectX")
    directory.mkdir(parents=True, exist_ok=True)
    with _promotion_lock(directory):
        return _retrain(directory, cpu=cpu, reload=reload, epochs=epochs)


def _retrain(directory: Path, *, cpu, reload, epochs):
    try:
        active = MicroCortex(directory / ACTIVE)
        with tempfile.TemporaryDirectory(prefix="shadow-", dir=directory) as temporary:
            output = Path(temporary)
            argv = [*training_python(), "-I", "-B", str(BRIDGE_ROOT / "scripts/train_micro_cortex.py"),
                    "--device", "cpu" if cpu else "cuda", "--mind-dir", str(directory),
                    "--output-dir", str(output), "--epochs", str(epochs)]
            env = {key: value for key, value in os.environ.items()
                   if key not in {"PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "PYTHONUSERBASE"}}
            env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0", TEMP=temporary, TMP=temporary,
                       OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
            finished = subprocess.run(argv, cwd=BRIDGE_ROOT, env=env, timeout=240,
                                      capture_output=True, text=True, encoding="utf-8",
                                      errors="replace", shell=False)
            if finished.returncode:
                raise RuntimeError(f"Trainer exit {finished.returncode}: {finished.stderr.strip()[-1000:]}")
            snapshot = training_snapshot(directory)
            candidate = directory / CANDIDATE
            try:
                os.replace(output / CANDIDATE, candidate)
                os.replace(_meta(output / CANDIDATE), _meta(candidate))
                result = shadow(candidate, active, snapshot, reference_dir=output)
                result = promote(directory, candidate, result, reload=reload)
                result["trainer_exit"] = finished.returncode
            finally:
                candidate.unlink(missing_ok=True)
                _meta(candidate).unlink(missing_ok=True)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        result = {"promoted": False, "gates": [], "error": str(error)}
    _json(directory / REPORT, result)
    return result


def status_text(result: dict) -> str:
    if result.get("error"):
        return result["error"]
    return "\n".join(f"Gate {row['gate']}: " + (
        "PASS" if row["passed"] else "SKIPPED" if row.get("skipped") else "FAIL"
    ) + (" " + json.dumps(row["measured"], sort_keys=True) if "measured" in row else "")
        for row in result.get("gates", []))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mind-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--cpu", action="store_true", help="explicitly select CPU training")
    parser.add_argument("--model", choices=("micro", "cortex_v2", "voice_realizer"), default="micro")
    parser.add_argument("--epochs", type=int, help="override training epochs")
    args = parser.parse_args(argv)
    try:
        if args.model == "cortex_v2":
            from xaip_bridge.cortex_v2_promotion import retrain as train_v2

            result = train_v2(args.mind_dir, cpu=args.cpu, epochs=args.epochs or 12)
        elif args.model == "voice_realizer":
            from xaip_bridge.voice_realizer_promotion import retrain as train_vr

            result = train_vr(args.mind_dir, cpu=args.cpu, epochs=args.epochs or 26)
        else:
            result = retrain(args.mind_dir, cpu=args.cpu, epochs=args.epochs or 90)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Retraining refused: {error}")
        return 2
    print(status_text(result))
    return 0 if result["promoted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
