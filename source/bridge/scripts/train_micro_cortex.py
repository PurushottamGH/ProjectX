"""Offline FP32 trainer; writes a candidate and PyTorch parity evidence only."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

def block_network(event, args):
    if event in {"socket.connect", "socket.bind", "socket.getaddrinfo", "socket.gethostbyname",
                 "socket.gethostbyaddr", "socket.sendto"}:
        raise RuntimeError("The training subprocess is offline")


sys.addaudithook(block_network)

import numpy as np

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from xaip_bridge.cortex_data import LABELS
from xaip_bridge.cortex_evaluation import benchmark_hash, ece, fit_ood_calibration, training_snapshot
from xaip_bridge.micro_cortex import DEFAULT_FEATURE_CONFIG, SCHEMA, UNKNOWN, featurize
from xaip_bridge.workspace_policy import overlaps_kernel

def build_arrays(state: dict) -> dict:
    temperature = state["temperature"]
    if hasattr(temperature, "detach"):
        temperature = temperature.detach().cpu().item()
    return {
        "w1": state["w1"].detach().cpu().numpy().astype(np.float32),
        "b1": state["b1"].detach().cpu().numpy().astype(np.float32),
        "ln1_w": state["ln1_w"].detach().cpu().numpy().astype(np.float32),
        "ln1_b": state["ln1_b"].detach().cpu().numpy().astype(np.float32),
        "w2": state["w2"].detach().cpu().numpy().astype(np.float32),
        "b2": state["b2"].detach().cpu().numpy().astype(np.float32),
        "ln2_w": state["ln2_w"].detach().cpu().numpy().astype(np.float32),
        "ln2_b": state["ln2_b"].detach().cpu().numpy().astype(np.float32),
        "w3": state["w3"].detach().cpu().numpy().astype(np.float32),
        "b3": state["b3"].detach().cpu().numpy().astype(np.float32),
        "temperature": np.asarray([float(temperature)], dtype=np.float32),
    }


class MicroNet:
    """Small factory wrapper so the model definition stays torch-only."""

    @staticmethod
    def build(num_features: int, hidden1: int, hidden2: int, num_labels: int):
        import torch
        from torch import nn

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.w1 = nn.Parameter(torch.empty(num_features, hidden1))
                self.b1 = nn.Parameter(torch.zeros(hidden1))
                self.ln1_w = nn.Parameter(torch.ones(hidden1))
                self.ln1_b = nn.Parameter(torch.zeros(hidden1))
                self.w2 = nn.Parameter(torch.empty(hidden1, hidden2))
                self.b2 = nn.Parameter(torch.zeros(hidden2))
                self.ln2_w = nn.Parameter(torch.ones(hidden2))
                self.ln2_b = nn.Parameter(torch.zeros(hidden2))
                self.w3 = nn.Parameter(torch.empty(hidden2, num_labels))
                self.b3 = nn.Parameter(torch.zeros(num_labels))
                self.layer_norm_eps = 1e-5
                nn.init.xavier_uniform_(self.w1)
                nn.init.xavier_uniform_(self.w2)
                nn.init.xavier_uniform_(self.w3)

            def forward(self, values):
                import torch

                hidden = values @ self.w1 + self.b1
                hidden = torch.nn.functional.layer_norm(
                    hidden, (hidden1,), self.ln1_w, self.ln1_b, self.layer_norm_eps
                )
                hidden = torch.nn.functional.gelu(hidden, approximate="tanh")
                hidden = torch.nn.functional.dropout(hidden, 0.2, self.training)
                hidden = hidden @ self.w2 + self.b2
                hidden = torch.nn.functional.layer_norm(
                    hidden, (hidden2,), self.ln2_w, self.ln2_b, self.layer_norm_eps
                )
                hidden = torch.nn.functional.gelu(hidden, approximate="tanh")
                return hidden @ self.w3 + self.b3

        return Net()



def calibrate(logits, labels, torch):
    """Fit temperature on validation only, then select a validation-supported cutoff."""
    device = logits.device
    temperatures = torch.linspace(.40, 2.25, 74, device=device)
    log_probs = torch.log_softmax(logits[None, :, :] / temperatures[:, None, None], dim=-1)
    correct_log_probs = log_probs[:, torch.arange(len(labels), device=device), labels]
    val_weight = torch.where(labels == LABELS.index(UNKNOWN), .5, 1.0)
    val_nll = -(correct_log_probs * val_weight).mean(dim=1)
    index = int(torch.argmin(val_nll))
    probs = log_probs[index].exp().cpu().numpy()
    truth = labels.cpu().numpy()
    top = probs.argmax(axis=1)
    confidence = probs.max(axis=1)
    unknown_idx = LABELS.index(UNKNOWN)
    known = truth != unknown_idx
    best = None
    for moderate in (.25, .30, .35, .40, .45, .50, .55, .60):
        prediction = np.where(confidence >= moderate, top, unknown_idx)
        key = (np.mean(prediction[known] == truth[known])
               + .12 * np.mean(prediction[~known] == unknown_idx), moderate)
        if best is None or key > best:
            best = key
    threshold = best[1]
    return float(temperatures[index]), {
        "moderate": threshold, "high": max(.73, threshold), "margin": .20,
    }, ece(confidence, top == truth)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--mind-dir", type=Path, default=ROOT / ".scratch" / "native_mind")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--epochs", type=int, default=90)
    parser.add_argument("--seed", type=int, default=2706)
    parser.add_argument("--no-local", action="store_true")
    args = parser.parse_args(argv)
    output = (args.output_dir or args.mind_dir).resolve()
    if overlaps_kernel(args.mind_dir) or overlaps_kernel(output):
        parser.error("training storage must be outside ProjectX")
    if args.epochs < 1:
        parser.error("epochs must be positive")

    import torch
    from torch import nn

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Use --device cpu explicitly to train on CPU.")
    torch.set_num_threads(2)
    torch.set_default_dtype(torch.float32)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)
    dataset, local, owner, audit = training_snapshot(args.mind_dir, include_local=not args.no_local)
    if any(audit[key] for key in ("exact_overlap_count", "family_cross_split_count",
                                  "near_duplicate_count")):
        raise SystemExit("Training split failed the leakage audit")

    def tensor(rows):
        values = np.stack([featurize(row.text) for row in rows])
        labels = np.asarray([LABELS.index(row.label) for row in rows], dtype=np.int64)
        return torch.from_numpy(values).to(device), torch.from_numpy(labels).to(device)

    train, train_y = tensor(dataset.train)
    val, val_y = tensor(dataset.val)
    test, _ = tensor(dataset.test + dataset.ood)
    frequencies = {label: sum(row.label == label for row in dataset.train) for label in LABELS}
    weights = torch.tensor([
        .06 if row.family.startswith("ood.training.") else
        owner.get("weights", {}).get(row.text, 1) * min(2.0, (45 / frequencies[row.label]) ** .35)
        for row in dataset.train
    ], device=device, dtype=torch.float32)
    model = MicroNet.build(train.shape[1], 256, 128, len(LABELS)).to(device=device, dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4, foreach=False)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=.05, reduction="none")
    rng = np.random.default_rng(args.seed)
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    best_val = float("inf")
    best = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.from_numpy(rng.permutation(len(train))).to(device)
        losses = []
        for batch in order.split(32):
            optimizer.zero_grad(set_to_none=True)
            loss = (loss_fn(model(train[batch]), train_y[batch]) * weights[batch]).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True, foreach=False)
            optimizer.step()
            losses.append(loss.detach())
        model.eval()
        with torch.no_grad():
            val_weight = torch.where(val_y == LABELS.index(UNKNOWN), .15, 1.0)
            score = float((loss_fn(model(val), val_y) * val_weight).mean())
        if score < best_val:
            best_val = score
            best = {key: value.detach().clone() for key, value in model.state_dict().items()}
        if epoch == 1 or epoch % 15 == 0 or epoch == args.epochs:
            print(f"epoch {epoch}: train={float(torch.stack(losses).mean()):.5f} "
                  f"val={score:.5f} best={best_val:.5f}", flush=True)

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    peak = torch.cuda.max_memory_allocated() / 1048576 if device.type == "cuda" else 0
    model.load_state_dict(best)
    model.eval()
    with torch.no_grad():
        val_logits = model(val)
        temperature, thresholds, calibration_error = calibrate(val_logits, val_y, torch)
        vocabulary, calibration = fit_ood_calibration(
            dataset, torch.softmax(val_logits / temperature, dim=-1).cpu().numpy()
        )
        logits = model(test).cpu().numpy()

    output.mkdir(parents=True, exist_ok=True)
    candidate = output / "micro_cortex.candidate.npz"
    arrays = build_arrays({**model.state_dict(), "temperature": temperature})
    np.savez_compressed(candidate, **arrays)
    np.save(output / "candidate_torch_logits.npy", logits, allow_pickle=False)
    metadata = {
        "schema": SCHEMA, "version": "28.0", "arch": "mlp", "labels": LABELS,
        "feature_config": DEFAULT_FEATURE_CONFIG, "thresholds": thresholds, "temperature": temperature,
        "layer_norm_eps": 1e-5, "dataset_version": dataset.version, "dataset_counts": audit["counts"],
        "benchmark_sha256": benchmark_hash(dataset), "local_train_rows": len(local),
        "train_sha256": hashlib.sha256(json.dumps([row.to_dict() for row in dataset.train],
                                                 sort_keys=True).encode()).hexdigest(),
        "digest": hashlib.sha256(candidate.read_bytes()).hexdigest(),
        "torch_logits_sha256": hashlib.sha256((output / "candidate_torch_logits.npy").read_bytes()).hexdigest(),
        "size_bytes": candidate.stat().st_size, "parameters": sum(p.numel() for p in model.parameters()),
        "device": args.device, "gpu": torch.cuda.get_device_name() if device.type == "cuda" else "CPU",
        "torch": torch.__version__, "cuda": torch.version.cuda, "dtype": "float32",
        "training_seconds": elapsed, "peak_vram_mib": peak, "seed": args.seed,
        "epochs": args.epochs, "validation_ece": calibration_error,
        "support_vocabulary": vocabulary, "ood_calibration": calibration,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (output / "micro_cortex.candidate_meta.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
