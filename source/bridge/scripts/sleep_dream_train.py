"""Sleep-dream consolidation training - the ONLY place torch is ever imported.

Runs as an isolated subprocess under the system Python 3.11 (the Bridge virtual
environment has no torch). It warm-starts from the promoted Ring 1 checkpoint,
rehearses the frozen SCFG curriculum as an anchor alongside the verified wake
and synthesized dream rows, and writes an artifact in exactly the format
``cortex_v2_promotion.shadow`` can read.

Safety properties this script enforces by construction:

* torch is imported only after the offline audit hook is installed, so a
  network call anywhere in training raises instead of silently succeeding;
* FP32 only - ``float32`` default dtype, TF32 disabled, deterministic
  algorithms on, fixed seeds - so a rerun reproduces byte-identical weights;
* the anchor replay ratio is realized, not promised: the frozen curriculum
  contributes at least ``--anchor-ratio`` of every training epoch, which is
  what makes catastrophic forgetting structurally hard;
* an L2 anchor regularizer pulls every parameter back toward the warm-start
  weights, and the realized drift is reported, never asserted;
* ``--dry-run`` and ``--consolidate-only`` write nothing at all.

Row format (both ``--wake`` and ``--dream``) is ``data_scfg.Example.to_dict()``
JSONL, the same rows ``load_rows``/``target_tokens`` already consume.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
for entry in (str(ROOT), str(SCRIPTS)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from xaip_bridge.cortex_v2_vocab import Vocabulary
from xaip_bridge.data_scfg import Example, build_dataset, context_prefix, frozen_hash
from xaip_bridge.plan_grammar import SYMBOLS, decoder_inputs, target_tokens
from xaip_bridge.plan_ir import Op, operator_ring
from xaip_bridge.workspace_policy import overlaps_kernel

ACTIVE = "cortex_v2"
DEFAULT_ANCHOR_RATIO = 0.85
# The sleep cycle always passes an explicit --epochs; this default mirrors the
# measured retention-safe shape (one epoch plus --novel-repeat) so a direct
# invocation does not silently use the 6-12 epoch shape that loses Split C.
DEFAULT_EPOCHS = 1
DEFAULT_LR = 2e-5
DEFAULT_LAMBDA_ANCHOR = 1.0
DEFAULT_SEED = 285
DEFAULT_BATCH = 64
DEFAULT_NOVEL_REPEAT = 3


def _read_examples(path: Path) -> tuple[list[Example], int]:
    """Read owner-authored dream/wake rows; every row must be grammar-valid."""
    rows: list[Example] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(Example.from_dict(json.loads(line)))
        except (TypeError, ValueError, KeyError):
            continue
    return rows, 0


def _validate(rows: list[Example], vocab) -> tuple[list[Example], int]:
    """Keep only rows whose gold transition the real typed grammar accepts."""
    kept, dropped = [], 0
    for row in rows:
        try:
            source = vocab.source(row.utterance, context_prefix(row.context))
            target_tokens(row, source)
        except ValueError:
            dropped += 1
            continue
        kept.append(row)
    return kept, dropped


def _ring_labels(rows: list[Example]) -> dict:
    """The realized operator -> ring surface, derived from plan_ir, never claimed."""
    labels: dict[str, str] = {}
    for row in rows:
        for name, _args in row.actions:
            labels[name] = operator_ring(Op[name])
    return labels


def _mix(anchor_rows: int, novel_rows: int, ratio: float) -> tuple[int, int]:
    """Realize the anchor floor: cap novel rows so the floor always holds."""
    if not novel_rows:
        return anchor_rows, 0
    # anchor >= ratio * (anchor + novel)  ->  novel <= anchor * (1 - ratio) / ratio
    ceiling = int(anchor_rows * (1.0 - ratio) / ratio)
    return anchor_rows, min(novel_rows, ceiling)


def _drift(model, anchor_state) -> float:
    total = 0.0
    for name, parameter in model.named_parameters():
        start = anchor_state.get(name)
        if start is None:
            continue
        delta = (parameter.detach() - start).reshape(-1)
        total += float(delta.double().pow(2).sum())
    return math.sqrt(total)


def _warm_start(model, weights: Path, torch):
    arrays = dict(np.load(weights))
    state = {key: torch.from_numpy(np.asarray(value, dtype=np.float32))
             for key, value in arrays.items()}
    model.load_state_dict(state, strict=True)
    return {name: parameter.detach().clone() for name, parameter in model.named_parameters()}


def train(args, torch):
    from scripts.train_cortex_v2 import (  # noqa: PLC0415 - lazy, shares the architecture
        _gpu_table, _table_batches, build_network, load_rows, save_artifact, schedule,
    )

    if overlaps_kernel(args.mind_dir):
        raise SystemExit("Sleep training requires Ring 1 storage")
    snapshot = build_dataset(args.mind_dir)
    anchor_examples = snapshot["train"]
    novel_examples: list[Example] = []
    grammar_invalid = 0
    for path in (args.wake, args.dream):
        rows, _ = _read_examples(path)
        novel_examples.extend(rows)

    anchor_texts = [context_prefix(row.context) + " " + row.utterance
                    for row in anchor_examples]
    # The vocabulary MUST be built from the anchor curriculum alone: the trainer
    # warm-starts from ``cortex_v2/weights.npz``, whose embedding rows are indexed
    # by exactly this training vocabulary. Mixing the novel rows into the corpus
    # re-orders token ids and silently destroys every warm-started embedding.
    vocab = Vocabulary.train(anchor_texts[:10000], SYMBOLS)
    novel_examples, grammar_invalid = _validate(novel_examples, vocab)
    if not anchor_examples or not novel_examples:
        raise SystemExit("Sleep training needs anchored curriculum rows and novel wake/dream rows")

    anchor_rows = load_rows(anchor_examples, vocab)
    if args.anchor_limit:
        anchor_rows = anchor_rows[:max(1, int(args.anchor_limit))]
    novel_rows = load_rows(novel_examples, vocab)
    anchor_count, novel_count = _mix(len(anchor_rows), len(novel_rows), args.anchor_ratio)
    novel_rows = novel_rows[:novel_count]
    repeat = max(1, int(args.novel_repeat))
    # Dream replay: each verified episode is rehearsed ``repeat`` times inside the
    # single consolidation epoch. This gives a brand-new routine enough gradient
    # updates to be learned without a second full pass over the anchor curriculum
    # (which is what erodes Split C and inflates decode latency).
    training_rows = anchor_rows + novel_rows * repeat
    replay_ratio = anchor_count / max(1, len(training_rows))
    if replay_ratio + 1e-9 < args.anchor_ratio:
        raise SystemExit(f"Realized anchor replay {replay_ratio:.4f} is below the floor "
                         f"{args.anchor_ratio:.4f}; refusing to train")
    labels = _ring_labels(novel_examples)

    device = torch.device(args.device)
    model = build_network(torch, vocab.size).to(device=device, dtype=torch.float32)
    anchor_state = _warm_start(model, args.mind_dir / ACTIVE / "weights.npz", torch)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01,
                                  **({"fused": True} if device.type == "cuda" else
                                     {"foreach": False}))
    rng = np.random.default_rng(args.seed)
    started = time.perf_counter()
    table = _gpu_table(training_rows, torch, device)
    steps_per_epoch = math.ceil(len(training_rows) / args.batch)
    total_steps = steps_per_epoch * args.epochs
    warmup = max(1, int(.06 * total_steps))
    decision_weight = torch.tensor([
        6.0 if token.startswith("OP_") else
        3.0 if token in {"ABSTAIN", "EOS", "NONE", "COPY_START"}
        or token.startswith(("REF_", "$")) else 0.5 for token in SYMBOLS
    ], dtype=torch.float32, device=device)
    exposure_weight = torch.tensor([1.0, 3.0], dtype=torch.float32, device=device)

    def loss(x, y, target, ptr, reject, *, measure=False):
        from torch.nn import functional as F

        tokens, pointers, novelty, confidence = model(x, y)
        flat = target.reshape(-1)
        valid = flat >= 0
        token_loss = F.cross_entropy(tokens.reshape(-1, tokens.shape[-1]), flat,
                                     ignore_index=-100, reduction="none")
        importance = decision_weight[flat.clamp(min=0)] * valid
        grammar_loss = (token_loss * importance).sum() / importance.sum().clamp(min=1)
        pointer_mask = ptr >= 0
        pointer_loss = F.cross_entropy(pointers.reshape(-1, pointers.shape[-1]), ptr.reshape(-1),
                                       ignore_index=-100, reduction="sum")
        pointer_loss = pointer_loss / pointer_mask.sum().clamp(min=1)
        novelty_loss = F.cross_entropy(novelty, reject, weight=exposure_weight)
        first_is_correct = ((tokens[:, 1].detach().argmax(-1) == target[:, 1]) | (reject == 1)).float()
        trust_loss = F.binary_cross_entropy_with_logits(confidence, first_is_correct)
        total = grammar_loss + args.pointer_weight * pointer_loss + .65 * novelty_loss \
            + .15 * trust_loss
        if args.lambda_anchor:
            squared = (model.emb.weight - anchor_state["emb.weight"]).pow(2).sum()
            for name, parameter in model.named_parameters():
                if name == "emb.weight":
                    continue
                squared = squared + (parameter - anchor_state[name]).pow(2).sum()
            total = total + args.lambda_anchor * squared / max(1, sum(
                parameter.numel() for parameter in model.parameters()))
        if measure:
            return total, float(grammar_loss), float(pointer_loss)
        return total

    step = 0
    for _epoch in range(args.epochs):
        model.train()
        for batch in _table_batches(table, rng, args.batch, torch, device):
            for group in optimizer.param_groups:
                group["lr"] = schedule(step, total_steps, warmup, args.lr)
            optimizer.zero_grad(set_to_none=True)
            loss(*batch).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            step += 1
    if device.type == "cuda":
        torch.cuda.synchronize()
    duration = time.perf_counter() - started
    vram = torch.cuda.max_memory_allocated() / 1048576 if device.type == "cuda" else 0.0
    drift = _drift(model, anchor_state)

    model.eval()
    witnesses = []
    with torch.no_grad():
        for row in snapshot["val"][::max(1, len(snapshot["val"]) // 16)][:16]:
            source = vocab.source(row.utterance, context_prefix(row.context))
            dst = decoder_inputs(vocab, target_tokens(row, source))
            outputs = model(torch.tensor([list(source.ids)], device=device),
                            torch.tensor([dst], device=device))
            witnesses.append({"source": list(source.ids), "target": dst,
                              "outputs": [value[0].cpu().tolist() for value in outputs]})
    digest = save_artifact(model, vocab, args.out, duration=duration, vram=vram,
                           device_name=(torch.cuda.get_device_name() if device.type == "cuda"
                                        else args.device),
                           torch_version=torch.__version__, train_n=len(training_rows),
                           val_n=len(snapshot["val"]), epochs=args.epochs, seed=args.seed,
                           witnesses=witnesses, benchmark_sha256=frozen_hash(snapshot))
    installed = json.loads((args.out / "metadata.json").read_text(encoding="utf-8"))
    installed["declared_rings"] = labels
    installed["anchor_ratio"] = round(replay_ratio, 6)
    installed["novel_rows"] = len(novel_rows)
    installed["novel_repeat"] = repeat
    installed["train_rows"] = len(training_rows)
    installed["anchor_rows"] = len(anchor_rows)
    installed["anchor_drift_l2"] = drift
    installed["grammar_invalid"] = grammar_invalid
    installed["lambda_anchor"] = args.lambda_anchor
    (args.out / "metadata.json").write_text(json.dumps(installed), encoding="utf-8")
    (args.out / "sleep_metrics.json").write_text(json.dumps({
        "replay_ratio": round(replay_ratio, 6), "anchor_drift_l2": drift,
        "anchor_rows": len(anchor_rows), "novel_rows": len(novel_rows),
        "unique_rows": len(anchor_rows) + len(novel_rows),
        "novel_repeat": repeat, "rows": len(training_rows), "epochs": args.epochs,
        "device": args.device, "seed": args.seed, "lr": args.lr,
        "lambda_anchor": args.lambda_anchor,
        "grammar_invalid": grammar_invalid, "train_seconds": duration,
        "weights_sha256": digest, "declared_rings": labels,
    }), encoding="utf-8")
    return {"weights_sha256": digest, "train_seconds": duration, "peak_vram_mib": vram,
            "replay_ratio": round(replay_ratio, 6), "anchor_drift_l2": drift,
            "epochs": args.epochs, "rows": len(anchor_rows) + len(novel_rows),
            "train_rows": len(training_rows), "novel_repeat": repeat,
            "device": args.device, "anchor_rows": len(anchor_rows),
            "novel_rows": len(novel_rows), "grammar_invalid": grammar_invalid,
            "declared_rings": labels}


def inspect(args, torch):
    """The readiness pass: validate the rows and report the honest mix, write nothing."""
    snapshot = build_dataset(args.mind_dir)
    anchor_examples = snapshot["train"]
    if args.anchor_limit:
        anchor_examples = anchor_examples[:max(1, int(args.anchor_limit))]
    novel_examples: list[Example] = []
    for path in (args.wake, args.dream):
        rows, _ = _read_examples(path)
        novel_examples.extend(rows)
    texts = [context_prefix(row.context) + " " + row.utterance
             for row in anchor_examples]
    vocab = Vocabulary.train(texts[:10000], SYMBOLS)
    novel_examples, grammar_invalid = _validate(novel_examples, vocab)
    anchor_count, novel_count = _mix(len(anchor_examples), len(novel_examples), args.anchor_ratio)
    repeat = max(1, int(getattr(args, "novel_repeat", 1)))
    training_rows = anchor_count + novel_count * repeat
    replay_ratio = anchor_count / max(1, training_rows)
    if not args.dry_run and replay_ratio + 1e-9 < args.anchor_ratio:
        raise SystemExit(f"Realized anchor replay {replay_ratio:.4f} is below the floor "
                         f"{args.anchor_ratio:.4f}; refusing to consolidate")
    return {"dry_run": bool(args.dry_run), "consolidate_only": bool(args.consolidate_only),
            "replay_ratio": round(replay_ratio, 6), "epochs": args.epochs,
            "rows": anchor_count + novel_count, "train_rows": training_rows,
            "novel_repeat": repeat,
            "anchor_rows": anchor_count,
            "novel_rows": novel_count, "grammar_invalid": grammar_invalid,
            "device": args.device, "trained": False, "anchor_drift_l2": 0.0,
            "weights_sha256": "", "train_seconds": 0.0, "peak_vram_mib": 0.0,
            "declared_rings": _ring_labels(novel_examples)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mind-dir", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--wake", required=True, type=Path)
    parser.add_argument("--dream", required=True, type=Path)
    parser.add_argument("--anchor-ratio", type=float, default=DEFAULT_ANCHOR_RATIO)
    parser.add_argument("--anchor-limit", type=int, default=0,
                        help="rehearse at most N anchor rows (0 = the whole curriculum)")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--novel-repeat", type=int, default=DEFAULT_NOVEL_REPEAT,
                        help="rehearse each wake/dream row N times inside one epoch")
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--lambda-anchor", type=float, default=DEFAULT_LAMBDA_ANCHOR)
    parser.add_argument("--pointer-weight", type=float, default=2.0)
    parser.add_argument("--batch", type=int, default=DEFAULT_BATCH)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--consolidate-only", action="store_true")
    args = parser.parse_args()
    if not 0.0 < args.anchor_ratio < 1.0:
        parser.error("--anchor-ratio must be between 0 and 1")
    if args.novel_repeat < 1:
        parser.error("--novel-repeat must be at least 1")
    if not (args.dry_run or args.consolidate_only) and (args.out is None or args.epochs < 1):
        parser.error("Training needs --out and at least one epoch")

    def offline(event, _args):
        if event in {"socket.connect", "socket.getaddrinfo", "socket.bind", "socket.sendto"}:
            raise RuntimeError("Sleep training is offline")
    sys.addaudithook(offline)
    import torch
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable on the selected system Python")
    torch.set_num_threads(2)
    torch.set_default_dtype(torch.float32)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    if args.device == "cpu":
        torch.set_num_threads(max(1, min(2, os.cpu_count() or 1)))
    payload = inspect(args, torch) if (args.dry_run or args.consolidate_only) else train(args, torch)
    print(json.dumps(payload, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())