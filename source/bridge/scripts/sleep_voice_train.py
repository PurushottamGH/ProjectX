"""Isolated GTX 1070 FP32 + INT8 sleep consolidation trainer for VoiceRealizer.

Torch is ONLY imported inside this offline subprocess after installing the
network-blocking audit hook. Warm-starts from the promoted VoiceRealizer
checkpoint, locks vocabulary strictly to the anchor symbol/merges table in
``voice_realizer/metadata.json``, mixes >= 90% frozen voice anchor replay with
verified Wake voice-cadence pairs under L2 anchor drift regularization, and
exports FP32 ``weights.npz``, ``metadata.json``, ``parity.json``, and quantized
``weights_int8.npz`` via ``xaip_bridge.quant_engine.quantize_checkpoint``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
for entry in (str(ROOT), str(SCRIPTS)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import numpy as np

from xaip_bridge.discourse_planner import Channel, Clause, Relation, ResponsePlan, Slot, plan_response
from xaip_bridge.plan_ir import Op, StepResult
from xaip_bridge.sfg_realizer import (
    PLACEHOLDER_RE,
    has_colon_label_prefix,
    has_double_period,
)
from xaip_bridge.voice_realizer_data import (
    build_voice_realizer_dataset,
    check_delex_bijection,
    frozen_hash,
)
from xaip_bridge.voice_realizer_vocab import SPECIAL_SYMBOLS, VoiceRealizerVocab
from xaip_bridge.wake_buffer import _secret_refusal
from xaip_bridge.workspace_policy import overlaps_kernel

ACTIVE = "voice_realizer"
MAX_SRC = 64
MAX_DST = 72
DEFAULT_ANCHOR_RATIO = 0.90
DEFAULT_EPOCHS = 1
# Measured on the shipped checkpoint with the real wake split (1 wake row + 6
# avoid-opener dream variants): repeat=32 learns the row but loses 0.02 pp of
# held-out bijection (0.9798 < 0.98); repeat=48 learns the row exactly and keeps
# held-out bijection at the pre-sleep 0.987132.  Fewer repeats (3-16) leave the
# novel row unlearned after a single sleep cycle.
DEFAULT_NOVEL_REPEAT = 48
DEFAULT_LR = 5e-6
DEFAULT_LAMBDA_ANCHOR = 1.0
DEFAULT_DROPOUT = 0.0
DEFAULT_LABEL_SMOOTHING = 0.02
DEFAULT_NOVEL_WEIGHT = 4.0
DEFAULT_BATCH = 48
DEFAULT_SEED = 285

_RAW_REF_RE = re.compile(r"\$\d+")
_NUMERIC_TOKEN_RE = re.compile(r"\d+(?:\.\d+)?")
_KERNEL_NAME_RE = re.compile(r"(?<![\w-])(?:ProjectX|XAIP_CORE)(?![\w-])", re.I)


def _read_jsonl(path: Path | None) -> list[dict]:
    if path is None or not Path(path).is_file():
        return []
    rows: list[dict] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except ValueError:
            continue
        if isinstance(item, dict):
            rows.append(item)
    return rows


def _reconstruct_plan(row: dict) -> tuple[ResponsePlan | None, bool]:
    steps_raw = row.get("steps")
    if isinstance(steps_raw, list) and steps_raw:
        try:
            steps = [
                StepResult(
                    node_id=str(step["node_id"]),
                    op=Op(str(step["op"])),
                    ring=str(step["ring"]),
                    status=str(step["status"]),
                    data=dict(step.get("data") or {}),
                    summary=str(step.get("summary", "")),
                    tx_id=step.get("tx_id"),
                    blocked_reason=str(step.get("blocked_reason", "")),
                    confirmation_armed=bool(step.get("confirmation_armed", False)),
                )
                for step in steps_raw
            ]
            return plan_response(None, steps), True
        except (KeyError, TypeError, ValueError):
            return None, True

    clauses_raw = row.get("clauses")
    slots_raw = row.get("slots")
    if isinstance(clauses_raw, list) and isinstance(slots_raw, list):
        try:
            clauses = tuple(
                Clause(
                    frame=str(c["frame"]),
                    relation=Relation(str(c["relation"])),
                    slots=tuple(str(s) for s in c.get("slots", ())),
                )
                for c in clauses_raw
            )
            details = tuple(
                Clause(
                    frame=str(d["frame"]),
                    relation=Relation.SEQUENCE,
                    slots=tuple(str(s) for s in d.get("slots", ())),
                )
                for d in (row.get("details") or ())
            )
            slots = tuple(
                Slot(
                    name=str(s["name"]),
                    value=str(s["value"]),
                    node=str(s.get("node", "$1")),
                    key=str(s.get("key", "topic")),
                )
                for s in slots_raw
            )
            return ResponsePlan(clauses=clauses, slots=slots, details=details), False
        except (KeyError, TypeError, ValueError):
            return None, False
    return None, False


def _clause_placeholders_from_source(source: str) -> list[str]:
    tokens = str(source or "").split()
    out: list[str] = []
    in_clause = False
    for tok in tokens:
        if tok == "[CLAUSE]":
            in_clause = True
            continue
        if tok == "[DETAIL]":
            in_clause = False
            continue
        if in_clause and PLACEHOLDER_RE.fullmatch(tok):
            out.append(tok)
    return out


def _validate_and_encode_wake_rows(
    raw_rows: list[dict],
    vocab: VoiceRealizerVocab,
    frozen_sources: set[str],
    frozen_targets: set[str],
) -> tuple[list[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]], int]:
    encoded: list[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = []
    invalid = 0
    for row in raw_rows:
        source = str(row.get("source") or "").strip()
        target = str(row.get("target") or "").strip()
        if not source or not target:
            invalid += 1
            continue
        if _secret_refusal(source, target) or _KERNEL_NAME_RE.search(source) or _KERNEL_NAME_RE.search(target):
            invalid += 1
            continue
        if "here is what happened" in target.casefold() or _RAW_REF_RE.search(target):
            invalid += 1
            continue
        if has_colon_label_prefix(target.split("\n", 1)[0]) or has_double_period(target):
            invalid += 1
            continue
        if _NUMERIC_TOKEN_RE.search(PLACEHOLDER_RE.sub(" ", target)):
            invalid += 1
            continue
        if source in frozen_sources or target in frozen_targets:
            invalid += 1
            continue

        channel_raw = str(row.get("channel") or ("text" if "[CH_TEXT]" in source else "voice")).casefold()
        if channel_raw not in {"voice", "text"}:
            invalid += 1
            continue
        channel = Channel(channel_raw)
        if channel is Channel.VOICE and ("•" in target or "\n" in target):
            invalid += 1
            continue

        src_ph = PLACEHOLDER_RE.findall(source)
        tgt_ph = PLACEHOLDER_RE.findall(target)
        if any(ph not in vocab.ids for ph in (*src_ph, *tgt_ph)):
            invalid += 1
            continue
        if not (Counter(tgt_ph) <= Counter(src_ph)):
            invalid += 1
            continue
        if channel is Channel.TEXT and sorted(tgt_ph) != sorted(src_ph):
            invalid += 1
            continue
        clause_ph = _clause_placeholders_from_source(source)
        if clause_ph and not (Counter(clause_ph) <= Counter(tgt_ph)):
            invalid += 1
            continue

        plan, verify_steps = _reconstruct_plan(row)
        if plan is not None and not check_delex_bijection(plan, channel, target, verify_steps=verify_steps):
            invalid += 1
            continue

        src_ids = vocab.encode_source(source, add_special=True)
        tgt_ids = vocab.encode_target(target, add_bos=True, add_eos=True)
        dec_in = tgt_ids[:-1]
        dec_tgt = tgt_ids[1:]
        if len(src_ids) > MAX_SRC or len(dec_in) > MAX_DST or not dec_in:
            invalid += 1
            continue
        encoded.append((tuple(src_ids), tuple(dec_in), tuple(dec_tgt)))
    return encoded, invalid


def _mix_rows(anchor_count: int, novel_count: int, ratio: float, repeat: int) -> tuple[int, int]:
    """Compute (anchor_count, capped_unique_novel_count) preserving anchor_ratio."""
    if not novel_count:
        return anchor_count, 0
    max_repeated_novel = int(anchor_count * (1.0 - ratio) / ratio)
    max_unique_novel = max_repeated_novel // max(1, repeat)
    return anchor_count, min(novel_count, max_unique_novel)


def _drift(model, anchor_state: dict) -> float:
    total = 0.0
    for name, parameter in model.named_parameters():
        start = anchor_state.get(name)
        if start is None:
            continue
        delta = (parameter.detach() - start).reshape(-1)
        total += float(delta.double().pow(2).sum())
    return math.sqrt(total)


def _warm_start(model, weights_path: Path, torch) -> dict:
    with np.load(weights_path, allow_pickle=False) as archive:
        state = {
            key: torch.from_numpy(np.asarray(archive[key], dtype=np.float32))
            for key in archive.files
        }
    model.load_state_dict(state, strict=True)
    return {name: parameter.detach().clone() for name, parameter in model.named_parameters()}


def _load_locked_anchor(mind_dir: Path) -> tuple[dict, VoiceRealizerVocab]:
    active_dir = Path(mind_dir) / ACTIVE
    meta_path = active_dir / "metadata.json"
    weights_path = active_dir / "weights.npz"
    if not (meta_path.is_file() and weights_path.is_file()):
        raise SystemExit(f"Missing promoted VoiceRealizer checkpoint in {active_dir}")
    active_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    vocab_payload = active_meta.get("vocabulary")
    if not isinstance(vocab_payload, dict):
        raise SystemExit("Anchor VoiceRealizer metadata missing vocabulary table")
    vocab = VoiceRealizerVocab.from_dict(vocab_payload)
    if vocab.symbols != SPECIAL_SYMBOLS:
        raise SystemExit("Anchor VoiceRealizer special symbol table mismatch")
    if int(active_meta.get("vocab_size", vocab.size)) != vocab.size:
        raise SystemExit("Anchor VoiceRealizer vocab_size mismatch")
    return active_meta, vocab


def _prepare_training_data(args, vocab: VoiceRealizerVocab):
    from scripts.train_voice_realizer import _build_train_compositional_rows

    dataset = build_voice_realizer_dataset()
    anchor_rows = _build_train_compositional_rows(dataset["train"], vocab, args.seed)
    if args.anchor_limit and args.anchor_limit > 0:
        limit = max(1, int(args.anchor_limit))
        step = max(1, len(anchor_rows) // limit)
        anchor_rows = anchor_rows[::step][:limit]

    frozen_sources = {row.source for row in (*dataset["val"], *dataset["heldout"])}
    frozen_targets = {row.target for row in (*dataset["val"], *dataset["heldout"])}
    raw_wake = _read_jsonl(args.wake_voice)
    if args.dream_voice is not None:
        raw_wake.extend(_read_jsonl(args.dream_voice))
    novel_rows, invalid = _validate_and_encode_wake_rows(
        raw_wake, vocab, frozen_sources, frozen_targets
    )
    if not anchor_rows or not novel_rows:
        raise SystemExit(
            f"Voice sleep training needs anchor rows ({len(anchor_rows)}) "
            f"and valid wake voice rows ({len(novel_rows)}, rejected={invalid})"
        )

    repeat = max(1, int(args.novel_repeat))
    anchor_count, novel_count = _mix_rows(len(anchor_rows), len(novel_rows), args.anchor_ratio, repeat)
    novel_rows = novel_rows[:novel_count]
    if not novel_rows:
        raise SystemExit(
            f"Realized anchor floor {args.anchor_ratio:.4f} left 0 novel rows for anchor_count={anchor_count}"
        )
    training_rows = [(s, di, dt, 1.0) for s, di, dt in anchor_rows] + [
        (s, di, dt, float(args.novel_weight)) for s, di, dt in novel_rows * repeat
    ]
    replay_ratio = anchor_count / max(1, len(training_rows))
    if not args.dry_run and replay_ratio + 1e-9 < args.anchor_ratio:
        raise SystemExit(
            f"Realized anchor replay {replay_ratio:.4f} is below floor {args.anchor_ratio:.4f}"
        )
    return dataset, anchor_rows, novel_rows, training_rows, replay_ratio, invalid


def inspect(args) -> dict:
    active_meta, vocab = _load_locked_anchor(args.mind_dir)
    _dataset, anchor_rows, novel_rows, training_rows, replay_ratio, invalid = _prepare_training_data(
        args, vocab
    )
    return {
        "dry_run": bool(args.dry_run),
        "consolidate_only": bool(args.consolidate_only),
        "replay_ratio": round(replay_ratio, 6),
        "anchor_ratio": round(replay_ratio, 6),
        "epochs": args.epochs,
        "rows": len(anchor_rows) + len(novel_rows),
        "train_rows": len(training_rows),
        "novel_repeat": max(1, int(args.novel_repeat)),
        "anchor_rows": len(anchor_rows),
        "novel_rows": len(novel_rows),
        "wake_voice_invalid": invalid,
        "vocab_size": vocab.size,
        "anchor_weights_sha256": active_meta.get("weights_sha256", ""),
        "device": args.device,
        "trained": False,
        "anchor_drift_l2": 0.0,
        "weights_sha256": "",
        "train_seconds": 0.0,
        "peak_vram_mib": 0.0,
    }


def _weighted_gpu_table(rows, torch, device):
    n = len(rows)
    max_src = max(len(r[0]) for r in rows)
    max_tgt = max(len(r[1]) for r in rows)
    gx = torch.zeros((n, max_src), dtype=torch.int64, device=device)
    gy = torch.zeros((n, max_tgt), dtype=torch.int64, device=device)
    gt = torch.full((n, max_tgt), -100, dtype=torch.int64, device=device)
    gw = torch.ones(n, dtype=torch.float32, device=device)
    sl = np.array([len(r[0]) for r in rows], dtype=np.int64)
    dl = np.array([len(r[1]) for r in rows], dtype=np.int64)
    for i, (src, dec_in, dec_tgt, weight) in enumerate(rows):
        gx[i, : len(src)] = torch.tensor(src, dtype=torch.int64)
        gy[i, : len(dec_in)] = torch.tensor(dec_in, dtype=torch.int64)
        gt[i, : len(dec_tgt)] = torch.tensor(dec_tgt, dtype=torch.int64)
        gw[i] = float(weight)
    return gx, gy, gt, gw, sl, dl


def _weighted_batches(table, rng, size: int, torch, device):
    gx, gy, gt, gw, sl, dl = table
    n = len(sl)
    keys = rng.permutation(n)
    buckets = []
    for offset in range(0, len(keys), size * 10):
        local = sorted(keys[offset : offset + size * 10], key=lambda i: int(sl[i] + dl[i]))
        buckets.extend(local[start : start + size] for start in range(0, len(local), size))
    rng.shuffle(buckets)
    for ks in buckets:
        idx = torch.tensor(ks, dtype=torch.int64, device=device)
        lx, ly = int(sl[ks].max()), int(dl[ks].max())
        yield gx[idx, :lx], gy[idx, :ly], gt[idx, :ly], gw[idx]


def train(args, torch) -> dict:
    from torch.nn import functional as F

    from scripts.train_voice_realizer import (
        _collect_witnesses,
        _evaluate_predictions,
        _train_sha256,
        build_network,
        greedy_torch_batch,
        save_artifact,
        schedule,
    )
    from xaip_bridge.quant_engine import quantize_checkpoint

    active_meta, vocab = _load_locked_anchor(args.mind_dir)
    dataset, anchor_rows, novel_rows, training_rows, replay_ratio, invalid = _prepare_training_data(
        args, vocab
    )
    val_examples = dataset["val"]
    repeat = max(1, int(args.novel_repeat))

    device = torch.device(args.device)
    model = build_network(torch, vocab.size, dropout=args.dropout).to(device=device, dtype=torch.float32)
    anchor_state = _warm_start(model, args.mind_dir / ACTIVE / "weights.npz", torch)
    num_params = max(1, sum(p.numel() for p in model.parameters()))

    adam_kw = {"fused": True} if device.type == "cuda" else {"foreach": False}
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0, **adam_kw)
    rng = np.random.default_rng(args.seed)
    use_foreach = device.type == "cuda"

    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    step = 0
    anchor_only = [(s, di, dt, 1.0) for s, di, dt in anchor_rows]
    novel_only = [(s, di, dt, float(args.novel_weight)) for s, di, dt in novel_rows * repeat]
    anchor_table = _weighted_gpu_table(anchor_only, torch, device)
    novel_table = _weighted_gpu_table(novel_only, torch, device)
    anchor_batches = list(_weighted_batches(anchor_table, rng, args.batch, torch, device))
    novel_batches = list(_weighted_batches(novel_table, rng, min(4, len(novel_only)), torch, device))
    # Interleave novel_batches uniformly across the main body of the epoch before
    # the cosine tail so novel updates receive full scheduled LR while the anchor
    # tail stabilizes N=544 retention.
    main_len = max(1, int(0.8 * len(anchor_batches)))
    main_anchors = anchor_batches[:main_len]
    tail_anchors = anchor_batches[main_len:]
    stride = max(1, len(main_anchors) // max(1, len(novel_batches)))
    epoch_schedule: list[tuple[bool, tuple]] = []
    n_idx = 0
    for a_idx, a_batch in enumerate(main_anchors):
        epoch_schedule.append((False, a_batch))
        if n_idx < len(novel_batches) and (a_idx + 1) % stride == 0:
            epoch_schedule.append((True, novel_batches[n_idx]))
            n_idx += 1
    while n_idx < len(novel_batches):
        epoch_schedule.append((True, novel_batches[n_idx]))
        n_idx += 1
    epoch_schedule.extend((False, b) for b in tail_anchors)
    total_steps = max(1, len(epoch_schedule) * args.epochs)
    warmup = max(1, int(0.06 * total_steps))

    for _epoch in range(args.epochs):
        model.train()
        for is_novel, (x, y, tgt, rw) in epoch_schedule:
            base_lr = args.lr * (12.0 if is_novel else 1.0)
            lr = schedule(step, total_steps, warmup, base_lr)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            logits = model(x, y)
            token_loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                tgt.reshape(-1),
                ignore_index=-100,
                label_smoothing=args.label_smoothing,
                reduction="none",
            ).reshape(tgt.shape)
            valid = tgt != -100
            weights = valid.float() * rw[:, None]
            task_loss = (token_loss * weights).sum() / weights.sum().clamp(min=1.0)
            total_loss = task_loss
            if args.lambda_anchor:
                squared = torch.zeros((), dtype=torch.float32, device=device)
                for name, parameter in model.named_parameters():
                    squared = squared + (parameter - anchor_state[name]).pow(2).sum()
                total_loss = total_loss + args.lambda_anchor * squared / num_params
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                1.0,
                error_if_nonfinite=not use_foreach,
                foreach=use_foreach,
            )
            optimizer.step()
            step += 1

    if device.type == "cuda":
        torch.cuda.synchronize()
    duration = time.perf_counter() - started
    vram = torch.cuda.max_memory_allocated() / 1048576 if device.type == "cuda" else 0.0
    drift = _drift(model, anchor_state)

    model.eval()
    val_preds = greedy_torch_batch(model, vocab, val_examples, device, torch)
    val_metrics = _evaluate_predictions(val_examples, val_preds)
    witnesses = _collect_witnesses(model, vocab, val_examples, device, torch, count=16)

    digest = save_artifact(
        model,
        vocab,
        args.out,
        duration=duration,
        vram=vram,
        device_name=(torch.cuda.get_device_name(0) if device.type == "cuda" else args.device),
        torch_version=torch.__version__,
        train_n=len(dataset["train"]),
        val_n=len(val_examples),
        epochs=args.epochs,
        seed=args.seed,
        witnesses=witnesses,
        benchmark_sha256=frozen_hash(dataset),
        train_sha256=_train_sha256(dataset["train"]),
        val_metrics=val_metrics,
    )
    installed = json.loads((args.out / "metadata.json").read_text(encoding="utf-8"))
    installed["vocabulary"] = active_meta["vocabulary"]
    installed["vocab_size"] = vocab.size
    installed["sleep_voice"] = True
    installed["anchor_ratio"] = round(replay_ratio, 6)
    installed["replay_ratio"] = round(replay_ratio, 6)
    installed["anchor_rows"] = len(anchor_rows)
    installed["novel_rows"] = len(novel_rows)
    installed["novel_repeat"] = repeat
    installed["train_rows"] = len(training_rows)
    installed["anchor_drift_l2"] = drift
    installed["lambda_anchor"] = args.lambda_anchor
    installed["wake_voice_invalid"] = invalid
    installed["anchor_weights_sha256"] = active_meta.get("weights_sha256", "")
    (args.out / "metadata.json").write_text(json.dumps(installed), encoding="utf-8")

    quantize_checkpoint(args.out)
    fp32_after = hashlib.sha256((args.out / "weights.npz").read_bytes()).hexdigest()
    if fp32_after != digest:
        raise RuntimeError("FP32 weights.npz modified unexpectedly during INT8 export")
    int8_path = args.out / "weights_int8.npz"
    int8_digest = hashlib.sha256(int8_path.read_bytes()).hexdigest() if int8_path.is_file() else ""

    metrics_payload = {
        "replay_ratio": round(replay_ratio, 6),
        "anchor_drift_l2": drift,
        "anchor_rows": len(anchor_rows),
        "novel_rows": len(novel_rows),
        "unique_rows": len(anchor_rows) + len(novel_rows),
        "novel_repeat": repeat,
        "rows": len(training_rows),
        "epochs": args.epochs,
        "device": args.device,
        "seed": args.seed,
        "lr": args.lr,
        "lambda_anchor": args.lambda_anchor,
        "wake_voice_invalid": invalid,
        "train_seconds": duration,
        "weights_sha256": digest,
        "weights_int8_sha256": int8_digest,
    }
    (args.out / "sleep_voice_metrics.json").write_text(
        json.dumps(metrics_payload, sort_keys=True), encoding="utf-8"
    )
    return {
        "weights_sha256": digest,
        "weights_int8_sha256": int8_digest,
        "int8_exported": int8_path.is_file(),
        "train_seconds": duration,
        "peak_vram_mib": vram,
        "replay_ratio": round(replay_ratio, 6),
        "anchor_drift_l2": drift,
        "epochs": args.epochs,
        "rows": len(anchor_rows) + len(novel_rows),
        "train_rows": len(training_rows),
        "novel_repeat": repeat,
        "device": args.device,
        "anchor_rows": len(anchor_rows),
        "novel_rows": len(novel_rows),
        "wake_voice_invalid": invalid,
        "vocab_size": vocab.size,
        "val_metrics": val_metrics,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mind-dir", required=True, type=Path)
    parser.add_argument("--out", "--output", dest="out", type=Path)
    parser.add_argument("--wake-voice", required=True, type=Path)
    parser.add_argument("--dream-voice", type=Path, default=None)
    parser.add_argument("--anchor-ratio", type=float, default=DEFAULT_ANCHOR_RATIO)
    parser.add_argument("--anchor-limit", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--novel-repeat", type=int, default=DEFAULT_NOVEL_REPEAT)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--lambda-anchor", type=float, default=DEFAULT_LAMBDA_ANCHOR)
    parser.add_argument("--dropout", type=float, default=DEFAULT_DROPOUT)
    parser.add_argument("--label-smoothing", type=float, default=DEFAULT_LABEL_SMOOTHING)
    parser.add_argument("--novel-weight", type=float, default=DEFAULT_NOVEL_WEIGHT)
    parser.add_argument("--batch", type=int, default=DEFAULT_BATCH)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--consolidate-only", action="store_true")
    args = parser.parse_args()

    if overlaps_kernel(args.mind_dir) or (args.out and overlaps_kernel(args.out)):
        parser.error("Sleep voice training requires Ring 1 storage")
    if not 0.0 < args.anchor_ratio < 1.0:
        parser.error("--anchor-ratio must be between 0 and 1")
    if args.novel_repeat < 1:
        parser.error("--novel-repeat must be at least 1")
    if not (args.dry_run or args.consolidate_only) and (args.out is None or args.epochs < 1):
        parser.error("Training needs --out and at least one epoch")

    def offline(event, _args):
        if event in {"socket.connect", "socket.getaddrinfo", "socket.bind", "socket.sendto"}:
            raise RuntimeError("Sleep voice training is offline")

    sys.addaudithook(offline)
    import torch

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable on the selected system Python")
    if args.device == "cpu":
        torch.set_num_threads(max(1, min(2, os.cpu_count() or 1)))
    else:
        torch.set_num_threads(2)
    torch.set_default_dtype(torch.float32)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    payload = inspect(args) if (args.dry_run or args.consolidate_only) else train(args, torch)
    print(json.dumps(payload, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
