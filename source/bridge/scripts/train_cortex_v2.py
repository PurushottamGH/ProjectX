"""Isolated FP32 Cortex-v2 trainer and numerical parity witness."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from xaip_bridge.cortex_v2_vocab import Vocabulary
from xaip_bridge.data_scfg import (build_dataset, canonical, context_prefix, frozen_hash,
                                   leakage)
from xaip_bridge.plan_grammar import PlanGrammar, SYMBOLS, decoder_inputs, target_tokens
from xaip_bridge.workspace_policy import overlaps_kernel

WIDTH = 256
HEADS = 4
FF = 768
ENCODERS = 4
DECODERS = 3
EPS = 1e-5


def build_network(torch, vocab):
    from torch import nn
    from torch.nn import functional as F

    class Attention(nn.Module):
        def __init__(self):
            super().__init__()
            self.q = nn.Linear(WIDTH, WIDTH, bias=False)
            self.k = nn.Linear(WIDTH, WIDTH, bias=False)
            self.v = nn.Linear(WIDTH, WIDTH, bias=False)
            self.o = nn.Linear(WIDTH, WIDTH, bias=False)

        def forward(self, query, source, mask):
            def split(x):
                return x.reshape(x.shape[0], -1, HEADS, WIDTH // HEADS).transpose(1, 2)
            q, k, v = split(self.q(query)), split(self.k(source)), split(self.v(source))
            score = q @ k.transpose(-1, -2) * ((WIDTH // HEADS) ** -.5)
            mixed = score.masked_fill(~mask, -1e9).softmax(-1) @ v
            return self.o(mixed.transpose(1, 2).reshape(query.shape))

    class Block(nn.Module):
        def __init__(self, decoder=False):
            super().__init__()
            self.self_attn = Attention()
            self.norm1 = nn.RMSNorm(WIDTH, eps=EPS)
            self.norm2 = nn.RMSNorm(WIDTH, eps=EPS)
            self.cross = Attention() if decoder else None
            self.norm_cross = nn.RMSNorm(WIDTH, eps=EPS) if decoder else None
            self.up = nn.Linear(WIDTH, FF, bias=False)
            self.down = nn.Linear(FF, WIDTH, bias=False)

        def forward(self, x, mask, memory=None, cross_mask=None):
            z = self.norm1(x)
            x = x + self.self_attn(z, z, mask)
            if self.cross is not None:
                x = x + self.cross(self.norm_cross(x), memory, cross_mask)
            return x + self.down(F.gelu(self.up(self.norm2(x)), approximate="tanh"))

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(vocab, WIDTH, padding_idx=0)
            self.src_pos = nn.Embedding(128, WIDTH)
            self.dst_pos = nn.Embedding(64, WIDTH)
            self.enc = nn.ModuleList(Block() for _ in range(ENCODERS))
            self.dec = nn.ModuleList(Block(True) for _ in range(DECODERS))
            self.enc_norm = nn.RMSNorm(WIDTH, eps=EPS)
            self.dec_norm = nn.RMSNorm(WIDTH, eps=EPS)
            self.ptr_q = nn.Linear(WIDTH, WIDTH, bias=False)
            self.ptr_k = nn.Linear(WIDTH, WIDTH, bias=False)
            self.ood = nn.Linear(WIDTH, 2)
            self.trust = nn.Linear(WIDTH, 1)
            for layer in (self.emb, self.src_pos, self.dst_pos):
                nn.init.normal_(layer.weight, std=.035)
            with torch.no_grad():
                self.emb.weight[0].zero_()

        def encode(self, source):
            source_valid = source != 0
            source_mask = source_valid[:, None, None, :]
            row = torch.arange(source.shape[1], device=source.device)
            x = self.emb(source) + self.src_pos(row)
            for block in self.enc:
                x = block(x, source_mask)
            return self.enc_norm(x), source_valid, source_mask

        def decode(self, x, source_valid, source_mask, target):
            row = torch.arange(target.shape[1], device=target.device)
            causal = row[None, :] <= row[:, None]
            y = self.emb(target) + self.dst_pos(row)
            for block in self.dec:
                y = block(y, causal[None, None, :, :], x, source_mask)
            y = self.dec_norm(y)
            tokens = y @ self.emb.weight[:len(SYMBOLS)].T
            pointers = self.ptr_q(y) @ self.ptr_k(x).transpose(-1, -2) * WIDTH ** -.5
            pointers = pointers.masked_fill(~source_valid[:, None, :], -1e9)
            return tokens, pointers

        def forward(self, source, target):
            x, source_valid, source_mask = self.encode(source)
            pooled = (x * source_valid.unsqueeze(-1)).sum(1) / source_valid.sum(1, keepdim=True)
            tokens, pointers = self.decode(x, source_valid, source_mask, target)
            return tokens, pointers, self.ood(pooled), self.trust(pooled).squeeze(-1)

    return Model()


def batches(rows, rng, size, torch, device, *, shuffle=True):
    keys = rng.permutation(len(rows)) if shuffle else np.arange(len(rows))
    buckets = []
    for offset in range(0, len(keys), size * 10):
        local = sorted(keys[offset:offset + size * 10], key=lambda i: len(rows[i][0]) + len(rows[i][1]))
        buckets.extend(local[start:start + size] for start in range(0, len(local), size))
    if shuffle:
        rng.shuffle(buckets)
    for keys in buckets:
        subset = [rows[i] for i in keys]
        longest, outputs = max(len(item[0]) for item in subset), max(len(item[1]) for item in subset)
        x = np.zeros((len(keys), longest), dtype=np.int64)
        y = np.zeros((len(keys), outputs), dtype=np.int64)
        target = np.full((len(keys), outputs), -100, dtype=np.int64)
        ptr = np.full_like(target, -100)
        ood = np.zeros(len(keys), dtype=np.int64)
        for i, (source, tokens, pointers, reject, inputs) in enumerate(subset):
            x[i, :len(source)] = source
            y[i, :len(inputs)] = inputs
            target[i, :len(tokens)] = tokens
            ptr[i, :len(tokens)] = [p if p >= 0 else -100 for p in pointers]
            ood[i] = reject
        yield tuple(torch.from_numpy(array).to(device) for array in (x, y, target, ptr, ood))


def load_rows(examples, vocab):
    rows = []
    for row in examples:
        source = vocab.source(row.utterance, context_prefix(row.context))
        target = target_tokens(row, source)
        rows.append((source.ids,
                     tuple(vocab.ids[token] for token, _ in target),
                     tuple(pointer for _, pointer in target),
                     int(not row.actions),
                     tuple(decoder_inputs(vocab, target))))
    return rows


def oracle_grammar(examples) -> dict:
    """Every authored gold transition must be legal in the typed grammar."""
    accepted = rejected = 0
    for row in examples:
        try:
            source = VOCAB_CACHE.source(row.utterance, context_prefix(row.context))
            target_tokens(row, source)
            accepted += 1
        except ValueError:
            rejected += 1
    return {"accepted": accepted, "rejected": rejected,
            "coverage": accepted / max(1, accepted + rejected)}


class _VocabHolder:
    source = None


VOCAB_CACHE = _VocabHolder()


def greedy_torch(model, vocab, row, device, torch, limit=64):
    """Grammar-masked greedy decode through the PyTorch forward pass."""
    source = vocab.source(row.utterance, context_prefix(row.context))
    grammar = PlanGrammar(source, row.context, allow_abstain=False)
    y_buf = torch.empty((1, limit + 1), dtype=torch.int64, device=device)
    y_buf[0, 0] = vocab.ids["BOS"]
    x = torch.tensor([list(source.ids)], device=device)
    with torch.no_grad():
        memory, source_valid, source_mask = model.encode(x)
        for step in range(limit):
            legal = grammar.legal()
            if not legal:
                break
            tokens, pointers = model.decode(memory, source_valid, source_mask, y_buf[:, :step + 1])
            ids = [vocab.ids[value] for value in legal]
            pick = ids[int(tokens[0, -1, ids].argmax())]
            symbol = vocab.symbols[pick]
            pointer = None
            if symbol in {"COPY_START", "COPY_END"}:
                candidates = grammar.pointer_choices(symbol)
                if not candidates:
                    break
                pointer = candidates[int(pointers[0, -1, list(candidates)].argmax())]
            try:
                grammar.accept(symbol, pointer)
            except ValueError:
                break
            y_buf[0, step + 1] = (vocab.ids["PTR_" + str(pointer)]
                                  if symbol == "COPY_START" and pointer is not None else pick)
            if grammar.done:
                return grammar
    return grammar if grammar.done else None


def save_artifact(model, vocab, output: Path, *, duration, vram, device_name, torch_version,
                  train_n, val_n, epochs, seed, witnesses, benchmark_sha256):
    output.mkdir(parents=True, exist_ok=True)
    state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    np.savez_compressed(output / "weights.npz", **{key: value.numpy() for key, value in state.items()})
    weights_digest = hashlib.sha256((output / "weights.npz").read_bytes()).hexdigest()
    metadata = {
        "schema": "xaip-cortex-v2", "vocabulary": vocab.to_dict(), "weights_sha256": weights_digest,
        "params": sum(p.numel() for p in model.parameters()), "width": WIDTH, "heads": HEADS,
        "encoders": ENCODERS, "decoders": DECODERS, "ff": FF, "dtype": "float32",
        "benchmark_sha256": benchmark_sha256, "train_n": train_n, "val_n": val_n,
        "train_seconds": duration, "peak_vram_mib": vram, "device": device_name,
        "torch": torch_version, "seed": seed, "epochs": epochs,
    }
    (output / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    (output / "parity.json").write_text(json.dumps(witnesses), encoding="utf-8")
    return weights_digest


def schedule(step, total, warmup, peak):
    if step < warmup:
        return peak * (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return peak * (.02 + .98 * .5 * (1 + math.cos(math.pi * min(1.0, progress))))


def sample_exact(model, vocab, rows, device, torch, count):
    """Exact plan match over an evenly spaced sample of held-out rows."""
    model.eval()
    sample = rows[::max(1, len(rows) // count)][:count]
    hits = 0
    for row in sample:
        grammar = greedy_torch(model, vocab, row, device, torch)
        hits += grammar is not None and canonical(grammar.result()) == canonical(row.dag())
    return hits / max(1, len(sample))


def _gpu_table(rows, torch, device):
    n = len(rows)
    ml = max(len(r[0]) for r in rows)
    mo = max(len(r[1]) for r in rows)
    gx = torch.zeros((n, ml), dtype=torch.int64, device=device)
    gy = torch.zeros((n, mo), dtype=torch.int64, device=device)
    gt = torch.full((n, mo), -100, dtype=torch.int64, device=device)
    gp = torch.full((n, mo), -100, dtype=torch.int64, device=device)
    go = torch.zeros(n, dtype=torch.int64, device=device)
    sl = np.array([len(r[0]) for r in rows], dtype=np.int64)
    dl = np.array([len(r[1]) for r in rows], dtype=np.int64)
    for i, (source, tokens, pointers, reject, inputs) in enumerate(rows):
        gx[i, :len(source)] = torch.tensor(source, dtype=torch.int64)
        gy[i, :len(inputs)] = torch.tensor(inputs, dtype=torch.int64)
        gt[i, :len(tokens)] = torch.tensor(tokens, dtype=torch.int64)
        gp[i, :len(tokens)] = torch.tensor([p if p >= 0 else -100 for p in pointers], dtype=torch.int64)
        go[i] = reject
    return gx, gy, gt, gp, go, sl, dl


def _table_batches(table, rng, size, torch, device, *, shuffle=True):
    gx, gy, gt, gp, go, sl, dl = table
    n = len(sl)
    keys = rng.permutation(n) if shuffle else np.arange(n)
    buckets = []
    for offset in range(0, len(keys), size * 10):
        local = sorted(keys[offset:offset + size * 10], key=lambda i: int(sl[i] + dl[i]))
        buckets.extend(local[start:start + size] for start in range(0, len(local), size))
    if shuffle:
        rng.shuffle(buckets)
    for ks in buckets:
        idx = torch.tensor(ks, dtype=torch.int64, device=device)
        lx, ly = int(sl[ks].max()), int(dl[ks].max())
        yield gx[idx, :lx], gy[idx, :ly], gt[idx, :ly], gp[idx, :ly], go[idx]


def probe_decode(model, vocab, snapshot, device, torch, count=16, cached_tables=None):
    """Cheap held-out signal: greedy exact match plus teacher-forced pointer accuracy."""
    model.eval()
    out = {}
    for name in ("unseen_entity_copy", "compositional_depth"):
        rows = snapshot[name]
        sample = rows[::max(1, len(rows) // count)][:count]
        hits = 0
        for row in sample:
            grammar = greedy_torch(model, vocab, row, device, torch)
            hits += grammar is not None and canonical(grammar.result()) == canonical(row.dag())
        pointer_hits = pointer_total = 0
        rng = np.random.default_rng(285)
        table = cached_tables[name] if cached_tables is not None else _gpu_table(load_rows(rows, vocab), torch, device)
        with torch.no_grad():
            for x, y, _target, ptr, _reject in _table_batches(table, rng, 64, torch, device, shuffle=False):
                predicted = model(x, y)[1].argmax(-1)
                mask = ptr >= 0
                pointer_hits += int((predicted[mask] == ptr[mask]).sum())
                pointer_total += int(mask.sum())
        out[name] = {"exact": round(hits / max(1, len(sample)), 4),
                     "pointer": round(pointer_hits / max(1, pointer_total), 4)}
    return out


def train(args, torch):
    from torch.nn import functional as F

    snapshot = build_dataset(args.mind_dir)
    audit = leakage(snapshot)
    if any(audit.values()):
        raise RuntimeError(f"SCFG split leakage: {audit}")
    vocab_texts = [context_prefix(row.context) + " " + row.utterance
                   for row in snapshot["train"]]
    vocab = Vocabulary.train(vocab_texts[:10000], SYMBOLS)
    VOCAB_CACHE.source = vocab.source
    oracle = oracle_grammar(snapshot["train"] + snapshot["val"]
                            + snapshot["paraphrase_acoustic"]
                            + snapshot["unseen_entity_copy"]
                            + snapshot["compositional_depth"])
    print(json.dumps({"oracle_grammar": oracle}), flush=True)
    if oracle["rejected"]:
        raise RuntimeError(f"Oracle grammar rejected gold transitions: {oracle}")
    train_rows, val_rows = [load_rows(snapshot[name], vocab) for name in ("train", "val")]
    device = torch.device(args.device)
    train_table = _gpu_table(train_rows, torch, device)
    val_table = _gpu_table(val_rows, torch, device)
    probe_tables = {name: _gpu_table(load_rows(snapshot[name], vocab), torch, device)
                    for name in ("unseen_entity_copy", "compositional_depth")}
    model = build_network(torch, vocab.size).to(device=device, dtype=torch.float32)
    adam_kw = {"fused": True} if device.type == "cuda" else {"foreach": False}
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01, **adam_kw)
    rng = np.random.default_rng(args.seed)
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    best, best_key = None, None
    decision_weight = torch.tensor([
        6.0 if token.startswith("OP_") else
        3.0 if token in {"ABSTAIN", "EOS", "NONE", "COPY_START"}
        or token.startswith(("REF_", "$")) else 0.5 for token in SYMBOLS
    ], dtype=torch.float32, device=device)
    exposure_weight = torch.tensor([1.0, 3.0], dtype=torch.float32, device=device)

    def loss(x, y, target, ptr, reject, *, measure=False):
        tokens, pointers, novelty, confidence = model(x, y)
        flat = target.reshape(-1)
        valid = flat >= 0
        token_loss = F.cross_entropy(tokens.reshape(-1, tokens.shape[-1]), flat, ignore_index=-100,
                                     reduction="none")
        importance = decision_weight[flat.clamp(min=0)] * valid
        grammar_loss = (token_loss * importance).sum() / importance.sum().clamp(min=1)
        pointer_mask = ptr >= 0
        pointer_loss = F.cross_entropy(pointers.reshape(-1, pointers.shape[-1]), ptr.reshape(-1),
                                       ignore_index=-100, reduction="sum")
        pointer_loss = pointer_loss / pointer_mask.sum().clamp(min=1)
        novelty_loss = F.cross_entropy(novelty, reject, weight=exposure_weight)
        first_is_correct = ((tokens[:, 1].detach().argmax(-1) == target[:, 1]) | (reject == 1)).float()
        trust_loss = F.binary_cross_entropy_with_logits(confidence, first_is_correct)
        total = grammar_loss + args.pointer_weight * pointer_loss + .65 * novelty_loss + .15 * trust_loss
        if measure:
            return total, float(grammar_loss), float(pointer_loss)
        return total

    steps_per_epoch = math.ceil(len(train_rows) / args.batch)
    total_steps = steps_per_epoch * args.epochs
    warmup = max(1, int(.06 * total_steps))
    step = 0
    use_foreach_clip = device.type == "cuda"
    for epoch in range(args.epochs):
        model.train()
        for batch in _table_batches(train_table, rng, args.batch, torch, device):
            for group in optimizer.param_groups:
                group["lr"] = schedule(step, total_steps, warmup, args.lr)
            optimizer.zero_grad(set_to_none=True)
            value = loss(*batch)
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0,
                                           error_if_nonfinite=not use_foreach_clip,
                                           foreach=use_foreach_clip)
            optimizer.step()
            step += 1
        model.eval()
        with torch.no_grad():
            measured = [loss(*batch, measure=True)[1:] for batch in
                        _table_batches(val_table, rng, args.batch, torch, device, shuffle=False)]
        grammar_val = sum(item[0] for item in measured) / len(measured)
        pointer_val = sum(item[1] for item in measured) / len(measured)
        score = grammar_val + args.pointer_weight * pointer_val
        print(f"Epoch {epoch + 1} grammar={grammar_val:.4f} pointer={pointer_val:.4f} "
              f"score={score:.4f} elapsed={time.perf_counter()-started:.2f}s", flush=True)
        if (epoch + 1) >= args.epochs // 2 and ((epoch + 1) % args.probe_every == 0 or epoch + 1 == args.epochs):
            probe = probe_decode(model, vocab, snapshot, device, torch, cached_tables=probe_tables)
            probe["val"] = {"exact": round(sample_exact(
                model, vocab, snapshot["val"], device, torch, count=len(snapshot["val"])), 4)}
            print(json.dumps({"epoch": epoch + 1, "probe_exact": probe}), flush=True)
            key = (probe["val"]["exact"], -grammar_val)
            if best_key is None or key > best_key:
                best_key = key
                best = {name: value.detach().cpu().clone()
                        for name, value in model.state_dict().items()}

    if device.type == "cuda":
        torch.cuda.synchronize()
    duration = time.perf_counter() - started
    vram = torch.cuda.max_memory_allocated() / 1048576 if device.type == "cuda" else 0
    if best is None:
        best = {name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()}
    model.load_state_dict(best)
    final_probe = probe_decode(model, vocab, snapshot, device, torch, count=32, cached_tables=probe_tables)
    witnesses = []
    model.eval()
    with torch.no_grad():
        for row in snapshot["val"][::max(1, len(snapshot["val"])//16)][:16]:
            source = vocab.source(row.utterance, context_prefix(row.context))
            dst = decoder_inputs(vocab, target_tokens(row, source))
            outputs = model(torch.tensor([list(source.ids)], device=device),
                            torch.tensor([dst], device=device))
            witnesses.append({"source": list(source.ids), "target": dst,
                              "outputs": [value[0].cpu().tolist() for value in outputs]})
    digest = save_artifact(model, vocab, args.output, duration=duration, vram=vram,
                           device_name=(torch.cuda.get_device_name() if device.type == "cuda" else
                                        args.device),
                           torch_version=torch.__version__, train_n=len(train_rows),
                           val_n=len(val_rows), epochs=args.epochs, seed=args.seed,
                           witnesses=witnesses, benchmark_sha256=frozen_hash(snapshot))
    print(json.dumps({"weights_sha256": digest, "train_seconds": duration, "peak_vram_mib": vram,
                      "train_n": len(train_rows), "val_n": len(val_rows),
                      "best_val_exact": best_key[0] if best_key else None,
                      "best_val_grammar": -best_key[1] if best_key else None,
                      "probe_exact": final_probe}), flush=True)
    return 0


def pick_diverse(examples, count, seed=285):
    """Round-robin over single-step, 2/3/4-step, context, repair and entity copies."""
    buckets = {name: [] for name in
               ("repair", "chain4", "chain3", "chain2", "entity_single", "plain_single")}

    def bucket(row):
        text = row.utterance.casefold()
        if ", wait no," in text or "— sorry" in text or "— sorry" in row.utterance:
            return "repair"
        if len(row.actions) >= 4:
            return "chain4"
        if len(row.actions) == 3:
            return "chain3"
        if len(row.actions) == 2:
            return "chain2"
        if any(value.startswith(("Tamarind", "my_weird_script", "dropbox_", "verify_auburn"))
               for _, args in row.actions for value in args.values()):
            return "entity_single"
        return "plain_single"

    for row in examples:
        buckets[bucket(row)].append(row)
    order = ("repair", "chain4", "chain3", "chain2", "entity_single", "plain_single")
    picked, cursor = [], {name: 0 for name in order}
    while len(picked) < count and any(cursor[name] < len(buckets[name]) for name in order):
        for name in order:
            if len(picked) >= count:
                break
            if cursor[name] < len(buckets[name]):
                picked.append(buckets[name][cursor[name]])
                cursor[name] += 1
    return picked


def overfit(args, torch):
    """Fail-fast: 64 diverse examples must reach >=98% exact match on both decoders."""
    from torch.nn import functional as F
    from xaip_bridge.cortex_v2_runtime import CortexV2

    snapshot = build_dataset(args.mind_dir)
    vocab = Vocabulary.train((context_prefix(row.context) + " " + row.utterance
                              for row in snapshot["train"][:6000]), SYMBOLS)
    VOCAB_CACHE.source = vocab.source
    examples = pick_diverse(snapshot["train"], args.overfit_sanity)
    rows = load_rows(examples, vocab)
    device = torch.device(args.device)
    model = build_network(torch, vocab.size).to(device=device, dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01, foreach=False)
    rng = np.random.default_rng(args.seed)
    decision_weight = torch.tensor([
        6.0 if token.startswith("OP_") else
        3.0 if token in {"ABSTAIN", "EOS", "NONE", "COPY_START"}
        or token.startswith(("REF_", "$")) else 0.5 for token in SYMBOLS
    ], dtype=torch.float32, device=device)
    exposure_weight = torch.tensor([1.0, 3.0], dtype=torch.float32, device=device)

    def loss(x, y, target, ptr, reject):
        tokens, pointers, novelty, confidence = model(x, y)
        flat = target.reshape(-1)
        valid = flat >= 0
        token_loss = F.cross_entropy(tokens.reshape(-1, tokens.shape[-1]), flat, ignore_index=-100,
                                     reduction="none")
        importance = decision_weight[flat.clamp(min=0)] * valid
        grammar_loss = (token_loss * importance).sum() / importance.sum().clamp(min=1)
        pointer_mask = ptr >= 0
        pointer_loss = F.cross_entropy(pointers.reshape(-1, pointers.shape[-1]), ptr.reshape(-1),
                                       ignore_index=-100, reduction="sum")
        pointer_loss = pointer_loss / pointer_mask.sum().clamp(min=1)
        novelty_loss = F.cross_entropy(novelty, reject, weight=exposure_weight)
        first_is_correct = ((tokens[:, 1].detach().argmax(-1) == target[:, 1]) | (reject == 1)).float()
        trust_loss = F.binary_cross_entropy_with_logits(confidence, first_is_correct)
        return grammar_loss + args.pointer_weight * pointer_loss + .65 * novelty_loss + .15 * trust_loss

    started = time.perf_counter()
    steps = args.overfit_steps
    warmup = max(1, steps // 10)
    step = 0
    while step < steps:
        model.train()
        for batch in batches(rows, rng, min(args.batch, len(rows)), torch, device):
            if step >= steps:
                break
            for group in optimizer.param_groups:
                group["lr"] = schedule(step, steps, warmup, args.lr)
            optimizer.zero_grad(set_to_none=True)
            value = loss(*batch)
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True,
                                           foreach=False)
            optimizer.step()
            step += 1
    model.eval()
    torch_hits = 0
    torch_misses = []
    for row in examples:
        grammar = greedy_torch(model, vocab, row, device, torch)
        gold = canonical(row.dag())
        got = canonical(grammar.result()) if grammar is not None else None
        torch_hits += got == gold
        if got != gold:
            torch_misses.append({"utterance": row.utterance, "gold": gold, "torch": got})
    with tempfile.TemporaryDirectory(prefix="overfit-", dir=args.mind_dir) as tmp:
        output = Path(tmp) / "candidate"
        save_artifact(model, vocab, output, duration=time.perf_counter() - started, vram=0,
                      device_name=args.device, torch_version=torch.__version__,
                      train_n=len(rows), val_n=0, epochs=1, seed=args.seed, witnesses=[],
                      benchmark_sha256=frozen_hash(snapshot))
        runtime = CortexV2(output)
        numpy_hits = 0
        numpy_misses = []
        for row in examples:
            prediction = runtime.predict(row.utterance, row.context, check_thresholds=False)
            gold = canonical(row.dag())
            got = canonical(prediction.plan) if prediction.plan is not None else None
            numpy_hits += got == gold
            if got != gold:
                numpy_misses.append({"utterance": row.utterance, "gold": gold, "numpy": got})
    report = {"n": len(examples), "steps": steps, "torch_exact": torch_hits,
              "numpy_exact": numpy_hits,
              "torch_rate": torch_hits / len(examples), "numpy_rate": numpy_hits / len(examples),
              "wall_s": time.perf_counter() - started,
              "torch_misses": torch_misses[:5], "numpy_misses": numpy_misses[:5],
              "oracle": oracle_grammar(snapshot["train"] + snapshot["val"]
                                       + snapshot["paraphrase_acoustic"]
                                       + snapshot["unseen_entity_copy"]
                                       + snapshot["compositional_depth"])}
    print(json.dumps(report), flush=True)
    ok = min(torch_hits, numpy_hits) >= math.ceil(.98 * len(examples))
    return 0 if ok else 3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mind-dir", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--seed", type=int, default=285)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=6.5e-4)
    parser.add_argument("--pointer-weight", type=float, default=2.0)
    parser.add_argument("--overfit-sanity", type=int, default=0, metavar="N")
    parser.add_argument("--overfit-steps", type=int, default=180)
    parser.add_argument("--probe-every", type=int, default=15)
    args = parser.parse_args()
    if overlaps_kernel(args.mind_dir) or (args.output and overlaps_kernel(args.output)):
        parser.error("Training requires Ring 1 storage.")
    if not args.overfit_sanity and (args.output is None or args.epochs < 1):
        parser.error("Full training needs --output and at least one epoch.")

    def offline(event, _args):
        if event in {"socket.connect", "socket.getaddrinfo", "socket.bind", "socket.sendto"}:
            raise RuntimeError("Training is offline")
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
    if args.overfit_sanity:
        return overfit(args, torch)
    return train(args, torch)


if __name__ == "__main__":
    raise SystemExit(main())
