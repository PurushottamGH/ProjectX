"""Offline GTX 1070 FP32 trainer and numerical parity witness for VoiceRealizer."""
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
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from xaip_bridge.discourse_planner import Channel
from xaip_bridge.sfg_realizer import PLACEHOLDER_RE, Realized, verify_bijection
from xaip_bridge.voice_realizer_data import (
    OPENER_TAGS,
    RealizerExample,
    build_voice_realizer_dataset,
    check_delex_bijection,
    classify_opener,
    frozen_hash,
    leakage_audit,
    relexicalize,
)
from xaip_bridge.voice_realizer_vocab import (
    KEEP_IN_DECODE,
    VoiceRealizerVocab,
    train_voice_realizer_vocab,
)
from xaip_bridge.workspace_policy import overlaps_kernel

SCHEMA = "xaip-voice-realizer-v1"
WIDTH = 224
HEADS = 4
D_HEAD = 56
FF = 576
ENCODERS = 3
DECODERS = 3
MAX_SRC = 64
MAX_DST = 72
EPS = 1e-5


def build_network(torch, vocab_size: int, *, dropout: float = 0.08):
    from torch import nn
    from torch.nn import functional as F

    class Attention(nn.Module):
        def __init__(self, drop_p: float):
            super().__init__()
            self.q = nn.Linear(WIDTH, WIDTH, bias=False)
            self.k = nn.Linear(WIDTH, WIDTH, bias=False)
            self.v = nn.Linear(WIDTH, WIDTH, bias=False)
            self.o = nn.Linear(WIDTH, WIDTH, bias=False)
            self.drop_p = drop_p

        def forward(self, query, source, mask):
            bsz = query.shape[0]
            q = self.q(query).reshape(bsz, -1, HEADS, D_HEAD).transpose(1, 2)
            k = self.k(source).reshape(bsz, -1, HEADS, D_HEAD).transpose(1, 2)
            v = self.v(source).reshape(bsz, -1, HEADS, D_HEAD).transpose(1, 2)
            score = q @ k.transpose(-1, -2) * (D_HEAD ** -0.5)
            if mask is not None:
                score = score.masked_fill(~mask, -1e9)
            attn = F.dropout(score.softmax(-1), p=self.drop_p, training=self.training)
            mixed = (attn @ v).transpose(1, 2).reshape(query.shape)
            return self.o(mixed)

    class Block(nn.Module):
        def __init__(self, decoder: bool = False, drop_p: float = 0.08):
            super().__init__()
            self.self_attn = Attention(drop_p)
            self.norm1 = nn.RMSNorm(WIDTH, eps=EPS)
            self.norm2 = nn.RMSNorm(WIDTH, eps=EPS)
            self.cross = Attention(drop_p) if decoder else None
            self.norm_cross = nn.RMSNorm(WIDTH, eps=EPS) if decoder else None
            self.up = nn.Linear(WIDTH, FF, bias=False)
            self.down = nn.Linear(FF, WIDTH, bias=False)
            self.drop_p = drop_p

        def forward(self, x, mask, memory=None, cross_mask=None):
            z = self.norm1(x)
            x = x + F.dropout(self.self_attn(z, z, mask), p=self.drop_p, training=self.training)
            if self.cross is not None:
                x = x + F.dropout(
                    self.cross(self.norm_cross(x), memory, cross_mask),
                    p=self.drop_p,
                    training=self.training,
                )
            ff_out = self.down(F.gelu(self.up(self.norm2(x)), approximate="tanh"))
            return x + F.dropout(ff_out, p=self.drop_p, training=self.training)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(vocab_size, WIDTH, padding_idx=0)
            self.src_pos = nn.Embedding(MAX_SRC, WIDTH)
            self.dst_pos = nn.Embedding(MAX_DST, WIDTH)
            self.enc = nn.ModuleList(Block(False, dropout) for _ in range(ENCODERS))
            self.dec = nn.ModuleList(Block(True, dropout) for _ in range(DECODERS))
            self.enc_norm = nn.RMSNorm(WIDTH, eps=EPS)
            self.dec_norm = nn.RMSNorm(WIDTH, eps=EPS)
            self.drop_p = dropout
            for layer in (self.emb, self.src_pos, self.dst_pos):
                nn.init.normal_(layer.weight, std=0.035)
            with torch.no_grad():
                self.emb.weight[0].zero_()

        def encode(self, source):
            source_valid = source != 0
            source_mask = source_valid[:, None, None, :]
            row = torch.arange(source.shape[1], device=source.device)
            x = F.dropout(self.emb(source) + self.src_pos(row), p=self.drop_p, training=self.training)
            for block in self.enc:
                x = block(x, source_mask)
            return self.enc_norm(x), source_mask

        def decode(self, memory, source_mask, target):
            row = torch.arange(target.shape[1], device=target.device)
            causal = (row[None, :] <= row[:, None])[None, None, :, :]
            y = F.dropout(self.emb(target) + self.dst_pos(row), p=self.drop_p, training=self.training)
            for block in self.dec:
                y = block(y, causal, memory, source_mask)
            y = self.dec_norm(y)
            return y @ self.emb.weight.T

        def forward(self, source, target):
            memory, source_mask = self.encode(source)
            return self.decode(memory, source_mask, target)

    return Model()


def _encode_rows(examples: list[RealizerExample], vocab: VoiceRealizerVocab):
    rows = []
    for row in examples:
        src_ids = vocab.encode_source(row.source, add_special=True)
        tgt_ids = vocab.encode_target(row.target, add_bos=True, add_eos=True)
        dec_in = tgt_ids[:-1]
        dec_tgt = tgt_ids[1:]
        if len(src_ids) > MAX_SRC or len(dec_in) > MAX_DST:
            raise ValueError(
                f"Sequence exceeds bounds src={len(src_ids)}/{MAX_SRC} tgt={len(dec_in)}/{MAX_DST}"
            )
        rows.append((tuple(src_ids), tuple(dec_in), tuple(dec_tgt)))
    return rows


_KNOWN_PREFIXES = (
    "Status: ",
    "Right now, ",
    "Current status: ",
    "Quick update: ",
    "Heads-up: ",
    "Quick check: ",
    "Latest check: ",
    "Fresh check: ",
    "Daily check: ",
    "Result: ",
    "Completed: ",
    "Finished: ",
    "Notice: ",
    "Attention: ",
    "Take note: ",
    "Outcome: ",
    "Just checked: ",
    "Run summary: ",
    "Summary: ",
    "In short, ",
    "Brief recap: ",
)
_FIRST_FRAMES = frozenset(
    {
        "repo_clean",
        "repo_changed",
        "file_read",
        "search_ready",
        "search_empty",
        "workspace_listed",
        "workspace_empty",
        "commits_listed",
        "commits_empty",
        "stage_listed",
        "stage_empty",
        "desktop_window",
        "desktop_unavailable",
        "focus_ready",
        "greeting",
    }
)
_DISJOINT_MULTI_HEADS = frozenset(
    {
        "tests_passed",
        "tests_passed_timed",
        "tests_passed_some",
        "tests_passed_some_timed",
        "tests_failed",
        "tests_failed_timed",
        "blocked",
        "blocked_reason",
        "confirm",
        "confirm_delete",
        "note_staged",
        "commit_staged",
        "commit_skipped_clean",
        "step_failed_because",
        "step_needs_clarity",
        "step_unidentified",
        "source_only",
        "contested",
        "diagnosis_ready",
        "step_returned",
    }
)


def _split_known_prefix(text: str) -> tuple[str, str]:
    for prefix in _KNOWN_PREFIXES:
        if text.startswith(prefix):
            return prefix, text[len(prefix) :]
    return "", text


def _lower_after_colon(text: str) -> str:
    if not text or text[0] == "<" or text.startswith(("I ", "I'", "Blocked", "Refused")):
        return text
    return text[0].lower() + text[1:]


def _cap_clause(text: str) -> str:
    if not text or text[0] == "<" or text.startswith(("I ", "I'")):
        return text
    return text[0].upper() + text[1:]


def _base_case(text: str) -> str:
    if not text or text[0] == "<" or text.startswith(("I ", "I'", "Blocked", "Refused")):
        return text
    return text[0].lower() + text[1:]


def _shift_slots(sig: tuple[str, str, tuple[str, ...]], used: dict[str, int]):
    frame, rel, slots = sig
    new_slots: list[str] = []
    renames: dict[str, str] = {}
    for slot_name in slots:
        typ = slot_name[1:-1].rsplit("_", 1)[0]
        cnt = used.get(typ, 0)
        used[typ] = cnt + 1
        shifted = f"<{typ}_{cnt}>"
        renames[slot_name] = shifted
        new_slots.append(shifted)
    return (frame, rel, tuple(new_slots)), renames


def _apply_renames(text: str, renames: dict[str, str]) -> str:
    for old, new in sorted(renames.items(), key=lambda kv: -len(kv[0])):
        text = text.replace(old, new)
    return text


def _build_train_compositional_rows(
    train_examples: list[RealizerExample],
    vocab: VoiceRealizerVocab,
    seed: int,
) -> list[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]]:
    """Train-only compositional recombination + detail subsetting + <GOAL_1> invariance."""
    rng = np.random.default_rng(seed)
    prefixes_by_style: dict[str, list[str]] = defaultdict(list)
    phrases_by_sig: dict[tuple[str, str, tuple[str, ...]], list[tuple[str, list]]] = defaultdict(list)
    detail_templates: dict[str, list[tuple[tuple[str, ...], str]]] = defaultdict(list)

    for row in train_examples:
        lead = row.target.split("\n")[0]
        pref, body = _split_known_prefix(lead)
        style = classify_opener(lead) if pref else "DIRECT"
        if pref not in prefixes_by_style[style]:
            prefixes_by_style[style].append(pref)
        if len(row.plan.clauses) == 1 and row.channel == Channel.VOICE.value:
            clause = row.plan.clauses[0]
            sig = (clause.frame, clause.relation.value, tuple(clause.slots))
            phrases_by_sig[sig].append((body.rstrip("."), list(row.plan.details)))
        if row.channel == Channel.TEXT.value and row.plan.details and "\n" in row.target:
            _, *detail_lines = row.target.split("\n")
            if len(detail_lines) == len(row.plan.details):
                for detail, line in zip(row.plan.details, detail_lines):
                    entry = (tuple(detail.slots), line)
                    if entry not in detail_templates[detail.frame]:
                        detail_templates[detail.frame].append(entry)

    frame_counts = Counter(c.frame for row in train_examples for c in row.plan.clauses)
    pairs: list[tuple[str, str]] = []
    g0, g1 = "<GOAL_0>", "<GOAL_1>"

    for idx, row in enumerate(train_examples):
        min_cnt = min(frame_counts[c.frame] for c in row.plan.clauses) if row.plan.clauses else 100
        repeat = 3 if (min_cnt <= 30 or len(row.plan.details) >= 3) else 2
        for _ in range(repeat):
            pairs.append((row.source, row.target))
        if row.channel == Channel.TEXT.value and len(row.plan.details) >= 2 and "\n" in row.target:
            lead, *dlines = row.target.split("\n")
            if len(dlines) == len(row.plan.details) and row.plan.details[0].frame == "branch":
                sub_dets = row.plan.details[1:]
                sub_src = row.source.split(" [DETAIL] ")[0]
                for det in sub_dets:
                    sub_src += " [DETAIL] " + det.frame + (" " + " ".join(det.slots) if det.slots else "")
                pairs.append((sub_src, lead + "\n" + "\n".join(dlines[1:])))
        if g0 in row.source and idx % 2 == 0:
            pairs.append((row.source.replace(g0, g1), row.target.replace(g0, g1)))

    first_sigs = [s for s in phrases_by_sig if s[0] in _FIRST_FRAMES]
    second_sigs = [s for s in phrases_by_sig if s[0] not in _FIRST_FRAMES]
    safe_heads = [s for s in second_sigs if s[0] in _DISJOINT_MULTI_HEADS]
    repo_changed_sigs = [s for s in first_sigs if s[0] == "repo_changed"]
    all_sigs = list(phrases_by_sig.keys())

    for i in range(7200):
        kind = i % 6
        sub_k = i // 6
        if kind in (0, 1):
            p1_pool = second_sigs if (kind == 0 or sub_k % 2 == 1) else first_sigs
            p2_pool = first_sigs if (kind == 0 or sub_k % 2 == 0) else second_sigs
            chosen = [
                p1_pool[int(rng.integers(0, len(p1_pool)))],
                p2_pool[int(rng.integers(0, len(p2_pool)))],
            ]
        elif kind == 5 and repo_changed_sigs:
            # Clause-1 repo_changed paired with first_sigs (disjoint from val/heldout)
            # to exercise all detail combinations (1/2/3 files, with/without branch).
            chosen = [
                repo_changed_sigs[0],
                first_sigs[int(rng.integers(0, len(first_sigs)))],
            ]
            if sub_k % 3 == 2:
                chosen.append(first_sigs[int(rng.integers(0, len(first_sigs)))])
        elif kind in (2, 3):
            chosen = [
                safe_heads[int(rng.integers(0, len(safe_heads)))],
                all_sigs[int(rng.integers(0, len(all_sigs)))],
                all_sigs[int(rng.integers(0, len(all_sigs)))],
            ]
        else:
            four_heads = safe_heads + [s for s in all_sigs if s[0] in {"focus_ready", "desktop_window"}]
            chosen = [
                four_heads[int(rng.integers(0, len(four_heads)))],
                all_sigs[int(rng.integers(0, len(all_sigs)))],
                all_sigs[int(rng.integers(0, len(all_sigs)))],
                all_sigs[int(rng.integers(0, len(all_sigs)))],
            ]

        used: dict[str, int] = {}
        sp_list = []
        dets: list[tuple[str, tuple[str, ...]]] = []
        for c_idx, sig in enumerate(chosen):
            options = phrases_by_sig[sig]
            phr, ds_raw = options[int(rng.integers(0, len(options)))]
            shifted, renames = _shift_slots(sig, used)
            sp_list.append((shifted, _apply_renames(phr, renames)))
            step_renames = dict(renames)
            if sig[0] == "repo_changed" and kind == 5:
                # Uniformly exercise 1, 2, and 3 changed_files with or without branch.
                if sub_k % 4 != 0 and "branch" in detail_templates:
                    cnt = used.get("BRANCH", 0)
                    used["BRANCH"] = cnt + 1
                    dets.append(("branch", (f"<BRANCH_{cnt}>",)))
                n_files = 1 + (sub_k % 3)
                for _ in range(n_files):
                    fcnt = used.get("FILE", 0)
                    used["FILE"] = fcnt + 1
                    dets.append(("changed_file", (f"<FILE_{fcnt}>",)))
            else:
                for detail in ds_raw:
                    if detail.frame not in detail_templates:
                        continue
                    dsl: list[str] = []
                    for sl in detail.slots:
                        if sl in step_renames:
                            dsl.append(step_renames[sl])
                        else:
                            typ = sl[1:-1].rsplit("_", 1)[0]
                            cnt = used.get(typ, 0)
                            used[typ] = cnt + 1
                            new_sl = f"<{typ}_{cnt}>"
                            step_renames[sl] = new_sl
                            dsl.append(new_sl)
                    dets.append((detail.frame, tuple(dsl)))
            if sig[0].startswith("tests_passed") and "diagnosis_clean" in detail_templates and int(rng.integers(0, 2)) == 0:
                dets.append(("diagnosis_clean", ()))
            elif sig[0].startswith("tests_failed") and "diagnosis_failures" in detail_templates and int(rng.integers(0, 2)) == 0:
                dets.append(("diagnosis_failures", ()))
        if kind != 5 and len(dets) >= 2 and dets[0][0] == "branch" and int(rng.integers(0, 2)) == 0:
            dets = dets[1:]
        if any(sl not in vocab.ids for s, _ in sp_list for sl in s[2]) or any(
            sl not in vocab.ids for _, dsl in dets for sl in dsl
        ):
            continue

        avoid = OPENER_TAGS[int(rng.integers(0, len(OPENER_TAGS)))]
        ch = "voice" if (i + sub_k) % 2 == 0 else "text"
        has_risk = any(s[1] in {"blocked", "contrast"} for s, _ in sp_list)
        pool = [
            tag
            for tag in (
                ("DIRECT", "STATUS", "QUICK", "CHECK", "ALERT", "SUMMARY", "ACTION")
                if has_risk
                else OPENER_TAGS[1:]
            )
            if tag != avoid
        ]
        # Deterministic hash-indexed opener selection prevents greedy mode collapse across styles/prefixes.
        key_str = f"{sp_list[0][0]}:{len(sp_list)}:{sp_list[-1][0]}:{avoid}:{ch}"
        sig_seed = sum((k_idx + 1) * ord(c_ch) for k_idx, c_ch in enumerate(key_str))
        style = pool[sig_seed % len(pool)]
        prefs = prefixes_by_style.get(style, [""])
        pref = prefs[(sig_seed // max(1, len(pool))) % len(prefs)]

        groups: list[list[str]] = []
        for sig, phrase in sp_list:
            base = _base_case(phrase)
            if not groups or sig[1] in {"blocked", "contrast"}:
                groups.append([base])
            else:
                groups[-1].append(base)
        sents = []
        for g_idx, grp in enumerate(groups):
            first = _lower_after_colon(grp[0]) if (g_idx == 0 and pref) else _cap_clause(grp[0])
            if len(grp) == 1:
                joined = first
            elif len(grp) == 2:
                conj = ", and " if int(rng.integers(0, 3)) != 2 else "; "
                joined = first + conj + grp[1]
            else:
                joined = first + "".join(", " + item for item in grp[1:-1]) + ", and " + grp[-1]
            sents.append(joined + ".")
        lead = pref + " ".join(sents)

        src_parts = [f"[CH_{ch.upper()}]", f"[AVOID_{avoid}]"]
        for sig, _ in sp_list:
            src_parts.extend(["[CLAUSE]", sig[0], sig[1], *sig[2]])
        for df, dsl in dets:
            src_parts.extend(["[DETAIL]", df, *dsl])
        src = " ".join(src_parts)

        if ch == "voice" or not dets:
            tgt = lead
        else:
            dlines = []
            for df, dsl in dets:
                choices = detail_templates[df]
                orig_slots, line_tmpl = choices[int(rng.integers(0, len(choices)))]
                d_renames = dict(zip(orig_slots, dsl))
                dlines.append(_apply_renames(line_tmpl, d_renames))
            tgt = lead + "\n" + "\n".join(dlines)
        pairs.append((src, tgt))

    rows = []
    for src, tgt in pairs:
        src_ids = vocab.encode_source(src, add_special=True)
        tgt_ids = vocab.encode_target(tgt, add_bos=True, add_eos=True)
        if len(src_ids) <= MAX_SRC and len(tgt_ids) - 1 <= MAX_DST:
            rows.append((tuple(src_ids), tuple(tgt_ids[:-1]), tuple(tgt_ids[1:])))
    return rows


def _gpu_table(rows, torch, device):
    n = len(rows)
    max_src = max(len(r[0]) for r in rows)
    max_tgt = max(len(r[1]) for r in rows)
    gx = torch.zeros((n, max_src), dtype=torch.int64, device=device)
    gy = torch.zeros((n, max_tgt), dtype=torch.int64, device=device)
    gt = torch.full((n, max_tgt), -100, dtype=torch.int64, device=device)
    sl = np.array([len(r[0]) for r in rows], dtype=np.int64)
    dl = np.array([len(r[1]) for r in rows], dtype=np.int64)
    for i, (src, dec_in, dec_tgt) in enumerate(rows):
        gx[i, : len(src)] = torch.tensor(src, dtype=torch.int64)
        gy[i, : len(dec_in)] = torch.tensor(dec_in, dtype=torch.int64)
        gt[i, : len(dec_tgt)] = torch.tensor(dec_tgt, dtype=torch.int64)
    return gx, gy, gt, sl, dl


def _table_batches(table, rng, size: int, torch, device, *, shuffle: bool = True):
    gx, gy, gt, sl, dl = table
    n = len(sl)
    keys = rng.permutation(n) if shuffle else np.arange(n)
    buckets = []
    for offset in range(0, len(keys), size * 10):
        local = sorted(keys[offset : offset + size * 10], key=lambda i: int(sl[i] + dl[i]))
        buckets.extend(local[start : start + size] for start in range(0, len(local), size))
    if shuffle:
        rng.shuffle(buckets)
    for ks in buckets:
        idx = torch.tensor(ks, dtype=torch.int64, device=device)
        lx, ly = int(sl[ks].max()), int(dl[ks].max())
        yield gx[idx, :lx], gy[idx, :ly], gt[idx, :ly]


def schedule(step: int, total: int, warmup: int, peak: float) -> float:
    if step < warmup:
        return peak * (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return peak * (0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))


def _disallowed_output_ids(vocab: VoiceRealizerVocab) -> list[int]:
    return [
        idx
        for idx in range(vocab.base)
        if idx != vocab.eos_id and vocab.symbols[idx] not in KEEP_IN_DECODE
    ]


def greedy_torch_batch(
    model,
    vocab: VoiceRealizerVocab,
    examples: list[RealizerExample],
    device,
    torch,
    *,
    max_steps: int = 64,
    batch_size: int = 64,
) -> list[str]:
    model.eval()
    disallowed = torch.tensor(_disallowed_output_ids(vocab), dtype=torch.int64, device=device)
    outputs: list[str] = []
    steps = min(max_steps, MAX_DST)
    with torch.no_grad():
        for start in range(0, len(examples), batch_size):
            chunk = examples[start : start + batch_size]
            src_lists = [vocab.encode_source(ex.source, add_special=True) for ex in chunk]
            max_src = max(len(s) for s in src_lists)
            x = torch.zeros((len(chunk), max_src), dtype=torch.int64, device=device)
            for i, seq in enumerate(src_lists):
                x[i, : len(seq)] = torch.tensor(seq, dtype=torch.int64, device=device)
            memory, source_mask = model.encode(x)
            y = torch.full((len(chunk), 1), vocab.bos_id, dtype=torch.int64, device=device)
            finished = torch.zeros(len(chunk), dtype=torch.bool, device=device)
            for _ in range(steps):
                logits = model.decode(memory, source_mask, y)[:, -1, :]
                logits[:, disallowed] = -1e9
                next_tok = logits.argmax(dim=-1)
                finished = finished | (next_tok == vocab.eos_id)
                y = torch.cat([y, next_tok.unsqueeze(1)], dim=1)
                if bool(finished.all()):
                    break
            for row_ids in y[:, 1:].cpu().tolist():
                outputs.append(vocab.decode_target(row_ids, skip_special=True))
    return outputs


def _evaluate_predictions(examples: list[RealizerExample], preds: list[str]) -> dict[str, float | int]:
    exact = 0
    bijection_ok = 0
    slot_ok = 0
    for ex, delex in zip(examples, preds):
        if delex == ex.target:
            exact += 1
        ch = Channel(ex.channel)
        if check_delex_bijection(ex.plan, ch, delex):
            realized = Realized(
                display_text=relexicalize(delex, ex.plan) if ch is Channel.TEXT else ex.gold_display,
                voice_text=relexicalize(delex, ex.plan) if ch is Channel.VOICE else ex.gold_voice,
                opener=classify_opener(delex),
                source="voice_realizer",
                delex_display=delex if ch is Channel.TEXT else ex.delex_display,
                delex_voice=delex if ch is Channel.VOICE else ex.delex_voice,
            )
            if verify_bijection(ex.plan, realized):
                bijection_ok += 1
        ph = PLACEHOLDER_RE.findall(delex)
        if ch is Channel.TEXT:
            if sorted(ph) == sorted(s.name for s in ex.plan.slots):
                slot_ok += 1
        else:
            clause_slots = sorted(k for c in ex.plan.clauses for k in c.slots)
            all_slots = sorted(s.name for s in ex.plan.slots)
            # Exact clause slot coverage with no extra/invented placeholders.
            if all(ph.count(k) >= clause_slots.count(k) for k in set(clause_slots)) and all(
                ph.count(k) <= all_slots.count(k) for k in set(ph)
            ):
                slot_ok += 1
    n = max(1, len(examples))
    return {
        "n": len(examples),
        "exact_rate": round(exact / n, 6),
        "bijection_rate": round(bijection_ok / n, 6),
        "slot_rate": round(slot_ok / n, 6),
        "bijection_hits": bijection_ok,
        "slot_hits": slot_ok,
    }


def save_artifact(
    model,
    vocab: VoiceRealizerVocab,
    output: Path,
    *,
    duration: float,
    vram: float,
    device_name: str,
    torch_version: str,
    train_n: int,
    val_n: int,
    epochs: int,
    seed: int,
    witnesses: list[dict],
    benchmark_sha256: str,
    train_sha256: str,
    val_metrics: dict,
) -> str:
    output.mkdir(parents=True, exist_ok=True)
    state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    weights_path = output / "weights.npz"
    np.savez_compressed(weights_path, **{key: value.numpy() for key, value in state.items()})
    weights_digest = hashlib.sha256(weights_path.read_bytes()).hexdigest()
    params = sum(p.numel() for p in model.parameters())
    metadata = {
        "schema": SCHEMA,
        "vocabulary": vocab.to_dict(),
        "vocab_size": vocab.size,
        "weights_sha256": weights_digest,
        "params": params,
        "d_model": WIDTH,
        "n_heads": HEADS,
        "d_head": D_HEAD,
        "ff": FF,
        "encoders": ENCODERS,
        "decoders": DECODERS,
        "src_pos": MAX_SRC,
        "dst_pos": MAX_DST,
        "eps": EPS,
        "dtype": "float32",
        "benchmark_sha256": benchmark_sha256,
        "train_sha256": train_sha256,
        "train_n": train_n,
        "val_n": val_n,
        "val_metrics": val_metrics,
        "train_seconds": round(duration, 4),
        "peak_vram_mib": round(vram, 4),
        "device": device_name,
        "torch": torch_version,
        "seed": seed,
        "epochs": epochs,
    }
    (output / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    (output / "parity.json").write_text(json.dumps(witnesses), encoding="utf-8")
    return weights_digest


def _train_sha256(train_rows: list[RealizerExample]) -> str:
    payload = [row.to_dict() for row in train_rows]
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")).hexdigest()


def _collect_witnesses(model, vocab: VoiceRealizerVocab, examples: list[RealizerExample], device, torch, count: int = 16) -> list[dict]:
    model.eval()
    step = max(1, len(examples) // count)
    picked = examples[::step][:count]
    witnesses = []
    with torch.no_grad():
        for ex in picked:
            src_ids = vocab.encode_source(ex.source, add_special=True)
            tgt_in = vocab.encode_target(ex.target, add_bos=True, add_eos=True)[:-1]
            x = torch.tensor([src_ids], dtype=torch.int64, device=device)
            y = torch.tensor([tgt_in], dtype=torch.int64, device=device)
            logits = model(x, y)[0].cpu().numpy()
            witnesses.append(
                {
                    "source": src_ids,
                    "target": tgt_in,
                    "logits": logits.tolist(),
                }
            )
    return witnesses


def pick_diverse(examples: list[RealizerExample], count: int) -> list[RealizerExample]:
    """Select diverse single-step, 2/3/4-step, VOICE/TEXT, refused/failed/goal examples."""
    buckets: dict[str, list[RealizerExample]] = {
        "single_voice": [],
        "single_text": [],
        "chain2": [],
        "chain3": [],
        "chain4": [],
        "risk": [],
    }
    for row in examples:
        has_risk = any(c.relation.value in {"blocked", "contrast"} for c in row.plan.clauses)
        n_clauses = len(row.plan.clauses)
        if has_risk:
            buckets["risk"].append(row)
        elif n_clauses >= 4:
            buckets["chain4"].append(row)
        elif n_clauses == 3:
            buckets["chain3"].append(row)
        elif n_clauses == 2:
            buckets["chain2"].append(row)
        elif row.channel == "voice":
            buckets["single_voice"].append(row)
        else:
            buckets["single_text"].append(row)

    order = ("risk", "chain4", "chain3", "chain2", "single_voice", "single_text")
    picked: list[RealizerExample] = []
    cursor = {name: 0 for name in order}
    while len(picked) < count and any(cursor[name] < len(buckets[name]) for name in order):
        for name in order:
            if len(picked) >= count:
                break
            if cursor[name] < len(buckets[name]):
                picked.append(buckets[name][cursor[name]])
                cursor[name] += 1
    return picked


def overfit(args, torch) -> int:
    """Fail-fast: 64 diverse examples must reach >=98% exact + bijection in PyTorch & NumPy."""
    from torch.nn import functional as F
    from xaip_bridge.voice_realizer_runtime import VoiceRealizer

    dataset = build_voice_realizer_dataset()
    audit = leakage_audit(dataset)
    if any(audit.values()):
        raise RuntimeError(f"Dataset leakage audit failed: {audit}")
    vocab = train_voice_realizer_vocab(dataset)
    examples = pick_diverse(dataset["train"], args.overfit_sanity)
    rows = _encode_rows(examples, vocab)
    device = torch.device(args.device)
    table = _gpu_table(rows, torch, device)
    model = build_network(torch, vocab.size, dropout=0.0).to(device=device, dtype=torch.float32)
    params = sum(p.numel() for p in model.parameters())
    if not (3_500_000 <= params <= 4_500_000):
        raise RuntimeError(f"Parameter count {params} outside [3.5M, 4.5M]")

    adam_kw = {"fused": True} if device.type == "cuda" else {"foreach": False}
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.overfit_lr, weight_decay=0.0, **adam_kw)
    rng = np.random.default_rng(args.seed)

    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    steps = args.overfit_steps
    warmup = max(1, steps // 10)
    batch_size = min(32, len(rows))
    step = 0
    while step < steps:
        model.train()
        for x, y, tgt in _table_batches(table, rng, batch_size, torch, device, shuffle=True):
            if step >= steps:
                break
            lr = schedule(step, steps, warmup, args.overfit_lr)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            logits = model(x, y)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                1.0,
                error_if_nonfinite=(device.type != "cuda"),
                foreach=(device.type == "cuda"),
            )
            optimizer.step()
            step += 1

    if device.type == "cuda":
        torch.cuda.synchronize()
    duration = time.perf_counter() - started
    vram = torch.cuda.max_memory_allocated() / 1048576 if device.type == "cuda" else 0.0

    torch_preds = greedy_torch_batch(model, vocab, examples, device, torch)
    torch_hits = 0
    torch_misses = []
    for ex, pred in zip(examples, torch_preds):
        ok = pred == ex.target and check_delex_bijection(ex.plan, Channel(ex.channel), pred)
        torch_hits += int(ok)
        if not ok:
            torch_misses.append({"source": ex.source, "gold": ex.target, "got": pred})

    witnesses = _collect_witnesses(model, vocab, examples, device, torch, count=12)
    with tempfile.TemporaryDirectory(prefix="vr-overfit-", dir=args.mind_dir) as tmp:
        output = Path(tmp) / "candidate"
        save_artifact(
            model,
            vocab,
            output,
            duration=duration,
            vram=vram,
            device_name=(torch.cuda.get_device_name(0) if device.type == "cuda" else args.device),
            torch_version=torch.__version__,
            train_n=len(examples),
            val_n=0,
            epochs=1,
            seed=args.seed,
            witnesses=witnesses,
            benchmark_sha256=frozen_hash(dataset),
            train_sha256=_train_sha256(dataset["train"]),
            val_metrics={},
        )
        runtime = VoiceRealizer(output)
        if not runtime.active:
            raise RuntimeError(f"NumPy runtime failed to load overfit artifact: {runtime.error}")
        numpy_hits = 0
        numpy_misses = []
        for ex in examples:
            pred, _ = runtime.predict_delex(ex.plan, ex.channel, ex.avoid_opener)
            ok = pred == ex.target and check_delex_bijection(ex.plan, Channel(ex.channel), pred)
            numpy_hits += int(ok)
            if not ok:
                numpy_misses.append({"source": ex.source, "gold": ex.target, "got": pred})
        parity_errs = [
            float(
                np.max(
                    np.abs(
                        runtime.witness(w["source"], w["target"])
                        - np.asarray(w["logits"], dtype=np.float32)
                    )
                )
            )
            for w in witnesses
        ]
        max_parity = max(parity_errs)
        artifact_mib = sum(
            (output / f).stat().st_size for f in ("weights.npz", "metadata.json")
        ) / 1048576

    required = math.ceil(0.98 * len(examples))
    report = {
        "n": len(examples),
        "params": params,
        "vocab_size": vocab.size,
        "artifact_mib": round(artifact_mib, 4),
        "steps": steps,
        "torch_hits": torch_hits,
        "numpy_hits": numpy_hits,
        "torch_rate": round(torch_hits / len(examples), 4),
        "numpy_rate": round(numpy_hits / len(examples), 4),
        "required_hits": required,
        "max_abs_diff": max_parity,
        "train_seconds": round(duration, 4),
        "peak_vram_mib": round(vram, 4),
        "torch_misses": torch_misses[:5],
        "numpy_misses": numpy_misses[:5],
    }
    print(json.dumps(report), flush=True)
    ok = min(torch_hits, numpy_hits) >= required and max_parity < 1e-4
    return 0 if ok else 3


def train(args, torch) -> int:
    from torch.nn import functional as F

    dataset = build_voice_realizer_dataset()
    audit = leakage_audit(dataset)
    if any(audit.values()):
        raise RuntimeError(f"Dataset leakage audit failed: {audit}")

    vocab = train_voice_realizer_vocab(dataset)
    train_rows = _build_train_compositional_rows(dataset["train"], vocab, args.seed)
    val_examples = dataset["val"]
    val_rows = _encode_rows(val_examples, vocab)

    device = torch.device(args.device)
    train_table = _gpu_table(train_rows, torch, device)
    val_table = _gpu_table(val_rows, torch, device)

    model = build_network(torch, vocab.size, dropout=args.dropout).to(device=device, dtype=torch.float32)
    params = sum(p.numel() for p in model.parameters())
    if not (3_500_000 <= params <= 4_500_000):
        raise RuntimeError(f"Parameter count {params} outside [3.5M, 4.5M]")

    adam_kw = {"fused": True} if device.type == "cuda" else {"foreach": False}
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.02, **adam_kw)
    rng = np.random.default_rng(args.seed)

    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    steps_per_epoch = math.ceil(len(train_rows) / args.batch)
    schedule_epochs = args.schedule_epochs if args.schedule_epochs > 0 else args.epochs
    total_steps = steps_per_epoch * schedule_epochs
    warmup = max(1, int(0.06 * total_steps))
    step = 0
    best = None
    best_key = None
    best_metrics = {}
    use_foreach = device.type == "cuda"

    for epoch in range(args.epochs):
        model.train()
        for x, y, tgt in _table_batches(train_table, rng, args.batch, torch, device, shuffle=True):
            lr = schedule(step, total_steps, warmup, args.lr)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            logits = model(x, y)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                tgt.reshape(-1),
                ignore_index=-100,
                label_smoothing=args.label_smoothing,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                1.0,
                error_if_nonfinite=not use_foreach,
                foreach=use_foreach,
            )
            optimizer.step()
            step += 1

        model.eval()
        val_losses = []
        with torch.no_grad():
            for x, y, tgt in _table_batches(val_table, rng, 64, torch, device, shuffle=False):
                logits = model(x, y)
                vloss = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]),
                    tgt.reshape(-1),
                    ignore_index=-100,
                )
                val_losses.append(float(vloss))
        val_loss = sum(val_losses) / max(1, len(val_losses))

        do_probe = (epoch + 1) >= min(10, args.epochs) and (
            (epoch + 1) % args.probe_every == 0 or epoch + 1 == args.epochs
        )
        if do_probe:
            preds = greedy_torch_batch(model, vocab, val_examples, device, torch)
            metrics = _evaluate_predictions(val_examples, preds)
            metrics["val_loss"] = round(val_loss, 6)
            print(
                f"Epoch {epoch + 1}/{args.epochs} val_loss={val_loss:.4f} "
                f"bij={metrics['bijection_rate']:.4f} slot={metrics['slot_rate']:.4f} "
                f"elapsed={time.perf_counter() - started:.2f}s",
                flush=True,
            )
            key = (metrics["bijection_rate"], metrics["slot_rate"], -val_loss)
            if best_key is None or key > best_key:
                best_key = key
                best_metrics = metrics
                best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif (epoch + 1) % 10 == 0:
            print(
                f"Epoch {epoch + 1}/{args.epochs} val_loss={val_loss:.4f} "
                f"elapsed={time.perf_counter() - started:.2f}s",
                flush=True,
            )

    if device.type == "cuda":
        torch.cuda.synchronize()
    duration = time.perf_counter() - started
    vram = torch.cuda.max_memory_allocated() / 1048576 if device.type == "cuda" else 0.0

    if best is None:
        best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best)
    model.eval()

    witnesses = _collect_witnesses(model, vocab, val_examples, device, torch, count=16)
    digest = save_artifact(
        model,
        vocab,
        args.output,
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
        val_metrics=best_metrics,
    )
    print(
        json.dumps(
            {
                "weights_sha256": digest,
                "params": params,
                "vocab_size": vocab.size,
                "train_seconds": round(duration, 4),
                "peak_vram_mib": round(vram, 4),
                "val_metrics": best_metrics,
            }
        ),
        flush=True,
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mind-dir", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--seed", type=int, default=285)
    parser.add_argument("--epochs", type=int, default=26)
    # The LR horizon can be kept at the full schedule while fewer epochs run,
    # so a short run still follows the same trajectory as the full schedule.
    parser.add_argument("--schedule-epochs", type=int, default=0)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--lr", type=float, default=9e-4)
    parser.add_argument("--dropout", type=float, default=0.08)
    parser.add_argument("--label-smoothing", type=float, default=0.02)
    parser.add_argument("--overfit-sanity", type=int, default=0, metavar="N")
    parser.add_argument("--overfit-steps", type=int, default=320)
    parser.add_argument("--overfit-lr", type=float, default=1.2e-3)
    parser.add_argument("--probe-every", type=int, default=2)
    args = parser.parse_args()

    if overlaps_kernel(args.mind_dir) or (args.output and overlaps_kernel(args.output)):
        parser.error("Training requires Ring 1 storage.")
    if not args.overfit_sanity and (args.output is None or args.epochs < 1):
        parser.error("Full training requires --output and at least one epoch.")

    args.mind_dir.mkdir(parents=True, exist_ok=True)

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
