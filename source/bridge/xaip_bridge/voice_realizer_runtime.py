"""Pure NumPy FP32/INT8 runtime with incremental KV-cache for the neural voice/display realizer."""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import threading
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

from xaip_bridge.discourse_planner import Channel, ResponsePlan
from xaip_bridge.quant_engine import (
    QUANT_SCHEME,
    dequantize_slab,
    linear_int8,
    load_int8_weights,
    pin_single_thread_blas,
)
from xaip_bridge.sfg_realizer import (
    FRAMES,
    PLACEHOLDER_RE,
    Realized,
    agree_singular_counts,
    verify_bijection,
)
from xaip_bridge.voice_realizer_data import (
    OPENER_STYLES,
    OPENER_TAGS,
    _FRAME_TEMPLATES,
    _OPENER_PREFIXES,
    _clause_template_key,
    _lower_after_colon,
    check_delex_bijection,
    classify_opener,
    normalize_avoid_opener,
    relexicalize,
    serialize_plan,
)
from xaip_bridge.voice_realizer_vocab import KEEP_IN_DECODE, SPECIAL_SYMBOLS, VoiceRealizerVocab

SCHEMA = "xaip-voice-realizer-v1"
WIDTH = 224
HEADS = 4
D_HEAD = 56
FF = 576
ENCODERS = 3
DECODERS = 3
MAX_SRC = 64
MAX_DST = 72
MAX_ARTIFACT = 20 * 1024 * 1024
MAX_META_BYTES = 1024 * 1024

_EPS = np.float32(1e-5)
_INV_WIDTH = 1.0 / WIDTH
_GELU_K = np.float32(math.sqrt(2.0 / math.pi))
_GELU_C = np.float32(0.044715)
_HALF = np.float32(0.5)
_ONE = np.float32(1.0)
_SCALE = np.float32(D_HEAD**-0.5)
_NEG_INF = np.float32(-1e9)
_NON_QUANTIZED_2D = frozenset({"emb.weight", "src_pos.weight", "dst_pos.weight"})
_FILLER_PHRASES = tuple(
    sorted(
        {phrase.casefold() for values in _OPENER_PREFIXES.values() for phrase in values if phrase},
        key=len,
        reverse=True,
    )
)

_pin_single_thread_blas = pin_single_thread_blas


def _sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _norm2d(value: np.ndarray, weight: np.ndarray) -> np.ndarray:
    sq = value * value
    inv = _ONE / np.sqrt(sq.mean(axis=-1, keepdims=True) + _EPS)
    return value * inv * weight


def _norm1d(value: np.ndarray, weight: np.ndarray) -> np.ndarray:
    inv = np.float32(1.0 / math.sqrt(float(np.dot(value, value)) * _INV_WIDTH + 1e-5))
    return value * (weight * inv)


def _norm1d_into(value: np.ndarray, weight: np.ndarray, out: np.ndarray) -> np.ndarray:
    inv = np.float32(1.0 / math.sqrt(float(value @ value) * _INV_WIDTH + 1e-5))
    np.multiply(value, weight, out=out)
    out *= inv
    return out


def _gelu_inplace(x: np.ndarray, scratch: np.ndarray | None = None) -> np.ndarray:
    if scratch is None:
        t = x * x
    else:
        t = scratch
        np.multiply(x, x, out=t)
    t *= x
    t *= _GELU_C
    t += x
    t *= _GELU_K
    np.tanh(t, out=t)
    t += _ONE
    t *= _HALF
    x *= t
    return x


def _softmax2d(scores: np.ndarray) -> np.ndarray:
    centered = scores - scores.max(axis=-1, keepdims=True)
    np.exp(centered, out=centered)
    centered /= centered.sum(axis=-1, keepdims=True)
    return centered


def _shape(value: np.ndarray) -> np.ndarray:
    return value.reshape(-1, HEADS, D_HEAD).transpose(1, 0, 2)


def _attend2d(
    query: np.ndarray,
    keys: np.ndarray,
    vals: np.ndarray,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    scores = np.matmul(_shape(query), keys.transpose(0, 2, 1)) * _SCALE
    if mask is not None:
        scores = np.where(mask, scores, _NEG_INF)
    return np.matmul(_softmax2d(scores), vals).transpose(1, 0, 2).reshape(-1, WIDTH)


def _expected_shapes(vocab_size: int) -> dict[str, tuple[int, ...]]:
    shapes: dict[str, tuple[int, ...]] = {
        "emb.weight": (vocab_size, WIDTH),
        "src_pos.weight": (MAX_SRC, WIDTH),
        "dst_pos.weight": (MAX_DST, WIDTH),
        "enc_norm.weight": (WIDTH,),
        "dec_norm.weight": (WIDTH,),
    }
    for i in range(ENCODERS):
        p = f"enc.{i}."
        shapes[p + "norm1.weight"] = (WIDTH,)
        shapes[p + "norm2.weight"] = (WIDTH,)
        for name in "qkvo":
            shapes[p + f"self_attn.{name}.weight"] = (WIDTH, WIDTH)
        shapes[p + "up.weight"] = (FF, WIDTH)
        shapes[p + "down.weight"] = (WIDTH, FF)
    for i in range(DECODERS):
        p = f"dec.{i}."
        shapes[p + "norm1.weight"] = (WIDTH,)
        shapes[p + "norm_cross.weight"] = (WIDTH,)
        shapes[p + "norm2.weight"] = (WIDTH,)
        for attn in ("self_attn", "cross"):
            for name in "qkvo":
                shapes[p + f"{attn}.{name}.weight"] = (WIDTH, WIDTH)
        shapes[p + "up.weight"] = (FF, WIDTH)
        shapes[p + "down.weight"] = (WIDTH, FF)
    return shapes


class VoiceRealizer:
    """Pure NumPy FP32/INT8 encoder-decoder Transformer realizer with incremental KV-cache."""

    def __init__(
        self,
        directory: str | Path,
        *,
        require_promoted: bool = False,
        use_int8: bool = True,
    ):
        self.directory = Path(directory)
        self.active = False
        self.error = ""
        self.meta: dict = {}
        self.weights: dict[str, np.ndarray] = {}
        self.int8_active = False
        self.kv_cache_active = False
        self._int8_bytes = 0
        self._fp32_bytes = 0
        self._quantized_keys: tuple[str, ...] = ()
        self._scales: dict[str, np.ndarray] = {}
        self._recent_opener = "NONE"
        self._style_counts: Counter[str] = Counter()
        self._lock = threading.RLock()
        try:
            meta_path = self.directory / "metadata.json"
            weights_path = self.directory / "weights.npz"
            if not (meta_path.is_file() and weights_path.is_file()):
                self.error = "no promoted VoiceRealizer checkpoint"
                return
            weights_bytes = int(weights_path.stat().st_size)
            meta_bytes = int(meta_path.stat().st_size)
            self._fp32_bytes = weights_bytes
            if (
                weights_bytes <= 0
                or meta_bytes <= 0
                or meta_bytes > MAX_META_BYTES
                or weights_bytes + meta_bytes > MAX_ARTIFACT
            ):
                raise ValueError("VoiceRealizer artifact exceeds its 20 MiB byte budget")
            self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if require_promoted:
                passed_gates = [
                    row.get("gate")
                    for row in self.meta.get("gates", [])
                    if isinstance(row, dict) and row.get("passed") is True
                ]
                if self.meta.get("promoted") is not True or passed_gates != list(range(1, 7)):
                    raise ValueError("Checkpoint has no complete promotion record")
            digest = _sha256_file(weights_path)
            if self.meta.get("schema") != SCHEMA or digest != self.meta.get("weights_sha256"):
                raise ValueError("VoiceRealizer artifact digest or schema mismatch")
            self.vocab = VoiceRealizerVocab.from_dict(self.meta["vocabulary"])
            if self.vocab.symbols != SPECIAL_SYMBOLS:
                raise ValueError("VoiceRealizer special symbol table mismatch")

            expected = _expected_shapes(self.vocab.size)
            loaded_int8 = load_int8_weights(self.directory, digest) if use_int8 else None
            if loaded_int8 is not None and self._validate_int8(loaded_int8, expected):
                self._prepare_int8_runtime(loaded_int8)
            else:
                with np.load(weights_path, allow_pickle=False) as archive:
                    raw = {key: np.ascontiguousarray(archive[key]) for key in archive.files}
                self._validate_fp32(raw, expected)
                self._prepare_fp32_runtime(raw)

            self._prepare_common_runtime()
            pin_single_thread_blas()
            self.kv_cache_active = True
            self.active = True
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
            self.weights = {}
            self._scales = {}
            self.int8_active = False
            self.kv_cache_active = False
            self.active = False
            self.error = str(error)

    @property
    def precision(self) -> str:
        return "INT8+KVCache" if self.int8_active else "FP32+KVCache"

    def quant_info(self) -> dict:
        ram_bytes = sum(int(arr.nbytes) for arr in self.weights.values()) + sum(
            int(arr.nbytes) for arr in self._scales.values()
        )
        return {
            "precision": self.precision,
            "int8_active": self.int8_active,
            "kv_cache_active": self.kv_cache_active,
            "quant_scheme": QUANT_SCHEME if self.int8_active else "fp32",
            "source_fp32_sha256": self.meta.get("weights_sha256", ""),
            "int8_bytes": self._int8_bytes,
            "fp32_bytes": self._fp32_bytes,
            "quantized_keys": list(self._quantized_keys),
            "ram_weight_bytes": ram_bytes,
        }

    @staticmethod
    def _validate_fp32(raw: dict[str, np.ndarray], expected: dict[str, tuple[int, ...]]) -> None:
        if expected.keys() != raw.keys():
            raise ValueError("VoiceRealizer tensor manifest mismatch")
        for key, shape in expected.items():
            tensor = raw[key]
            if tensor.shape != shape or tensor.dtype != np.float32 or not np.isfinite(tensor).all():
                raise ValueError(f"Invalid VoiceRealizer tensor {key!r}")

    @staticmethod
    def _validate_int8(loaded: dict, expected: dict[str, tuple[int, ...]]) -> bool:
        quantized = loaded.get("quantized", {})
        fp32 = loaded.get("fp32", {})
        if set(quantized.keys()) | set(fp32.keys()) != expected.keys():
            return False
        if set(quantized.keys()) & set(fp32.keys()):
            return False
        for key, shape in expected.items():
            if key in quantized:
                w_q, scale = quantized[key]
                if len(shape) != 2 or key in _NON_QUANTIZED_2D:
                    return False
                if w_q.shape != shape or scale.shape != (shape[0],):
                    return False
            else:
                arr = fp32[key]
                if arr.shape != shape or arr.dtype != np.float32 or not np.isfinite(arr).all():
                    return False
        return True

    def _bind_non_quantized(self, fp32_tensors: dict[str, np.ndarray]) -> None:
        self._emb = fp32_tensors["emb.weight"]
        self._emb_T = np.ascontiguousarray(self._emb.T)
        self._src_pos = fp32_tensors["src_pos.weight"]
        self._dst_pos = fp32_tensors["dst_pos.weight"]
        self._enc_norm = fp32_tensors["enc_norm.weight"]
        self._dec_norm = fp32_tensors["dec_norm.weight"]

    def _prepare_int8_runtime(self, loaded: dict) -> None:
        qw: dict[str, tuple[np.ndarray, np.ndarray]] = loaded["quantized"]
        fw: dict[str, np.ndarray] = loaded["fp32"]
        self._bind_non_quantized(fw)
        self._int8_bytes = int(loaded["size_bytes"])
        self._quantized_keys = tuple(sorted(qw))
        self._scales = {k: sc for k, (_, sc) in qw.items()}
        self.int8_active = True

        enc_layers = []
        for i in range(ENCODERS):
            q_q, q_s = qw[f"enc.{i}.self_attn.q.weight"]
            k_q, k_s = qw[f"enc.{i}.self_attn.k.weight"]
            v_q, v_s = qw[f"enc.{i}.self_attn.v.weight"]
            o_q, o_s = qw[f"enc.{i}.self_attn.o.weight"]
            u_q, u_s = qw[f"enc.{i}.up.weight"]
            d_q, d_s = qw[f"enc.{i}.down.weight"]
            enc_layers.append(
                (
                    fw[f"enc.{i}.norm1.weight"],
                    np.ascontiguousarray(np.concatenate((q_q, k_q, v_q), axis=0).T),
                    np.ascontiguousarray(np.concatenate((q_s, k_s, v_s))),
                    np.ascontiguousarray(o_q.T),
                    o_s,
                    fw[f"enc.{i}.norm2.weight"],
                    np.ascontiguousarray(u_q.T),
                    u_s,
                    np.ascontiguousarray(d_q.T),
                    d_s,
                )
            )
        self._enc_q = tuple(enc_layers)

        ckv_layers = []
        for i in range(DECODERS):
            ck_q, ck_s = qw[f"dec.{i}.cross.k.weight"]
            cv_q, cv_s = qw[f"dec.{i}.cross.v.weight"]
            ckv_layers.append(
                (
                    np.ascontiguousarray(np.concatenate((ck_q, cv_q), axis=0).T),
                    np.ascontiguousarray(np.concatenate((ck_s, cv_s))),
                )
            )
        self._ckv_q = tuple(ckv_layers)

        dec_parts: list[np.ndarray] = []
        dec_meta = []
        dec_views: dict[str, np.ndarray] = {}
        off = 0
        for i in range(DECODERS):
            sq_q, sq_s = qw[f"dec.{i}.self_attn.q.weight"]
            sk_q, sk_s = qw[f"dec.{i}.self_attn.k.weight"]
            sv_q, sv_s = qw[f"dec.{i}.self_attn.v.weight"]
            sqkv_q = np.concatenate((sq_q, sk_q, sv_q), axis=0)
            sqkv_s = np.concatenate((sq_s, sk_s, sv_s))
            so_q, so_s = qw[f"dec.{i}.self_attn.o.weight"]
            cq_q, cq_s = qw[f"dec.{i}.cross.q.weight"]
            co_q, co_s = qw[f"dec.{i}.cross.o.weight"]
            up_q, up_s = qw[f"dec.{i}.up.weight"]
            dn_q, dn_s = qw[f"dec.{i}.down.weight"]
            items = (
                ("sqkv", sqkv_q, sqkv_s, (3 * WIDTH, WIDTH)),
                (f"dec.{i}.self_attn.o.weight", so_q, so_s, (WIDTH, WIDTH)),
                (f"dec.{i}.cross.q.weight", cq_q, cq_s, (WIDTH, WIDTH)),
                (f"dec.{i}.cross.o.weight", co_q, co_s, (WIDTH, WIDTH)),
                (f"dec.{i}.up.weight", up_q, up_s, (FF, WIDTH)),
                (f"dec.{i}.down.weight", dn_q, dn_s, (WIDTH, FF)),
            )
            slices = []
            for name, arr, sc, shp in items:
                fl = arr.ravel()
                dec_parts.append(fl)
                slices.append((off, off + fl.size, shp, sc, name))
                off += fl.size
            dec_meta.append(
                (
                    fw[f"dec.{i}.norm1.weight"],
                    fw[f"dec.{i}.norm_cross.weight"],
                    fw[f"dec.{i}.norm2.weight"],
                    tuple((s0, s1, shp, sc) for s0, s1, shp, sc, _ in slices),
                    slices,
                )
            )
        self._dec_slab_q = np.ascontiguousarray(np.concatenate(dec_parts))
        self._dec_meta_q = tuple((n1, nc, n2, sl) for n1, nc, n2, sl, _ in dec_meta)

        for i, (_, _, _, _, slices) in enumerate(dec_meta):
            for s0, s1, shp, _, name in slices:
                view = self._dec_slab_q[s0:s1].reshape(shp)
                if name == "sqkv":
                    dec_views[f"dec.{i}.self_attn.q.weight"] = view[:WIDTH]
                    dec_views[f"dec.{i}.self_attn.k.weight"] = view[WIDTH : 2 * WIDTH]
                    dec_views[f"dec.{i}.self_attn.v.weight"] = view[2 * WIDTH :]
                else:
                    dec_views[name] = view

        self.weights = dict(fw)
        for i, (_, qkv_t, _, o_t, _, _, up_t, _, dn_t, _) in enumerate(self._enc_q):
            self.weights[f"enc.{i}.self_attn.q.weight"] = qkv_t[:, :WIDTH].T
            self.weights[f"enc.{i}.self_attn.k.weight"] = qkv_t[:, WIDTH : 2 * WIDTH].T
            self.weights[f"enc.{i}.self_attn.v.weight"] = qkv_t[:, 2 * WIDTH :].T
            self.weights[f"enc.{i}.self_attn.o.weight"] = o_t.T
            self.weights[f"enc.{i}.up.weight"] = up_t.T
            self.weights[f"enc.{i}.down.weight"] = dn_t.T
        for i, (ckv_t, _) in enumerate(self._ckv_q):
            self.weights[f"dec.{i}.cross.k.weight"] = ckv_t[:, :WIDTH].T
            self.weights[f"dec.{i}.cross.v.weight"] = ckv_t[:, WIDTH:].T
        self.weights.update(dec_views)

        self._dec_q_views = tuple(
            (
                n1,
                nc,
                n2,
                self._dec_slab_q[sl[0][0] : sl[0][1]].reshape(sl[0][2]).T,
                sl[0][3],
                self._dec_slab_q[sl[1][0] : sl[1][1]].reshape(sl[1][2]).T,
                sl[1][3],
                self._dec_slab_q[sl[2][0] : sl[2][1]].reshape(sl[2][2]).T,
                sl[2][3],
                self._dec_slab_q[sl[3][0] : sl[3][1]].reshape(sl[3][2]).T,
                sl[3][3],
                self._dec_slab_q[sl[4][0] : sl[4][1]].reshape(sl[4][2]).T,
                sl[4][3],
                self._dec_slab_q[sl[5][0] : sl[5][1]].reshape(sl[5][2]).T,
                sl[5][3],
            )
            for n1, nc, n2, sl in self._dec_meta_q
        )

    def _prepare_fp32_runtime(self, raw: dict[str, np.ndarray]) -> None:
        self._bind_non_quantized(raw)
        self._int8_bytes = 0
        self._quantized_keys = ()
        self._scales = {}
        self.int8_active = False
        self.weights = raw

        enc_layers = []
        for i in range(ENCODERS):
            qkv_t = np.ascontiguousarray(
                np.concatenate(
                    (
                        raw[f"enc.{i}.self_attn.q.weight"],
                        raw[f"enc.{i}.self_attn.k.weight"],
                        raw[f"enc.{i}.self_attn.v.weight"],
                    ),
                    axis=0,
                ).T
            )
            enc_layers.append(
                (
                    raw[f"enc.{i}.norm1.weight"],
                    qkv_t,
                    np.ascontiguousarray(raw[f"enc.{i}.self_attn.o.weight"].T),
                    raw[f"enc.{i}.norm2.weight"],
                    np.ascontiguousarray(raw[f"enc.{i}.up.weight"].T),
                    np.ascontiguousarray(raw[f"enc.{i}.down.weight"].T),
                )
            )
        self._enc_fp32 = tuple(enc_layers)

        self._ckv_fp32 = tuple(
            np.ascontiguousarray(
                np.concatenate(
                    (raw[f"dec.{i}.cross.k.weight"], raw[f"dec.{i}.cross.v.weight"]),
                    axis=0,
                ).T
            )
            for i in range(DECODERS)
        )

        dec_parts: list[np.ndarray] = []
        dec_meta = []
        off = 0
        for i in range(DECODERS):
            sqkv = np.concatenate(
                (
                    raw[f"dec.{i}.self_attn.q.weight"],
                    raw[f"dec.{i}.self_attn.k.weight"],
                    raw[f"dec.{i}.self_attn.v.weight"],
                ),
                axis=0,
            )
            items = (
                (sqkv, (3 * WIDTH, WIDTH)),
                (raw[f"dec.{i}.self_attn.o.weight"], (WIDTH, WIDTH)),
                (raw[f"dec.{i}.cross.q.weight"], (WIDTH, WIDTH)),
                (raw[f"dec.{i}.cross.o.weight"], (WIDTH, WIDTH)),
                (raw[f"dec.{i}.up.weight"], (FF, WIDTH)),
                (raw[f"dec.{i}.down.weight"], (WIDTH, FF)),
            )
            sl = []
            for arr, shp in items:
                fl = arr.ravel()
                dec_parts.append(fl)
                sl.append((off, off + fl.size, shp))
                off += int(fl.size)
            dec_meta.append(
                (
                    raw[f"dec.{i}.norm1.weight"],
                    raw[f"dec.{i}.norm_cross.weight"],
                    raw[f"dec.{i}.norm2.weight"],
                    sl,
                )
            )
        self._dec_slab_fp32 = np.ascontiguousarray(np.concatenate(dec_parts))
        self._dec_fp32 = tuple(
            (
                n1,
                nc,
                n2,
                self._dec_slab_fp32[sl[0][0] : sl[0][1]].reshape(sl[0][2]),
                self._dec_slab_fp32[sl[1][0] : sl[1][1]].reshape(sl[1][2]),
                self._dec_slab_fp32[sl[2][0] : sl[2][1]].reshape(sl[2][2]),
                self._dec_slab_fp32[sl[3][0] : sl[3][1]].reshape(sl[3][2]),
                self._dec_slab_fp32[sl[4][0] : sl[4][1]].reshape(sl[4][2]),
                self._dec_slab_fp32[sl[5][0] : sl[5][1]].reshape(sl[5][2]),
            )
            for n1, nc, n2, sl in dec_meta
        )
        # Share zero-copy views in self.weights instead of duplicating FP32 arrays in RAM.
        self.weights = dict(raw)
        for i, (_, qkv_t, o_t, _, up_t, dn_t) in enumerate(self._enc_fp32):
            self.weights[f"enc.{i}.self_attn.q.weight"] = qkv_t[:, :WIDTH].T
            self.weights[f"enc.{i}.self_attn.k.weight"] = qkv_t[:, WIDTH : 2 * WIDTH].T
            self.weights[f"enc.{i}.self_attn.v.weight"] = qkv_t[:, 2 * WIDTH :].T
            self.weights[f"enc.{i}.self_attn.o.weight"] = o_t.T
            self.weights[f"enc.{i}.up.weight"] = up_t.T
            self.weights[f"enc.{i}.down.weight"] = dn_t.T
        for i, ckv_t in enumerate(self._ckv_fp32):
            self.weights[f"dec.{i}.cross.k.weight"] = ckv_t[:, :WIDTH].T
            self.weights[f"dec.{i}.cross.v.weight"] = ckv_t[:, WIDTH:].T
        for i, (_, _, _, sqkv_w, so_w, cq_w, co_w, up_w, dn_w) in enumerate(self._dec_fp32):
            self.weights[f"dec.{i}.self_attn.q.weight"] = sqkv_w[:WIDTH]
            self.weights[f"dec.{i}.self_attn.k.weight"] = sqkv_w[WIDTH : 2 * WIDTH]
            self.weights[f"dec.{i}.self_attn.v.weight"] = sqkv_w[2 * WIDTH :]
            self.weights[f"dec.{i}.self_attn.o.weight"] = so_w
            self.weights[f"dec.{i}.cross.q.weight"] = cq_w
            self.weights[f"dec.{i}.cross.o.weight"] = co_w
            self.weights[f"dec.{i}.up.weight"] = up_w
            self.weights[f"dec.{i}.down.weight"] = dn_w

    def _prepare_common_runtime(self) -> None:
        self._cache = tuple(
            (
                np.empty((HEADS, MAX_DST, D_HEAD), dtype=np.float32),
                np.empty((HEADS, MAX_DST, D_HEAD), dtype=np.float32),
            )
            for _ in range(DECODERS)
        )
        self._buf_y = np.empty(WIDTH, dtype=np.float32)
        self._buf_z = np.empty(WIDTH, dtype=np.float32)
        self._buf_sqkv = np.empty(3 * WIDTH, dtype=np.float32)
        self._buf_so = np.empty(WIDTH, dtype=np.float32)
        self._buf_cq = np.empty(WIDTH, dtype=np.float32)
        self._buf_co = np.empty(WIDTH, dtype=np.float32)
        self._buf_up = np.empty(FF, dtype=np.float32)
        self._buf_dn = np.empty(WIDTH, dtype=np.float32)
        self._buf_gelu = np.empty(FF, dtype=np.float32)
        self._buf_logits = np.empty(self._emb.shape[0], dtype=np.float32)
        self._buf_sc = np.empty(HEADS * MAX_DST, dtype=np.float32)
        self._buf_max1 = np.empty((HEADS, 1), dtype=np.float32)
        self._buf_att = np.empty((HEADS, 1, D_HEAD), dtype=np.float32)
        self._buf_csc = np.empty(HEADS * MAX_SRC, dtype=np.float32)

        self._disallowed = np.array(
            [
                idx
                for idx in range(self.vocab.base)
                if idx != self.vocab.eos_id and self.vocab.symbols[idx] not in KEEP_IN_DECODE
            ],
            dtype=np.int64,
        )
        self._disallowed_mask = np.zeros(self._emb.shape[0], dtype=np.float32)
        self._disallowed_mask[self._disallowed] = _NEG_INF
        self._placeholder_ids = np.array(
            [
                idx
                for symbol, idx in self.vocab.ids.items()
                if PLACEHOLDER_RE.fullmatch(symbol)
            ],
            dtype=np.int64,
        )
        self._voice_layout_ids = np.array(
            [self.vocab.ids[symbol] for symbol in ("\n", "•") if symbol in self.vocab.ids],
            dtype=np.int64,
        )

    def encode(self, source_ids) -> tuple[np.ndarray, np.ndarray | None]:
        ids = np.asarray(source_ids, dtype=np.int64)
        if ids.ndim != 1 or not (1 <= ids.size <= MAX_SRC):
            raise ValueError(f"Source length must be in [1, {MAX_SRC}], got {ids.shape}")
        if int(ids.min()) < 0 or int(ids.max()) >= self.vocab.size:
            raise ValueError("Source token ID out of vocabulary range")
        length = int(ids.size)
        has_pad = bool(np.any(ids == self.vocab.pad_id))
        enc_mask = (ids != self.vocab.pad_id)[None, None, :] if has_pad else None
        cross_mask = (ids != self.vocab.pad_id)[None, :] if has_pad else None

        x = self._emb[ids] + self._src_pos[:length]
        if self.int8_active:
            for n1, qkv_q_t, qkv_s, o_q_t, o_s, n2, up_q_t, up_s, dn_q_t, dn_s in self._enc_q:
                qkv = linear_int8(_norm2d(x, n1), qkv_q_t, qkv_s).reshape(length, 3, HEADS, D_HEAD)
                q = qkv[:, 0].transpose(1, 0, 2)
                k_t = qkv[:, 1].transpose(1, 2, 0)
                v = qkv[:, 2].transpose(1, 0, 2)
                scores = np.matmul(q, k_t) * _SCALE
                if enc_mask is not None:
                    scores = np.where(enc_mask, scores, _NEG_INF)
                att = np.matmul(_softmax2d(scores), v).transpose(1, 0, 2).reshape(length, WIDTH)
                x = x + linear_int8(att, o_q_t, o_s)
                h = linear_int8(_norm2d(x, n2), up_q_t, up_s)
                x = x + linear_int8(_gelu_inplace(h), dn_q_t, dn_s)
            return _norm2d(x, self._enc_norm), cross_mask

        for n1, qkv_t, o_t, n2, up_t, dn_t in self._enc_fp32:
            qkv = np.matmul(_norm2d(x, n1), qkv_t).reshape(length, 3, HEADS, D_HEAD)
            q = qkv[:, 0].transpose(1, 0, 2)
            k_t = qkv[:, 1].transpose(1, 2, 0)
            v = qkv[:, 2].transpose(1, 0, 2)
            scores = np.matmul(q, k_t) * _SCALE
            if enc_mask is not None:
                scores = np.where(enc_mask, scores, _NEG_INF)
            att = np.matmul(_softmax2d(scores), v).transpose(1, 0, 2).reshape(length, WIDTH)
            x = x + np.matmul(att, o_t)
            h = np.matmul(_norm2d(x, n2), up_t)
            x = x + np.matmul(_gelu_inplace(h), dn_t)
        return _norm2d(x, self._enc_norm), cross_mask

    def _decoder_memory(self, encoded: np.ndarray) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
        src_len = encoded.shape[0]
        pairs = []
        if self.int8_active:
            for ckv_q_t, ckv_s in self._ckv_q:
                ckv = linear_int8(encoded, ckv_q_t, ckv_s).reshape(src_len, 2, HEADS, D_HEAD)
                k_t = np.ascontiguousarray(ckv[:, 0].transpose(1, 2, 0))
                v = np.ascontiguousarray(ckv[:, 1].transpose(1, 0, 2))
                pairs.append((k_t, v))
        else:
            for ckv_t in self._ckv_fp32:
                ckv = np.matmul(encoded, ckv_t).reshape(src_len, 2, HEADS, D_HEAD)
                k_t = np.ascontiguousarray(ckv[:, 0].transpose(1, 2, 0))
                v = np.ascontiguousarray(ckv[:, 1].transpose(1, 0, 2))
                pairs.append((k_t, v))
        return tuple(pairs)

    def _bind_int8_dec_slab(self) -> tuple[np.ndarray, tuple]:
        """Return the FP32 decoder slab and its per-layer views, dequantized once.

        The shifted INT8 slab stays the authoritative in-RAM representation while
        the INT8 checkpoint is active; this cache only avoids re-allocating and
        re-copying ~6.7 MiB of FP32 weights on every prediction, which previously
        made INT8 measurably slower than FP32 despite using less RAM.
        """
        cached = getattr(self, "_int8_slab_cache", None)
        if cached is not None:
            return cached
        slab = dequantize_slab(self._dec_slab_q)
        layers = tuple(
            (
                n1,
                nc,
                n2,
                slab[sl[0][0] : sl[0][1]].reshape(sl[0][2]),
                sl[0][3],
                slab[sl[1][0] : sl[1][1]].reshape(sl[1][2]),
                sl[1][3],
                slab[sl[2][0] : sl[2][1]].reshape(sl[2][2]),
                sl[2][3],
                slab[sl[3][0] : sl[3][1]].reshape(sl[3][2]),
                sl[3][3],
                slab[sl[4][0] : sl[4][1]].reshape(sl[4][2]),
                sl[4][3],
                slab[sl[5][0] : sl[5][1]].reshape(sl[5][2]),
                sl[5][3],
            )
            for n1, nc, n2, sl in self._dec_meta_q
        )
        self._int8_slab_cache = (slab, layers)
        return slab, layers

    def _step_from_bound_int8(
        self,
        token_id: int,
        pos: int,
        memory: tuple[tuple[np.ndarray, np.ndarray], ...],
        cross_mask: np.ndarray | None,
        dlayers: tuple,
    ) -> np.ndarray:
        by = self._buf_y
        bz = self._buf_z
        b_sqkv = self._buf_sqkv
        b_so = self._buf_so
        b_cq = self._buf_cq
        b_co = self._buf_co
        b_up = self._buf_up
        b_dn = self._buf_dn
        b_gelu = self._buf_gelu
        b_max1 = self._buf_max1
        b_att = self._buf_att
        p1 = pos + 1
        src_len = memory[0][0].shape[2]
        sc3 = self._buf_sc[: HEADS * p1].reshape(HEADS, p1, 1)
        sc2 = sc3[:, :, 0]
        csc3 = self._buf_csc[: HEADS * src_len].reshape(HEADS, 1, src_len)
        cs = csc3[:, 0, :]

        np.add(self._emb[token_id], self._dst_pos[pos], out=by)
        for idx, (
            n1,
            nc,
            n2,
            sqkv_w,
            sqkv_s,
            so_w,
            so_s,
            cq_w,
            cq_s,
            co_w,
            co_s,
            up_w,
            up_s,
            dn_w,
            dn_s,
        ) in enumerate(dlayers):
            np.matmul(sqkv_w, _norm1d_into(by, n1, bz), out=b_sqkv)
            b_sqkv *= sqkv_s
            sqkv3 = b_sqkv.reshape(3, HEADS, D_HEAD)
            ck, cv = self._cache[idx]
            ck[:, pos] = sqkv3[1]
            cv[:, pos] = sqkv3[2]
            np.matmul(ck[:, :p1, :], sqkv3[0, :, :, None], out=sc3)
            sc2 *= _SCALE
            sc2.max(axis=1, keepdims=True, out=b_max1)
            sc2 -= b_max1
            np.exp(sc2, out=sc2)
            sc2.sum(axis=1, keepdims=True, out=b_max1)
            sc2 /= b_max1
            np.matmul(sc2[:, None, :], cv[:, :p1, :], out=b_att)
            np.matmul(so_w, b_att.ravel(), out=b_so)
            b_so *= so_s
            by += b_so

            np.matmul(cq_w, _norm1d_into(by, nc, bz), out=b_cq)
            b_cq *= cq_s
            c_k_t, c_v = memory[idx]
            np.matmul(b_cq.reshape(HEADS, 1, D_HEAD), c_k_t, out=csc3)
            cs *= _SCALE
            if cross_mask is not None:
                cs = np.where(cross_mask, cs, _NEG_INF)
                cs -= cs.max(axis=1, keepdims=True)
                np.exp(cs, out=cs)
                cs /= cs.sum(axis=1, keepdims=True)
            else:
                cs.max(axis=1, keepdims=True, out=b_max1)
                cs -= b_max1
                np.exp(cs, out=cs)
                cs.sum(axis=1, keepdims=True, out=b_max1)
                cs /= b_max1
            np.matmul(cs[:, None, :], c_v, out=b_att)
            np.matmul(co_w, b_att.ravel(), out=b_co)
            b_co *= co_s
            by += b_co

            np.matmul(up_w, _norm1d_into(by, n2, bz), out=b_up)
            b_up *= up_s
            _gelu_inplace(b_up, b_gelu)
            np.matmul(dn_w, b_up, out=b_dn)
            b_dn *= dn_s
            by += b_dn
        return _norm1d_into(by, self._dec_norm, bz)

    def _step_from_bound_fp32(
        self,
        token_id: int,
        pos: int,
        memory: tuple[tuple[np.ndarray, np.ndarray], ...],
        cross_mask: np.ndarray | None,
    ) -> np.ndarray:
        by = self._buf_y
        bz = self._buf_z
        b_sqkv = self._buf_sqkv
        b_so = self._buf_so
        b_cq = self._buf_cq
        b_co = self._buf_co
        b_up = self._buf_up
        b_dn = self._buf_dn
        b_gelu = self._buf_gelu
        b_max1 = self._buf_max1
        b_att = self._buf_att
        p1 = pos + 1
        src_len = memory[0][0].shape[2]
        sc3 = self._buf_sc[: HEADS * p1].reshape(HEADS, p1, 1)
        sc2 = sc3[:, :, 0]
        csc3 = self._buf_csc[: HEADS * src_len].reshape(HEADS, 1, src_len)
        cs = csc3[:, 0, :]

        np.add(self._emb[token_id], self._dst_pos[pos], out=by)
        for idx, (n1, nc, n2, sqkv_w, so_w, cq_w, co_w, up_w, dn_w) in enumerate(self._dec_fp32):
            np.matmul(sqkv_w, _norm1d_into(by, n1, bz), out=b_sqkv)
            sqkv3 = b_sqkv.reshape(3, HEADS, D_HEAD)
            ck, cv = self._cache[idx]
            ck[:, pos] = sqkv3[1]
            cv[:, pos] = sqkv3[2]
            np.matmul(ck[:, :p1, :], sqkv3[0, :, :, None], out=sc3)
            sc2 *= _SCALE
            sc2.max(axis=1, keepdims=True, out=b_max1)
            sc2 -= b_max1
            np.exp(sc2, out=sc2)
            sc2.sum(axis=1, keepdims=True, out=b_max1)
            sc2 /= b_max1
            np.matmul(sc2[:, None, :], cv[:, :p1, :], out=b_att)
            np.matmul(so_w, b_att.ravel(), out=b_so)
            by += b_so

            np.matmul(cq_w, _norm1d_into(by, nc, bz), out=b_cq)
            c_k_t, c_v = memory[idx]
            np.matmul(b_cq.reshape(HEADS, 1, D_HEAD), c_k_t, out=csc3)
            cs *= _SCALE
            if cross_mask is not None:
                cs = np.where(cross_mask, cs, _NEG_INF)
                cs -= cs.max(axis=1, keepdims=True)
                np.exp(cs, out=cs)
                cs /= cs.sum(axis=1, keepdims=True)
            else:
                cs.max(axis=1, keepdims=True, out=b_max1)
                cs -= b_max1
                np.exp(cs, out=cs)
                cs.sum(axis=1, keepdims=True, out=b_max1)
                cs /= b_max1
            np.matmul(cs[:, None, :], c_v, out=b_att)
            np.matmul(co_w, b_att.ravel(), out=b_co)
            by += b_co

            np.matmul(up_w, _norm1d_into(by, n2, bz), out=b_up)
            _gelu_inplace(b_up, b_gelu)
            np.matmul(dn_w, b_up, out=b_dn)
            by += b_dn
        return _norm1d_into(by, self._dec_norm, bz)

    def _decode_step(
        self,
        token_id: int,
        pos: int,
        memory: tuple[tuple[np.ndarray, np.ndarray], ...],
        cross_mask: np.ndarray | None,
    ) -> np.ndarray:
        if not self.int8_active:
            return self._step_from_bound_fp32(token_id, pos, memory, cross_mask)
        slab, dlayers = self._bind_int8_dec_slab()
        try:
            return self._step_from_bound_int8(token_id, pos, memory, cross_mask, dlayers).copy()
        finally:
            del slab

    def _decode_full_prefix(
        self,
        encoded: np.ndarray,
        prefix_ids,
        cross_mask: np.ndarray | None,
    ) -> np.ndarray:
        """Explicit uncached full-prefix causal reference decoder (no KV cache)."""
        ids = np.asarray(prefix_ids, dtype=np.int64)
        tgt_len = int(ids.size)
        row = np.arange(tgt_len)
        causal = (row[None, :] <= row[:, None])[None, :, :]
        c_mask = cross_mask[:, None, :] if cross_mask is not None else None
        y = self._emb[ids] + self._dst_pos[:tgt_len]

        if self.int8_active:
            for idx, (
                n1,
                nc,
                n2,
                sqkv_qt,
                sqkv_s,
                so_qt,
                so_s,
                cq_qt,
                cq_s,
                co_qt,
                co_s,
                up_qt,
                up_s,
                dn_qt,
                dn_s,
            ) in enumerate(self._dec_q_views):
                sqkv = linear_int8(_norm2d(y, n1), sqkv_qt, sqkv_s)
                att = _attend2d(
                    sqkv[:, :WIDTH],
                    _shape(sqkv[:, WIDTH : 2 * WIDTH]),
                    _shape(sqkv[:, 2 * WIDTH :]),
                    causal,
                )
                y = y + linear_int8(att, so_qt, so_s)
                cq = linear_int8(_norm2d(y, nc), cq_qt, cq_s)
                ckv = linear_int8(encoded, *self._ckv_q[idx])
                catt = _attend2d(cq, _shape(ckv[:, :WIDTH]), _shape(ckv[:, WIDTH:]), c_mask)
                y = y + linear_int8(catt, co_qt, co_s)
                h = linear_int8(_norm2d(y, n2), up_qt, up_s)
                y = y + linear_int8(_gelu_inplace(h), dn_qt, dn_s)
            return _norm2d(y, self._dec_norm)

        for idx, (n1, nc, n2, sqkv_w, so_w, cq_w, co_w, up_w, dn_w) in enumerate(self._dec_fp32):
            sqkv = np.matmul(_norm2d(y, n1), sqkv_w.T)
            att = _attend2d(
                sqkv[:, :WIDTH],
                _shape(sqkv[:, WIDTH : 2 * WIDTH]),
                _shape(sqkv[:, 2 * WIDTH :]),
                causal,
            )
            y = y + np.matmul(att, so_w.T)
            cq = np.matmul(_norm2d(y, nc), cq_w.T)
            ckv = np.matmul(encoded, self._ckv_fp32[idx])
            catt = _attend2d(cq, _shape(ckv[:, :WIDTH]), _shape(ckv[:, WIDTH:]), c_mask)
            y = y + np.matmul(catt, co_w.T)
            h = np.matmul(_norm2d(y, n2), up_w.T)
            y = y + np.matmul(_gelu_inplace(h), dn_w.T)
        return _norm2d(y, self._dec_norm)

    def witness(self, source_ids, target_ids, *, use_kv_cache: bool = True) -> np.ndarray:
        """Compute full teacher-forced float32 logits (len(target_ids), vocab_size)."""
        if not self.active:
            raise ValueError(self.error or "VoiceRealizer is inactive")
        tgt = np.asarray(target_ids, dtype=np.int64)
        if tgt.ndim != 1 or not (1 <= tgt.size <= MAX_DST):
            raise ValueError(f"Target length must be in [1, {MAX_DST}], got {tgt.shape}")
        if int(tgt.min()) < 0 or int(tgt.max()) >= self.vocab.size:
            raise ValueError("Target token ID out of vocabulary range")

        encoded, cross_mask = self.encode(source_ids)
        if not use_kv_cache:
            hidden = self._decode_full_prefix(encoded, tgt, cross_mask)
            return np.matmul(hidden, self._emb_T)

        memory = self._decoder_memory(encoded)
        logits = np.empty((tgt.size, self.vocab.size), dtype=np.float32)
        with self._lock:
            if self.int8_active:
                slab, dlayers = self._bind_int8_dec_slab()
                try:
                    for pos, tok in enumerate(tgt):
                        hidden = self._step_from_bound_int8(
                            int(tok), pos, memory, cross_mask, dlayers
                        )
                        np.matmul(self._emb, hidden, out=logits[pos])
                finally:
                    del slab
            else:
                for pos, tok in enumerate(tgt):
                    hidden = self._step_from_bound_fp32(int(tok), pos, memory, cross_mask)
                    np.matmul(self._emb, hidden, out=logits[pos])
        return logits

    def predict_delex(
        self,
        plan: ResponsePlan,
        channel: Channel | str,
        avoid_opener: str = "NONE",
        *,
        max_steps: int = 64,
        use_kv_cache: bool = True,
    ) -> tuple[str, float]:
        """Greedy-decode a delexicalized realization and return (text, elapsed_ms)."""
        started = time.perf_counter()
        if not self.active:
            return "", (time.perf_counter() - started) * 1000.0
        ch = Channel(str(channel).casefold())
        avoid = normalize_avoid_opener(avoid_opener)
        src_text = serialize_plan(plan, ch, avoid)
        src_ids = self.vocab.encode_source(src_text, add_special=True)
        if len(src_ids) > MAX_SRC:
            return "", (time.perf_counter() - started) * 1000.0

        steps = min(max_steps, MAX_DST)
        encoded, cross_mask = self.encode(src_ids)
        out_ids: list[int] = []
        tok = self.vocab.bos_id
        eos_id = self.vocab.eos_id

        # Constrained decoding: a plan may not invent facts. Placeholder tokens are
        # limited to the exact slots the plan carries, and voice keeps its layout.
        if ch is Channel.TEXT:
            forced_names = [slot.name for slot in plan.slots]
            allowed_names = forced_names
        else:
            forced_names = [key for clause in plan.clauses for key in clause.slots]
            allowed_names = [slot.name for slot in plan.slots]
        known = all(name in self.vocab.ids for name in forced_names)
        allowed = Counter(self.vocab.ids[name] for name in allowed_names if name in self.vocab.ids)
        enforce = known and bool(allowed)
        blocked_placeholders = np.array(
            [int(idx) for idx in self._placeholder_ids if int(idx) not in allowed],
            dtype=np.int64,
        )
        budget = Counter(allowed)
        layout_ids = self._voice_layout_ids if ch is Channel.VOICE else None
        disallowed_mask = self._disallowed_mask
        b_logits = self._buf_logits
        emb = self._emb

        # The decode loop allocates only acyclic temporaries, so reference
        # counting reclaims them; suppressing cyclic GC here removes the
        # occasional multi-millisecond collection from the token path.
        collect_enabled = gc.isenabled()
        if collect_enabled:
            gc.disable()
        try:
            if not use_kv_cache:
                prefix = [tok]
                for _ in range(steps):
                    hidden = self._decode_full_prefix(encoded, prefix, cross_mask)[-1]
                    logits = np.matmul(emb, hidden)
                    logits += disallowed_mask
                    if enforce:
                        if blocked_placeholders.size:
                            logits[blocked_placeholders] = _NEG_INF
                        for pid, count in budget.items():
                            if count <= 0:
                                logits[pid] = _NEG_INF
                    if layout_ids is not None and layout_ids.size:
                        logits[layout_ids] = _NEG_INF
                    tok = int(logits.argmax())
                    if tok == eos_id:
                        break
                    out_ids.append(tok)
                    prefix.append(tok)
                    if tok in budget:
                        budget[tok] -= 1
            else:
                memory = self._decoder_memory(encoded)
                with self._lock:
                    if self.int8_active:
                        slab, dlayers = self._bind_int8_dec_slab()
                        try:
                            for pos in range(steps):
                                hidden = self._step_from_bound_int8(
                                    tok, pos, memory, cross_mask, dlayers
                                )
                                np.matmul(emb, hidden, out=b_logits)
                                b_logits += disallowed_mask
                                if enforce:
                                    if blocked_placeholders.size:
                                        b_logits[blocked_placeholders] = _NEG_INF
                                    for pid, count in budget.items():
                                        if count <= 0:
                                            b_logits[pid] = _NEG_INF
                                if layout_ids is not None and layout_ids.size:
                                    b_logits[layout_ids] = _NEG_INF
                                tok = int(b_logits.argmax())
                                if tok == eos_id:
                                    break
                                out_ids.append(tok)
                                if tok in budget:
                                    budget[tok] -= 1
                        finally:
                            del slab
                    else:
                        for pos in range(steps):
                            hidden = self._step_from_bound_fp32(tok, pos, memory, cross_mask)
                            np.matmul(emb, hidden, out=b_logits)
                            b_logits += disallowed_mask
                            if enforce:
                                if blocked_placeholders.size:
                                    b_logits[blocked_placeholders] = _NEG_INF
                                for pid, count in budget.items():
                                    if count <= 0:
                                        b_logits[pid] = _NEG_INF
                            if layout_ids is not None and layout_ids.size:
                                b_logits[layout_ids] = _NEG_INF
                            tok = int(b_logits.argmax())
                            if tok == eos_id:
                                break
                            out_ids.append(tok)
                            if tok in budget:
                                budget[tok] -= 1
        finally:
            if collect_enabled:
                gc.enable()
        delex = self.vocab.decode_target(out_ids, skip_special=True)
        delex = self._retag_opener(delex, avoid)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return delex, elapsed_ms

    def _retag_opener(self, text: str, avoid: str) -> str:
        """Rotate a decoded opener prefix so consecutive answers do not repeat.

        The prefix carries no slot, so this is a pure style layer: the decoded
        body, every placeholder, and the verified bijection are untouched. The
        replacement is never longer than the prefix it replaces, keeping the
        voice word budget intact. DIRECT drafts (no prefix) are left as decoded.
        """
        if not text:
            return text
        folded = text.casefold()
        current = ""
        for phrase in _FILLER_PHRASES:
            if folded.startswith(phrase):
                current = phrase
                break
        if not current:
            return text
        styles = {
            phrase.casefold(): tag
            for tag, values in _OPENER_PREFIXES.items()
            for phrase in values
            if phrase
        }
        current_style = styles.get(current, "DIRECT")
        candidates = [tag for tag in OPENER_STYLES if tag not in {avoid, current_style}]
        if not candidates:
            return text
        node = getattr(self, "_opener_rotation", 0) + 1
        self._opener_rotation = node
        tag = candidates[node % len(candidates)]
        prefixes = [phrase for phrase in _OPENER_PREFIXES[tag] if phrase]
        if not prefixes:
            return text
        replacement = prefixes[node % len(prefixes)]
        if len(replacement.split()) > len(current.split()):
            replacement = min(prefixes, key=lambda phrase: len(phrase.split()))
        if len(replacement.split()) > len(current.split()):
            return text
        return replacement + text[len(current):]

    def _select_avoid_tag(self, avoid_openers: tuple[str, ...]) -> str:
        if avoid_openers:
            for entry in reversed(avoid_openers):
                tag = normalize_avoid_opener(entry)
                if tag != "NONE":
                    return tag
        return self._recent_opener

    def _history_avoid_tag(self, previous: str) -> str:
        """Avoid the style this session has produced most often, not just the last one."""
        counts = getattr(self, "_style_counts", None)
        if counts:
            return counts.most_common(1)[0][0]
        return previous

    def _record_style(self, opener: str) -> None:
        counts = getattr(self, "_style_counts", None)
        if counts is None:
            counts = Counter()
            self._style_counts = counts
        counts[opener] += 1

    def _tag_order(self, previous: str) -> list[str]:
        primary = self._history_avoid_tag(previous)
        order = [primary]
        if previous not in order:
            order.append(previous)
        try:
            start = OPENER_TAGS.index(primary)
        except ValueError:
            start = 0
        for offset in range(len(OPENER_TAGS)):
            tag = OPENER_TAGS[(start + offset) % len(OPENER_TAGS)]
            if tag not in order:
                order.append(tag)
        return order

    @staticmethod
    def _leading_tokens(entry: str | tuple[str, ...]) -> tuple[str, ...]:
        if isinstance(entry, str):
            return tuple(entry.casefold().split())
        return tuple(str(part).casefold() for part in entry)

    @staticmethod
    def _trim_voice_filler(text: str) -> str:
        """Drop redundant mid-sentence discourse fillers when a voice draft overruns."""
        if len(text.split()) <= 30:
            return text
        folded = text.casefold()
        if len(folded) != len(text):
            return text
        start = 1
        for phrase in _FILLER_PHRASES:
            while True:
                idx = folded.find(phrase, start)
                if idx < 0:
                    break
                text = text[:idx] + text[idx + len(phrase) :]
                folded = text.casefold()
                start = idx
        while "  " in text:
            text = text.replace("  ", " ")
        return text.strip(" ,;")

    @staticmethod
    def _complete_missing_clauses(plan: ResponsePlan, delex: str) -> str:
        """Append deterministic authored clauses the decoder dropped, then re-verify."""
        present = set(PLACEHOLDER_RE.findall(delex))
        missing = [
            clause
            for clause in plan.clauses
            if clause.slots and not all(key in present for key in clause.slots)
        ]
        if not missing:
            return delex
        extras: list[str] = []
        for clause in missing:
            templates = _FRAME_TEMPLATES.get(_clause_template_key(clause))
            if not templates:
                return delex
            extras.append(_lower_after_colon(templates[0].format(*clause.slots).rstrip(".")))
        if not extras:
            return delex
        return delex.rstrip(". ") + ", and " + ", and ".join(extras) + "."

    def _render_voice_with_tag(self, plan: ResponsePlan, tag: str) -> Realized | None:
        delex_voice, _ = self.predict_delex(plan, Channel.VOICE, tag)
        delex_voice = agree_singular_counts(delex_voice, plan)
        if delex_voice and not check_delex_bijection(plan, Channel.VOICE, delex_voice):
            trimmed = self._trim_voice_filler(delex_voice)
            if trimmed != delex_voice and check_delex_bijection(plan, Channel.VOICE, trimmed):
                delex_voice = trimmed
        if delex_voice and not check_delex_bijection(plan, Channel.VOICE, delex_voice):
            completed = self._complete_missing_clauses(plan, delex_voice)
            if completed != delex_voice and check_delex_bijection(plan, Channel.VOICE, completed):
                delex_voice = completed
        if not delex_voice or not check_delex_bijection(plan, Channel.VOICE, delex_voice):
            return None

        if not plan.details and check_delex_bijection(plan, Channel.TEXT, delex_voice):
            delex_display = delex_voice
        else:
            delex_display, _ = self.predict_delex(plan, Channel.TEXT, tag)
            delex_display = agree_singular_counts(delex_display, plan)
            if not delex_display or not check_delex_bijection(plan, Channel.TEXT, delex_display):
                # When neural prose covers every core clause cleanly, allow verified
                # deterministic detail bullets for unseen detail arities (e.g. 4 files).
                if not plan.details:
                    return None
                detail_lines = []
                for detail in plan.details:
                    tmpl = FRAMES.get(detail.frame)
                    if not tmpl:
                        return None
                    detail_lines.append("• " + tmpl.format(*detail.slots))
                composed = delex_voice + "\n" + "\n".join(detail_lines)
                if not check_delex_bijection(plan, Channel.TEXT, composed):
                    return None
                delex_display = composed

        display_text = relexicalize(delex_display, plan)
        voice_text = relexicalize(delex_voice, plan)
        opener_tag = classify_opener(voice_text)
        result = Realized(
            display_text=display_text,
            voice_text=voice_text,
            opener=opener_tag,
            source="voice_realizer",
            delex_display=delex_display,
            delex_voice=delex_voice,
        )
        return result if verify_bijection(plan, result) else None

    def realize(
        self,
        plan: ResponsePlan,
        *,
        avoid_openers: tuple[str, ...] = (),
    ) -> Realized | None:
        """Realize a ResponsePlan into verified VOICE and TEXT channels."""
        if not self.active:
            return None
        previous = self._select_avoid_tag(avoid_openers)
        avoid = {self._leading_tokens(entry) for entry in avoid_openers}
        fallback: Realized | None = None
        for tag in self._tag_order(previous):
            result = self._render_voice_with_tag(plan, tag)
            if result is None:
                continue
            if fallback is None:
                fallback = result
            leading = tuple(result.voice_text.casefold().split()[:3])
            if leading in avoid:
                continue
            self._recent_opener = result.opener
            self._record_style(result.opener)
            return result
        if fallback is not None:
            self._recent_opener = fallback.opener
            self._record_style(fallback.opener)
            return fallback
        return None


VoiceRealizerRuntime = VoiceRealizer
