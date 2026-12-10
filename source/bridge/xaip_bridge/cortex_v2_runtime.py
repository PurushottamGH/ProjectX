"""Pure NumPy FP32/INT8 runtime with incremental KV-cache for Cortex-v2."""
from __future__ import annotations

import gc
import hashlib
import json
import math
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from xaip_bridge.cortex_v2_vocab import MAX_SOURCE, Vocabulary
from xaip_bridge.data_scfg import context_prefix
from xaip_bridge.plan_grammar import PlanGrammar, SYMBOLS
from xaip_bridge.quant_engine import (
    QUANT_SCHEME,
    cached_decoder_slab,
    decoder_slab_cache_info,
    linear_int8,
    load_int8_weights,
    pin_single_thread_blas,
    populate_prescaled_dec_slab_t,
)

WIDTH = 256
HEADS = 4
D_HEAD = 64
FF = 768
ENCODERS = 4
DECODERS = 3
MAX_SRC = MAX_SOURCE
MAX_DST = 64
MAX_ARTIFACT = 30 * 1048576
MAX_META_BYTES = 1048576

_EPS = np.float32(1e-5)
_INV_WIDTH = 1.0 / WIDTH
_GELU_K = np.float32(math.sqrt(2.0 / math.pi))
_GELU_C = np.float32(0.044715)
_HALF = np.float32(0.5)
_ONE = np.float32(1.0)
_SCALE = np.float32(0.125)
_PTR_SCALE = np.float32(0.0625)
_NEG_INF = np.float32(-1e9)
_NON_QUANTIZED_2D = frozenset({"emb.weight", "src_pos.weight", "dst_pos.weight"})


def _softmax(score: np.ndarray) -> np.ndarray:
    centered = score - score.max(axis=-1, keepdims=True)
    np.exp(centered, out=centered)
    centered /= centered.sum(axis=-1, keepdims=True)
    return centered


def _shape(value: np.ndarray) -> np.ndarray:
    return value.reshape(-1, HEADS, D_HEAD).transpose(1, 0, 2)


def _norm(value: np.ndarray, weight: np.ndarray) -> np.ndarray:
    inv = _ONE / np.sqrt((value * value).mean(axis=-1, keepdims=True) + _EPS)
    out = value * weight
    out *= inv
    return out


def _norm1d_into(value: np.ndarray, weight: np.ndarray, out: np.ndarray) -> np.ndarray:
    inv = 1.0 / math.sqrt(float(np.dot(value, value)) * _INV_WIDTH + 1e-5)
    np.multiply(value, weight, out=out)
    out *= inv
    return out


def _gelu(x: np.ndarray) -> np.ndarray:
    t = x * x
    t *= x
    t *= _GELU_C
    t += x
    t *= _GELU_K
    np.tanh(t, out=t)
    t += _ONE
    t *= _HALF
    return x * t


def _gelu_inplace(x: np.ndarray) -> np.ndarray:
    t = x * x
    t *= x
    t *= _GELU_C
    t += x
    t *= _GELU_K
    np.tanh(t, out=t)
    t += _ONE
    t *= _HALF
    x *= t
    return x


def _gelu_1d_inplace(x: np.ndarray, scratch: np.ndarray) -> np.ndarray:
    np.multiply(x, x, out=scratch)
    scratch *= x
    scratch *= _GELU_C
    scratch += x
    scratch *= _GELU_K
    np.tanh(scratch, out=scratch)
    scratch += _ONE
    scratch *= _HALF
    x *= scratch
    return x


def _attend(query: np.ndarray, keys: np.ndarray, vals: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    scores = np.matmul(_shape(query), keys.transpose(0, 2, 1)) * _SCALE
    if mask is not None:
        scores = np.where(mask, scores, _NEG_INF)
    return np.matmul(_softmax(scores), vals).transpose(1, 0, 2).reshape(-1, WIDTH)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, x))))


def _sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _expected_shapes(vocab_size: int) -> dict[str, tuple[int, ...]]:
    shapes: dict[str, tuple[int, ...]] = {
        "emb.weight": (vocab_size, WIDTH),
        "src_pos.weight": (MAX_SRC, WIDTH),
        "dst_pos.weight": (MAX_DST, WIDTH),
        "enc_norm.weight": (WIDTH,),
        "dec_norm.weight": (WIDTH,),
        "ptr_q.weight": (WIDTH, WIDTH),
        "ptr_k.weight": (WIDTH, WIDTH),
        "ood.weight": (2, WIDTH),
        "ood.bias": (2,),
        "trust.weight": (1, WIDTH),
        "trust.bias": (1,),
    }
    for part, count in (("enc", ENCODERS), ("dec", DECODERS)):
        for index in range(count):
            prefix = f"{part}.{index}."
            shapes[prefix + "norm1.weight"] = (WIDTH,)
            shapes[prefix + "norm2.weight"] = (WIDTH,)
            shapes[prefix + "up.weight"] = (FF, WIDTH)
            shapes[prefix + "down.weight"] = (WIDTH, FF)
            for attn in ("self_attn", "cross") if part == "dec" else ("self_attn",):
                for name in "qkvo":
                    shapes[prefix + f"{attn}.{name}.weight"] = (WIDTH, WIDTH)
            if part == "dec":
                shapes[prefix + "norm_cross.weight"] = (WIDTH,)
    return shapes


@dataclass(frozen=True)
class Prediction:
    plan: object | None
    confidence: float
    ood_probability: float
    energy: float
    milliseconds: float
    valid: bool
    reason: str = ""


class CortexV2:
    """Pure NumPy encoder-decoder Transformer runtime (INT8 W8A32 or FP32 + KV-cache)."""

    def __init__(self, directory, *, require_promoted: bool = False, use_int8: bool = True):
        self.directory = Path(directory)
        self.active = False
        self.error = ""
        self.meta: dict = {}
        self.weights: dict[str, np.ndarray] = {}
        self.int8_active = False
        self.kv_cache_active = False
        self._int8_bytes = 0
        self._fp32_bytes = 0
        self._weights_sha256 = ""
        self._quantized_keys: tuple[str, ...] = ()
        self._scales: dict[str, np.ndarray] = {}
        self._linear_q_t: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._linear_fp32: dict[str, np.ndarray] = {}
        self._lock = threading.RLock()
        try:
            meta_path = self.directory / "metadata.json"
            weights_path = self.directory / "weights.npz"
            if not (meta_path.is_file() and weights_path.is_file()):
                self.error = "no promoted Cortex-v2 checkpoint"
                return
            self._fp32_bytes = int(weights_path.stat().st_size)
            if not 0 < self._fp32_bytes <= MAX_ARTIFACT or meta_path.stat().st_size > MAX_META_BYTES:
                raise ValueError("Cortex-v2 artifact exceeds its byte budget")
            self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if require_promoted and (
                self.meta.get("promoted") is not True
                or [
                    row.get("gate")
                    for row in self.meta.get("gates", [])
                    if isinstance(row, dict) and row.get("passed") is True
                ]
                != list(range(1, 7))
            ):
                raise ValueError("Checkpoint has no complete promotion record")
            digest = _sha256_file(weights_path)
            self._weights_sha256 = digest
            if self.meta.get("schema") != "xaip-cortex-v2" or digest != self.meta.get("weights_sha256"):
                raise ValueError("Cortex-v2 artifact digest or schema mismatch")
            self.vocab = Vocabulary(**self.meta["vocabulary"])
            if self.vocab.symbols != SYMBOLS:
                raise ValueError("Cortex-v2 structural vocabulary mismatch")

            expected = _expected_shapes(self.vocab.size)
            loaded_int8 = load_int8_weights(self.directory, digest) if use_int8 else None
            if loaded_int8 is not None and self._validate_int8(loaded_int8, expected):
                self._init_int8(loaded_int8)
            else:
                with np.load(weights_path, allow_pickle=False) as data:
                    raw = {key: np.ascontiguousarray(data[key]) for key in data.files}
                self._validate_fp32(raw, expected)
                self._init_fp32(raw)

            self._init_shared_buffers()
            pin_single_thread_blas()
            self.kv_cache_active = True
            self.active = True
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
            self.weights = {}
            self._scales = {}
            self._linear_q_t = {}
            self._linear_fp32 = {}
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
            "decoder_slab_cache": decoder_slab_cache_info(),
        }

    @staticmethod
    def _validate_fp32(raw: dict[str, np.ndarray], expected: dict[str, tuple[int, ...]]) -> None:
        if expected.keys() != raw.keys() or any(
            raw[key].shape != shape or raw[key].dtype != np.float32 or not np.isfinite(raw[key]).all()
            for key, shape in expected.items()
        ):
            raise ValueError("Cortex-v2 tensor manifest does not match its architecture")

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

    def _bind_common(self, fp32_tensors: dict[str, np.ndarray]) -> None:
        self._emb = fp32_tensors["emb.weight"]
        self._emb_syms = np.ascontiguousarray(self._emb[: len(SYMBOLS)])
        self._emb_syms_T = np.ascontiguousarray(self._emb_syms.T)
        self._src_pos = fp32_tensors["src_pos.weight"]
        self._dst_pos = fp32_tensors["dst_pos.weight"]
        self._enc_norm = fp32_tensors["enc_norm.weight"]
        self._dec_norm = fp32_tensors["dec_norm.weight"]
        self._ood_bias = fp32_tensors["ood.bias"]
        self._trust_bias = fp32_tensors["trust.bias"]

    def _init_int8(self, loaded: dict) -> None:
        qw: dict[str, tuple[np.ndarray, np.ndarray]] = loaded["quantized"]
        fw: dict[str, np.ndarray] = loaded["fp32"]
        self._bind_common(fw)
        self._int8_bytes = int(loaded["size_bytes"])
        self._quantized_keys = tuple(sorted(qw))
        self.int8_active = True

        self._scales = {k: sc for k, (_, sc) in qw.items()}
        self._ood_q_t = np.ascontiguousarray(qw["ood.weight"][0].T)
        self._ood_s = qw["ood.weight"][1]
        self._trust_q_t = np.ascontiguousarray(qw["trust.weight"][0].T)
        self._trust_s = qw["trust.weight"][1]
        self._ptr_k_q_t = np.ascontiguousarray(qw["ptr_k.weight"][0].T)
        self._ptr_k_s = qw["ptr_k.weight"][1]
        self._ptr_q_q_t = np.ascontiguousarray(qw["ptr_q.weight"][0].T)
        self._ptr_q_s = qw["ptr_q.weight"][1]

        enc_layers = []
        for i in range(ENCODERS):
            q_q, q_s = qw[f"enc.{i}.self_attn.q.weight"]
            k_q, k_s = qw[f"enc.{i}.self_attn.k.weight"]
            v_q, v_s = qw[f"enc.{i}.self_attn.v.weight"]
            qkv_q_t = np.ascontiguousarray(np.concatenate((q_q, k_q, v_q), axis=0).T)
            qkv_s = np.ascontiguousarray(np.concatenate((q_s, k_s, v_s)))
            o_q, o_s = qw[f"enc.{i}.self_attn.o.weight"]
            u_q, u_s = qw[f"enc.{i}.up.weight"]
            d_q, d_s = qw[f"enc.{i}.down.weight"]
            enc_layers.append(
                (
                    fw[f"enc.{i}.norm1.weight"],
                    qkv_q_t,
                    qkv_s,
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
            sqkv_q_t = np.ascontiguousarray(np.concatenate((sq_q, sk_q, sv_q), axis=0).T)
            sqkv_s = np.ascontiguousarray(np.concatenate((sq_s, sk_s, sv_s)))
            so_q, so_s = qw[f"dec.{i}.self_attn.o.weight"]
            cq_q, cq_s = qw[f"dec.{i}.cross.q.weight"]
            co_q, co_s = qw[f"dec.{i}.cross.o.weight"]
            up_q, up_s = qw[f"dec.{i}.up.weight"]
            dn_q, dn_s = qw[f"dec.{i}.down.weight"]
            items = (
                ("sqkv", sqkv_q_t, sqkv_s, (WIDTH, 3 * WIDTH)),
                (f"dec.{i}.self_attn.o.weight", np.ascontiguousarray(so_q.T), so_s, (WIDTH, WIDTH)),
                (f"dec.{i}.cross.q.weight", np.ascontiguousarray(cq_q.T), cq_s, (WIDTH, WIDTH)),
                (f"dec.{i}.cross.o.weight", np.ascontiguousarray(co_q.T), co_s, (WIDTH, WIDTH)),
                (f"dec.{i}.up.weight", np.ascontiguousarray(up_q.T), up_s, (WIDTH, FF)),
                (f"dec.{i}.down.weight", np.ascontiguousarray(dn_q.T), dn_s, (FF, WIDTH)),
            )
            slices = []
            for name, arr_t, sc, shp_t in items:
                flat = arr_t.ravel()
                dec_parts.append(flat)
                slices.append((off, off + flat.size, shp_t, sc, name))
                off += flat.size
            dec_meta.append(
                (
                    fw[f"dec.{i}.norm1.weight"],
                    fw[f"dec.{i}.norm_cross.weight"],
                    fw[f"dec.{i}.norm2.weight"],
                    slices,
                )
            )
        self._dec_slab_q = np.ascontiguousarray(np.concatenate(dec_parts))

        meta_specs = []
        for i, (n1, nc, n2, slices) in enumerate(dec_meta):
            layer_items = []
            for s0, s1, shp_t, sc, name in slices:
                q_t = self._dec_slab_q[s0:s1].reshape(shp_t)
                layer_items.append((s0, s1, shp_t, q_t, sc))
                if name == "sqkv":
                    dec_views[f"dec.{i}.self_attn.q.weight"] = q_t[:, :WIDTH].T
                    dec_views[f"dec.{i}.self_attn.k.weight"] = q_t[:, WIDTH : 2 * WIDTH].T
                    dec_views[f"dec.{i}.self_attn.v.weight"] = q_t[:, 2 * WIDTH :].T
                else:
                    dec_views[name] = q_t.T
            meta_specs.append((n1, nc, n2, tuple(layer_items)))
        self._dec_meta_q = tuple(meta_specs)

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
        self.weights["ood.weight"] = self._ood_q_t.T
        self.weights["trust.weight"] = self._trust_q_t.T
        self.weights["ptr_k.weight"] = self._ptr_k_q_t.T
        self.weights["ptr_q.weight"] = self._ptr_q_q_t.T
        self.weights.update(dec_views)

        self._linear_q_t = {
            k: (self.weights[k].T, self._scales[k]) for k in self._quantized_keys
        }
        self._dec_q_views = tuple(
            (
                n1,
                nc,
                n2,
                items[0][3],
                items[0][4],
                items[1][3],
                items[1][4],
                items[2][3],
                items[2][4],
                items[3][3],
                items[3][4],
                items[4][3],
                items[4][4],
                items[5][3],
                items[5][4],
            )
            for n1, nc, n2, items in self._dec_meta_q
        )

    def _init_fp32(self, raw: dict[str, np.ndarray]) -> None:
        self._bind_common(raw)
        self._int8_bytes = 0
        self._quantized_keys = ()
        self._scales = {}
        self.int8_active = False

        self._ood_t = np.ascontiguousarray(raw["ood.weight"].T)
        self._trust_t = np.ascontiguousarray(raw["trust.weight"].T)
        self._ptr_k_t = np.ascontiguousarray(raw["ptr_k.weight"].T)
        self._ptr_q_t = np.ascontiguousarray(raw["ptr_q.weight"].T)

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
            sqkv_t = np.ascontiguousarray(
                np.concatenate(
                    (
                        raw[f"dec.{i}.self_attn.q.weight"],
                        raw[f"dec.{i}.self_attn.k.weight"],
                        raw[f"dec.{i}.self_attn.v.weight"],
                    ),
                    axis=0,
                ).T
            )
            items = (
                (sqkv_t, (WIDTH, 3 * WIDTH)),
                (np.ascontiguousarray(raw[f"dec.{i}.self_attn.o.weight"].T), (WIDTH, WIDTH)),
                (np.ascontiguousarray(raw[f"dec.{i}.cross.q.weight"].T), (WIDTH, WIDTH)),
                (np.ascontiguousarray(raw[f"dec.{i}.cross.o.weight"].T), (WIDTH, WIDTH)),
                (np.ascontiguousarray(raw[f"dec.{i}.up.weight"].T), (WIDTH, FF)),
                (np.ascontiguousarray(raw[f"dec.{i}.down.weight"].T), (FF, WIDTH)),
            )
            sl = []
            for arr_t, shp_t in items:
                fl = arr_t.ravel()
                dec_parts.append(fl)
                sl.append((off, off + fl.size, shp_t))
                off += flat_len(fl)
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
        self.weights["ood.weight"] = self._ood_t.T
        self.weights["trust.weight"] = self._trust_t.T
        self.weights["ptr_k.weight"] = self._ptr_k_t.T
        self.weights["ptr_q.weight"] = self._ptr_q_t.T
        for i, (_, _, _, sqkv_t, so_t, cq_t, co_t, up_t, dn_t) in enumerate(self._dec_fp32):
            self.weights[f"dec.{i}.self_attn.q.weight"] = sqkv_t[:, :WIDTH].T
            self.weights[f"dec.{i}.self_attn.k.weight"] = sqkv_t[:, WIDTH : 2 * WIDTH].T
            self.weights[f"dec.{i}.self_attn.v.weight"] = sqkv_t[:, 2 * WIDTH :].T
            self.weights[f"dec.{i}.self_attn.o.weight"] = so_t.T
            self.weights[f"dec.{i}.cross.q.weight"] = cq_t.T
            self.weights[f"dec.{i}.cross.o.weight"] = co_t.T
            self.weights[f"dec.{i}.up.weight"] = up_t.T
            self.weights[f"dec.{i}.down.weight"] = dn_t.T
        self._linear_fp32 = {
            k: v for k, v in self.weights.items() if v.ndim == 2 and k not in _NON_QUANTIZED_2D
        }

    def _init_shared_buffers(self) -> None:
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
        self._buf_pq = np.empty(WIDTH, dtype=np.float32)
        self._buf_tok = np.empty(len(SYMBOLS), dtype=np.float32)
        self._buf_ptr = np.empty(MAX_SRC, dtype=np.float32)
        self._buf_sc = np.empty(HEADS * MAX_DST, dtype=np.float32)
        self._buf_max1 = np.empty((HEADS, 1), dtype=np.float32)
        self._buf_att = np.empty((HEADS, 1, D_HEAD), dtype=np.float32)
        self._buf_csc = np.empty(HEADS * MAX_SRC, dtype=np.float32)
        self._legal_id_cache: dict[tuple[str, ...], list[int]] = {}

    def linear(self, value: np.ndarray, key: str) -> np.ndarray:
        wkey = key + ".weight"
        if self.int8_active and wkey in self._linear_q_t:
            w_q_t, scale = self._linear_q_t[wkey]
            return linear_int8(value, w_q_t, scale)
        if not self.int8_active and wkey in self._linear_fp32:
            return np.matmul(value, self._linear_fp32[wkey].T)
        return np.matmul(value, self.weights[wkey].T)

    def norm(self, value: np.ndarray, key: str) -> np.ndarray:
        weight = self.weights[key + ".weight"]
        if value.ndim == 1:
            return _norm1d_into(value, weight, np.empty_like(value))
        return _norm(value, weight)

    def feed(self, value: np.ndarray, prefix: str) -> np.ndarray:
        return self.linear(_gelu(self.linear(self.norm(value, prefix + "norm2"), prefix + "up")), prefix + "down")

    def encode(self, ids) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        idx_list = list(ids)
        length = len(idx_list)
        x = self._emb[idx_list] + self._src_pos[:length]
        if self.int8_active:
            # ``linear_int8`` dequantizes each weight into one reusable
            # thread-local scratch and applies the scale to the (small) output.
            # This keeps the whole INT8 encoder path at one 786 KiB scratch
            # instead of materialising ~12 MiB of FP32 weights, which would push
            # the shipped CLI over its 95 MiB RSS gate.
            for n1, qkv_q_t, qkv_s, o_q_t, o_s, n2, up_q_t, up_s, dn_q_t, dn_s in self._enc_q:
                qkv = linear_int8(_norm(x, n1), qkv_q_t, qkv_s)
                q = _shape(qkv[:, :WIDTH])
                k = _shape(qkv[:, WIDTH : 2 * WIDTH])
                v = _shape(qkv[:, 2 * WIDTH :])
                scores = np.matmul(q, k.transpose(0, 2, 1)) * _SCALE
                att = np.matmul(_softmax(scores), v).transpose(1, 0, 2).reshape(length, WIDTH)
                x = x + linear_int8(att, o_q_t, o_s)
                h = linear_int8(_norm(x, n2), up_q_t, up_s)
                x = x + linear_int8(_gelu_inplace(h), dn_q_t, dn_s)
            x = _norm(x, self._enc_norm)
            pooled = x.mean(axis=0)
            ood = linear_int8(pooled, self._ood_q_t, self._ood_s) + self._ood_bias
            trust = linear_int8(pooled, self._trust_q_t, self._trust_s) + self._trust_bias
            return x, ood, trust[0]

        for n1, qkv_t, o_t, n2, up_t, dn_t in self._enc_fp32:
            qkv = np.dot(_norm(x, n1), qkv_t)
            q = _shape(qkv[:, :WIDTH])
            k = _shape(qkv[:, WIDTH : 2 * WIDTH])
            v = _shape(qkv[:, 2 * WIDTH :])
            scores = np.matmul(q, k.transpose(0, 2, 1)) * _SCALE
            att = np.matmul(_softmax(scores), v).transpose(1, 0, 2).reshape(length, WIDTH)
            x = x + np.dot(att, o_t)
            h = np.dot(_norm(x, n2), up_t)
            x = x + np.dot(_gelu_inplace(h), dn_t)
        x = _norm(x, self._enc_norm)
        pooled = x.mean(axis=0)
        ood = np.dot(pooled, self._ood_t) + self._ood_bias
        trust = np.dot(pooled, self._trust_t) + self._trust_bias
        return x, ood, trust[0]

    def _compute_pointer_keys(self, encoded: np.ndarray) -> np.ndarray:
        if self.int8_active:
            return linear_int8(encoded, self._ptr_k_q_t, self._ptr_k_s)
        return np.dot(encoded, self._ptr_k_t)

    def decoder_memory(self, encoded: np.ndarray):
        pairs = []
        if self.int8_active:
            for ckv_q_t, ckv_s in self._ckv_q:
                ckv = linear_int8(encoded, ckv_q_t, ckv_s)
                pairs.append(
                    (
                        np.ascontiguousarray(_shape(ckv[:, :WIDTH])),
                        np.ascontiguousarray(_shape(ckv[:, WIDTH:])),
                    )
                )
        else:
            for ckv_t in self._ckv_fp32:
                ckv = np.dot(encoded, ckv_t)
                pairs.append(
                    (
                        np.ascontiguousarray(_shape(ckv[:, :WIDTH])),
                        np.ascontiguousarray(_shape(ckv[:, WIDTH:])),
                    )
                )
        return pairs, self._compute_pointer_keys(encoded)

    def _decoder_memory_t(self, encoded: np.ndarray):
        pairs = []
        if self.int8_active:
            for ckv_q_t, ckv_s in self._ckv_q:
                ckv = linear_int8(encoded, ckv_q_t, ckv_s)
                pairs.append(
                    (
                        np.ascontiguousarray(_shape(ckv[:, :WIDTH]).transpose(0, 2, 1)),
                        np.ascontiguousarray(_shape(ckv[:, WIDTH:])),
                    )
                )
        else:
            for ckv_t in self._ckv_fp32:
                ckv = np.dot(encoded, ckv_t)
                pairs.append(
                    (
                        np.ascontiguousarray(_shape(ckv[:, :WIDTH]).transpose(0, 2, 1)),
                        np.ascontiguousarray(_shape(ckv[:, WIDTH:])),
                    )
                )
        return tuple(pairs), np.ascontiguousarray(self._compute_pointer_keys(encoded).T)

    def logits(self, y: np.ndarray, pointer_keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        token = np.dot(y, self._emb_syms_T)
        if self.int8_active:
            pq = linear_int8(y, self._ptr_q_q_t, self._ptr_q_s)
        else:
            pq = np.dot(y, self._ptr_q_t)
        pointer = np.matmul(pq, pointer_keys.T) * _PTR_SCALE
        return token, pointer

    def _populate_dec_slab(self, buf: np.ndarray) -> tuple:
        return populate_prescaled_dec_slab_t(buf, self._dec_meta_q)

    def _step_from_bound_fp32(
        self,
        token: int,
        position: int,
        cross_pairs_t: tuple[tuple[np.ndarray, np.ndarray], ...],
        dlayers: tuple,
        cache: tuple,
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
        b_att_flat = b_att.reshape(WIDTH)
        p1 = position + 1
        src_len = cross_pairs_t[0][0].shape[2]
        sc3 = self._buf_sc[: HEADS * p1].reshape(HEADS, p1, 1)
        sc2 = sc3[:, :, 0]
        csc3 = self._buf_csc[: HEADS * src_len].reshape(HEADS, 1, src_len)
        cs = csc3[:, 0, :]

        np.add(self._emb[token], self._dst_pos[position], out=by)
        for idx, (n1, nc, n2, sqkv_t, so_t, cq_t, co_t, up_t, dn_t) in enumerate(dlayers):
            np.dot(_norm1d_into(by, n1, bz), sqkv_t, out=b_sqkv)
            sqkv3 = b_sqkv.reshape(3, HEADS, D_HEAD)
            ck, cv = cache[idx]
            ck[:, position] = sqkv3[1]
            cv[:, position] = sqkv3[2]
            np.matmul(ck[:, :p1, :], sqkv3[0, :, :, None], out=sc3)
            sc2 *= _SCALE
            sc2.max(axis=1, keepdims=True, out=b_max1)
            sc2 -= b_max1
            np.exp(sc2, out=sc2)
            sc2.sum(axis=1, keepdims=True, out=b_max1)
            sc2 /= b_max1
            np.matmul(sc2[:, None, :], cv[:, :p1, :], out=b_att)
            np.dot(b_att_flat, so_t, out=b_so)
            by += b_so

            np.dot(_norm1d_into(by, nc, bz), cq_t, out=b_cq)
            c_k_t, c_v = cross_pairs_t[idx]
            np.matmul(b_cq.reshape(HEADS, 1, D_HEAD), c_k_t, out=csc3)
            cs *= _SCALE
            cs.max(axis=1, keepdims=True, out=b_max1)
            cs -= b_max1
            np.exp(cs, out=cs)
            cs.sum(axis=1, keepdims=True, out=b_max1)
            cs /= b_max1
            np.matmul(cs[:, None, :], c_v, out=b_att)
            np.dot(b_att_flat, co_t, out=b_co)
            by += b_co

            np.dot(_norm1d_into(by, n2, bz), up_t, out=b_up)
            _gelu_1d_inplace(b_up, b_gelu)
            np.dot(b_up, dn_t, out=b_dn)
            by += b_dn
        return _norm1d_into(by, self._dec_norm, bz)

    def _token(self, token: int, position: int, pairs, cache) -> np.ndarray:
        """Single incremental KV-cache step returning shape (1, WIDTH)."""
        cross_pairs_t = tuple((k.transpose(0, 2, 1), v) for k, v in pairs)
        with self._lock:
            if self.int8_active:
                with cached_decoder_slab(
                    "cortex_v2",
                    self._weights_sha256,
                    self._dec_slab_q.size,
                    self._populate_dec_slab,
                ) as dlayers:
                    hidden = self._step_from_bound_fp32(
                        token, position, cross_pairs_t, dlayers, cache
                    )
                    return hidden[None, :].copy()
            hidden = self._step_from_bound_fp32(
                token, position, cross_pairs_t, self._dec_fp32, cache
            )
            return hidden[None, :].copy()

    def _decode_full_prefix(self, encoded: np.ndarray, prefix_ids) -> np.ndarray:
        """Uncached full-prefix causal reference decoder (no self/cross KV cache)."""
        ids = list(prefix_ids)
        tgt_len = len(ids)
        row = np.arange(tgt_len)
        causal = (row[None, :] <= row[:, None])[None, :, :]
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
                sqkv = linear_int8(_norm(y, n1), sqkv_qt, sqkv_s)
                att = _attend(
                    sqkv[:, :WIDTH],
                    _shape(sqkv[:, WIDTH : 2 * WIDTH]),
                    _shape(sqkv[:, 2 * WIDTH :]),
                    causal,
                )
                y = y + linear_int8(att, so_qt, so_s)
                cq = linear_int8(_norm(y, nc), cq_qt, cq_s)
                ckv = linear_int8(encoded, *self._ckv_q[idx])
                catt = _attend(cq, _shape(ckv[:, :WIDTH]), _shape(ckv[:, WIDTH:]))
                y = y + linear_int8(catt, co_qt, co_s)
                h = linear_int8(_norm(y, n2), up_qt, up_s)
                y = y + linear_int8(_gelu(h), dn_qt, dn_s)
            return _norm(y, self._dec_norm)

        for idx, (n1, nc, n2, sqkv_t, so_t, cq_t, co_t, up_t, dn_t) in enumerate(self._dec_fp32):
            sqkv = np.dot(_norm(y, n1), sqkv_t)
            att = _attend(
                sqkv[:, :WIDTH],
                _shape(sqkv[:, WIDTH : 2 * WIDTH]),
                _shape(sqkv[:, 2 * WIDTH :]),
                causal,
            )
            y = y + np.dot(att, so_t)
            cq = np.dot(_norm(y, nc), cq_t)
            ckv = np.dot(encoded, self._ckv_fp32[idx])
            catt = _attend(cq, _shape(ckv[:, :WIDTH]), _shape(ckv[:, WIDTH:]))
            y = y + np.dot(catt, co_t)
            h = np.dot(_norm(y, n2), up_t)
            y = y + np.dot(_gelu_inplace(h), dn_t)
        return _norm(y, self._dec_norm)

    @staticmethod
    def _cache_alloc():
        return [
            (np.empty((HEADS, MAX_DST, D_HEAD), dtype=np.float32), np.empty((HEADS, MAX_DST, D_HEAD), dtype=np.float32))
            for _ in range(DECODERS)
        ]

    @staticmethod
    def _cache():
        return CortexV2._cache_alloc()

    def witness(self, source, target, *, use_kv_cache: bool = True):
        if not self.active:
            raise ValueError(self.error or "Cortex-v2 is inactive")
        encoded, novelty, trust = self.encode(source)
        if not use_kv_cache:
            hidden = self._decode_full_prefix(encoded, target)
            pointer_keys = self._compute_pointer_keys(encoded)
            token, pointer = self.logits(hidden, pointer_keys)
            return token, pointer, novelty, np.asarray(trust)

        pairs, pointer_keys = self.decoder_memory(encoded)
        cross_pairs_t = tuple((k.transpose(0, 2, 1), v) for k, v in pairs)
        tgt = list(target)
        out_hidden = np.empty((len(tgt), WIDTH), dtype=np.float32)
        with self._lock:
            if self.int8_active:
                with cached_decoder_slab(
                    "cortex_v2",
                    self._weights_sha256,
                    self._dec_slab_q.size,
                    self._populate_dec_slab,
                ) as dlayers:
                    for pos, tok in enumerate(tgt):
                        out_hidden[pos] = self._step_from_bound_fp32(
                            int(tok), pos, cross_pairs_t, dlayers, self._cache
                        )
            else:
                for pos, tok in enumerate(tgt):
                    out_hidden[pos] = self._step_from_bound_fp32(
                        int(tok), pos, cross_pairs_t, self._dec_fp32, self._cache
                    )
        token, pointer = self.logits(out_hidden, pointer_keys)
        return token, pointer, novelty, np.asarray(trust)

    def predict(
        self,
        text,
        context=None,
        *,
        check_thresholds: bool = True,
        use_kv_cache: bool = True,
    ):
        started = time.perf_counter()
        confidence, probability, energy = 0.0, 1.0, 0.0

        def done(plan, valid, reason=""):
            return Prediction(
                plan,
                confidence,
                probability,
                energy,
                (time.perf_counter() - started) * 1000.0,
                valid,
                reason,
            )

        if not self.active:
            return done(None, False, self.error)
        context = context or {}
        try:
            source = self.vocab.source(text, context_prefix(context))
            encoded, novelty, trust = self.encode(source.ids)
            temperature = max(0.05, float(self.meta.get("ood_temperature", 1.0)))
            scale = novelty / temperature
            max_s = float(scale.max())
            energy = -float(temperature * (max_s + math.log(float(np.exp(scale - max_s).sum()))))
            probability = float(_softmax(scale)[1])
            confidence = _sigmoid(float(trust) / float(self.meta.get("trust_temperature", 1.0)))
            if check_thresholds and probability >= float(self.meta.get("ood_cutoff", 0.5)):
                return done(None, True, "OOD")
            if check_thresholds and confidence < float(self.meta.get("confidence_cutoff", 0.25)):
                return done(None, True, "low confidence")

            grammar = PlanGrammar(source, context, allow_abstain=False)
            vids = self.vocab.ids
            syms = self.vocab.symbols
            token = vids["BOS"]

            if not use_kv_cache:
                pointer_keys = self._compute_pointer_keys(encoded)
                prefix = [token]
                collect_enabled = gc.isenabled()
                if collect_enabled:
                    gc.disable()
                try:
                    for _ in range(MAX_DST):
                        legal = grammar.legal()
                        if not legal:
                            break
                        hidden = self._decode_full_prefix(encoded, prefix)[-1:]
                        token_logits, pointer_logits = self.logits(hidden, pointer_keys)
                        ids = [vids[value] for value in legal]
                        token = ids[int(token_logits[0, ids].argmax())]
                        symbol = syms[token]
                        pointer = None
                        if symbol in {"COPY_START", "COPY_END"}:
                            candidates = grammar.pointer_choices(symbol)
                            if not candidates:
                                return done(None, True, "no legal source span")
                            pointer = candidates[int(pointer_logits[0, list(candidates)].argmax())]
                            if symbol == "COPY_START":
                                token = vids["PTR_" + str(pointer)]
                        grammar.accept(symbol, pointer)
                        if grammar.done:
                            return done(grammar.result(confidence), True)
                        prefix.append(token)
                finally:
                    if collect_enabled:
                        gc.enable()
                return done(None, True, "incomplete decode")

            cross_pairs_t, ptr_keys_t = self._decoder_memory_t(encoded)
            src_len = len(source.ids)
            b_tok = self._buf_tok
            ptr_out = self._buf_ptr[:src_len]
            b_pq = self._buf_pq

            emb_syms_t = self._emb_syms_T
            legal_cache = self._legal_id_cache

            collect_enabled = gc.isenabled()
            if collect_enabled:
                gc.disable()
            try:
                with self._lock:
                    if self.int8_active:
                        with cached_decoder_slab(
                            "cortex_v2",
                            self._weights_sha256,
                            self._dec_slab_q.size,
                            self._populate_dec_slab,
                        ) as dlayers:
                            for pos in range(MAX_DST):
                                legal = grammar.legal()
                                if not legal:
                                    break
                                hidden = self._step_from_bound_fp32(
                                    token, pos, cross_pairs_t, dlayers, self._cache
                                )
                                np.dot(hidden, emb_syms_t, out=b_tok)
                                ids = legal_cache.get(legal)
                                if ids is None:
                                    ids = [vids[value] for value in legal]
                                    legal_cache[legal] = ids
                                token = ids[int(b_tok[ids].argmax())]
                                symbol = syms[token]
                                pointer = None
                                if symbol in {"COPY_START", "COPY_END"}:
                                    candidates = grammar.pointer_choices(symbol)
                                    if not candidates:
                                        return done(None, True, "no legal source span")
                                    linear_int8(hidden, self._ptr_q_q_t, self._ptr_q_s, out=b_pq)
                                    np.dot(b_pq, ptr_keys_t, out=ptr_out)
                                    ptr_out *= _PTR_SCALE
                                    pointer = candidates[int(ptr_out[list(candidates)].argmax())]
                                    if symbol == "COPY_START":
                                        token = vids["PTR_" + str(pointer)]
                                grammar.accept(symbol, pointer)
                                if grammar.done:
                                    return done(grammar.result(confidence), True)
                    else:
                        dlayers = self._dec_fp32
                        for pos in range(MAX_DST):
                            legal = grammar.legal()
                            if not legal:
                                break
                            hidden = self._step_from_bound_fp32(
                                token, pos, cross_pairs_t, dlayers, self._cache
                            )
                            np.dot(hidden, emb_syms_t, out=b_tok)
                            ids = legal_cache.get(legal)
                            if ids is None:
                                ids = [vids[value] for value in legal]
                                legal_cache[legal] = ids
                            token = ids[int(b_tok[ids].argmax())]
                            symbol = syms[token]
                            pointer = None
                            if symbol in {"COPY_START", "COPY_END"}:
                                candidates = grammar.pointer_choices(symbol)
                                if not candidates:
                                    return done(None, True, "no legal source span")
                                np.dot(hidden, self._ptr_q_t, out=b_pq)
                                np.dot(b_pq, ptr_keys_t, out=ptr_out)
                                ptr_out *= _PTR_SCALE
                                pointer = candidates[int(ptr_out[list(candidates)].argmax())]
                                if symbol == "COPY_START":
                                    token = vids["PTR_" + str(pointer)]
                            grammar.accept(symbol, pointer)
                            if grammar.done:
                                return done(grammar.result(confidence), True)
            finally:
                if collect_enabled:
                    gc.enable()
            return done(None, True, "incomplete decode")
        except (ValueError, IndexError, KeyError, FloatingPointError) as error:
            return done(None, False, str(error))


def flat_len(arr: np.ndarray) -> int:
    return int(arr.size)
