"""Pure-NumPy per-output-channel symmetric INT8 quantization engine (W8A32)."""
from __future__ import annotations

from collections.abc import Callable, Iterable
from contextlib import contextmanager
import ctypes
import hashlib
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

QUANT_SCHEME = "w8a32_per_channel"
INT8_FILENAME = "weights_int8.npz"
META_KEY = "__quant_meta__"
NON_QUANTIZED_2D_KEYS = frozenset({"emb.weight", "src_pos.weight", "dst_pos.weight"})
DECODER_SLAB_CACHE_LIMIT = 1

_SCRATCH = threading.local()
_SLAB_LOCK = threading.RLock()
_SLAB_BUF: np.ndarray | None = None
_SLAB_KEY: tuple[str, str, int] | None = None
_SLAB_BOUND: tuple | None = None


def pin_single_thread_blas() -> None:
    """Keep OpenBLAS single-threaded for sub-millisecond small-GEMM/GEMV decoding."""
    if sys.platform != "win32":
        return
    try:
        np_root = Path(np.__file__).resolve().parent
        libs_dir = np_root.parent / "numpy.libs"
        if not libs_dir.is_dir():
            return
        for dll_path in libs_dir.glob("*openblas*.dll"):
            dll = ctypes.CDLL(str(dll_path))
            for symbol in (
                "scipy_openblas_set_num_threads64_",
                "scipy_openblas_set_num_threads",
                "openblas_set_num_threads",
            ):
                setter = getattr(dll, symbol, None)
                if setter is not None:
                    setter.argtypes = [ctypes.c_int]
                    setter(1)
                    return
    except (OSError, AttributeError, TypeError, ValueError):
        return


def _get_scratch(shape: tuple[int, int]) -> np.ndarray:
    """Return a contiguous FP32 thread-local view of ``shape`` without re-allocating."""
    needed = int(shape[0]) * int(shape[1])
    buf = getattr(_SCRATCH, "buf", None)
    if buf is None or buf.size < needed:
        buf = np.empty(max(needed, 768 * 256), dtype=np.float32)
        _SCRATCH.buf = buf
    return buf[:needed].reshape(shape)


def dequantize_slab(slab_q: np.ndarray, *, out: np.ndarray | None = None) -> np.ndarray:
    """Cast a packed 1D INT8 weight slab into a contiguous FP32 buffer."""
    buf = np.empty(slab_q.size, dtype=np.float32) if out is None else out
    np.copyto(buf, slab_q, casting="unsafe")
    return buf


@contextmanager
def cached_decoder_slab(
    model_id: str,
    fp32_sha256: str,
    needed_elems: int,
    populate_fn: Callable[[np.ndarray], tuple],
):
    """Borrow the single shared bounded FP32 decoder slab keyed by ``(model_id, fp32_sha256)``.

    Keeps model weights stored strictly as ``np.int8`` while eliminating per-utterance
    ``VirtualAlloc`` / page-fault / dequantization overhead and keeping at most one
    active decoder slab resident in RAM.
    """
    global _SLAB_BUF, _SLAB_KEY, _SLAB_BOUND
    elems = int(needed_elems)
    key = (str(model_id), str(fp32_sha256), elems)
    with _SLAB_LOCK:
        if _SLAB_KEY != key or _SLAB_BOUND is None or _SLAB_BUF is None or _SLAB_BUF.size < elems:
            if _SLAB_BUF is None or _SLAB_BUF.size < elems:
                _SLAB_BUF = np.empty(elems, dtype=np.float32)
            _SLAB_BOUND = populate_fn(_SLAB_BUF[:elems])
            _SLAB_KEY = key
        yield _SLAB_BOUND


def populate_prescaled_dec_slab_t(
    slab_buf: np.ndarray,
    dec_meta_q: tuple,
) -> tuple:
    """Populate pre-scaled ``(in_features, out_features)`` FP32 decoder views into ``slab_buf``."""
    layers = []
    for n1, nc, n2, items in dec_meta_q:
        bound: list[np.ndarray] = [n1, nc, n2]
        for s0, s1, shape, q_t, scale in items:
            view = slab_buf[s0:s1].reshape(shape)
            np.copyto(view, q_t, casting="unsafe")
            view *= scale
            bound.append(view)
        layers.append(tuple(bound))
    return tuple(layers)


def prescale_linear_t(
    w_q_t: np.ndarray,
    scale: np.ndarray,
    *,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Dequantize a ``(in_features, out_features)`` INT8 weight with per-output scale applied."""
    if w_q_t.ndim != 2 or w_q_t.dtype != np.int8:
        raise ValueError(f"Expected 2D int8 transposed weight, got {w_q_t.dtype} {w_q_t.shape}")
    if scale.shape != (w_q_t.shape[1],):
        raise ValueError(f"Scale shape {scale.shape} != ({w_q_t.shape[1]},)")
    buf = np.empty(w_q_t.shape, dtype=np.float32) if out is None else out
    np.copyto(buf, w_q_t, casting="unsafe")
    np.multiply(buf, scale[None, :], out=buf)
    return buf


def clear_decoder_slab_cache() -> None:
    """Release the cached shared FP32 decoder slab."""
    global _SLAB_BUF, _SLAB_KEY, _SLAB_BOUND
    with _SLAB_LOCK:
        _SLAB_BOUND = None
        _SLAB_KEY = None
        _SLAB_BUF = None


def decoder_slab_cache_info() -> dict:
    """Return telemetry for the bounded shared FP32 decoder slab cache."""
    with _SLAB_LOCK:
        return {
            "limit": DECODER_SLAB_CACHE_LIMIT,
            "active_key": _SLAB_KEY[:2] if _SLAB_KEY is not None else None,
            "buffer_bytes": int(_SLAB_BUF.nbytes) if _SLAB_BUF is not None else 0,
        }


def quantize_linear_per_channel(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize a 2D linear weight ``(out_features, in_features)`` symmetrically per output channel."""
    arr = np.asarray(w, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor, got shape {arr.shape}")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"Cannot quantize empty weight tensor with shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("Cannot quantize weight tensor containing non-finite values")
    max_abs = np.max(np.abs(arr), axis=1)
    scale = np.where(max_abs > np.float32(0.0), max_abs / np.float32(127.0), np.float32(1.0)).astype(
        np.float32
    )
    w_q = np.clip(np.rint(arr / scale[:, None]), -127.0, 127.0).astype(np.int8)
    return np.ascontiguousarray(w_q), np.ascontiguousarray(scale)


def dequantize_linear(
    w_q: np.ndarray,
    scale: np.ndarray,
    *,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Dequantize per-channel INT8 weight ``(out_features, in_features)`` back to FP32."""
    if w_q.ndim != 2 or w_q.dtype != np.int8:
        raise ValueError(f"Expected 2D int8 weight, got {w_q.dtype} {w_q.shape}")
    if scale.ndim != 1 or scale.shape[0] != w_q.shape[0]:
        raise ValueError(f"Scale shape {scale.shape} incompatible with weight shape {w_q.shape}")
    buf = np.empty(w_q.shape, dtype=np.float32) if out is None else out
    np.copyto(buf, w_q, casting="unsafe")
    np.multiply(buf, scale[:, None], out=buf)
    return buf


def linear_int8(
    x: np.ndarray,
    w_q_t: np.ndarray,
    scale: np.ndarray,
    out: np.ndarray | None = None,
    *,
    scratch: np.ndarray | None = None,
) -> np.ndarray:
    """Compute exact W8A32 linear projection ``(x @ w_q_t.astype(float32)) * scale``.

    Keeps ``w_q_t`` stored strictly as ``np.int8`` of shape ``(in_features, out_features)``
    in RAM and uses a thread-local FP32 scratch buffer + ``np.copyto`` + ``np.matmul``
    (fastest exact pure-NumPy formulation measured under ``OPENBLAS_NUM_THREADS=1``).
    """
    if w_q_t.ndim != 2 or w_q_t.dtype != np.int8:
        raise ValueError(f"Expected 2D int8 transposed weight, got {w_q_t.dtype} {w_q_t.shape}")
    in_features, out_features = w_q_t.shape
    if x.shape[-1] != in_features:
        raise ValueError(f"Input last dim {x.shape[-1]} != weight in_features {in_features}")
    if scale.shape != (out_features,):
        raise ValueError(f"Scale shape {scale.shape} != ({out_features},)")

    buf = _get_scratch((in_features, out_features)) if scratch is None else scratch
    np.copyto(buf, w_q_t, casting="unsafe")
    if x.ndim <= 2:
        if out is None:
            y = np.dot(x, buf)
            y *= scale
            return y
        np.dot(x, buf, out=out)
        np.multiply(out, scale, out=out)
        return out
    if out is None:
        y = np.matmul(x, buf)
        y *= scale
        return y
    np.matmul(x, buf, out=out)
    np.multiply(out, scale, out=out)
    return out


def benchmark_linear_int8(
    in_features: int = 224,
    out_features: int = 576,
    *,
    batch: int = 1,
    iters: int = 400,
) -> dict[str, float]:
    """Benchmark exact pure-NumPy W8A32 formulations and return us/call timings."""
    rng = np.random.default_rng(0)
    x_shape = (in_features,) if batch <= 1 else (batch, in_features)
    x = rng.standard_normal(x_shape, dtype=np.float32)
    w = rng.standard_normal((out_features, in_features), dtype=np.float32)
    w_q, scale = quantize_linear_per_channel(w)
    w_q_t = np.ascontiguousarray(w_q.T)
    out = np.empty((*x_shape[:-1], out_features), dtype=np.float32)
    scratch = np.empty((in_features, out_features), dtype=np.float32)

    def _astype() -> np.ndarray:
        y = np.dot(x, w_q_t.astype(np.float32))
        y *= scale
        return y

    def _copyto_dot() -> np.ndarray:
        np.copyto(scratch, w_q_t, casting="unsafe")
        np.dot(x, scratch, out=out)
        np.multiply(out, scale, out=out)
        return out

    def _copyto_matmul() -> np.ndarray:
        return linear_int8(x, w_q_t, scale, out=out, scratch=scratch)

    timings: dict[str, float] = {}
    for name, fn in (
        ("astype_dot", _astype),
        ("copyto_dot", _copyto_dot),
        ("copyto_matmul", _copyto_matmul),
    ):
        fn()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        timings[name] = round((time.perf_counter() - t0) * 1e6 / iters, 3)
    return timings


def quantize_checkpoint(
    directory: str | Path,
    linear_keys: Iterable[str] | None = None,
) -> dict:
    """Quantize 2D linear weights of ``weights.npz`` in ``directory`` into ``weights_int8.npz``.

    Preserves ``weights.npz`` and ``metadata.json`` byte-for-byte.
    """
    ckpt_dir = Path(directory)
    weights_path = ckpt_dir / "weights.npz"
    if not weights_path.is_file():
        raise FileNotFoundError(f"Missing FP32 checkpoint weights: {weights_path}")

    source_sha = hashlib.sha256(weights_path.read_bytes()).hexdigest()
    explicit_keys = None if linear_keys is None else set(linear_keys)

    save_payload: dict[str, np.ndarray] = {}
    quantized_keys: list[str] = []
    non_quantized_keys: list[str] = []

    with np.load(weights_path, allow_pickle=False) as archive:
        available = set(archive.files)
        if explicit_keys is not None:
            missing = sorted(explicit_keys - available)
            if missing:
                raise ValueError(f"Missing requested linear_keys in weights.npz: {missing}")
        for key in sorted(archive.files):
            arr = np.asarray(archive[key], dtype=np.float32)
            should_quantize = (
                key in explicit_keys
                if explicit_keys is not None
                else (arr.ndim == 2 and key not in NON_QUANTIZED_2D_KEYS)
            )
            if should_quantize:
                if arr.ndim != 2:
                    raise ValueError(f"Requested linear key {key!r} is not 2D: {arr.shape}")
                w_q, scale = quantize_linear_per_channel(arr)
                save_payload[f"{key}.q"] = w_q
                save_payload[f"{key}.scale"] = scale
                quantized_keys.append(key)
            else:
                save_payload[key] = np.ascontiguousarray(arr)
                non_quantized_keys.append(key)

    meta = {
        "version": 1,
        "quant_scheme": QUANT_SCHEME,
        "source_fp32_sha256": source_sha,
        "quantized_keys": quantized_keys,
        "non_quantized_keys": non_quantized_keys,
    }
    save_payload[META_KEY] = np.asarray(
        json.dumps(meta, sort_keys=True, ensure_ascii=True).encode("utf-8"),
        dtype="S",
    )

    out_path = ckpt_dir / INT8_FILENAME
    fd, tmp_name = tempfile.mkstemp(prefix=".weights_int8_", suffix=".npz", dir=ckpt_dir)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            np.savez_compressed(handle, **save_payload)
        os.replace(tmp_path, out_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    clear_decoder_slab_cache()
    return {
        **meta,
        "path": str(out_path),
        "size_bytes": out_path.stat().st_size,
    }


def load_int8_weights(
    directory: str | Path,
    expected_fp32_sha256: str,
) -> dict | None:
    """Load and verify ``weights_int8.npz`` against ``expected_fp32_sha256``.

    Returns ``None`` on missing file, digest mismatch, or malformed/corrupt tensors
    so runtimes cleanly fall back to FP32.
    """
    ckpt_dir = Path(directory)
    int8_path = ckpt_dir / INT8_FILENAME
    if not int8_path.is_file() or not expected_fp32_sha256:
        return None
    try:
        size_bytes = int8_path.stat().st_size
        if size_bytes <= 0:
            return None
        with np.load(int8_path, allow_pickle=False) as archive:
            if META_KEY not in archive.files:
                return None
            raw_meta = archive[META_KEY]
            meta = json.loads(bytes(raw_meta.tobytes()).decode("utf-8"))
            if not isinstance(meta, dict):
                return None
            if meta.get("quant_scheme") != QUANT_SCHEME:
                return None
            if meta.get("source_fp32_sha256") != expected_fp32_sha256:
                return None
            q_keys = meta.get("quantized_keys")
            nq_keys = meta.get("non_quantized_keys")
            if not isinstance(q_keys, list) or not isinstance(nq_keys, list) or not q_keys:
                return None

            quantized: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            fp32: dict[str, np.ndarray] = {}
            files = set(archive.files)
            for key in q_keys:
                qk, sk = f"{key}.q", f"{key}.scale"
                if qk not in files or sk not in files:
                    return None
                w_q = np.ascontiguousarray(archive[qk])
                scale = np.ascontiguousarray(archive[sk])
                if (
                    w_q.dtype != np.int8
                    or w_q.ndim != 2
                    or scale.dtype != np.float32
                    or scale.ndim != 1
                    or scale.shape[0] != w_q.shape[0]
                    or not np.isfinite(scale).all()
                    or np.any(scale <= 0.0)
                ):
                    return None
                quantized[key] = (w_q, scale)

            for key in nq_keys:
                if key not in files:
                    return None
                arr = np.ascontiguousarray(archive[key])
                if arr.dtype != np.float32 or not np.isfinite(arr).all():
                    return None
                fp32[key] = arr

            expected_files = {META_KEY} | {f"{k}.q" for k in q_keys} | {f"{k}.scale" for k in q_keys} | set(nq_keys)
            if files != expected_files:
                return None

        return {
            "meta": meta,
            "quantized": quantized,
            "fp32": fp32,
            "size_bytes": size_bytes,
        }
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError, UnicodeDecodeError):
        return None
