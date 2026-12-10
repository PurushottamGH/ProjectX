"""Optional local std-only Rust acceleration with an equivalent Python fallback.

The named-candidate pipeline hashes features inside Rust. Historical projected
kernels remain available. This facade performs no learning, network access,
authority decisions, or task execution. Prepared batches own
their ctypes allocations and permit honest kernel-only timing without repeated
marshalling. Every ordinary API validates and copies its inputs before FFI.
"""
import ast
from bisect import bisect_right
import ctypes as ct
import math
from pathlib import Path
import re
import statistics
import struct
import sys
import time

_I64_MIN, _I64_MAX = -(2**63), 2**63 - 1
_LIBRARY = None
_LOAD_ATTEMPTED = False
_PARITY = False
_FALLBACK_PARITY = False
_PACKAGED_RUST_VERSION = "1.99.1"
_MEASUREMENT = {"speedup_ratio": 0.0, "end_to_end_speedup_ratio": 0.0}
_D, _U, _S, _I, _B, _Q = (ct.c_double, ct.c_uint32, ct.c_size_t,
                           ct.c_int64, ct.c_uint8, ct.c_uint64)


class _FeatureRow(ct.Structure):
    _fields_ = [('tokens', ct.POINTER(_B)), ('tokens_len', _S),
                ('values', ct.POINTER(_D)), ('features', _S)]


# Keys and ctypes token buffers are immutable. Values and weights are never cached.
_TOKEN_LAYOUTS = {}
_TOKEN_LAYOUT_BYTES = 0


def _library():
    global _LIBRARY, _LOAD_ATTEMPTED
    if not _LOAD_ATTEMPTED:
        _LOAD_ATTEMPTED = True
        path = Path(__file__).resolve().parents[1] / "native" / "projectx_rust_core.dll"
        try:
            library = ct.CDLL(str(path))
            sparse = [ct.POINTER(_S), _S, ct.POINTER(_U), ct.POINTER(_D), _S, _S]
            library.px_rank_linear_batch.argtypes = sparse + [ct.POINTER(_D), _S, _D, ct.POINTER(_D), _S]
            library.px_rank_mlp_batch.argtypes = sparse + [ct.POINTER(_D), _S, ct.POINTER(_D), _S,
                                                         ct.POINTER(_D), _S, _D, ct.POINTER(_D), _S]
            library.px_eval_poly_int64_batch.argtypes = [ct.POINTER(_S), _S, ct.POINTER(_B),
                ct.POINTER(_I), _S, _S, ct.POINTER(_I), _S, ct.POINTER(_I), ct.POINTER(_B), _S]
            library.px_token_jaccard_and_edit_distance.argtypes = [ct.POINTER(_B), _S,
                ct.POINTER(_B), _S, ct.POINTER(_U), _S, ct.POINTER(_U), _S, ct.POINTER(_D), ct.POINTER(_U)]
            for name in ("px_rank_linear_batch", "px_rank_mlp_batch", "px_eval_poly_int64_batch",
                         "px_token_jaccard_and_edit_distance"):
                getattr(library, name).restype = ct.c_int32
            library.px_rust_version.argtypes = []
            library.px_rust_version.restype = ct.c_char_p
            # Optional exports permit an older DLL to retain its v19 contracts.
            if hasattr(library, 'px_hash_and_score_candidates_f64'):
                library.px_hash_and_score_candidates_f64.argtypes = [ct.POINTER(_FeatureRow), _S,
                    ct.POINTER(_D), _S, _D, ct.POINTER(_D), _S]
                library.px_hash_and_score_candidates_f64.restype = ct.c_int32
            if hasattr(library, 'px_simulate_workspace_plan_hash'):
                library.px_simulate_workspace_plan_hash.argtypes = [ct.POINTER(_B), _S,
                    ct.POINTER(_B), _S]
                library.px_simulate_workspace_plan_hash.restype = ct.c_int32
            if hasattr(library, 'px_scan_identifier_tokens_u64'):
                library.px_scan_identifier_tokens_u64.argtypes = [
                    ct.POINTER(_B), _S, ct.POINTER(_Q), _S,
                    ct.POINTER(_S), ct.POINTER(_S), ct.POINTER(_S)]
                library.px_scan_identifier_tokens_u64.restype = ct.c_int32
            _LIBRARY = library
        except (OSError, AttributeError, ImportError):
            _LIBRARY = None
    return _LIBRARY


def _flag(value):
    if type(value) is not bool:
        raise ValueError("use_native must be a Boolean")


def _number(value):
    if type(value) not in (int, float) or not -1e6 <= value <= 1e6 or not math.isfinite(value):
        raise ValueError("accelerator numbers must be finite and bounded by one million")
    return float(value)


def _vector(value, length):
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ValueError("invalid accelerator vector shape")
    return tuple(_number(v) for v in value)


def _rows(value):
    if not isinstance(value, (list, tuple)) or len(value) > 4096:
        raise ValueError("accelerator requires at most 4096 sparse rows")
    result = []
    for row in value:
        if not isinstance(row, dict) or len(row) > 512:
            raise ValueError("each projected sparse row must be a bounded dictionary")
        # Preserve insertion/summation order for bit-for-bit Python float parity.
        if any(type(k) is not int or not 0 <= k < 512 for k in row):
            raise ValueError("projected indices must be integers from zero through 511")
        result.append(tuple((k, _number(v)) for k, v in row.items()))
    return tuple(result)


def _array(kind, values):
    return (kind * len(values))(*values)


_SCAN_MAX_BYTES = 16 * 1024 * 1024
_SCAN_MAX_TOKENS = 1_048_576

# Align Python's Unicode property deltas with the packaged Rust scanner.
_RUST_ALPHA_EXTRA = (
    (0x0345, 0x0345),
    (0x0363, 0x036f),
    (0x05b0, 0x05bd),
    (0x05bf, 0x05bf),
    (0x05c1, 0x05c2),
    (0x05c4, 0x05c5),
    (0x05c7, 0x05c7),
    (0x0610, 0x061a),
    (0x064b, 0x0657),
    (0x0659, 0x065f),
    (0x0670, 0x0670),
    (0x06d6, 0x06dc),
    (0x06e1, 0x06e4),
    (0x06e7, 0x06e8),
    (0x06ed, 0x06ed),
    (0x0711, 0x0711),
    (0x0730, 0x073f),
    (0x07a6, 0x07b0),
    (0x0816, 0x0817),
    (0x081b, 0x0823),
    (0x0825, 0x0827),
    (0x0829, 0x082c),
    (0x088f, 0x088f),
    (0x0897, 0x0897),
    (0x08d4, 0x08df),
    (0x08e3, 0x08e9),
    (0x08f0, 0x0903),
    (0x093a, 0x093b),
    (0x093e, 0x094c),
    (0x094e, 0x094f),
    (0x0955, 0x0957),
    (0x0962, 0x0963),
    (0x0981, 0x0983),
    (0x09be, 0x09c4),
    (0x09c7, 0x09c8),
    (0x09cb, 0x09cc),
    (0x09d7, 0x09d7),
    (0x09e2, 0x09e3),
    (0x0a01, 0x0a03),
    (0x0a3e, 0x0a42),
    (0x0a47, 0x0a48),
    (0x0a4b, 0x0a4c),
    (0x0a51, 0x0a51),
    (0x0a70, 0x0a71),
    (0x0a75, 0x0a75),
    (0x0a81, 0x0a83),
    (0x0abe, 0x0ac5),
    (0x0ac7, 0x0ac9),
    (0x0acb, 0x0acc),
    (0x0ae2, 0x0ae3),
    (0x0afa, 0x0afc),
    (0x0b01, 0x0b03),
    (0x0b3e, 0x0b44),
    (0x0b47, 0x0b48),
    (0x0b4b, 0x0b4c),
    (0x0b56, 0x0b57),
    (0x0b62, 0x0b63),
    (0x0b82, 0x0b82),
    (0x0bbe, 0x0bc2),
    (0x0bc6, 0x0bc8),
    (0x0bca, 0x0bcc),
    (0x0bd7, 0x0bd7),
    (0x0c00, 0x0c04),
    (0x0c3e, 0x0c44),
    (0x0c46, 0x0c48),
    (0x0c4a, 0x0c4c),
    (0x0c55, 0x0c56),
    (0x0c5c, 0x0c5c),
    (0x0c62, 0x0c63),
    (0x0c81, 0x0c83),
    (0x0cbe, 0x0cc4),
    (0x0cc6, 0x0cc8),
    (0x0cca, 0x0ccc),
    (0x0cd5, 0x0cd6),
    (0x0cdc, 0x0cdc),
    (0x0ce2, 0x0ce3),
    (0x0cf3, 0x0cf3),
    (0x0d00, 0x0d03),
    (0x0d3e, 0x0d44),
    (0x0d46, 0x0d48),
    (0x0d4a, 0x0d4c),
    (0x0d57, 0x0d57),
    (0x0d62, 0x0d63),
    (0x0d81, 0x0d83),
    (0x0dcf, 0x0dd4),
    (0x0dd6, 0x0dd6),
    (0x0dd8, 0x0ddf),
    (0x0df2, 0x0df3),
    (0x0e31, 0x0e31),
    (0x0e34, 0x0e3a),
    (0x0e4d, 0x0e4d),
    (0x0eb1, 0x0eb1),
    (0x0eb4, 0x0eb9),
    (0x0ebb, 0x0ebc),
    (0x0ecd, 0x0ecd),
    (0x0f71, 0x0f83),
    (0x0f8d, 0x0f97),
    (0x0f99, 0x0fbc),
    (0x102b, 0x1036),
    (0x1038, 0x1038),
    (0x103b, 0x103e),
    (0x1056, 0x1059),
    (0x105e, 0x1060),
    (0x1062, 0x1064),
    (0x1067, 0x106d),
    (0x1071, 0x1074),
    (0x1082, 0x108d),
    (0x108f, 0x108f),
    (0x109a, 0x109d),
    (0x16ee, 0x16f0),
    (0x1712, 0x1713),
    (0x1732, 0x1733),
    (0x1752, 0x1753),
    (0x1772, 0x1773),
    (0x17b6, 0x17c8),
    (0x1885, 0x1886),
    (0x18a9, 0x18a9),
    (0x1920, 0x192b),
    (0x1930, 0x1938),
    (0x1a17, 0x1a1b),
    (0x1a55, 0x1a5e),
    (0x1a61, 0x1a74),
    (0x1abf, 0x1ac0),
    (0x1acc, 0x1ace),
    (0x1b00, 0x1b04),
    (0x1b35, 0x1b43),
    (0x1b80, 0x1b82),
    (0x1ba1, 0x1ba9),
    (0x1bac, 0x1bad),
    (0x1be7, 0x1bf1),
    (0x1c24, 0x1c36),
    (0x1c89, 0x1c8a),
    (0x1dd3, 0x1df4),
    (0x2160, 0x2182),
    (0x2185, 0x2188),
    (0x24b6, 0x24e9),
    (0x2de0, 0x2dff),
    (0x3007, 0x3007),
    (0x3021, 0x3029),
    (0x3038, 0x303a),
    (0xa674, 0xa67b),
    (0xa69e, 0xa69f),
    (0xa6e6, 0xa6ef),
    (0xa7cb, 0xa7cf),
    (0xa7d2, 0xa7d2),
    (0xa7d4, 0xa7d4),
    (0xa7da, 0xa7dc),
    (0xa7f1, 0xa7f1),
    (0xa802, 0xa802),
    (0xa80b, 0xa80b),
    (0xa823, 0xa827),
    (0xa880, 0xa881),
    (0xa8b4, 0xa8c3),
    (0xa8c5, 0xa8c5),
    (0xa8ff, 0xa8ff),
    (0xa926, 0xa92a),
    (0xa947, 0xa952),
    (0xa980, 0xa983),
    (0xa9b4, 0xa9bf),
    (0xa9e5, 0xa9e5),
    (0xaa29, 0xaa36),
    (0xaa43, 0xaa43),
    (0xaa4c, 0xaa4d),
    (0xaa7b, 0xaa7d),
    (0xaab0, 0xaab0),
    (0xaab2, 0xaab4),
    (0xaab7, 0xaab8),
    (0xaabe, 0xaabe),
    (0xaaeb, 0xaaef),
    (0xaaf5, 0xaaf5),
    (0xabe3, 0xabea),
    (0xfb1e, 0xfb1e),
    (0x10140, 0x10174),
    (0x10341, 0x10341),
    (0x1034a, 0x1034a),
    (0x10376, 0x1037a),
    (0x103d1, 0x103d5),
    (0x105c0, 0x105f3),
    (0x10940, 0x10959),
    (0x10a01, 0x10a03),
    (0x10a05, 0x10a06),
    (0x10a0c, 0x10a0f),
    (0x10d24, 0x10d27),
    (0x10d4a, 0x10d65),
    (0x10d69, 0x10d69),
    (0x10d6f, 0x10d85),
    (0x10eab, 0x10eac),
    (0x10ec2, 0x10ec7),
    (0x10efa, 0x10efc),
    (0x11000, 0x11002),
    (0x11038, 0x11045),
    (0x11073, 0x11074),
    (0x11080, 0x11082),
    (0x110b0, 0x110b8),
    (0x110c2, 0x110c2),
    (0x11100, 0x11102),
    (0x11127, 0x11132),
    (0x11145, 0x11146),
    (0x11180, 0x11182),
    (0x111b3, 0x111bf),
    (0x111ce, 0x111cf),
    (0x1122c, 0x11234),
    (0x11237, 0x11237),
    (0x1123e, 0x11241),
    (0x112df, 0x112e8),
    (0x11300, 0x11303),
    (0x1133e, 0x11344),
    (0x11347, 0x11348),
    (0x1134b, 0x1134c),
    (0x11357, 0x11357),
    (0x11362, 0x11363),
    (0x11380, 0x11389),
    (0x1138b, 0x1138b),
    (0x1138e, 0x1138e),
    (0x11390, 0x113b5),
    (0x113b7, 0x113c0),
    (0x113c2, 0x113c2),
    (0x113c5, 0x113c5),
    (0x113c7, 0x113ca),
    (0x113cc, 0x113cd),
    (0x113d1, 0x113d1),
    (0x113d3, 0x113d3),
    (0x11435, 0x11441),
    (0x11443, 0x11445),
    (0x114b0, 0x114c1),
    (0x115af, 0x115b5),
    (0x115b8, 0x115be),
    (0x115dc, 0x115dd),
    (0x11630, 0x1163e),
    (0x11640, 0x11640),
    (0x116ab, 0x116b5),
    (0x1171d, 0x1172a),
    (0x1182c, 0x11838),
    (0x11930, 0x11935),
    (0x11937, 0x11938),
    (0x1193b, 0x1193c),
    (0x11940, 0x11940),
    (0x11942, 0x11942),
    (0x119d1, 0x119d7),
    (0x119da, 0x119df),
    (0x119e4, 0x119e4),
    (0x11a01, 0x11a0a),
    (0x11a35, 0x11a39),
    (0x11a3b, 0x11a3e),
    (0x11a51, 0x11a5b),
    (0x11a8a, 0x11a97),
    (0x11b60, 0x11b67),
    (0x11bc0, 0x11be0),
    (0x11c2f, 0x11c36),
    (0x11c38, 0x11c3e),
    (0x11c92, 0x11ca7),
    (0x11ca9, 0x11cb6),
    (0x11d31, 0x11d36),
    (0x11d3a, 0x11d3a),
    (0x11d3c, 0x11d3d),
    (0x11d3f, 0x11d41),
    (0x11d43, 0x11d43),
    (0x11d47, 0x11d47),
    (0x11d8a, 0x11d8e),
    (0x11d90, 0x11d91),
    (0x11d93, 0x11d96),
    (0x11db0, 0x11ddb),
    (0x11ef3, 0x11ef6),
    (0x11f00, 0x11f10),
    (0x11f12, 0x11f3a),
    (0x11f3e, 0x11f40),
    (0x12400, 0x1246e),
    (0x1342f, 0x1342f),
    (0x13441, 0x13446),
    (0x13460, 0x143fa),
    (0x16100, 0x1612e),
    (0x16d40, 0x16d6c),
    (0x16ea0, 0x16eb8),
    (0x16ebb, 0x16ed3),
    (0x16f4f, 0x16f4f),
    (0x16f51, 0x16f87),
    (0x16f8f, 0x16f92),
    (0x16ff0, 0x16ff6),
    (0x187f8, 0x187ff),
    (0x18cff, 0x18cff),
    (0x18d09, 0x18d1e),
    (0x18d80, 0x18df2),
    (0x1b132, 0x1b132),
    (0x1b155, 0x1b155),
    (0x1bc9e, 0x1bc9e),
    (0x1df25, 0x1df2a),
    (0x1e000, 0x1e006),
    (0x1e008, 0x1e018),
    (0x1e01b, 0x1e021),
    (0x1e023, 0x1e024),
    (0x1e026, 0x1e02a),
    (0x1e030, 0x1e06d),
    (0x1e08f, 0x1e08f),
    (0x1e4d0, 0x1e4eb),
    (0x1e5d0, 0x1e5ed),
    (0x1e5f0, 0x1e5f0),
    (0x1e6c0, 0x1e6de),
    (0x1e6e0, 0x1e6f5),
    (0x1e6fe, 0x1e6ff),
    (0x1e947, 0x1e947),
    (0x1f130, 0x1f149),
    (0x1f150, 0x1f169),
    (0x1f170, 0x1f189),
    (0x2b739, 0x2b73f),
    (0x2cea2, 0x2cead),
    (0x2ebf0, 0x2ee5d),
    (0x31350, 0x33479),
)
_RUST_CONTINUE_EXTRA = (
    (0x10d40, 0x10d49),
    (0x116d0, 0x116e3),
    (0x11bf0, 0x11bf9),
    (0x11de0, 0x11de9),
    (0x11f50, 0x11f59),
    (0x16130, 0x16139),
    (0x16d70, 0x16d79),
    (0x1ccf0, 0x1ccf9),
    (0x1d2c0, 0x1d2d3),
    (0x1e4f0, 0x1e4f9),
    (0x1e5f1, 0x1e5fa),
)
_RUST_CONTINUE_EXCLUDED = (

)


def _scan_codepoint_in_ranges(codepoint, ranges):
    index = bisect_right(ranges, (codepoint, 0x110000)) - 1
    return index >= 0 and codepoint <= ranges[index][1]



def _scan_bytes(source):
    if type(source) is str:
        try:
            source = source.encode('utf-8')
        except UnicodeError as error:
            raise ValueError('source must contain valid UTF-8') from error
    elif type(source) is not bytes:
        raise ValueError('source must be text or UTF-8 bytes')
    if len(source) > _SCAN_MAX_BYTES:
        raise ValueError('source exceeds the 16 MiB scanner bound')
    try:
        text = source.decode('utf-8')
    except UnicodeDecodeError as error:
        raise ValueError('source must contain valid UTF-8') from error
    return source, text


def _scan_hash(token):
    value = 0xcbf29ce484222325
    for byte in token.encode('utf-8'):
        value ^= byte
        value = (value * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return value


def _scan_python(source):
    source, text = _scan_bytes(source)
    lines = 0 if not source else source.count(b'\n') - int(source.endswith(b'\n')) + 1
    imports = 0
    for line in text.split('\n'):
        stripped = line.lstrip(' \t\r')
        if stripped == 'import' or stripped.startswith(('import ', 'import\t')):
            imports += 1
        elif stripped == 'from' or stripped.startswith(('from ', 'from\t')):
            imports += 1
        elif stripped == 'use' or stripped.startswith(('use ', 'use\t')):
            imports += 1
    hashes = []
    token = []
    for character in text + '\0':
        codepoint = ord(character)
        alphabetic = character.isalpha() or (codepoint > 127 and
                                              _scan_codepoint_in_ranges(codepoint, _RUST_ALPHA_EXTRA))
        numeric = character.isnumeric()
        if codepoint > 127:
            if _scan_codepoint_in_ranges(codepoint, _RUST_CONTINUE_EXTRA):
                numeric = True
            elif _scan_codepoint_in_ranges(codepoint, _RUST_CONTINUE_EXCLUDED):
                numeric = False
        identifier = character == '_' or alphabetic or (token and numeric)
        if identifier:
            token.append(character)
        elif token:
            hashes.append(_scan_hash(''.join(token)))
            token.clear()
            if len(hashes) > _SCAN_MAX_TOKENS:
                raise ValueError('source contains too many identifier tokens')
    return {'token_hashes': hashes, 'tokens': hashes, 'token_count': len(hashes),
            'line_count': lines, 'import_count': imports}


def scan_identifier_tokens_u64(source, *, use_native=True):
    """Scan UTF-8 source into deterministic identifier hashes and counts.

    The Python path is byte-for-byte equivalent to the pure-std Rust export.
    ``source`` may also be a list/tuple of documents; those are scanned in
    order and combined without inserting synthetic separators.
    """
    _flag(use_native)
    if isinstance(source, (list, tuple)):
        if len(source) > 4096:
            raise ValueError('scanner accepts at most 4096 documents')
        combined = {'token_hashes': [], 'tokens': [], 'token_count': 0,
                    'line_count': 0, 'import_count': 0}
        for document in source:
            result = scan_identifier_tokens_u64(document, use_native=use_native)
            combined['token_hashes'].extend(result['token_hashes'])
            combined['tokens'].extend(result['token_hashes'])
            combined['line_count'] += result['line_count']
            combined['import_count'] += result['import_count']
        combined['token_count'] = len(combined['token_hashes'])
        return combined
    data, _ = _scan_bytes(source)
    library = _library() if use_native else None
    if library is None or not hasattr(library, 'px_scan_identifier_tokens_u64'):
        return _scan_python(data)
    hashes_len = min(len(data), _SCAN_MAX_TOKENS)
    hashes = (_Q * hashes_len)()
    token_count, line_count, import_count = _S(), _S(), _S()
    raw = (_B * len(data)).from_buffer_copy(data)
    code = library.px_scan_identifier_tokens_u64(raw, len(data), hashes, hashes_len,
                                                  ct.byref(token_count), ct.byref(line_count),
                                                  ct.byref(import_count))
    if code:
        raise ValueError('native accelerator rejected scanner descriptor')
    values = [int(hashes[index]) for index in range(token_count.value)]
    return {'token_hashes': values, 'tokens': values, 'token_count': token_count.value,
            'line_count': line_count.value, 'import_count': import_count.value}


def scan_identifier_tokens(source, *, use_native=True):
    """Readable alias for :func:`scan_identifier_tokens_u64`."""
    return scan_identifier_tokens_u64(source, use_native=use_native)


def _token_layout(row):
    global _TOKEN_LAYOUT_BYTES
    if not isinstance(row, dict) or len(row) > 512:
        raise ValueError('ranker expects at most 512 named sparse features')
    key = tuple(row)
    cached = _TOKEN_LAYOUTS.get(key)
    if cached is not None:
        return cached
    if any(type(name) is not str or not name or len(name) > 256 for name in key):
        raise ValueError('invalid ranker feature name')
    names = tuple(sorted(key))
    try:
        chunks = []
        for name in names:
            token = name.encode('utf-8')
            chunks.append(struct.pack('<H', len(token)) + token)
        data = b''.join(chunks)
    except UnicodeError as error:
        raise ValueError('invalid ranker feature UTF-8') from error
    buffer = (_B * len(data)).from_buffer_copy(data)
    layout = names, buffer, len(data)
    if len(_TOKEN_LAYOUTS) >= 512 or _TOKEN_LAYOUT_BYTES + len(data) > 2 * 1048576:
        _TOKEN_LAYOUTS.clear()
        _TOKEN_LAYOUT_BYTES = 0
    _TOKEN_LAYOUTS[key] = layout
    _TOKEN_LAYOUT_BYTES += len(data)
    return layout


def hash_and_score_candidates(feature_rows, weights, bias=0.0, use_native=True):
    """Pack named UTF-8 tokens and current numbers; Rust projects and scores."""
    _flag(use_native)
    # Native arithmetic follows CPython <=3.11 sequential accumulation.
    library = _library() if use_native and sys.version_info[:2] < (3, 12) else None
    if library is None or not hasattr(library, 'px_hash_and_score_candidates_f64'):
        from xaip.learning.native_ranker import _python_hash_and_score_candidates
        return _python_hash_and_score_candidates(feature_rows, weights, bias)
    if not isinstance(feature_rows, (list, tuple)) or len(feature_rows) > 4096:
        raise ValueError('ranker batch requires at most 4096 feature maps')
    weights, bias = _vector(weights, 512), _number(bias)
    descriptors, allocations, total = (_FeatureRow * len(feature_rows))(), [], 0
    for index, row in enumerate(feature_rows):
        names, tokens, token_len = _token_layout(row)
        total += token_len
        if total > 8 * 1048576:
            raise ValueError('candidate token bytes exceed batch bounds')
        current = tuple(row[name] for name in names)
        # The bounded comparison rejects NaN and infinity as well as large values.
        if any(type(value) not in (int, float) or not -1e6 <= value <= 1e6 for value in current):
            raise ValueError('ranker values must be bounded finite numbers')
        packed = struct.pack('<' + str(len(current)) + 'd', *current)
        values = (_D * len(current)).from_buffer_copy(packed)
        allocations.append((tokens, values))
        descriptors[index] = _FeatureRow(tokens, token_len, values, len(current))
    w, output = _array(_D, weights), (_D * len(feature_rows))()
    code = library.px_hash_and_score_candidates_f64(descriptors, len(feature_rows), w, 512,
                                                  bias, output, len(feature_rows))
    if code:
        raise ValueError('native accelerator rejected candidate descriptor')
    result = list(output)
    if any(not math.isfinite(value) for value in result):
        raise ValueError('native candidate scores must be finite')
    return result


def _hash_canonical_plan_bytes(data):
    library = _library()
    if library is None or not hasattr(library, 'px_simulate_workspace_plan_hash'):
        import hashlib
        return hashlib.sha256(data).hexdigest()
    source = (_B * len(data)).from_buffer_copy(data)
    output = (_B * 32)()
    if library.px_simulate_workspace_plan_hash(source, len(data), output, 32):
        raise ValueError('native accelerator rejected plan hash descriptor')
    return bytes(output).hex()


def simulate_workspace_plan_hash(value, use_native=True):
    _flag(use_native)
    from xaip.python_tools import _canonical_plan_bytes
    data = _canonical_plan_bytes(value)
    if use_native:
        return _hash_canonical_plan_bytes(data)
    import hashlib
    return hashlib.sha256(data).hexdigest()


def _dot(weights, sparse):
    # Explicit accumulation is stable on Python versions with compensated sum.
    value = 0.0
    for k, v in sparse:
        value += weights[k] * v
    return value


class PreparedRankBatch:
    """Validated owning batch; kernel() excludes output conversion/marshalling."""
    def __init__(self, rows, weights, bias, input_weights=None, hidden_bias=None):
        rows, bias = _rows(rows), _number(bias)
        if input_weights is None:
            weights = _vector(weights, 512)
            if hidden_bias is not None:
                raise ValueError("linear batches cannot carry hidden biases")
        else:
            if not isinstance(input_weights, (list, tuple)) or len(input_weights) != 32:
                raise ValueError("MLP input matrix must have 32 rows of 512 values")
            input_weights = tuple(_vector(row, 512) for row in input_weights)
            hidden_bias, weights = _vector(hidden_bias, 32), _vector(weights, 32)
        self._rows, self._weights, self._bias = rows, weights, bias
        self._input_weights, self._hidden_bias = input_weights, hidden_bias
        offsets, indices, values = [0], [], []
        for row in rows:
            indices.extend(k for k, _ in row)
            values.extend(v for _, v in row)
            offsets.append(len(indices))
        self._offsets, self._indices, self._values = _array(_S, offsets), _array(_U, indices), _array(_D, values)
        self._w, self._output = _array(_D, weights), (_D * len(rows))()
        self._sparse = (self._offsets, len(offsets), self._indices, self._values, len(indices), len(rows))
        if input_weights is not None:
            self._iw = _array(_D, tuple(v for row in input_weights for v in row))
            self._hb = _array(_D, hidden_bias)

    def kernel(self, *, use_native=True):
        _flag(use_native)
        library = _library() if use_native else None
        if library:
            if self._input_weights is None:
                code = library.px_rank_linear_batch(*self._sparse, self._w, 512, self._bias,
                                                   self._output, len(self._rows))
            else:
                code = library.px_rank_mlp_batch(*self._sparse, self._iw, 512*32, self._hb, 32,
                                                self._w, 32, self._bias, self._output, len(self._rows))
            if code:
                raise ValueError("native accelerator rejected the batch descriptor")
        else:
            for i, sparse in enumerate(self._rows):
                if self._input_weights is None:
                    value = self._bias + _dot(self._weights, sparse)
                else:
                    hidden = [max(0.0, b + _dot(w, sparse))
                              for w, b in zip(self._input_weights, self._hidden_bias)]
                    total = 0.0
                    for w, h in zip(self._weights, hidden):
                        total += w * h
                    value = self._bias + total
                self._output[i] = value
        return self

    def run(self, *, use_native=True):
        return list(self.kernel(use_native=use_native)._output)


def prepare_linear_batch(projected_sparse_rows, weights, bias=0.0):
    return PreparedRankBatch(projected_sparse_rows, weights, bias)


def prepare_mlp_batch(projected_sparse_rows, input_weights, hidden_bias, output_weights, output_bias=0.0):
    return PreparedRankBatch(projected_sparse_rows, output_weights, output_bias, input_weights, hidden_bias)


def rank_linear_batch(projected_sparse_rows, weights, bias=0.0, *, use_native=True):
    _flag(use_native)
    return prepare_linear_batch(projected_sparse_rows, weights, bias).run(use_native=use_native)


def rank_mlp_batch(projected_sparse_rows, input_weights, hidden_bias, output_weights, output_bias=0.0, *, use_native=True):
    _flag(use_native)
    return prepare_mlp_batch(projected_sparse_rows, input_weights, hidden_bias, output_weights,
                             output_bias).run(use_native=use_native)


def _integer(value):
    if type(value) is not int or not _I64_MIN <= value <= _I64_MAX:
        raise ValueError("integer accelerator inputs must fit signed int64")
    return value


def _program(candidate):
    if isinstance(candidate, (list, tuple)):
        if not 1 <= len(candidate) <= 32:
            raise ValueError("polynomials require one to 32 low-order coefficients")
        coefficients = [_integer(v) for v in candidate]
        program = [coefficients[-1]]
        for coefficient in reversed(coefficients[:-1]):
            program.extend(("x", "*", coefficient, "+"))
    elif isinstance(candidate, dict) and set(candidate) == {"rpn"}:
        program = candidate["rpn"]
        if not isinstance(program, (list, tuple)):
            raise ValueError("RPN must be a list or tuple")
    elif isinstance(candidate, str) and len(candidate) <= 4096:
        # Expressions only, a single variable x, no evaluation or execution.
        try:
            tree = ast.parse(candidate, mode="eval")
        except (SyntaxError, RecursionError) as error:
            raise ValueError("invalid arithmetic expression") from error
        program = []
        def emit(node, depth=0):
            if depth > 32 or len(program) > 256:
                raise ValueError("arithmetic expression exceeds bounds")
            if isinstance(node, ast.Constant) and type(node.value) is int:
                program.append(_integer(node.value))
            elif isinstance(node, ast.Name) and node.id == "x":
                program.append("x")
            elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
                # Treat a negative literal as one signed int64 constant.
                if isinstance(node.operand, ast.Constant) and type(node.operand.value) is int:
                    program.append(_integer(-node.operand.value if isinstance(node.op, ast.USub) else node.operand.value))
                else:
                    if isinstance(node.op, ast.USub):
                        program.append(0)
                    emit(node.operand, depth+1)
                    if isinstance(node.op, ast.USub):
                        program.append("-")
            elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
                emit(node.left, depth+1); emit(node.right, depth+1)
                program.append({ast.Add: "+", ast.Sub: "-", ast.Mult: "*"}[type(node.op)])
            elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow) and isinstance(node.right, ast.Constant) and type(node.right.value) is int and 1 <= node.right.value <= 16:
                exponent = node.right.value
                emit(node.left, depth+1)
                for _ in range(exponent-1):
                    emit(node.left, depth+1); program.append("*")
            else:
                raise ValueError("unsupported arithmetic expression")
        emit(tree.body)
    else:
        raise ValueError("candidate must be coefficients, a safe expression, or an RPN dictionary")
    if not 1 <= len(program) <= 256:
        raise ValueError("arithmetic program must have one to 256 instructions")
    checked, depth = [], 0
    for instruction in program:
        if type(instruction) is int:
            checked.append(_integer(instruction)); depth += 1
        elif type(instruction) is str and instruction in ("x", "+", "-", "*"):
            if instruction == "x":
                depth += 1
            else:
                if depth < 2:
                    raise ValueError("invalid arithmetic stack shape")
                depth -= 1
            checked.append(instruction)
        else:
            raise ValueError("invalid arithmetic instruction")
    if depth != 1:
        raise ValueError("arithmetic program must leave exactly one value")
    return tuple(checked)


def _evaluate_program(program, x):
    stack = []
    for op in program:
        if type(op) is int:
            stack.append(op)
        elif op == "x":
            stack.append(x)
        else:
            b, a = stack.pop(), stack.pop()
            value = a + b if op == "+" else a - b if op == "-" else a * b
            if not _I64_MIN <= value <= _I64_MAX:
                return None
            stack.append(value)
    return stack[0]


class PreparedPolyBatch:
    """Checked int64 program batch, candidate-major output and overflow flags."""
    def __init__(self, candidates, inputs, expected=None):
        if not isinstance(candidates, (list, tuple)) or len(candidates) > 256:
            raise ValueError("at most 256 integer candidates are allowed")
        if not isinstance(inputs, (list, tuple)) or len(inputs) > 4096:
            raise ValueError("at most 4096 integer inputs are allowed")
        programs, inputs = tuple(_program(c) for c in candidates), tuple(_integer(x) for x in inputs)
        if expected is not None:
            if not isinstance(expected, (list, tuple)) or len(expected) != len(inputs):
                raise ValueError("expected values must match input length")
            expected = tuple(_integer(v) for v in expected)
        self._programs, self._inputs, self._expected = programs, inputs, expected
        offsets, ops, literals = [0], [], []
        codes = {"x": 1, "+": 2, "-": 3, "*": 4}
        for program in programs:
            for op in program:
                ops.append(0 if type(op) is int else codes[op])
                literals.append(op if type(op) is int else 0)
            offsets.append(len(ops))
        self._offsets, self._ops, self._literals = _array(_S, offsets), _array(_B, ops), _array(_I, literals)
        self._xs = _array(_I, inputs)
        cells = len(programs) * len(inputs)
        self._output, self._valid = (_I * cells)(), (_B * cells)()

    def kernel(self, *, use_native=True):
        _flag(use_native)
        library = _library() if use_native else None
        if library:
            code = library.px_eval_poly_int64_batch(self._offsets, len(self._offsets), self._ops,
                self._literals, len(self._ops), len(self._programs), self._xs, len(self._inputs),
                self._output, self._valid, len(self._output))
            if code:
                raise ValueError("native accelerator rejected arithmetic descriptor")
        else:
            for c, program in enumerate(self._programs):
                for i, x in enumerate(self._inputs):
                    value = _evaluate_program(program, x)
                    at = c * len(self._inputs) + i
                    self._valid[at], self._output[at] = int(value is not None), value if value is not None else 0
        return self

    def run(self, *, use_native=True):
        self.kernel(use_native=use_native)
        width = len(self._inputs)
        values = [[self._output[c*width+i] if self._valid[c*width+i] else None
                   for i in range(width)] for c in range(len(self._programs))]
        return {"values": values, "matches": None if self._expected is None else
                [all(v is not None and v == e for v, e in zip(row, self._expected)) for row in values],
                "overflow": [[v is None for v in row] for row in values]}


def prepare_poly_int64_batch(candidates, inputs, expected=None):
    return PreparedPolyBatch(candidates, inputs, expected)


def eval_poly_int64_batch(candidates, inputs, expected=None, *, use_native=True):
    """Evaluate low-order coefficients or bounded x/+/-/*/** expressions.

An intermediate int64 overflow yields None and a true overflow flag. A candidate
matches only when every output is non-overflowing and equals supplied expected.
"""
    _flag(use_native)
    return prepare_poly_int64_batch(candidates, inputs, expected).run(use_native=use_native)


def _tokens(text):
    tokens = set()
    for token in re.findall(r"\w+", text):
        if len(token) > 5 and token.endswith("ies"):
            token = token[:-3] + "y"
        elif len(token) > 5 and token.endswith("ing"):
            token = token[:-3]
        elif len(token) > 4 and token.endswith("ed"):
            token = token[:-2]
        elif len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "is", "us")):
            token = token[:-1]
        tokens.add(token)
    return tokens


def _distance(a, b):
    if abs(len(a)-len(b)) > 2:
        return 3
    previous = [min(j, 3) for j in range(len(b)+1)]
    for i, char in enumerate(a, 1):
        current = [3] * (len(b)+1)
        current[0] = min(i, 3)
        for j in range(max(1, i-2), min(len(b), i+2)+1):
            current[j] = min(previous[j]+1, current[j-1]+1,
                             previous[j-1]+(char != b[j-1]), 3)
        previous = current
    return min(previous[len(b)], 3)


def token_jaccard_and_edit_distance(left, right, *, use_native=True):
    """Stem-token overlap and lowercase Unicode distance, clipped to 3 (>2)."""
    _flag(use_native)
    if type(left) is not str or type(right) is not str or len(left) > 4096 or len(right) > 4096:
        raise ValueError("token inputs must be strings with at most 4096 characters")
    left, right = left.lower(), right.lower()
    if len(left) > 4096 or len(right) > 4096:
        raise ValueError("lowercase token inputs exceed the character ceiling")
    a, b = _tokens(left), _tokens(right)
    library = _library() if use_native else None
    if library:
        ab, bb = "\0".join(sorted(a)).encode("utf-8"), "\0".join(sorted(b)).encode("utf-8")
        la, rb = _array(_B, ab), _array(_B, bb)
        lc, rc = _array(_U, tuple(map(ord, left))), _array(_U, tuple(map(ord, right)))
        jaccard, distance = _D(), _U()
        code = library.px_token_jaccard_and_edit_distance(la, len(ab), rb, len(bb), lc, len(left),
                    rc, len(right), ct.byref(jaccard), ct.byref(distance))
        if code:
            raise ValueError("native accelerator rejected token descriptor")
        return {"jaccard": jaccard.value, "edit_distance": distance.value}
    union = a | b
    return {"jaccard": len(a & b)/len(union) if union else 1.0, "edit_distance": _distance(left, right)}


def verify_accelerator():
    """Run deterministic parity checks and measure real prepared/end-to-end MLP.

No result or speedup is advertised until all four exports agree with fallback.
Timing uses medians of three trials and explicitly names its measured workload.
"""
    global _PARITY, _MEASUREMENT
    library = _library()
    if not library:
        return accelerator_status(verify=False)
    rows = [{(i*19+j*7) % 512: ((i+j) % 13-6)/13 for j in range(24)} for i in range(128)]
    weights = [((i % 17)-8)/17 for i in range(512)]
    matrix = [[((i*3+h*7) % 23-11)/23 for i in range(512)] for h in range(32)]
    hb, ow = [((h % 5)-2)/5 for h in range(32)], [((h % 7)-3)/7 for h in range(32)]
    linear = prepare_linear_batch(rows, weights, -0.25)
    mlp = prepare_mlp_batch(rows, matrix, hb, ow, 0.5)
    for batch in (linear, mlp):
        if batch.run() != batch.run(use_native=False):
            raise RuntimeError("Rust ranker parity verification failed")
    candidates = [[1, -2, 3], "x*x - 2*x + 1", {"rpn": ["x", -1, "*"]},
                  [_I64_MAX, 1], "-9223372036854775808", "0-x"]
    xs = [_I64_MIN, -17, 0, 1, 17, _I64_MAX]
    if eval_poly_int64_batch(candidates, xs) != eval_poly_int64_batch(candidates, xs, use_native=False):
        raise RuntimeError("Rust arithmetic parity verification failed")
    for left, right in (("", ""), ("cat", "cats"), ("Running files", "run file"),
                        ("kitten", "sitting"), ("café", "cafe"), ("a"*80, "a"*79+"b")):
        if token_jaccard_and_edit_distance(left, right) != token_jaccard_and_edit_distance(left, right, use_native=False):
            raise RuntimeError("Rust token parity verification failed")
    def measure(call):
        values = []
        for _ in range(3):
            started = time.perf_counter()
            call()
            values.append(time.perf_counter()-started)
        return statistics.median(values)
    native = measure(lambda: mlp.kernel())
    fallback = measure(lambda: mlp.kernel(use_native=False))
    run_native = measure(lambda: mlp.run())
    run_python = measure(lambda: mlp.run(use_native=False))
    end_native = measure(lambda: rank_mlp_batch(rows, matrix, hb, ow, 0.5))
    end_python = measure(lambda: rank_mlp_batch(rows, matrix, hb, ow, 0.5, use_native=False))
    _MEASUREMENT = {"speedup_ratio": fallback/native, "end_to_end_speedup_ratio": end_python/end_native,
        "prepared_native_seconds": native, "prepared_python_seconds": fallback,
        "prepared_run_native_seconds": run_native, "prepared_run_python_seconds": run_python,
        "prepared_run_speedup_ratio": run_python/run_native,
        "end_to_end_native_seconds": end_native, "end_to_end_python_seconds": end_python,
        "benchmark": "128 sparse rows, 24 entries each, 512x32x1 ReLU, median of 3",
        "timing_scope": "speedup_ratio excludes marshalling and output conversion; prepared_run includes output conversion; end_to_end includes both"}
    _PARITY = True
    return accelerator_status(verify=False)


def _verify_python_fallback():
    """Verify independent known answers without claiming an unloaded Rust run."""
    global _FALLBACK_PARITY
    weights = [0.0] * 512
    weights[0], weights[511] = 2.0, -3.0
    if rank_linear_batch([{0: 2.0, 511: -1.0}, {}], weights, 0.5, use_native=False) != [7.5, 0.5]:
        raise RuntimeError("Python linear accelerator verification failed")
    matrix = [[0.0] * 512 for _ in range(32)]
    matrix[0][0] = 2.0
    hb, ow = [0.0] * 32, [0.0] * 32
    hb[0], ow[0] = -1.0, 3.0
    if rank_mlp_batch([{0: 2.0}, {0: -2.0}], matrix, hb, ow, 0.5, use_native=False) != [9.5, 0.5]:
        raise RuntimeError("Python ReLU accelerator verification failed")
    observed = eval_poly_int64_batch([[1, 2, 3], [_I64_MAX, 1]], [0, 1], use_native=False)
    if observed != {"values": [[1, 6], [_I64_MAX, None]], "matches": None,
                    "overflow": [[False, False], [False, True]]}:
        raise RuntimeError("Python integer accelerator verification failed")
    for left, right, expected in (("", "", {"jaccard": 1.0, "edit_distance": 0}),
            ("files", "file", {"jaccard": 1.0, "edit_distance": 1}),
            ("cat", "cut", {"jaccard": 0.0, "edit_distance": 1}),
            ("abc", "xyz", {"jaccard": 0.0, "edit_distance": 3})):
        if token_jaccard_and_edit_distance(left, right, use_native=False) != expected:
            raise RuntimeError("Python token accelerator verification failed")
    _FALLBACK_PARITY = True


def accelerator_status(*, verify=True):
    """Report loaded backend and measured parity/speedup, never promised values."""
    _flag(verify)
    library = _library()
    if library is None:
        if verify and not _FALLBACK_PARITY:
            _verify_python_fallback()
        return {"backend": "python_fallback", "library_loaded": False,
                "rust_version": _PACKAGED_RUST_VERSION, "rust_version_source": "packaged_build",
                "parity_verified": _FALLBACK_PARITY,
                "verification_scope": "Python fallback independent known vectors; Rust library unavailable",
                "speedup_ratio": 1.0, "end_to_end_speedup_ratio": 1.0,
                "timing_scope": "Python fallback compared with itself; no Rust timing claimed"}
    if verify and library and not _PARITY:
        return verify_accelerator()
    return {"backend": "rust_cdylib" if library else "python_fallback",
            "library_loaded": library is not None,
            "rust_version": library.px_rust_version().decode("ascii") if library else None,
            "parity_verified": _PARITY, **_MEASUREMENT}
