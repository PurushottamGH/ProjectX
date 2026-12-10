"""Compact word/punctuation + byte-level BPE vocabulary for voice realization."""
from __future__ import annotations

import re
from collections import Counter
from typing import Iterable, Sequence

from xaip_bridge.discourse_planner import Relation
from xaip_bridge.sfg_realizer import FRAMES
from xaip_bridge.voice_realizer_data import OPENER_TAGS

CONTROL_TOKENS = ("[PAD]", "[BOS]", "[EOS]", "[UNK]")
CHANNEL_TOKENS = ("[CH_VOICE]", "[CH_TEXT]", "[CLAUSE]", "[DETAIL]")
AVOID_TOKENS = tuple(f"[AVOID_{tag}]" for tag in OPENER_TAGS)
RELATION_TOKENS = tuple(rel.value for rel in Relation)
FRAME_TOKENS = tuple(FRAMES.keys())
FORMAT_TOKENS = ("\n• ", "\n", "•")
PLACEHOLDER_TOKENS = (
    *(f"<REPO_{i}>" for i in range(4)),
    *(f"<BRANCH_{i}>" for i in range(2)),
    *(f"<INT_{i}>" for i in range(4)),
    *(f"<NUM_{i}>" for i in range(2)),
    *(f"<FILE_{i}>" for i in range(6)),
    *(f"<REASON_{i}>" for i in range(2)),
    *(f"<ACTION_{i}>" for i in range(2)),
    *(f"<CAUSE_{i}>" for i in range(2)),
    *(f"<GOAL_{i}>" for i in range(2)),
    *(f"<NOTE_{i}>" for i in range(2)),
    *(f"<FOCUS_{i}>" for i in range(2)),
    *(f"<APP_{i}>" for i in range(2)),
    *(f"<WIN_{i}>" for i in range(2)),
    *(f"<EVIDENCE_{i}>" for i in range(2)),
    *(f"<TOPIC_{i}>" for i in range(2)),
    *(f"<STATE_{i}>" for i in range(2)),
    *(f"<AGE_{i}>" for i in range(2)),
    *(f"<BLOCKER_{i}>" for i in range(2)),
    *(f"<MEMORY_{i}>" for i in range(2)),
    *(f"<PROVENANCE_{i}>" for i in range(2)),
)

SPECIAL_SYMBOLS = tuple(
    dict.fromkeys(
        (
            *CONTROL_TOKENS,
            *CHANNEL_TOKENS,
            *AVOID_TOKENS,
            *RELATION_TOKENS,
            *FRAME_TOKENS,
            *FORMAT_TOKENS,
            *PLACEHOLDER_TOKENS,
        )
    )
)
KEEP_IN_DECODE = frozenset((*FORMAT_TOKENS, *PLACEHOLDER_TOKENS))

_ATOMIC_RE = re.compile(r"<[A-Z]+_\d+>|\[[A-Z0-9_]+\]|\n• |\n|•")
_PIECE_RE = re.compile(r" ?[A-Za-z0-9]+(?:'[A-Za-z]+|-[A-Za-z0-9]+)*|[^\w\s]| +")


def _merge(seq: tuple[int, ...], left: int, right: int, new: int) -> tuple[int, ...]:
    out: list[int] = []
    pos = 0
    n = len(seq)
    while pos < n:
        if pos + 1 < n and seq[pos] == left and seq[pos + 1] == right:
            out.append(new)
            pos += 2
        else:
            out.append(seq[pos])
            pos += 1
    return tuple(out)


def _bpe(seq: tuple[int, ...], ranks: dict[tuple[int, int], int]) -> tuple[int, ...]:
    while len(seq) > 1:
        best_rank = None
        best_pair = None
        for pair in zip(seq, seq[1:]):
            rank = ranks.get(pair)
            if rank is not None and (best_rank is None or rank < best_rank):
                best_rank = rank
                best_pair = pair
        if best_pair is None or best_rank is None:
            break
        seq = _merge(seq, best_pair[0], best_pair[1], best_rank)
    return seq


def _extract_train_texts(train_data) -> list[str]:
    if isinstance(train_data, dict):
        if "train" not in train_data:
            raise ValueError("Dataset dict must contain a 'train' split")
        train_data = train_data["train"]
    texts: list[str] = []
    for item in train_data:
        if isinstance(item, str):
            texts.append(item)
            continue
        split = getattr(item, "split", None)
        if split is None and isinstance(item, dict):
            split = item.get("split")
        if split is not None and split != "train":
            raise ValueError(f"Vocabulary must be trained strictly on train split, got {split!r}")
        target = getattr(item, "target", None)
        if target is None and isinstance(item, dict):
            target = item.get("target")
        if not isinstance(target, str):
            raise TypeError("Training item must be a string or carry a string 'target'")
        texts.append(target)
    return texts


class VoiceRealizerVocab:
    def __init__(
        self,
        symbols: Sequence[str] = SPECIAL_SYMBOLS,
        merges: Sequence[Sequence[int]] = (),
    ):
        self.symbols = tuple(symbols)
        self.ids = {token: idx for idx, token in enumerate(self.symbols)}
        if len(self.ids) != len(self.symbols):
            raise ValueError("Duplicate symbol in VoiceRealizerVocab")
        self.merges = tuple((int(left), int(right)) for left, right in merges)
        self.base = len(self.symbols)
        self.ranks = {
            pair: self.base + 256 + index
            for index, pair in enumerate(self.merges)
        }
        self._token_bytes: list[bytes] = [b""] * self.base + [bytes([b]) for b in range(256)]
        for left, right in self.merges:
            self._token_bytes.append(self._token_bytes[left] + self._token_bytes[right])
        self._cache: dict[str, tuple[int, ...]] = {}

        self.pad_id = self.ids["[PAD]"]
        self.bos_id = self.ids["[BOS]"]
        self.eos_id = self.ids["[EOS]"]
        self.unk_id = self.ids["[UNK]"]

    @property
    def size(self) -> int:
        return self.base + 256 + len(self.merges)

    def __len__(self) -> int:
        return self.size

    @classmethod
    def train(
        cls,
        train_data: Iterable | dict,
        *,
        symbols: Sequence[str] = SPECIAL_SYMBOLS,
        limit: int = 1536,
    ) -> "VoiceRealizerVocab":
        if limit < len(symbols) + 256:
            raise ValueError(f"limit ({limit}) must be >= {len(symbols) + 256}")
        texts = _extract_train_texts(train_data)
        base = len(symbols)
        corpus: Counter[tuple[int, ...]] = Counter()
        for text in texts:
            pos = 0
            for match in _ATOMIC_RE.finditer(text):
                if match.start() > pos:
                    cls._count_chunk(text[pos : match.start()], base, corpus)
                pos = match.end()
            if pos < len(text):
                cls._count_chunk(text[pos:], base, corpus)

        merges: list[tuple[int, int]] = []
        while base + 256 + len(merges) < limit:
            pairs: Counter[tuple[int, int]] = Counter()
            for seq, freq in corpus.items():
                if len(seq) < 2:
                    continue
                for pair in zip(seq, seq[1:]):
                    pairs[pair] += freq
            if not pairs:
                break
            left, right = min(pairs, key=lambda pair: (-pairs[pair], pair))
            new_id = base + 256 + len(merges)
            merges.append((left, right))
            next_corpus: Counter[tuple[int, ...]] = Counter()
            for seq, freq in corpus.items():
                next_corpus[_merge(seq, left, right, new_id)] += freq
            corpus = next_corpus
        return cls(symbols, merges)

    @staticmethod
    def _count_chunk(chunk: str, base: int, corpus: Counter[tuple[int, ...]]) -> None:
        idx = 0
        for match in _PIECE_RE.finditer(chunk):
            if match.start() > idx:
                raw = tuple(base + b for b in chunk[idx : match.start()].encode("utf-8"))
                if raw:
                    corpus[raw] += 1
            raw = tuple(base + b for b in match[0].encode("utf-8"))
            if raw:
                corpus[raw] += 1
            idx = match.end()
        if idx < len(chunk):
            raw = tuple(base + b for b in chunk[idx:].encode("utf-8"))
            if raw:
                corpus[raw] += 1

    def _encode_piece(self, piece: str) -> tuple[int, ...]:
        cached = self._cache.get(piece)
        if cached is not None:
            return cached
        raw = tuple(self.base + b for b in piece.encode("utf-8"))
        merged = _bpe(raw, self.ranks)
        if len(self._cache) < 4096:
            self._cache[piece] = merged
        return merged

    def _encode_plain(self, chunk: str, out: list[int]) -> None:
        idx = 0
        for match in _PIECE_RE.finditer(chunk):
            if match.start() > idx:
                out.extend(self._encode_piece(chunk[idx : match.start()]))
            out.extend(self._encode_piece(match[0]))
            idx = match.end()
        if idx < len(chunk):
            out.extend(self._encode_piece(chunk[idx:]))

    def encode_source(self, source_text: str, *, add_special: bool = True) -> list[int]:
        ids: list[int] = [self.bos_id] if add_special else []
        for token in str(source_text or "").split():
            tok_id = self.ids.get(token)
            if tok_id is not None:
                ids.append(tok_id)
            else:
                ids.extend(self._encode_piece(token))
        if add_special:
            ids.append(self.eos_id)
        return ids

    def encode_target(
        self,
        target_text: str,
        *,
        add_bos: bool = True,
        add_eos: bool = True,
    ) -> list[int]:
        ids: list[int] = [self.bos_id] if add_bos else []
        text = str(target_text or "")
        pos = 0
        for match in _ATOMIC_RE.finditer(text):
            if match.start() > pos:
                self._encode_plain(text[pos : match.start()], ids)
            atom = match[0]
            ids.append(self.ids.get(atom, self.unk_id))
            pos = match.end()
        if pos < len(text):
            self._encode_plain(text[pos:], ids)
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode_target(self, ids: Sequence[int], *, skip_special: bool = True) -> str:
        parts: list[str] = []
        byte_buf = bytearray()

        def flush_bytes() -> None:
            if byte_buf:
                parts.append(bytes(byte_buf).decode("utf-8", errors="replace"))
                byte_buf.clear()

        for raw_id in ids:
            idx = int(raw_id)
            if idx == self.pad_id or idx == self.bos_id:
                continue
            if idx == self.eos_id:
                break
            if 0 <= idx < self.base:
                sym = self.symbols[idx]
                if sym in KEEP_IN_DECODE or not skip_special:
                    flush_bytes()
                    parts.append(sym)
            elif self.base <= idx < self.size:
                byte_buf.extend(self._token_bytes[idx])
        flush_bytes()
        return "".join(parts)

    def to_dict(self) -> dict:
        return {
            "version": 1,
            "symbols": list(self.symbols),
            "merges": [[left, right] for left, right in self.merges],
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "VoiceRealizerVocab":
        return cls(symbols=payload["symbols"], merges=payload["merges"])


def train_voice_realizer_vocab(train_data: Iterable | dict, *, limit: int = 1536) -> VoiceRealizerVocab:
    return VoiceRealizerVocab.train(train_data, limit=limit)
