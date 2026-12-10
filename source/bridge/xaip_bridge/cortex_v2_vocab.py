"""Deterministic UTF-8 BPE with immutable offsets into the original input."""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

WORD = re.compile(r"[\w]+(?:[./\\-][\w]+)*|[^\w\s]", re.UNICODE)
# Digits are tokenized one at a time so an identifier that was never seen in
# training (e.g. my_weird_script_1048.py) is composed from the same pieces as a
# seen one (my_weird_script_1148.py) instead of a never-seen merged byte run.
SEGMENT = re.compile(r"\d+|\D+", re.UNICODE)
MAX_SOURCE = 128


@dataclass(frozen=True)
class Source:
    text: str
    ids: tuple[int, ...]
    offsets: tuple[tuple[int, int], ...]
    starts: tuple[int, ...]
    ends: tuple[int, ...]

    def span(self, start: int, end: int) -> str:
        if start not in self.starts or end not in self.ends or end < start:
            raise ValueError("Invalid source span")
        return self.text[self.offsets[start][0]:self.offsets[end][1]]


def _merge(seq, left, right, new):
    out, pos = [], 0
    while pos < len(seq):
        if pos + 1 < len(seq) and (seq[pos], seq[pos + 1]) == (left, right):
            out.append(new)
            pos += 2
        else:
            out.append(seq[pos])
            pos += 1
    return tuple(out)


def _bpe(seq, ranks):
    while len(seq) > 1:
        pairs = [(ranks[pair], pair) for pair in zip(seq, seq[1:]) if pair in ranks]
        if not pairs:
            break
        rank, pair = min(pairs)
        seq = _merge(seq, *pair, rank)
    return seq


class Vocabulary:
    def __init__(self, symbols, merges):
        self.symbols = tuple(symbols)
        self.ids = {token: index for index, token in enumerate(symbols)}
        if len(self.ids) != len(self.symbols):
            raise ValueError("Duplicate vocabulary symbol")
        self.merges = tuple(tuple(pair) for pair in merges)
        self.base = len(self.symbols)
        self.ranks = {pair: self.base + 256 + index for index, pair in enumerate(self.merges)}
        self.cache = {}

    @property
    def size(self):
        return self.base + 256 + len(self.merges)

    @classmethod
    def train(cls, texts, symbols, limit=1536):
        base = len(symbols)
        corpus = Counter()
        for text in texts:
            for match in WORD.finditer(text):
                for segment in SEGMENT.findall(match[0].casefold()):
                    if segment.isdigit():
                        for digit in segment:
                            corpus[(base + ord(digit),)] += 1
                    else:
                        corpus[tuple(base + value for value in segment.encode("utf-8"))] += 1
        merges = []
        while base + 256 + len(merges) < limit:
            pairs = Counter()
            for seq, freq in corpus.items():
                for pair in zip(seq, seq[1:]):
                    pairs[pair] += freq
            if not pairs:
                break
            left, right = min(pairs, key=lambda pair: (-pairs[pair], pair))
            new = base + 256 + len(merges)
            merges.append((left, right))
            next_corpus = Counter()
            for seq, freq in corpus.items():
                next_corpus[_merge(seq, left, right, new)] += freq
            corpus = next_corpus
        return cls(symbols, merges)

    def _word(self, word):
        key = word.casefold()
        if key in self.cache:
            return self.cache[key]
        seq = []
        for segment in SEGMENT.findall(key):
            raw = tuple(self.base + value for value in segment.encode("utf-8"))
            # A digit run stays one token per digit: merges never cross into it,
            # so every identifier is built from the same digit vocabulary.
            seq.extend(raw if segment.isdigit() else _bpe(raw, self.ranks))
        seq = tuple(seq)
        if len(self.cache) < 2048:
            self.cache[key] = seq
        return seq

    def source(self, text, prefix="") -> Source:
        ids, offsets = [self.ids["BOS"]], [(-1, -1)]
        for match in WORD.finditer(prefix):
            parts = self._word(match[0])
            ids.extend(parts)
            offsets.extend([(-1, -1)] * len(parts))
        ids.append(self.ids["SEP"])
        offsets.append((-1, -1))
        starts, ends = [], []
        for match in WORD.finditer(text):
            parts = self._word(match[0])
            if len(ids) + len(parts) + 1 > MAX_SOURCE:
                raise ValueError("Cortex-v2 input exceeds the source token budget")
            starts.append(len(ids))
            ids.extend(parts)
            offsets.extend([match.span()] * len(parts))
            ends.append(len(ids) - 1)
        ids.append(self.ids["EOS"])
        offsets.append((-1, -1))
        return Source(text, tuple(ids), tuple(offsets), tuple(starts), tuple(ends))

    def to_dict(self):
        return {"symbols": self.symbols, "merges": self.merges}
