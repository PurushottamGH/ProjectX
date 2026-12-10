"""Self-built hybrid retrieval over personal memory and workspace text.

No pretrained weights, no embeddings, no network. Two independent signals:

* **BM25** over word tokens rewards exact and rare term matches.
* **Character 3-4 gram TF-IDF cosine** survives typos, spacing and partial
  words ("sampl", "voic copis", "wat shud i focus on").

They are blended, then multiplied by an exponential recency boost so what the
owner touched recently naturally floats up.
"""

from __future__ import annotations

import math
import os
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

TEXT_EXTENSIONS = {".txt", ".md", ".py", ".json", ".csv"}
SKIP_DIRS = {".git", ".scratch", "__pycache__", "node_modules", ".venv"}

BM25_K1 = 1.5
BM25_B = 0.75
BM25_WEIGHT = 0.55
GRAM_WEIGHT = 0.45
RECENCY_WEIGHT = 0.4
RECENCY_HALF_LIFE_HOURS = 72.0


@dataclass
class RetrievedItem:
    source_type: str
    source_ref: str
    snippet: str
    score: float
    timestamp: float


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def _grams(text: str) -> Counter:
    compact = re.sub(r"[^a-z0-9]+", "", (text or "").lower())
    counts: Counter = Counter()
    for size in (3, 4):
        for index in range(len(compact) - size + 1):
            counts[compact[index : index + size]] += 1
    return counts


def _norm(vector: Counter) -> float:
    return math.sqrt(sum(value * value for value in vector.values()))


def _cosine(left: Counter, left_norm: float, right: Counter, right_norm: float) -> float:
    if left_norm <= 0 or right_norm <= 0:
        return 0.0
    if len(left) <= len(right):
        dot = sum(count * right.get(gram, 0) for gram, count in left.items())
    else:
        dot = sum(count * left.get(gram, 0) for gram, count in right.items())
    return dot / (left_norm * right_norm)


class LocalRetriever:
    def __init__(
        self,
        memory,
        root=None,
        *,
        max_files: int = 200,
        max_bytes: int = 64 * 1024,
        max_index_chars: int = 2000,
        max_depth: int = 6,
    ):
        self.memory = memory
        self.root = Path(root) if root is not None else None
        self.max_files = max(0, int(max_files))
        self.max_bytes = max(0, int(max_bytes))
        self.max_index_chars = max(200, int(max_index_chars))
        self.max_depth = max_depth
        self._docs: list[dict] = []
        self._df: Counter = Counter()
        self._avgdl: float = 0.0
        self._built = False

    # -- workspace scan ---------------------------------------------------
    def _scan_files(self) -> list[tuple[str, str, float]]:
        if self.root is None or not self.root.is_dir():
            return []
        found: list[tuple[str, str, float]] = []
        root = self.root
        for current, directories, files in os.walk(root, followlinks=False):
            depth = len(Path(current).relative_to(root).parts)
            directories[:] = sorted(
                name
                for name in directories
                if name not in SKIP_DIRS and not name.startswith(".")
            )
            if depth >= self.max_depth:
                directories[:] = []
            for name in sorted(files):
                if len(found) >= self.max_files:
                    return found
                if name.startswith("."):
                    continue
                path = Path(current) / name
                if path.suffix.lower() not in TEXT_EXTENSIONS:
                    continue
                try:
                    info = path.stat()
                except OSError:
                    continue
                if info.st_size > self.max_bytes or info.st_size == 0:
                    continue
                try:
                    text = path.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                relative = path.relative_to(root).as_posix()
                found.append((relative, text[: self.max_index_chars], info.st_mtime))
        return found

    # -- index ------------------------------------------------------------
    def _make_doc(self, source_type: str, ref: str, text: str, timestamp: float) -> dict:
        tokens = _tokens(text)
        return {
            "type": source_type,
            "ref": ref,
            "text": text,
            "ts": float(timestamp or 0.0),
            "tokens": tokens,
            "counts": Counter(tokens),
            "length": max(1, len(tokens)),
            "grams": _grams(text),
        }

    def refresh(self) -> int:
        docs: list[dict] = []

        for goal in self.memory.goals():
            text = f"{goal.title} project {goal.project} blocker {goal.blocker} {goal.status} goal"
            docs.append(self._make_doc("goal", goal.id, text, goal.created_at))
        for note in self.memory.notes():
            text = f"{note.text} {' '.join(note.tags)} note"
            docs.append(self._make_doc("note", note.id, text, note.created_at))
        for index, episode in enumerate(self.memory.episodes(limit=200)):
            text = (
                f"{episode.get('utterance', '')} {episode.get('outcome', '')} "
                f"{episode.get('intent', '')} {episode.get('ring', '')} episode"
            )
            docs.append(
                self._make_doc("episode", f"episode:{index}", text, episode.get("ts", 0.0))
            )

        loader = getattr(self.memory, "reflections", None)
        if callable(loader):
            for index, reflection in enumerate(loader(limit=20)):
                wins = " ".join(
                    str(item.get("utterance", ""))
                    for item in (reflection.get("wins") or [])
                    if isinstance(item, dict)
                )
                losses = " ".join(
                    str(item.get("utterance", ""))
                    for item in (reflection.get("reversals") or [])
                    if isinstance(item, dict)
                )
                focus = " ".join(str(item) for item in (reflection.get("top_focus_areas") or []))
                text = (
                    f"{reflection.get('summary', '')} accomplishments recent sessions "
                    f"what did i accomplish recently summarize my recent sessions "
                    f"reflection autobiography wins {wins} reversals {losses} focus {focus}"
                )
                docs.append(
                    self._make_doc(
                        "reflection",
                        str(reflection.get("id") or f"reflection:{index}"),
                        text,
                        reflection.get("timestamp", 0.0),
                    )
                )

        for relative, text, mtime in self._scan_files():
            # The path is repeated: a filename is the strongest possible signal.
            docs.append(
                self._make_doc("file", relative, f"{relative} {relative} {relative} {text}", mtime)
            )

        self._docs = docs
        self._df = Counter()
        for doc in docs:
            for token in doc["counts"]:
                self._df[token] += 1
        self._avgdl = (
            sum(doc["length"] for doc in docs) / len(docs) if docs else 0.0
        )
        for doc in docs:
            doc["gram_norm"] = _norm(doc["grams"])
        self._built = True
        return len(docs)

    def documents(self) -> list[dict]:
        if not self._built:
            self.refresh()
        return [{"type": doc["type"], "ref": doc["ref"], "ts": doc["ts"]} for doc in self._docs]

    # -- scoring ----------------------------------------------------------
    def _bm25(self, query_tokens: list[str], doc: dict) -> float:
        if not query_tokens or not self._docs:
            return 0.0
        total = 0.0
        count = len(self._docs)
        for token in set(query_tokens):
            frequency = doc["counts"].get(token, 0)
            if not frequency:
                continue
            df = self._df.get(token, 0)
            idf = math.log(1.0 + (count - df + 0.5) / (df + 0.5))
            denominator = frequency + BM25_K1 * (
                1 - BM25_B + BM25_B * doc["length"] / max(self._avgdl, 1e-9)
            )
            total += idf * frequency * (BM25_K1 + 1) / denominator
        return total

    def search(self, query: str, limit: int = 5) -> list[RetrievedItem]:
        if not self._built:
            self.refresh()
        value = (query or "").strip()
        if not value or not self._docs:
            return []

        query_tokens = _tokens(value)
        query_grams = _grams(value)
        query_norm = _norm(query_grams)
        now = time.time()

        scored: list[tuple[float, dict]] = []
        raw_bm25: list[float] = []
        for doc in self._docs:
            raw_bm25.append(self._bm25(query_tokens, doc))
        peak = max(raw_bm25) if raw_bm25 else 0.0

        for doc, bm25 in zip(self._docs, raw_bm25):
            lexical = bm25 / peak if peak > 0 else 0.0
            semantic = _cosine(query_grams, query_norm, doc["grams"], doc["gram_norm"])
            base = BM25_WEIGHT * lexical + GRAM_WEIGHT * semantic
            if base <= 0:
                continue
            age_hours = max(0.0, (now - doc["ts"]) / 3600.0) if doc["ts"] else 0.0
            recency = math.exp(-age_hours / RECENCY_HALF_LIFE_HOURS)
            scored.append((base * (1.0 + RECENCY_WEIGHT * recency), doc))

        scored.sort(key=lambda pair: pair[0], reverse=True)

        results: list[RetrievedItem] = []
        for score, doc in scored[:limit]:
            snippet = re.sub(r"\s+", " ", doc["text"]).strip()
            results.append(
                RetrievedItem(
                    source_type=doc["type"],
                    source_ref=doc["ref"],
                    snippet=snippet[:220],
                    score=round(score, 6),
                    timestamp=doc["ts"],
                )
            )
        return results
