"""Lightweight retrieval over markdown knowledge files (TF-IDF, no external vector DB required)."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_KNOWLEDGE_DIR = ROOT / "data" / "knowledge"


def _split_markdown_chunks(text: str, source: str) -> list[tuple[str, str]]:
    """Split on ## headings; fallback to whole document."""
    parts = re.split(r"\n(?=##\s)", text.strip())
    chunks: list[tuple[str, str]] = []
    for i, block in enumerate(parts):
        block = block.strip()
        if len(block) < 40:
            continue
        title = block.split("\n", 1)[0][:120]
        chunks.append((f"{source}::{title}", block))
    if not chunks and text.strip():
        chunks.append((source, text.strip()))
    return chunks


class KnowledgeStore:
    def __init__(self, knowledge_dir: Path | None = None):
        self.dir = knowledge_dir or DEFAULT_KNOWLEDGE_DIR
        self._chunks: list[tuple[str, str]] = []
        self._vectorizer: TfidfVectorizer | None = None
        self._matrix = None

    def load(self) -> None:
        self._chunks = []
        if not self.dir.is_dir():
            return

        for path in sorted(self.dir.glob("*.md")):
            raw = path.read_text(encoding="utf-8", errors="replace")
            for cid, body in _split_markdown_chunks(raw, path.name):
                self._chunks.append((cid, body))

        if not self._chunks:
            return

        texts = [c[1] for c in self._chunks]
        self._vectorizer = TfidfVectorizer(
            max_features=4096,
            ngram_range=(1, 2),
            stop_words="english",
        )
        self._matrix = self._vectorizer.fit_transform(texts)

    def retrieve(self, query: str, top_k: int = 4) -> list[tuple[str, str, float]]:
        """Return list of (chunk_id, text, score)."""
        if not self._chunks or self._vectorizer is None or self._matrix is None:
            return []

        qv = self._vectorizer.transform([query])
        sims = cosine_similarity(qv, self._matrix).ravel()
        idx = np.argsort(-sims)[:top_k]
        out: list[tuple[str, str, float]] = []
        for i in idx:
            cid, body = self._chunks[int(i)]
            out.append((cid, body, float(sims[int(i)])))
        return out


_GLOBAL_STORE: KnowledgeStore | None = None


def get_knowledge_store() -> KnowledgeStore:
    global _GLOBAL_STORE
    if _GLOBAL_STORE is None:
        _GLOBAL_STORE = KnowledgeStore()
        _GLOBAL_STORE.load()
    return _GLOBAL_STORE
