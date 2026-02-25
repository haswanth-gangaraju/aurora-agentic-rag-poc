from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

try:
    from rank_bm25 import BM25Okapi
    HAS_BM25 = True
except ImportError:
    HAS_BM25 = False
    BM25Okapi = None

from app.config import SETTINGS
from app.models import RetrievedChunk


@dataclass
class DocChunk:
    source: str
    text: str


class HybridRetriever:
    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.chunks: List[DocChunk] = self._load_chunks()
        self._tokenized = [self._tokenize(c.text) for c in self.chunks]
        self._bm25 = BM25Okapi(self._tokenized) if (self._tokenized and HAS_BM25) else None

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return [t.strip(".,:;!?()[]{}\"'").lower() for t in text.split() if t.strip()]

    def _split_text(self, text: str, source: str) -> List[DocChunk]:
        size = SETTINGS.max_chars_per_chunk
        text = text.strip()
        if len(text) <= size:
            return [DocChunk(source=source, text=text)]

        chunks: List[DocChunk] = []
        start = 0
        while start < len(text):
            end = min(start + size, len(text))
            chunks.append(DocChunk(source=source, text=text[start:end].strip()))
            start = end
        return chunks

    def _load_chunks(self) -> List[DocChunk]:
        chunks: List[DocChunk] = []
        for file_path in sorted(self.data_dir.glob("*.md")):
            raw = file_path.read_text(encoding="utf-8")
            chunks.extend(self._split_text(raw, file_path.name))
        return chunks

    def retrieve(self, query: str, top_k: int | None = None) -> List[RetrievedChunk]:
        top_k = top_k or SETTINGS.top_k
        tokens = self._tokenize(query)
        if self._bm25:
            scores = self._bm25.get_scores(tokens)
            ranked = sorted(enumerate(scores), key=lambda it: it[1], reverse=True)[:top_k]
        else:
            token_set = set(tokens)
            scores = []
            for idx, chunk_tokens in enumerate(self._tokenized):
                overlap = len(token_set.intersection(set(chunk_tokens)))
                scores.append((idx, float(overlap)))
            ranked = sorted(scores, key=lambda it: it[1], reverse=True)[:top_k]

        output: List[RetrievedChunk] = []
        for idx, score in ranked:
            if score <= 0:
                continue
            chunk = self.chunks[idx]
            output.append(RetrievedChunk(source=chunk.source, text=chunk.text, score=float(score)))
        return output
