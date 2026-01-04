from __future__ import annotations
import re
from rank_bm25 import BM25Okapi

def _tokenize(s: str) -> list[str]:
    s = s.lower()
    return re.findall(r"[a-zà-ỹ0-9]+", s)

def bm25_prefilter(query: str, chunks: list[dict], top_m: int = 100) -> list[dict]:
    if not chunks:
        return []
    tokenized_corpus = [_tokenize(ch["text"]) for ch in chunks]
    bm25 = BM25Okapi(tokenized_corpus)
    scores = bm25.get_scores(_tokenize(query))

    scored = list(zip(scores, chunks))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [ch for _, ch in scored[: min(top_m, len(scored))]]
