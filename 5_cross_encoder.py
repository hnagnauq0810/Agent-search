from __future__ import annotations
from sentence_transformers import CrossEncoder

class CrossEncoderReranker:
    def __init__(self, model_name: str):
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, chunks: list[dict], top_k: int = 10) -> list[dict]:
        if not chunks:
            return []
        pairs = [(query, ch["text"]) for ch in chunks]
        scores = self.model.predict(pairs)
        scored = list(zip(scores, chunks))
        scored.sort(key=lambda x: float(x[0]), reverse=True)
        return [ch for _, ch in scored[: min(top_k, len(scored))]]
