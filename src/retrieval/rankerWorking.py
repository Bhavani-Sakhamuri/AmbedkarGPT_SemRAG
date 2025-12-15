# src/retrieval/ranker.py

import logging
from typing import List, Dict, Sequence
import numpy as np

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def _normalize_scores(scores: Sequence[float]) -> List[float]:
    arr = np.array(scores, dtype=float)
    if arr.size == 0:
        return []
    minv, maxv = float(arr.min()), float(arr.max())
    if maxv - minv < 1e-6:
        return [1.0 for _ in arr]
    norm = (arr - minv) / (maxv - minv)
    return norm.tolist()


class RAGRanker:
    """
    Hybrid ranker:
      final_score = alpha * local_sim + beta * global_sim
    - local_retriever.retrieve(query_embedding, top_k) -> list of chunk dicts with 'similarity'
    - global_retriever.retrieve(query_embedding) -> dict {community_id: score}
    """

    def __init__(self, chunks: List[Dict], local_retriever, global_retriever, alpha: float = 0.7, beta: float = 0.3):
        self.chunks = chunks
        self.local_retriever = local_retriever
        self.global_retriever = global_retriever
        self.alpha = alpha
        self.beta = beta

    def rank(self, query_embedding, top_k: int = 5) -> List[Dict]:
        # get candidates (we request extra to allow re-ranking)
        candidates = self.local_retriever.retrieve(query_embedding, top_k=top_k * 3)
        if not candidates:
            return []

        # local similarities
        local_scores = [c.get("similarity", 0.0) for c in candidates]
        local_norm = _normalize_scores(local_scores)

        # global community scores
        community_scores = self.global_retriever.retrieve(query_embedding)  # dict: cid->score
        # prepare final scores
        final_scores = []
        for i, c in enumerate(candidates):
            comm_id = c.get("community_id")
            gscore = 0.0
            if comm_id is not None:
                gscore = community_scores.get(comm_id, 0.0)
            # normalize gscore later across candidates
            final_scores.append((c, local_norm[i], gscore))

        # normalize global scores
        g_scores = [t[2] for t in final_scores]
        g_norm = _normalize_scores(g_scores)

        combined = []
        for i, (chunk, lnorm, _) in enumerate(final_scores):
            gnorm = g_norm[i] if i < len(g_norm) else 0.0
            final = self.alpha * lnorm + self.beta * gnorm
            combined.append((chunk, final))

        # sort and return top_k
        combined.sort(key=lambda x: x[1], reverse=True)
        top_chunks = [c for c, _ in combined[:top_k]]
        logger.info("Ranker: returning top %d chunks", len(top_chunks))
        return top_chunks
