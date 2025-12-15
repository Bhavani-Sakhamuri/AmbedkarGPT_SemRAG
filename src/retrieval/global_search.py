# src/retrieval/global_search.py

import logging
import numpy as np
from typing import Dict, List
from src.retrieval.local_search import LocalGraphRetriever

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


class GlobalGraphRetriever:
    """
    Implements global RAG retrieval (Equation 5) using community-level summaries.
    """

    def __init__(self, community_summaries: Dict[int, str], embedding_model):
        self.community_summaries = community_summaries
        self.model = embedding_model
        # Precompute embeddings for summaries
        self.community_embeddings = {
            cid: self.model.encode(text, normalize_embeddings=True)
            for cid, text in community_summaries.items()
        }

    @staticmethod
    def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
        return float(np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2)))

    def retrieve(self, query_embedding: np.ndarray, top_k: int = 3) -> List[int]:
        scores = []
        for cid, emb in self.community_embeddings.items():
            sim = self.cosine_similarity(query_embedding, emb)
            scores.append((cid, sim))

        scores.sort(key=lambda x: x[1], reverse=True)
        top_communities = [cid for cid, _ in scores[:top_k]]

        logger.info(f"Retrieved top {top_k} communities (global)")
        return top_communities
