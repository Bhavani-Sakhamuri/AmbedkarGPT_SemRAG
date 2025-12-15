import logging
from typing import List, Dict
import numpy as np

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


class RAGRanker:
    """
    Hybrid ranking: combines local retrieval score + global/community boost.
    """

    def __init__(self, chunks: List[Dict], local_retriever, global_retriever, alpha: float = 0.7, beta: float = 0.3):
        self.chunks = chunks
        self.local_retriever = local_retriever
        self.global_retriever = global_retriever
        self.alpha = alpha
        self.beta = beta

    def rank(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Dict]:
        # Local retrieval
        local_results = self.local_retriever.retrieve(query_embedding, top_k=top_k)

        # Global/community retrieval
        top_communities = self.global_retriever.retrieve(query_embedding)

        # Apply hybrid scoring
        ranked_chunks = []
        for chunk in local_results:
            score = chunk.get("score", 1.0)  # local score
            # Boost if chunk belongs to top community
            if "community_id" in chunk and chunk["community_id"] in top_communities:
                score += self.beta
            # Final score = weighted combination
            final_score = self.alpha * score + (1 - self.alpha) * score
            ranked_chunks.append((chunk, final_score))

        ranked_chunks.sort(key=lambda x: x[1], reverse=True)
        top_chunks = [c for c, _ in ranked_chunks[:top_k]]

        logger.info(f"Final ranked {len(top_chunks)} chunks")
        return top_chunks
