# src/retrieval/local_search.py

import logging
import numpy as np
import networkx as nx
from typing import List, Dict, Tuple

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


class LocalGraphRetriever:
    """
    Implements local RAG retrieval (Equation 4).
    """

    def __init__(self, chunks: List[Dict], graph: nx.Graph):
        self.chunks = chunks
        self.graph = graph
        # Build a simple chunk_id → embedding lookup
        self.chunk_embeddings = {
            chunk["chunk_id"]: np.array(chunk["embedding"]) for chunk in chunks if "embedding" in chunk
        }

    @staticmethod
    def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
        return float(np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2)))

    def retrieve(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Dict]:
        scores = []

        for chunk_id, emb in self.chunk_embeddings.items():
            score = self.cosine_similarity(query_embedding, emb)

            # Graph proximity factor: number of neighbors (simple heuristic)
            neighbors = list(self.graph.neighbors(chunk_id)) if self.graph.has_node(chunk_id) else []
            score += 0.1 * len(neighbors)  # tweakable weight

            scores.append((chunk_id, score))

        # Sort descending
        scores.sort(key=lambda x: x[1], reverse=True)
        top_chunks = [self._get_chunk(cid) for cid, _ in scores[:top_k]]

        logger.info(f"Retrieved top {top_k} chunks (local)")
        return top_chunks

    def _get_chunk(self, chunk_id: str) -> Dict:
        for c in self.chunks:
            if c["chunk_id"] == chunk_id:
                return c
        return {}
