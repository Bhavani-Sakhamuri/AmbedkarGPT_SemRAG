# src/chunking/buffer_merger.py

import numpy as np
from typing import List, Dict


class BufferMerger:
    """
    Implements the core buffer merging logic for Algorithm 1 (Semantic Chunking).
    This class is intentionally stateless and deterministic for unit testing.
    """

    def __init__(self, cosine_threshold: float, max_tokens: int):
        self.cosine_threshold = cosine_threshold
        self.max_tokens = max_tokens

    @staticmethod
    def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
        return float(np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2)))

    @staticmethod
    def estimate_tokens(text: str) -> int:
        """
        Approximate token count using whitespace heuristic.
        Deterministic and testable.
        """
        return len(text.split())

    def should_merge(
        self,
        buffer_embedding: np.ndarray,
        new_embedding: np.ndarray,
        merged_text: str,
    ) -> bool:
        sim = self.cosine_similarity(buffer_embedding, new_embedding)
        token_count = self.estimate_tokens(merged_text)

        if sim < self.cosine_threshold:
            return False

        if token_count > self.max_tokens:
            return False

        return True
