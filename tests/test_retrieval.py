# tests/test_retrieval.py

import numpy as np
from src.retrieval.local_search import LocalGraphRetriever
from src.retrieval.global_search import GlobalGraphRetriever
from src.retrieval.ranker import RAGRanker

def test_local_retrieval():
    chunks = [{"chunk_id": "1", "embedding": [1.0, 0.0], "provenance": []}]
    graph = {}
    retriever = LocalGraphRetriever(chunks, graph)
    query_emb = np.array([1.0, 0.0])
    results = retriever.retrieve(query_emb)
    assert len(results) == 1
    assert results[0]["chunk_id"] == "1"

def test_global_retrieval():
    class DummyModel:
        def encode(self, text, normalize_embeddings=True):
            return np.array([1.0, 0.0])
    communities = {0: ["Node1"]}
    retriever = GlobalGraphRetriever(communities, DummyModel())
    query_emb = np.array([1.0, 0.0])
    top_comms = retriever.retrieve(query_emb)
    assert top_comms[0] == 0

def test_ranking():
    chunks = [{"chunk_id": "1", "embedding": [1.0, 0.0], "provenance": [], "community_id": 0}]
    class DummyLocal:
        def retrieve(self, q, top_k=5): return chunks
    class DummyGlobal:
        def retrieve(self, q, top_k=5): return [0]
    ranker = RAGRanker(chunks, DummyLocal(), DummyGlobal())
    query_emb = np.array([1.0, 0.0])
    top_chunks = ranker.rank(query_emb)
    assert top_chunks[0]["chunk_id"] == "1"
