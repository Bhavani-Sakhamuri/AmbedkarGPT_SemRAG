# src/pipeline/ambedkargpt.py

import logging
import pickle
import json
from pathlib import Path
import yaml
from sentence_transformers import SentenceTransformer

from src.retrieval.local_search import LocalGraphRetriever
from src.retrieval.global_search import GlobalGraphRetriever
from src.retrieval.ranker import RAGRanker
from src.llm.answer_generator import AnswerGenerator
from src.graph.summarizer import CommunitySummarizer
from src.graph.community_detector import CommunityDetector

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


class AmbedkarGPTPipeline:
    def __init__(self, config_path: str):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)

        self.chunks_path = self.config["paths"]["chunks_json"]
        self.kg_path = self.config["paths"]["kg_pkl"]
        self.community_path = self.config["paths"]["community_summaries"]

        # sentence-transformer (for query embedding)
        self.embedding_model = SentenceTransformer(self.config["chunking"]["embedding_model"])

        # hyperparams
        self.top_n_communities = self.config.get("summarization", {}).get("top_n", 50)
        self.summary_batch_size = self.config.get("summarization", {}).get("batch_size", 1)
        self.alpha = self.config.get("retrieval", {}).get("alpha", 0.7)
        self.beta = self.config.get("retrieval", {}).get("beta", 0.3)

        self.answer_gen = AnswerGenerator()

    def _load_chunks_and_kg(self):
        with open(self.chunks_path, "r", encoding="utf-8") as f:
            chunks = json.load(f)
        with open(self.kg_path, "rb") as f:
            kg = pickle.load(f)
        return chunks, kg

    def _ensure_community_summaries(self, chunks, kg):
        # load existing if present
        if Path(self.community_path).exists():
            logger.info("Loading existing community summaries...")
            with open(self.community_path, "r", encoding="utf-8") as f:
                community_summaries = json.load(f)
            return community_summaries

        # detect communities
        detector = CommunityDetector()
        communities = detector.detect(kg)
        logger.info("Detected %d communities", len(communities))

        # summarizer: build summaries from chunks and communities
        summarizer = CommunitySummarizer(
            output_path=self.community_path,
            top_n=self.top_n_communities,
            batch_size=self.summary_batch_size,
            summary_sentences=self.config.get("summarization", {}).get("sentences", 3),
        )
        community_summaries = summarizer.summarize(communities, chunks)
        return community_summaries

    def run(self, query: str, top_k: int = 5):
        chunks, kg = self._load_chunks_and_kg()
        community_summaries = self._ensure_community_summaries(chunks, kg)

        # encode query
        q_emb = self.embedding_model.encode(query, normalize_embeddings=True)

        # retrievers
        local_ret = LocalGraphRetriever(chunks, kg)
        global_ret = GlobalGraphRetriever(community_summaries, self.embedding_model)

        ranker = RAGRanker(chunks, local_ret, global_ret, alpha=self.alpha, beta=self.beta)
        top_chunks = ranker.rank(q_emb, top_k=top_k)

        # generate answer
        answer = self.answer_gen.generate_answer(query, top_chunks)
        return answer


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()

    pipeline = AmbedkarGPTPipeline(args.config)

    print("\nAmbedkarGPT (Interactive Mode)")
    print("Type your question and press Enter.")
    print("Type 'quit', 'exit', or 'q' to stop.\n")

    while True:
        query = input("🔍 Ask a question: ").strip()

        if query.lower() in ["quit", "exit", "q"]:
            print("Exiting AmbedkarGPT. Goodbye!")
            break

        if not query:
            print("⚠️ Please enter a valid query.\n")
            continue

        print("\n=== ANSWER ===\n")
        try:
            answer = pipeline.run(query)
            print(answer)
        except Exception as e:
            print(f"❌ Error: {e}")

        print("\n---------------------------------------------\n")
