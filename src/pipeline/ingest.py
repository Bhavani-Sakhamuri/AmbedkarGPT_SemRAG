# src/pipeline/ingest.py

import argparse
import json
import logging
import pickle
import os
from typing import List, Dict

from src.chunking.semantic_chunker import SemanticChunker
from src.graph.graph_builder import GraphBuilder
from src.graph.entity_extractor import EntityExtractor
from src.graph.community_detector import CommunityDetector
from src.graph.summarizer import CommunitySummarizer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def ingest(config_path: str):
    import yaml

    logger.info("Loading config...")
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    pdf_path = config["paths"]["pdf"]
    chunks_json_path = config["paths"]["chunks_json"]
    kg_pkl_path = config["paths"]["kg_pkl"]
    community_summaries_path = config["paths"]["community_summaries"]

    # === Chunking ===
    logger.info("Extracting sentences from PDF...")
    chunker = SemanticChunker(config_path=config_path)
    sentence_objs = chunker.extract_sentences(pdf_path)

    logger.info("Generating semantic chunks...")
    chunks = chunker.create_chunks(sentence_objs)
    logger.info(f"Chunks generated: {len(chunks)}")

    # Save chunks
    os.makedirs(os.path.dirname(chunks_json_path), exist_ok=True)
    with open(chunks_json_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2)

    # === Entity & Relation Extraction ===
    logger.info("Extracting entities from chunks...")
    entity_extractor = EntityExtractor()

    extracted_data: List[Dict] = []

    for i, chunk in enumerate(chunks):
        #entities, relations = entity_extractor.extract(chunk["text"])
        extracted_chunk_list = entity_extractor.extract([chunk])
        extracted_chunk = extracted_chunk_list[0]

        extracted_data.append({
            "chunk_id": i,
            "provenance": chunk.get("provenance", {}),
            "entities": extracted_chunk.get("entities", []),
            "relations": extracted_chunk.get("relations", []),
        })

    # === Knowledge Graph ===
    logger.info("Building knowledge graph...")
    graph_builder = GraphBuilder()
    graph = graph_builder.build(extracted_data)

    logger.info(f"Saving KG to {kg_pkl_path}")
    os.makedirs(os.path.dirname(kg_pkl_path), exist_ok=True)
    with open(kg_pkl_path, "wb") as f:
        pickle.dump(graph, f)

    # === Community Detection ===
    logger.info("Detecting communities...")
    detector = CommunityDetector()
    communities = detector.detect(graph)
    logger.info(f"Detected {len(communities)} communities")

    # === Top-N Summaries (performance optimized) ===
    logger.info("Selecting Top-N communities for summarization...")
    sorted_communities = dict(
        sorted(communities.items(), key=lambda item: len(item[1]), reverse=True)
    )

    TOP_N = 50
    selected_communities = dict(list(sorted_communities.items())[:TOP_N])

    logger.info(f"Summarizing top {TOP_N} communities...")
    summarizer = CommunitySummarizer(community_summaries_path)

    summaries = summarizer.summarize(communities=selected_communities,chunks=chunks)

    logger.info("Saving community summaries...")
    with open(community_summaries_path, "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2)

    logger.info("Ingestion completed successfully!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    ingest(args.config)
