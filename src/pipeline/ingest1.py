# src/pipeline/ingest.py

import argparse
import json
import logging
import pickle
import os

#from sentence_transformers import SentenceTransformer
from langchain_community.document_loaders import PyPDFLoader

from src.chunking.semantic_chunker import SemanticChunker
from src.graph.graph_builder import GraphBuilder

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

    logger.info(f"Loading PDF: {pdf_path}")
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()

    full_text = "\n".join([p.page_content for p in pages])
    # Load embeddings model
    #emb_model = SentenceTransformer(config["chunking"]["embedding_model"])
    # === Chunking ===
    # Initialize SemanticChunker with config.yaml path
    chunker = SemanticChunker(config_path=config_path)

    logger.info("Generating chunks...")

    # Split text into sentences dicts
    doc = chunker.nlp(full_text)
    sentences = [{"text": sent.text.strip()} for sent in doc.sents]

    # Generate chunks
    chunks = chunker.create_chunks(sentences, chunker.model)
    logger.info(f"Chunks generated: {len(chunks)}")

    #logger.info("Generating chunks...")
    #chunks = chunker.create_chunks(full_text, chunker.model)

    # === Store chunks & embeddings ===
    #logger.info(f"Saving chunks to {chunks_json_path}")
    os.makedirs(os.path.dirname(chunks_json_path), exist_ok=True)

    with open(chunks_json_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2)

    # === Build Graph ===
    logger.info("Building knowledge graph...")
    graph_builder = GraphBuilder()
    graph = graph_builder.build(chunks)

    logger.info(f"Saving KG to {kg_pkl_path}")
    os.makedirs(os.path.dirname(kg_pkl_path), exist_ok=True)

    with open(kg_pkl_path, "wb") as f:
        pickle.dump(graph, f)

    logger.info("Ingestion completed successfully!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    ingest(args.config)
