# src/chunking/semantic_chunker.py

import json
import uuid
import logging
from pathlib import Path
from typing import List, Dict

import numpy as np
import pdfplumber
import spacy
import yaml
from sentence_transformers import SentenceTransformer

from src.chunking.buffer_merger import BufferMerger


logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


class SemanticChunker:
    """
    Implements Algorithm 1: Semantic Chunking for SemRAG.
    """

    def __init__(self, config_path: str):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)

        chunk_cfg = self.config["chunking"]

        self.model = SentenceTransformer(chunk_cfg["embedding_model"])
        self.nlp = spacy.load(chunk_cfg["sentence_split_model"])

        self.buffer_merger = BufferMerger(
            cosine_threshold=chunk_cfg["cosine_merge_threshold"],
            max_tokens=chunk_cfg["max_tokens_per_chunk"],
        )

        self.store_embeddings = chunk_cfg["store_embeddings_in_chunks_json"]

    def extract_sentences(self, pdf_path: str) -> List[Dict]:
        sentences = []

        with pdfplumber.open(pdf_path) as pdf:
            for page_num, page in enumerate(pdf.pages):
                text = page.extract_text() or ""
                doc = self.nlp(text)

                for sent in doc.sents:
                    sentences.append(
                        {
                            "text": sent.text.strip(),
                            "page": page_num + 1,
                            "char_start": sent.start_char,
                            "char_end": sent.end_char,
                        }
                    )

        logger.info(f"Extracted {len(sentences)} sentences from PDF")
        return sentences

    def embed_sentences(self, sentences: List[str]) -> np.ndarray:
        embeddings = self.model.encode(sentences, normalize_embeddings=True)
        return embeddings

    def create_chunks(self, sentence_objs: List[Dict]) -> List[Dict]:
        chunks = []
        buffer_texts = []
        buffer_embeddings = []
        buffer_provenance = []

        for sent_obj in sentence_objs:
            text = sent_obj["text"]
            emb = self.model.encode(text, convert_to_numpy=True)

            if not buffer_texts:
                buffer_texts.append(text)
                buffer_embeddings.append(emb)
                #buffer_embeddings.append(embeddings.encode(sent_obj["text"]))
                buffer_provenance.append(sent_obj)
                continue

            merged_text = " ".join(buffer_texts + [text])
            buffer_mean_embedding = np.mean(buffer_embeddings, axis=0)

            if self.buffer_merger.should_merge(
                buffer_embedding=buffer_mean_embedding,
                new_embedding=emb,
                merged_text=merged_text,
            ):
                buffer_texts.append(text)
                buffer_embeddings.append(emb)
                #buffer_embeddings.append(embeddings.encode(sent_obj["text"]))
                buffer_provenance.append(sent_obj)
            else:
                chunks.append(self._flush_buffer(buffer_texts, buffer_embeddings, buffer_provenance))
                buffer_texts = [text]
                buffer_embeddings = [emb]
                buffer_provenance = [sent_obj]

        if buffer_texts:
            chunks.append(self._flush_buffer(buffer_texts, buffer_embeddings, buffer_provenance))

        logger.info(f"Generated {len(chunks)} semantic chunks")
        return chunks
    
    def _flush_buffer(self, texts, embeddings, provenance):
        chunk_text = " ".join(texts)
        chunk_embedding = np.mean(embeddings, axis=0)

        chunk = {
            "chunk_id": str(uuid.uuid4()),
            "text": chunk_text,
            "token_count": self.buffer_merger.estimate_tokens(chunk_text),
            "provenance": provenance,
        }

        if self.store_embeddings:
            chunk["embedding"] = chunk_embedding.tolist()

        return chunk

    def run(self, pdf_path: str, output_path: str):
        sentences = self.extract_sentences(pdf_path)
        sentence_texts = [s["text"] for s in sentences]

        embeddings = self.embed_sentences(sentence_texts)
        chunks = self.create_chunks(sentences, embeddings)

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(chunks, f, indent=2, ensure_ascii=False)

        logger.info(f"Chunks saved to {output_path}")
