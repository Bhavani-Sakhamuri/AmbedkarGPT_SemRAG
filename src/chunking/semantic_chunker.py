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
    Semantic chunking with token limits and overlapping sub-chunks.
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

        self.store_embeddings = chunk_cfg.get("store_embeddings_in_chunks_json", False)

        # New token limits for sub-chunks
        self.max_chunk_tokens = chunk_cfg.get("max_tokens_per_chunk", 1024)
        self.sub_chunk_tokens = chunk_cfg.get("sub_chunk_tokens", 128)
        self.sub_chunk_overlap = chunk_cfg.get("sub_chunk_overlap", 32)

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
        embeddings = self.model.encode(sentences, convert_to_numpy=True, normalize_embeddings=True)
        return embeddings

    def create_chunks(self, sentence_objs: List[Dict]) -> List[Dict]:
        chunks = []
        buffer_texts, buffer_embeddings, buffer_provenance = [], [], []

        for sent_obj in sentence_objs:
            text = sent_obj["text"]
            emb = self.model.encode(text, convert_to_numpy=True)

            if not buffer_texts:
                buffer_texts.append(text)
                buffer_embeddings.append(emb)
                buffer_provenance.append(sent_obj)
                continue

            merged_text = " ".join(buffer_texts + [text])
            buffer_mean_emb = np.mean(buffer_embeddings, axis=0)

            if self.buffer_merger.should_merge(buffer_mean_emb, emb, merged_text):
                buffer_texts.append(text)
                buffer_embeddings.append(emb)
                buffer_provenance.append(sent_obj)
            else:
                # Flush buffer into sub-chunks
                chunks.extend(self._flush_with_subchunks(buffer_texts, buffer_embeddings, buffer_provenance))
                buffer_texts, buffer_embeddings, buffer_provenance = [text], [emb], [sent_obj]

        if buffer_texts:
            chunks.extend(self._flush_with_subchunks(buffer_texts, buffer_embeddings, buffer_provenance))

        logger.info(f"Generated {len(chunks)} semantic chunks")
        return chunks

    def _flush_with_subchunks(self, texts, embeddings, provenance) -> List[Dict]:
        """
        Flush buffer into chunks, splitting into sub-chunks with overlap if too large.
        """
        full_text = " ".join(texts)
        full_emb = np.mean(embeddings, axis=0)
        tokens = full_text.split()  # crude tokenization by whitespace

        chunks = []
        start = 0
        while start < len(tokens):
            end = min(start + self.sub_chunk_tokens, len(tokens))
            sub_tokens = tokens[start:end]
            sub_text = " ".join(sub_tokens)
            sub_chunk = {
                "chunk_id": str(uuid.uuid4()),
                "text": sub_text,
                "token_count": len(sub_tokens),
                "provenance": provenance,
            }
            if self.store_embeddings:
                sub_chunk["embedding"] = full_emb.tolist()
            chunks.append(sub_chunk)
            start += self.sub_chunk_tokens - self.sub_chunk_overlap  # move with overlap
        return chunks

    def run(self, pdf_path: str, output_path: str) -> List[Dict]:
        sentences = self.extract_sentences(pdf_path)
        chunks = self.create_chunks(sentences)

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(chunks, f, indent=2, ensure_ascii=False)

        logger.info(f"Chunks saved to {output_path}")
        return chunks
