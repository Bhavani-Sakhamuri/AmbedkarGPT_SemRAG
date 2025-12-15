import logging
import spacy
from typing import List, Dict

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


class EntityExtractor:
    """
    Extracts entities and dependency-based relationships from text using spaCy.
    """

    def __init__(self, spacy_model: str = "en_core_web_sm"):
        self.nlp = spacy.load(spacy_model)

    def extract(self, chunks: List[Dict]) -> List[Dict]:
        all_extractions = []

        for chunk in chunks:
            doc = self.nlp(chunk["text"])

            entities = [
                {
                    "text": ent.text,
                    "label": ent.label_,
                    "start": ent.start_char,
                    "end": ent.end_char,
                }
                for ent in doc.ents
            ]

            relations = []
            for token in doc:
                if token.dep_ in ("nsubj", "dobj") and token.head.pos_ == "VERB":
                    relations.append(
                        {
                            "subject": token.text,
                            "relation": token.head.text,
                            "object": [child.text for child in token.head.children if child.dep_ == "dobj"],
                        }
                    )

            extraction = {
                "chunk_id": chunk["chunk_id"],
                "entities": entities,
                "relations": relations,
                "provenance": chunk["provenance"],
            }

            all_extractions.append(extraction)

        logger.info(f"Extracted entities from {len(all_extractions)} chunks")
        return all_extractions
