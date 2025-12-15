# src/graph/summarizer.py

import json
import logging
from pathlib import Path
from typing import Dict, List
from src.llm.llm_client import LLMClient

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

class CommunitySummarizer:
    """
    Summarizes each community based on the chunk texts associated with its nodes.
    Uses a safe prompt to avoid refusals.
    """

    def __init__(self, output_path: str):
        self.llm = LLMClient()
        self.output_path = output_path

    def summarize(self, communities: Dict[int, List[str]], chunks: List[Dict]) -> Dict[int, str]:
        summaries = {}

        # Map node_text -> list of chunk texts containing this node
        node_to_chunks = {}
        for chunk in chunks:
            text = chunk["text"]
            for node_text in communities.get(chunk.get("community_id", -1), []):
                if node_text.lower() in text.lower():
                    node_to_chunks.setdefault(node_text, []).append(text)

        for cid, nodes in communities.items():
            # Collect all chunk texts containing nodes from this community
            related_texts = []
            for chunk in chunks:
                if any(node.lower() in chunk["text"].lower() for node in nodes):
                    related_texts.append(chunk["text"])

            combined_text = "\n".join(related_texts[:5])  # limit for speed/safety

            prompt = f"""
You are a neutral academic summarizer.

You will receive:
1. A list of entity names from a Knowledge Graph community.
2. Original text excerpts from a historical/documentary source.

Your task:
- Produce a **neutral, factual summary** of the themes/topics discussed.
- DO NOT make any moral judgments, opinions, or claims.
- DO NOT rewrite sensitive content; just summarize the *topics mentioned*.
- If content is sensitive (religion, caste, politics), simply say: 
  "This community discusses themes related to <topic> based on the source text."

Entities:
{nodes}

Source text excerpts:
\"\"\" 
{combined_text}
\"\"\"

Now provide a short, factual summary (3–4 sentences) of what topics this community contains.
"""

            summary = self.llm.generate(prompt)
            summaries[cid] = summary

        Path(self.output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(self.output_path, "w", encoding="utf-8") as f:
            json.dump(summaries, f, indent=2, ensure_ascii=False)

        logger.info(f"Saved {len(summaries)} summaries → {self.output_path}")
        return summaries
